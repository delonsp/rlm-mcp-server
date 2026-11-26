"""rlm_upload_link: link pré-assinado p/ enviar arquivo LOCAL ao MinIO sem credencial.

Cobre validação de chave/validade, recusa de sobrescrita, rate limit compartilhado,
formato da resposta (curl + próximo passo), anúncio no wire e a chamada real ao
SDK minio (assinatura offline, com região fixa p/ não sondar a rede).
"""

from urllib.parse import parse_qs, urlparse

import pytest

from rlm_mcp.rate_limiter import RateLimitExceeded, SlidingWindowRateLimiter
from rlm_mcp.tools.context import ToolContext
from rlm_mcp.tools.handlers import s3_tools
from rlm_mcp.tools.handlers.s3_tools import _validate_upload_key, rlm_upload_link


class FakeS3:
    def __init__(self, existing=()):
        self.existing = set(existing)
        self.presign_calls = []

    def object_exists(self, bucket, key):
        return (bucket, key) in self.existing

    def get_presigned_put_url(self, bucket, key, expires=3600):
        self.presign_calls.append((bucket, key, expires))
        return f"https://s3.example.com/{bucket}/{key}?X-Amz-Signature=abc&X-Amz-Expires={expires}"


@pytest.fixture
def fake_s3(monkeypatch):
    s3 = FakeS3(existing={("claude-code", "pdfs/ja_existe.pdf")})
    monkeypatch.setattr(s3_tools, "require_s3_configured", lambda: (s3, None))
    return s3


def _ctx(max_requests=10):
    return ToolContext(
        repl=None,
        task_manager=None,
        upload_rate_limiter=SlidingWindowRateLimiter(max_requests=max_requests, window_seconds=60),
        call_tool=lambda *a, **k: {},
        client_id="teste",
    )


def _text(res):
    return res["content"][0]["text"]


@pytest.mark.parametrize("key", [
    "", "   ", "/abs/x.pdf", "a/../b.pdf", "./x.pdf", "a//b.pdf", "a/", "a\\b.pdf",
    "a\nb.pdf", "x" * 1025, None, 123,
])
def test_chave_invalida_e_recusada(key):
    assert _validate_upload_key(key) is not None


@pytest.mark.parametrize("key", ["pdfs/livro.pdf", "a.txt", "pdfs/sub/Livro Novo (2ª ed).pdf"])
def test_chave_valida_passa(key):
    assert _validate_upload_key(key) is None


def test_sucesso_devolve_curl_com_link_e_proximo_passo(fake_s3):
    res = rlm_upload_link({"key": "pdfs/livro.pdf"}, _ctx())
    assert not res.get("isError")
    txt = _text(res)
    assert fake_s3.presign_calls == [("claude-code", "pdfs/livro.pdf", 15 * 60)]
    assert "curl -sS --fail -X PUT -H 'Content-Type: application/pdf' -T '<ARQUIVO_LOCAL>'" in txt
    assert "'https://s3.example.com/claude-code/pdfs/livro.pdf?X-Amz-Signature=abc&X-Amz-Expires=900'" in txt
    assert 'rlm_process_pdf(key="pdfs/livro.pdf")' in txt


def test_validade_customizada_e_bucket_no_proximo_passo(fake_s3):
    res = rlm_upload_link({"key": "data/x.csv", "bucket": "outro", "expires_minutes": 60}, _ctx())
    assert not res.get("isError")
    assert fake_s3.presign_calls == [("outro", "data/x.csv", 3600)]
    assert 'rlm_load_s3(key="data/x.csv", bucket="outro", name="<nome>")' in _text(res)


@pytest.mark.parametrize("minutes", [0, 61, -5, "abc", None])
def test_validade_fora_do_limite_e_recusada(fake_s3, minutes):
    res = rlm_upload_link({"key": "pdfs/a.pdf", "expires_minutes": minutes}, _ctx())
    assert res["isError"] is True
    assert fake_s3.presign_calls == []


def test_nao_sobrescreve_sem_overwrite(fake_s3):
    res = rlm_upload_link({"key": "pdfs/ja_existe.pdf"}, _ctx())
    assert res["isError"] is True
    assert "já existe" in _text(res)
    assert fake_s3.presign_calls == []


def test_overwrite_true_libera(fake_s3):
    res = rlm_upload_link({"key": "pdfs/ja_existe.pdf", "overwrite": True}, _ctx())
    assert not res.get("isError")
    assert len(fake_s3.presign_calls) == 1


def test_chave_invalida_nao_gera_link(fake_s3):
    res = rlm_upload_link({"key": "../segredo"}, _ctx())
    assert res["isError"] is True
    assert fake_s3.presign_calls == []


def test_rate_limit_compartilhado_de_upload(fake_s3):
    ctx = _ctx(max_requests=1)
    rlm_upload_link({"key": "pdfs/a.pdf"}, ctx)
    with pytest.raises(RateLimitExceeded):
        rlm_upload_link({"key": "pdfs/b.pdf"}, ctx)


def test_falha_ao_gerar_nao_consome_cota(monkeypatch):
    class Quebrado(FakeS3):
        def get_presigned_put_url(self, bucket, key, expires=3600):
            raise RuntimeError("minio fora")

    monkeypatch.setattr(s3_tools, "require_s3_configured", lambda: (Quebrado(), None))
    ctx = _ctx(max_requests=1)
    res = rlm_upload_link({"key": "pdfs/a.pdf"}, ctx)
    assert res["isError"] is True
    assert ctx.upload_rate_limiter.check("teste").allowed


def test_tool_anunciada_no_wire():
    from rlm_mcp.http_server import _ANNOUNCED_TOOL_NAMES
    assert "rlm_upload_link" in _ANNOUNCED_TOOL_NAMES


def test_sdk_minio_real_gera_put_assinado_com_validade():
    """Chama o minio-py instalado (sem rede: região fixa) pelo mesmo caminho do servidor."""
    from minio import Minio
    from rlm_mcp.s3_client import S3Client

    client = S3Client()
    client._client = Minio("s3.example.com", access_key="AK", secret_key="SK", secure=True, region="us-east-1")
    url = client.get_presigned_put_url("claude-code", "pdfs/livro.pdf", expires=900)

    parsed = urlparse(url)
    qs = parse_qs(parsed.query)
    assert parsed.scheme == "https" and parsed.netloc == "s3.example.com"
    assert parsed.path == "/claude-code/pdfs/livro.pdf"
    assert qs["X-Amz-Expires"] == ["900"]
    assert qs["X-Amz-SignedHeaders"] == ["host"]  # Content-Type livre no curl
    assert "X-Amz-Signature" in qs
