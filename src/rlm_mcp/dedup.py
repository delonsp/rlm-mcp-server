"""
Detecção de conteúdo repetido na carga (2026-11-26).

Antes só havia checagens por NOME (skip_if_exists, overwrite do upload_link,
add idempotente na coleção): o mesmo documento entrava livre com outro nome
(resumo + PDF completo, a mesma aula com dois nomes de arquivo, um livro inteiro
dentro de outra variável). Cada texto agora ganha uma impressão digital:

- exact: sha256 dos tokens normalizados (ignora acento, caixa, pontuação e
  quebra de linha) → "idêntico".
- sample: amostra determinística (1/16) dos hashes de 6-gramas de palavras →
  estima quanto de A está contido em B, robusto a quebra de linha/markup.

Política: a carga RECUSA só conteúdo idêntico a OUTRA variável (allow_duplicate
força). Sobreposição alta (>= 90%) só AVISA — pode ser intencional (resumo ao
lado do original). A checagem nunca derruba uma carga: erro aqui vira log.
"""

from __future__ import annotations

import hashlib
import logging
import re
import threading
import time
import unicodedata
import zlib
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger("rlm-mcp.dedup")

K = 6                    # palavras por shingle
SAMPLE_MOD = 16          # guarda 1/16 dos shingles (amostra consistente entre textos)
MIN_TOKENS_EXACT = 50    # textos minúsculos não são recusados (notas, testes)
MIN_SAMPLE_NEAR = 30     # ~500 palavras: abaixo disso a estimativa é ruído
NEAR_THRESHOLD = 0.90
MAX_REPORTED = 3

_TOKEN = re.compile(r"[a-z0-9]+")
_P = np.uint64(1099511628211)
_MIX = np.uint64(0x9E3779B97F4A7C15)


@dataclass
class Fingerprint:
    exact: str
    n_tokens: int
    text_len: int
    sample: np.ndarray  # uint64, ordenado e único


@dataclass
class DupReport:
    fp: Fingerprint
    identical: list[str] = field(default_factory=list)
    near: list[tuple[str, float, str]] = field(default_factory=list)  # (outra, fração, "dentro"|"contem")


def _tokens(text: str) -> list[str]:
    norm = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return _TOKEN.findall(norm)


def compute(text: str) -> Fingerprint:
    toks = _tokens(text)
    exact = hashlib.sha256(" ".join(toks).encode()).hexdigest()
    n = len(toks)
    if n < K:
        return Fingerprint(exact, n, len(text), np.empty(0, dtype=np.uint64))
    ids = np.fromiter((zlib.crc32(t.encode()) for t in toks), dtype=np.uint64, count=n)
    m = n - K + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for i in range(K):
            h = h * _P + ids[i:i + m]
        h ^= h >> np.uint64(29)
        h *= _MIX
        h ^= h >> np.uint64(32)
    sample = np.unique(h[h % np.uint64(SAMPLE_MOD) == 0])
    return Fingerprint(exact, n, len(text), sample)


class FingerprintStore:
    """Cache em memória + tabela `fingerprints` do SQLite."""

    def __init__(self):
        self._fps: dict[str, Fingerprint] = {}
        self._lock = threading.RLock()
        self._loaded = False

    def _persistence(self):
        from .persistence import get_persistence
        return get_persistence()

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            try:
                for name, exact, n_tokens, text_len, blob in self._persistence().load_fingerprints():
                    self._fps[name] = Fingerprint(exact, n_tokens, text_len,
                                                  np.frombuffer(blob, dtype="<u8").astype(np.uint64))
            except Exception as e:
                logger.warning(f"Não carreguei impressões digitais do banco: {e}")
            self._loaded = True

    def items(self) -> list[tuple[str, Fingerprint]]:
        self._ensure_loaded()
        with self._lock:
            return list(self._fps.items())

    def get(self, name: str) -> Optional[Fingerprint]:
        self._ensure_loaded()
        with self._lock:
            return self._fps.get(name)

    def put(self, name: str, fp: Fingerprint, persist: bool = True) -> None:
        self._ensure_loaded()
        with self._lock:
            self._fps[name] = fp
        if persist:
            self._persistence().save_fingerprint(
                name, fp.exact, fp.n_tokens, fp.text_len, fp.sample.astype("<u8").tobytes())

    def forget(self, name: str) -> None:
        with self._lock:
            self._fps.pop(name, None)
        try:
            self._persistence().delete_fingerprint(name)
        except Exception:
            pass

    def reset(self) -> None:
        """Só para testes: esquece o cache (o banco do teste é outro)."""
        with self._lock:
            self._fps.clear()
            self._loaded = False


store = FingerprintStore()
# fp calculada no guard antes da carga, reaproveitada no record (evita 2x CPU)
_pending: dict[str, Fingerprint] = {}
_pending_lock = threading.Lock()


def fp_for(name: str, value: str) -> Fingerprint:
    """Impressão digital atual de uma variável (recalcula se o texto mudou)."""
    fp = store.get(name)
    if fp is None or fp.text_len != len(value):
        fp = compute(value)
        store.put(name, fp)
    return fp


def _overlap(a: Fingerprint, b: Fingerprint) -> tuple[float, float]:
    if len(a.sample) < MIN_SAMPLE_NEAR or len(b.sample) < MIN_SAMPLE_NEAR:
        return 0.0, 0.0
    inter = np.intersect1d(a.sample, b.sample, assume_unique=True).size
    return inter / len(a.sample), inter / len(b.sample)


def check(name: str, text: str) -> DupReport:
    fp = compute(text)
    report = DupReport(fp)
    for other, ofp in store.items():
        if other == name:
            continue
        if fp.n_tokens >= MIN_TOKENS_EXACT and ofp.exact == fp.exact:
            report.identical.append(other)
            continue
        a_in_b, b_in_a = _overlap(fp, ofp)
        if a_in_b >= NEAR_THRESHOLD:
            report.near.append((other, a_in_b, "dentro"))
        elif b_in_a >= NEAR_THRESHOLD:
            report.near.append((other, b_in_a, "contem"))
    report.identical.sort()
    report.near.sort(key=lambda x: -x[1])
    report.near = report.near[:MAX_REPORTED]
    return report


def _names(names: list[str]) -> str:
    shown = ", ".join(f"'{n}'" for n in names[:MAX_REPORTED])
    return shown + (f" e mais {len(names) - MAX_REPORTED}" if len(names) > MAX_REPORTED else "")


def warning_text(name: str, report: DupReport, allowed_identical: bool = False) -> str:
    lines = []
    if allowed_identical and report.identical:
        lines.append(f"⚠️ Cópia IDÊNTICA de {_names(report.identical)} carregada (allow_duplicate=true).")
    for other, pct, kind in report.near:
        if kind == "dentro":
            lines.append(f"⚠️ Possível repetição: ~{pct:.0%} deste conteúdo já está em '{other}'.")
        else:
            lines.append(f"⚠️ Possível repetição: este conteúdo contém ~{pct:.0%} de '{other}', que já existe.")
    if lines:
        lines.append(f"Se foi engano: rlm_clear(name='{name}') apaga de vez.")
    return "\n".join(lines)


def guard(name: str, text, allow_duplicate: bool = False) -> tuple[Optional[dict], str]:
    """Chamar ANTES de carregar. Devolve (resposta_de_recusa | None, aviso).

    Só textos são checados. Falha interna nunca bloqueia a carga.
    """
    if not isinstance(text, str):
        return None, ""
    try:
        report = check(name, text)
    except Exception as e:
        logger.warning(f"Checagem de repetição falhou para '{name}' (carga segue): {e}")
        return None, ""
    if report.identical and not allow_duplicate:
        msg = (f"Recusado: o conteúdo de '{name}' é IDÊNTICO ao de {_names(report.identical)}, "
               f"que já existe no RLM. Nada foi carregado.\n"
               f"Se quiser mesmo uma segunda cópia, repita com allow_duplicate=true.")
        return {"content": [{"type": "text", "text": msg}], "isError": True}, ""
    with _pending_lock:
        _pending[name] = report.fp
    return None, warning_text(name, report, allowed_identical=bool(report.identical))


def record(name: str, value) -> None:
    """Chamado ao persistir (persist_and_index): grava a impressão digital."""
    if not isinstance(value, str):
        return
    try:
        with _pending_lock:
            fp = _pending.pop(name, None)
        if fp is None or fp.text_len != len(value):
            fp = compute(value)
        store.put(name, fp)
    except Exception as e:
        logger.warning(f"Não gravei a impressão digital de '{name}': {e}")


def forget(name: str) -> None:
    with _pending_lock:
        _pending.pop(name, None)
    store.forget(name)


def collection_warnings(repl, new_names: list[str], all_members: list[str]) -> str:
    """Avisos quando um membro novo repete outro membro da mesma coleção."""
    lines = []
    try:
        for a in new_names:
            va = repl.variables.get(a)
            if not isinstance(va, str):
                continue
            fa = fp_for(a, va)
            for b in all_members:
                if b == a or (b in new_names and b < a):
                    continue
                vb = repl.variables.get(b)
                if not isinstance(vb, str):
                    continue
                fb = fp_for(b, vb)
                if fa.n_tokens >= MIN_TOKENS_EXACT and fa.exact == fb.exact:
                    lines.append(f"⚠️ '{a}' é IDÊNTICA a '{b}', que já está nesta coleção.")
                    continue
                a_in_b, b_in_a = _overlap(fa, fb)
                if a_in_b >= NEAR_THRESHOLD:
                    lines.append(f"⚠️ ~{a_in_b:.0%} de '{a}' já está em '{b}' (mesma coleção).")
                elif b_in_a >= NEAR_THRESHOLD:
                    lines.append(f"⚠️ '{a}' contém ~{b_in_a:.0%} de '{b}' (mesma coleção).")
    except Exception as e:
        logger.warning(f"Checagem de repetição na coleção falhou: {e}")
        return ""
    if lines:
        lines.append("A busca da coleção mostraria o mesmo trecho mais de uma vez. "
                     "Para tirar uma delas: rlm_collection(action=\"remove\", name=..., vars=[...]).")
    return "\n".join(lines)


def backfill(repl, pause_s: float = 0.05) -> int:
    """Calcula impressões digitais das variáveis persistidas que ainda não têm.

    Roda em thread de fundo no startup; cede a CPU entre variáveis.
    """
    from .persistence import get_persistence
    done = 0
    try:
        persisted = {v["name"] for v in get_persistence().list_variables()}
        for name in sorted(persisted):
            value = repl.variables.get(name)
            if not isinstance(value, str):
                continue
            fp = store.get(name)
            if fp is not None and fp.text_len == len(value):
                continue
            store.put(name, compute(value))
            done += 1
            time.sleep(pause_s)
        logger.info(f"Impressões digitais: {done} calculadas no backfill")
    except Exception as e:
        logger.warning(f"Backfill de impressões digitais interrompido: {e}")
    return done


def start_backfill(repl) -> threading.Thread:
    t = threading.Thread(target=backfill, args=(repl,), name="dedup-backfill", daemon=True)
    t.start()
    return t
