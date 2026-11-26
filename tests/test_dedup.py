"""Checagem de conteúdo repetido na carga e na coleção (dedup.py, 2026-11-26).

Contrato: idêntico a OUTRA variável → recusado (allow_duplicate força);
>= 90% contido (em qualquer direção) → carrega com aviso; mesmo nome → recarga
normal; texto pequeno → nunca recusado; rlm_clear esquece a impressão digital.
"""
import random
import sqlite3
import uuid

from rlm_mcp import dedup
from rlm_mcp import http_server as hs
from rlm_mcp.persistence import get_persistence

_WORDS = ("alfa beta gama delta epsilon zeta eta teta iota kapa lambda mi ni csi omicron pi ro sigma "
          "tau upsilon fi qui psi omega cobre ferro zinco selenio magnesio iodo cromo boro").split()


def _doc(seed, n_words=1500):
    rnd = random.Random(seed)
    words = [rnd.choice(_WORDS) + str(rnd.randint(0, 999)) for _ in range(n_words)]
    lines = [" ".join(words[i:i + 12]) for i in range(0, len(words), 12)]
    return "\n".join(lines)


def _n(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _load(name, text, **kw):
    return hs.call_tool("rlm_load_data", {"name": name, "data": text, **kw})


def _t(res):
    return res["content"][0]["text"]


def test_impressao_digital_ignora_formatacao():
    a = dedup.compute("Água  Mineral\nCOM gás! — 10 mg")
    b = dedup.compute("agua mineral com gas 10 mg")
    c = dedup.compute("agua mineral sem gas 10 mg")
    assert a.exact == b.exact != c.exact


def test_contencao_estimada():
    big = _doc(1, 6000)
    part = "\n".join(big.splitlines()[:200])  # ~2400 palavras de dentro do grande
    fa, fb = dedup.compute(part), dedup.compute(big)
    a_in_b, b_in_a = dedup._overlap(fa, fb)
    assert a_in_b > 0.95 and b_in_a < 0.6
    other = dedup.compute(_doc(2, 3000))
    assert dedup._overlap(fa, other)[0] < 0.05


def test_identico_com_outro_nome_e_recusado():
    text = _doc(10)
    a, b = _n("dup_a"), _n("dup_b")
    assert not _load(a, text).get("isError")
    res = _load(b, "  " + text.replace("\n", " \n"))  # mesma coisa, formatação diferente
    assert res["isError"] is True
    assert "IDÊNTICO" in _t(res) and a in _t(res)
    assert b not in hs.repl.variables
    assert not get_persistence().variable_exists(b)


def test_allow_duplicate_forca_e_avisa():
    text = _doc(11)
    a, b = _n("dup_a"), _n("dup_b")
    _load(a, text)
    res = _load(b, text, allow_duplicate=True)
    assert not res.get("isError"), res
    assert "Cópia IDÊNTICA" in _t(res) and b in hs.repl.variables


def test_mesmo_nome_recarrega_sem_recusa():
    text = _doc(12)
    a = _n("same")
    _load(a, text)
    res = _load(a, text)
    assert not res.get("isError"), res
    assert "IDÊNTIC" not in _t(res)


def test_parcial_avisa_nas_duas_direcoes():
    big = _doc(13, 6000)
    part = "\n".join(big.splitlines()[:200])
    g, p = _n("grande"), _n("parte")
    _load(g, big)
    res = _load(p, part)
    assert not res.get("isError"), res
    assert f"já está em '{g}'" in _t(res)
    # carregar o grande depois do pedaço: avisa que CONTÉM o existente
    g2 = _n("grande2")
    hs.call_tool("rlm_clear", {"name": g})
    res2 = _load(g2, big)
    assert f"contém" in _t(res2) and p in _t(res2)


def test_texto_pequeno_nunca_recusado():
    a, b = _n("mini_a"), _n("mini_b")
    _load(a, "nota curta igual")
    res = _load(b, "nota curta igual")
    assert not res.get("isError"), res


def test_clear_esquece_impressao_digital():
    text = _doc(14)
    a, b = _n("gone"), _n("again")
    _load(a, text)
    assert dedup.store.get(a) is not None
    hs.call_tool("rlm_clear", {"name": a})
    assert dedup.store.get(a) is None
    with sqlite3.connect(get_persistence().db_path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM fingerprints WHERE var_name=?", (a,)).fetchone()[0] == 0
    assert not _load(b, text).get("isError")  # o original foi apagado: não é mais repetição


def test_colecao_avisa_membro_repetido():
    big = _doc(15, 5000)
    part = "\n".join(big.splitlines()[:150])
    g, p, coll = _n("cg"), _n("cp"), _n("coll")
    _load(g, big)
    _load(p, part)
    hs.call_tool("rlm_collection", {"action": "create", "name": coll})
    hs.call_tool("rlm_collection", {"action": "add", "name": coll, "vars": [g]})
    res = hs.call_tool("rlm_collection", {"action": "add", "name": coll, "vars": [p]})
    assert not res.get("isError"), res
    assert "mesma coleção" in _t(res) and g in _t(res)


def test_backfill_preenche_quem_nao_tem():
    text = _doc(16)
    a = _n("bf")
    _load(a, text)
    dedup.forget(a)  # simula variável antiga, sem impressão digital
    assert dedup.store.get(a) is None
    dedup.backfill(hs.repl, pause_s=0)
    assert dedup.store.get(a) is not None


def test_falha_interna_nao_bloqueia_carga(monkeypatch):
    monkeypatch.setattr(dedup, "check", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    res = _load(_n("safe"), _doc(17))
    assert not res.get("isError"), res
