"""rlm_clear(name) apaga DE VEZ; rlm_clear(all=true) só libera a memória.

Até 2026-11 o rlm_clear(name) só tirava da memória e a variável voltava no
reinício (delete_variable existia, nunca ligado). Estes testes travam o contrato
novo: banco + índice + embeddings + coleções somem; all=true não toca no banco.
"""
import sqlite3
import uuid

from rlm_mcp import http_server as hs
from rlm_mcp.persistence import get_persistence
from rlm_mcp.tools.schemas import TOOL_SCHEMAS


def _name(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:8]}"


def _text(res):
    return res["content"][0]["text"]


def _load(name, text="conteúdo de teste do clear"):
    res = hs.call_tool("rlm_load_data", {"name": name, "data": text})
    assert not res.get("isError"), res
    assert get_persistence().variable_exists(name)


def _rows(table, col, name):
    with sqlite3.connect(get_persistence().db_path) as conn:
        return conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} = ?", (name,)).fetchone()[0]


def test_clear_name_apaga_do_banco_indice_e_embeddings():
    name = _name("clr")
    _load(name)
    p = get_persistence()
    with sqlite3.connect(p.db_path) as conn:  # garante linhas dependentes para provar a limpeza
        conn.execute("INSERT OR REPLACE INTO indices (var_name, index_data, terms_count, created_at) VALUES (?, ?, 0, 'x')", (name, b"x"))
        cols = [r[1] for r in conn.execute("PRAGMA table_info(embeddings)")]
        vals = {c: 0 for c in cols if c != "id"}
        vals.update({"var_name": name, "chunk_text": "t"})
        for c in cols:
            if c == "embedding":
                vals[c] = b"x"
        conn.execute(f"INSERT INTO embeddings ({', '.join(vals)}) VALUES ({', '.join('?' * len(vals))})", list(vals.values()))
    assert _rows("indices", "var_name", name) == 1 and _rows("embeddings", "var_name", name) == 1

    res = hs.call_tool("rlm_clear", {"name": name})
    assert not res.get("isError"), res
    assert "apagada de vez" in _text(res)
    assert name not in hs.repl.variables
    assert not p.variable_exists(name)
    assert p.load_variable(name) is None
    assert _rows("indices", "var_name", name) == 0
    assert _rows("embeddings", "var_name", name) == 0


def test_clear_name_tira_das_colecoes():
    name, coll = _name("clc"), _name("coll")
    _load(name, "tatu bola amarelo")
    hs.call_tool("rlm_collection", {"action": "create", "name": coll})
    hs.call_tool("rlm_collection", {"action": "add", "name": coll, "vars": [name]})
    res = hs.call_tool("rlm_clear", {"name": name})
    assert not res.get("isError"), res
    assert coll in _text(res)
    assert name not in get_persistence().get_collection_vars(coll)
    assert get_persistence().get_collection_info(coll) is not None  # a coleção continua


def test_clear_variavel_so_em_memoria():
    name = _name("clm")
    hs.repl.variables[name] = "criada no execute"
    res = hs.call_tool("rlm_clear", {"name": name})
    assert "não estava salva no banco" in _text(res)
    assert name not in hs.repl.variables


def test_clear_variavel_so_no_banco():
    name = _name("clb")
    _load(name)
    hs.repl.clear_variable(name)  # some da memória (ex.: GC), segue no banco
    res = hs.call_tool("rlm_clear", {"name": name})
    assert not res.get("isError"), res
    assert "não estava carregada na memória" in _text(res)
    assert not get_persistence().variable_exists(name)


def test_clear_orfao_de_colecao():
    name, coll = _name("clo"), _name("coll")
    _load(name)
    hs.call_tool("rlm_collection", {"action": "create", "name": coll})
    hs.call_tool("rlm_collection", {"action": "add", "name": coll, "vars": [name]})
    hs.repl.clear_variable(name)
    get_persistence().delete_variable(name)  # órfão: associação sem variável
    res = hs.call_tool("rlm_clear", {"name": name})
    assert "já não existia" in _text(res)
    assert name not in get_persistence().get_collection_vars(coll)


def test_clear_inexistente():
    res = hs.call_tool("rlm_clear", {"name": _name("nada")})
    assert "não encontrada" in _text(res)


def test_clear_all_so_libera_memoria():
    name = _name("cla")
    _load(name)
    res = hs.call_tool("rlm_clear", {"all": True})
    assert "MEMÓRIA" in _text(res) and "Nada foi apagado do banco" in _text(res)
    assert name not in hs.repl.variables
    assert get_persistence().variable_exists(name)  # volta no reinício
    get_persistence().delete_variable(name)


def test_falha_no_banco_vira_erro(monkeypatch):
    name = _name("clf")
    _load(name)
    monkeypatch.setattr(type(get_persistence()), "delete_variable", lambda self, n: False)
    res = hs.call_tool("rlm_clear", {"name": name})
    assert res["isError"] is True
    assert "pode voltar" in _text(res)
    monkeypatch.undo()
    get_persistence().delete_variable(name)


def test_schema_explica_a_diferenca():
    desc = next(t for t in TOOL_SCHEMAS if t["name"] == "rlm_clear")["description"]
    assert "DE VEZ" in desc and "MEMÓRIA" in desc
