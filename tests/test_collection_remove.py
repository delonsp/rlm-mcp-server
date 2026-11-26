"""rlm_collection(action="remove"): tira da coleção sem apagar a variável.

Cobre: remoção + busca deixa de achar, variável continua existindo e persistida,
membro órfão (variável já apagada) sai, não-membro é avisado, entradas inválidas,
coleção inexistente, esvaziar a coleção e o anúncio no schema público.
"""
import uuid

from rlm_mcp import http_server as hs
from rlm_mcp.persistence import get_persistence
from rlm_mcp.tools.schemas import TOOL_SCHEMAS


def _coll(*docs):
    name = "rm_" + uuid.uuid4().hex[:8]
    hs.call_tool("rlm_collection", {"action": "create", "name": name})
    for var, text in docs:
        hs.call_tool("rlm_load_data", {"name": var, "data": text})
    hs.call_tool("rlm_collection", {"action": "add", "name": name, "vars": [v for v, _ in docs]})
    return name


def _remove(name, vars_):
    return hs.call_tool("rlm_collection", {"action": "remove", "name": name, "vars": vars_})


def _search(name, term):
    res = hs.call_tool("rlm_collection", {"action": "search", "name": name, "terms": [term]})
    return res["content"][0]["text"]


def _text(res):
    return res["content"][0]["text"]


def test_remove_tira_da_busca_mas_mantem_variavel():
    a, b = "rma_" + uuid.uuid4().hex[:6], "rmb_" + uuid.uuid4().hex[:6]
    name = _coll((a, "pinguim dourado raro"), (b, "tucano prateado comum"))
    assert "pinguim" in _search(name, "pinguim")

    res = _remove(name, [a])
    assert not res.get("isError"), res
    assert "removida" in _text(res) and "NÃO foram apagadas" in _text(res)

    assert get_persistence().get_collection_vars(name) == [b]
    assert "pinguim dourado raro" not in _search(name, "pinguim")
    assert "tucano prateado comum" in _search(name, "tucano")
    # a variável continua viva na memória e no SQLite
    assert hs.repl.variables[a] == "pinguim dourado raro"
    assert get_persistence().load_variable(a) == "pinguim dourado raro"


def test_remove_membro_orfao():
    a, b = "rmo_" + uuid.uuid4().hex[:6], "rmk_" + uuid.uuid4().hex[:6]
    name = _coll((a, "texto orfao"), (b, "texto que fica"))
    # Simula órfão "de fábrica" (variável apagada por fora, associação ficou) —
    # o rlm_clear(name) atual já tira das coleções, então não serve para isso.
    hs.repl.clear_variable(a)
    get_persistence().delete_variable(a)
    assert a in get_persistence().get_collection_vars(name)

    res = _remove(name, [a])
    assert not res.get("isError"), res
    assert get_persistence().get_collection_vars(name) == [b]


def test_nao_membro_e_avisado_e_membro_sai():
    a, b = "rmn_" + uuid.uuid4().hex[:6], "rmm_" + uuid.uuid4().hex[:6]
    name = _coll((a, "alfa"), (b, "beta"))
    res = _remove(name, [a, "nao_existe_xyz"])
    assert not res.get("isError"), res
    assert "nao_existe_xyz" in _text(res)
    assert get_persistence().get_collection_vars(name) == [b]


def test_so_nao_membros_e_erro():
    a = "rms_" + uuid.uuid4().hex[:6]
    name = _coll((a, "gama"))
    res = _remove(name, ["nao_existe_xyz"])
    assert res["isError"] is True
    assert get_persistence().get_collection_vars(name) == [a]


def test_entradas_invalidas():
    a = "rmi_" + uuid.uuid4().hex[:6]
    name = _coll((a, "delta"))
    for bad in ([], None, "texto", [""], [1]):
        res = hs.call_tool("rlm_collection", {"action": "remove", "name": name, "vars": bad})
        assert res["isError"] is True, bad
    assert hs.call_tool("rlm_collection", {"action": "remove", "vars": [a]})["isError"] is True
    assert _remove("colecao_inexistente_" + uuid.uuid4().hex[:6], [a])["isError"] is True
    assert get_persistence().get_collection_vars(name) == [a]


def test_esvaziar_colecao_limpa_indice_combinado():
    a = "rme_" + uuid.uuid4().hex[:6]
    name = _coll((a, "epsilon unico"))
    _search(name, "epsilon")
    res = _remove(name, [a])
    assert not res.get("isError"), res
    assert f"_coll_{name}_combined" not in hs.repl.variables
    assert get_persistence().get_collection_vars(name) == []
    assert get_persistence().get_collection_info(name) is not None  # coleção continua existindo


def test_schema_anuncia_remove():
    schema = next(t for t in TOOL_SCHEMAS if t["name"] == "rlm_collection")
    assert "remove" in schema["inputSchema"]["properties"]["action"]["enum"]
    assert "remove:" in schema["description"]
