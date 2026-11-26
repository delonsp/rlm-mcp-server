"""
Handlers de dados/REPL: rlm_execute, rlm_load_data, rlm_load_file,
rlm_list_vars, rlm_var_info, rlm_clear, rlm_memory, rlm_pin_var.

Corpos movidos verbatim do call_tool monolítico (http_server) — só as
referências a globals viraram acessos via ctx (ToolContext).
"""

import logging
import json

from ... import response_formatter as fmt
from ... import code_parser
from ...pdf_parser import extract_pdf
from ... import dedup
from ...persistence import get_persistence
from ...services.persistence_service import persist_and_index
from ...vector_index import get_vector_index
from ...document_reader import read_passage
from ..context import ToolContext

logger = logging.getLogger("rlm-http")


def rlm_read(arguments: dict, ctx: ToolContext) -> dict:
    """Return exact text and provenance, independent of response verbosity."""
    try:
        passage = read_passage(ctx.repl, arguments)
        return {"content": [{"type": "text", "text": json.dumps(passage, ensure_ascii=False)}]}
    except (ValueError, KeyError) as error:
        return {"content": [{"type": "text", "text": str(error)}], "isError": True}


def rlm_execute(arguments: dict, ctx: ToolContext) -> dict:
    result = ctx.repl.execute(arguments["code"])
    return {
        "content": [
            {"type": "text", "text": fmt.format_execution_result(result)}
        ]
    }


def rlm_load_data(arguments: dict, ctx: ToolContext) -> dict:
    repl = ctx.repl
    var_name = arguments["name"]
    data = arguments["data"]
    data_type = arguments.get("data_type", "text")

    # "code" loads as text but also auto-parses the code structure
    actual_type = "text" if data_type == "code" else data_type

    dup_warning = ""
    if actual_type == "text":
        refusal, dup_warning = dedup.guard(var_name, data, bool(arguments.get("allow_duplicate")))
        if refusal:
            return refusal

    result = repl.load_data(name=var_name, data=data, data_type=actual_type)
    if not result.success:
        # Sem isto, JSON inválido etc. retornava resposta de SUCESSO
        # ([var | ? | json]) com a var inexistente — erro mascarado
        # (achado do harness QA 2026-06-06).
        return {
            "content": [{"type": "text", "text": result.stderr or "Erro ao carregar dados"}],
            "isError": True
        }

    # Auto-parse code structure if data_type="code"
    if data_type == "code" and result.success:
        lang = code_parser.detect_language(var_name, data)
        if lang and code_parser.is_available():
            structure = code_parser.parse(data, lang)
            if structure:
                repl.variables[f"_code_structure_{var_name}"] = structure

    # Auto-persistência e indexação
    value = repl.variables.get(var_name)
    persist_msg, index_msg, persist_error = persist_and_index(var_name, value, repl)
    if ctx.show_persistence_errors:
        pass  # persist_error already contains the error
    else:
        persist_error = ""

    size_human = repl.variable_metadata[var_name].size_human if var_name in repl.variable_metadata else "?"
    output = fmt.format_load_response(
        source="direct", var_name=var_name, size_human=size_human,
        data_type=data_type, exec_result=result,
        persist_msg=persist_msg, index_msg=index_msg, persist_error=persist_error,
    )
    if dup_warning:
        output += "\n" + dup_warning

    return {"content": [{"type": "text", "text": output}]}


def rlm_load_file(arguments: dict, ctx: ToolContext) -> dict:
    repl = ctx.repl
    path = arguments["path"]
    data_type = arguments.get("data_type", "text")

    # Validação de segurança
    if not path.startswith("/data/"):
        return {
            "content": [
                {"type": "text", "text": "Erro: Caminho deve começar com /data/"}
            ],
            "isError": True
        }

    import os.path
    real_path = os.path.realpath(path)
    # `startswith("/data")` casava irmãos como /database, /data-backup: um symlink
    # dentro de /data resolvendo p/ lá escapava a sandbox de leitura. Exigir a
    # barra (ou o dir exato) fecha isso.
    if real_path != "/data" and not real_path.startswith("/data/"):
        return {
            "content": [
                {"type": "text", "text": "Erro: Path traversal detectado"}
            ],
            "isError": True
        }

    try:
        # PDF handling
        if data_type in ("pdf", "pdf_ocr"):
            method = "ocr" if data_type == "pdf_ocr" else "auto"
            pdf_result = extract_pdf(path, method=method)

            if not pdf_result.success:
                return {
                    "content": [
                        {"type": "text", "text": f"Erro ao extrair PDF: {pdf_result.error}"}
                    ],
                    "isError": True
                }

            data = pdf_result.text
            var_name = arguments["name"]
            refusal, dup_warning = dedup.guard(var_name, data, bool(arguments.get("allow_duplicate")))
            if refusal:
                return refusal
            result = repl.load_data(
                name=var_name,
                data=data,
                data_type="text", source=f"file:{path}"
            )
            if not result.success:
                # PDF extraiu mas a var não coube/carregou — não mascarar
                return {
                    "content": [{"type": "text", "text": result.stderr or "Erro ao carregar dados do PDF"}],
                    "isError": True
                }

            # Persistir + indexar (igual load_data/load_s3): sem isto o var some no
            # restart e nunca ganha índice/embeddings. Achado corretude #6.
            persist_and_index(var_name, repl.variables.get(var_name), repl)

            text = fmt.format_file_load_pdf(path, pdf_result, result, var_name)
            if dup_warning:
                text += "\n" + dup_warning
            return {"content": [{"type": "text", "text": text}]}

        # Regular file handling
        with open(path, 'r', encoding='utf-8', errors='replace') as f:
            data = f.read()

        var_name = arguments["name"]
        actual_type = "text" if data_type == "code" else data_type
        dup_warning = ""
        if actual_type == "text":
            refusal, dup_warning = dedup.guard(var_name, data, bool(arguments.get("allow_duplicate")))
            if refusal:
                return refusal
        result = repl.load_data(
            name=var_name,
            data=data,
            data_type=actual_type, source=f"file:{path}"
        )
        # Falha de load não deve seguir como sucesso (achado corretude #6).
        if not result.success:
            return {
                "content": [
                    {"type": "text", "text": fmt.format_execution_result(result)}
                ],
                "isError": True
            }

        # Auto-parse code structure if data_type="code"
        if data_type == "code" and result.success:
            lang = code_parser.detect_language(path, data)
            if lang and code_parser.is_available():
                structure = code_parser.parse(data, lang)
                if structure:
                    repl.variables[f"_code_structure_{var_name}"] = structure

        # Persistir + indexar (igual load_data/load_s3): sem isto o var some no
        # restart e nunca ganha índice/embeddings. Achado corretude #6.
        persist_and_index(var_name, repl.variables.get(var_name), repl)

        text = fmt.format_execution_result(result)
        if dup_warning:
            text += "\n" + dup_warning
        return {"content": [{"type": "text", "text": text}]}
    except FileNotFoundError:
        return {
            "content": [
                {"type": "text", "text": f"Erro: Arquivo não encontrado: {path}"}
            ],
            "isError": True
        }


def rlm_list_vars(arguments: dict, ctx: ToolContext) -> dict:
    limit = arguments.get("limit", 50)
    offset = arguments.get("offset", 0)
    vars_list = ctx.repl.list_variables()
    text = fmt.format_list_vars(vars_list, len(vars_list), offset, limit)
    return {"content": [{"type": "text", "text": text}]}


def rlm_var_info(arguments: dict, ctx: ToolContext) -> dict:
    info = ctx.repl.get_variable_info(arguments["name"])
    if not info:
        text = f"Variável '{arguments['name']}' não encontrada."
    else:
        # Cobertura de embeddings (emb:X/Y) — invariante observável de fora;
        # X<Y = cobertura parcial (classe de bug do batching 2026-06-06).
        vi = get_vector_index(arguments["name"])
        text = fmt.format_var_info(info, vector_stats=vi.get_stats() if vi else None)
    return {"content": [{"type": "text", "text": text}]}


def rlm_clear(arguments: dict, ctx: ToolContext) -> dict:
    """name → apaga DE VEZ (memória + banco + índice + embeddings + coleções).
    all=true → só libera a memória (apagar o banco inteiro num comando seria perigoso).

    Até 2026-11 o rlm_clear(name) só tirava da memória: a variável voltava no
    próximo restart (delete_variable existia desde a persistência, nunca ligado).
    A limpeza automática por memória (repl._auto_cleanup) é outro caminho e
    continua sem tocar no banco.
    """
    repl = ctx.repl
    if arguments.get("all"):
        count = repl.clear_all()
        text = (f"{count} variáveis liberadas da MEMÓRIA. Nada foi apagado do banco: as variáveis salvas "
                f"voltam no próximo reinício do servidor. Para apagar uma de vez, use rlm_clear(name=...).")
        return {"content": [{"type": "text", "text": text}]}

    name = arguments.get("name")
    if not isinstance(name, str) or not name.strip():
        return {"content": [{"type": "text", "text": "Especifique 'name' ou 'all=true'."}]}

    try:
        persistence = get_persistence()
        in_db = persistence.variable_exists(name)
        colls = persistence.get_collections_for_var(name)
    except Exception as e:
        return {"content": [{"type": "text",
                             "text": f"Erro ao consultar o banco; nada foi apagado: {e}"}],
                "isError": True}

    in_mem = repl.clear_variable(name)
    if not (in_mem or in_db or colls):
        return {"content": [{"type": "text", "text": f"Variável '{name}' não encontrada."}]}

    problems = []
    if in_db and not persistence.delete_variable(name):
        problems.append("não consegui apagar do banco (ver logs) — ela pode voltar no próximo reinício")
    dedup.forget(name)
    for coll in colls:
        persistence.remove_from_collection(coll, [name])
    still_in = [c for c in colls if name in persistence.get_collection_vars(c)]
    if still_in:
        problems.append(f"continua listada nas coleções: {', '.join(still_in)}")

    if in_db:
        where = "memória, banco, índice e embeddings" if in_mem else "banco, índice e embeddings (não estava carregada na memória)"
        text = f"🗑️ Variável '{name}' apagada de vez ({where})."
    elif in_mem:
        text = f"Variável '{name}' removida da memória (não estava salva no banco)."
    else:
        text = f"Variável '{name}' já não existia; restava só a associação em coleção."
    left_colls = [c for c in colls if c not in still_in]
    if left_colls:
        text += f"\nTambém saiu das coleções: {', '.join(left_colls)}."
    if problems:
        text += "\n⚠️ Atenção: " + "; ".join(problems) + "."
        return {"content": [{"type": "text", "text": text}], "isError": True}
    return {"content": [{"type": "text", "text": text}]}


def rlm_memory(arguments: dict, ctx: ToolContext) -> dict:
    mem = ctx.repl.get_memory_usage()
    text = fmt.format_memory(mem)
    # Include persistence stats
    try:
        persistence = get_persistence()
        stats = persistence.get_stats()
        saved_vars = persistence.list_variables()
        persist_text = fmt.format_persistence_stats(stats, saved_vars)
        text += "\n" + persist_text
    except Exception:
        pass
    return {"content": [{"type": "text", "text": text}]}


def rlm_pin_var(arguments: dict, ctx: ToolContext) -> dict:
    var_name = arguments["name"]
    pin = arguments.get("pin", True)

    if ctx.repl.pin_variable(var_name, pin):
        text = fmt.format_pin_response(var_name, pin)
    else:
        text = f"Variável '{var_name}' não encontrada."
        return {"content": [{"type": "text", "text": text}], "isError": True}
    return {"content": [{"type": "text", "text": text}]}
