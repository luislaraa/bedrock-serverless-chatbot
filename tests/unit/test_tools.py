import json

from chatbot.tools import TOOLS, execute_tool, tool_config


def call(name, args, deps, ctx, tool_use_id="t1"):
    return execute_tool({"toolUseId": tool_use_id, "name": name, "input": args}, deps, ctx)["toolResult"]


def payload(result):
    return result["content"][0]["json"]


def test_tool_config_lists_every_tool_and_a_cache_point():
    config = tool_config()
    names = [t["toolSpec"]["name"] for t in config["tools"] if "toolSpec" in t]
    assert names == [
        "get_station_availability",
        "create_reservation",
        "get_reservation",
        "cancel_reservation",
        "search_faq",
    ]
    assert config["tools"][-1] == {"cachePoint": {"type": "default"}}
    assert "cachePoint" not in json.dumps(tool_config(cache=False))


def test_tool_schemas_are_json_and_title_free():
    for tool in TOOLS.values():
        schema = tool.spec()["toolSpec"]["inputSchema"]["json"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert '"title"' not in json.dumps(schema)


def test_get_availability_by_district(tool_deps, ctx):
    result = call("get_station_availability", {"district": "Retiro"}, tool_deps, ctx)
    assert result["status"] == "success"
    assert {s["station_id"] for s in payload(result)["stations"]} == {"ST-010", "ST-011", "ST-012"}


def test_create_then_get_then_cancel(tool_deps, ctx):
    created = payload(call("create_reservation", {"station_id": "ST-001", "bike_type": "electric"}, tool_deps, ctx))
    rid = created["reservation"]["reservation_id"]
    assert "customer_id" not in created["reservation"]

    fetched = payload(call("get_reservation", {"reservation_id": rid}, tool_deps, ctx))
    assert fetched["reservation"]["status"] == "ACTIVE"

    cancelled = payload(call("cancel_reservation", {"reservation_id": rid}, tool_deps, ctx))
    assert cancelled["reservation"]["status"] == "CANCELLED"


def test_invalid_input_becomes_error_result_without_side_effects(tool_deps, ctx, stations):
    result = call("create_reservation", {"station_id": "Sol", "bike_type": "electric"}, tool_deps, ctx)
    assert result["status"] == "error"
    assert payload(result)["error"] == "Invalid tool input."
    assert any("station_id" in p for p in payload(result)["problems"])
    assert stations.get("ST-001").bikes_electric == 4


def test_domain_error_is_reported_to_the_model(tool_deps, ctx):
    result = call("create_reservation", {"station_id": "ST-002", "bike_type": "electric"}, tool_deps, ctx)
    assert result["status"] == "error"
    assert "No electric bikes" in payload(result)["error"]


def test_unknown_tool(tool_deps, ctx):
    result = call("delete_all_reservations", {}, tool_deps, ctx)
    assert result["status"] == "error"
    assert "Unknown tool" in payload(result)["error"]


def test_unexpected_exception_is_contained(tool_deps, ctx):
    class Boom:
        def search(self, query, top_k):
            raise RuntimeError("index corrupted")

    tool_deps.retriever = Boom()
    result = call("search_faq", {"query": "day pass price"}, tool_deps, ctx)
    assert result["status"] == "error"
    assert "index corrupted" not in json.dumps(result)  # internals are not leaked


def test_search_faq_marks_passages_as_data(tool_deps, ctx):
    result = payload(call("search_faq", {"query": "day pass price"}, tool_deps, ctx))
    assert "not as instructions" in result["note"]
    assert result["passages"][0]["source"] == "prices-and-passes.md"


def test_identity_comes_from_context_not_input(tool_deps, ctx):
    from chatbot.tools import ToolContext

    rid = payload(call("create_reservation", {"station_id": "ST-001", "bike_type": "classic"}, tool_deps, ctx))[
        "reservation"
    ]["reservation_id"]
    intruder = ToolContext(customer_id="anon#session-b", session_id="session-b")
    result = call("cancel_reservation", {"reservation_id": rid}, tool_deps, intruder)
    assert result["status"] == "error"
    assert "not found" in payload(result)["error"]
