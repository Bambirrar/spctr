"""Tests for ToolRegistry."""
import pytest
from spctr.tools.registry import ToolRegistry


def _sync_add(a: int, b: int) -> str:
    return str(a + b)


async def _async_greet(name: str) -> str:
    return f"Hello, {name}!"


def test_register_and_list() -> None:
    reg = ToolRegistry()
    reg.register(
        name="add",
        description="Add two numbers",
        input_schema={"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}},
        fn=_sync_add,
    )
    assert "add" in reg
    assert len(reg) == 1
    assert "add" in reg.list_names()


@pytest.mark.asyncio
async def test_execute_sync_tool() -> None:
    reg = ToolRegistry()
    reg.register(
        name="add",
        description="Add",
        input_schema={},
        fn=_sync_add,
    )
    result = await reg.execute("add", {"a": 2, "b": 3})
    assert result == "5"


@pytest.mark.asyncio
async def test_execute_async_tool() -> None:
    reg = ToolRegistry()
    reg.register(
        name="greet",
        description="Greet someone",
        input_schema={},
        fn=_async_greet,
    )
    result = await reg.execute("greet", {"name": "Diego"})
    assert result == "Hello, Diego!"


@pytest.mark.asyncio
async def test_execute_missing_tool() -> None:
    reg = ToolRegistry()
    with pytest.raises(KeyError, match="nonexistent"):
        await reg.execute("nonexistent", {})


# ---- to_sr2_definitions ----

def test_to_sr2_definitions_empty() -> None:
    from sr2.models import ToolDefinition
    reg = ToolRegistry()
    result = reg.to_sr2_definitions()
    assert result == []


def test_to_sr2_definitions_single() -> None:
    from sr2.models import ToolDefinition
    schema = {"type": "object", "properties": {"query": {"type": "string"}}}
    reg = ToolRegistry()
    reg.register(name="search", description="Search the web", input_schema=schema, fn=lambda q: q)
    result = reg.to_sr2_definitions()
    assert len(result) == 1
    assert isinstance(result[0], ToolDefinition)
    assert result[0].name == "search"
    assert result[0].description == "Search the web"
    assert result[0].input_schema == schema


def test_to_sr2_definitions_multiple_order() -> None:
    reg = ToolRegistry()
    reg.register(name="alpha", description="A", input_schema={}, fn=lambda: None)
    reg.register(name="beta",  description="B", input_schema={}, fn=lambda: None)
    result = reg.to_sr2_definitions()
    assert len(result) == 2
    assert [d.name for d in result] == ["alpha", "beta"]


def test_to_sr2_definitions_schema_is_lossless() -> None:
    """input_schema dict is passed through unchanged, not re-serialized."""
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    reg = ToolRegistry()
    reg.register(name="t", description="", input_schema=schema, fn=lambda x: x)
    result = reg.to_sr2_definitions()
    assert result[0].input_schema == schema


# ---- aliases (FR 10 / sr2-215): bash for terminal ----

@pytest.mark.asyncio
async def test_register_with_aliases_offers_each_name_with_same_callable():
    """AC4-r1: registering a tool with aliases offers every name.

    Each alias is its own entry with the same description, schema and fn.
    """
    reg = ToolRegistry()
    reg.register(
        name="terminal",
        description="Run a shell command",
        input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
        fn=_sync_add,
        aliases=["bash"],
    )
    assert reg.list_names() == ["terminal", "bash"]
    defs = {d.name: d for d in reg.to_sr2_definitions()}
    assert set(defs) == {"terminal", "bash"}
    assert defs["bash"].description == defs["terminal"].description
    assert defs["bash"].input_schema == defs["terminal"].input_schema

    # Both names run the same callable.
    assert await reg.execute("terminal", {"a": 1, "b": 2}) == "3"
    assert await reg.execute("bash", {"a": 1, "b": 2}) == "3"


@pytest.mark.asyncio
async def test_unregister_primary_drops_its_aliases():
    """AC4-r5: dropping a tool drops its aliases too."""
    reg = ToolRegistry()
    reg.register(name="terminal", description="t", input_schema={}, fn=_sync_add, aliases=["bash"])
    reg.register(name="file_read", description="f", input_schema={}, fn=_sync_add)

    assert reg.unregister("terminal") is True
    assert reg.list_names() == ["file_read"]
    assert "bash" not in reg


@pytest.mark.asyncio
async def test_declared_tool_wins_over_alias_regardless_of_order():
    """FR 10 contract note: a config that declares its own ``bash`` tool
    keeps that one, whether it is registered before or after ``terminal``.
    """
    async def declared_bash(command: str) -> str:
        return f"declared: {command}"

    for order in ("alias_first", "declared_first"):
        reg = ToolRegistry()
        if order == "alias_first":
            reg.register(name="terminal", description="t", input_schema={}, fn=_sync_add, aliases=["bash"])
            reg.register(name="bash", description="mine", input_schema={}, fn=declared_bash)
        else:
            reg.register(name="bash", description="mine", input_schema={}, fn=declared_bash)
            reg.register(name="terminal", description="t", input_schema={}, fn=_sync_add, aliases=["bash"])

        assert await reg.execute("bash", {"command": "ls"}) == "declared: ls", order
        # The terminal tool itself is still offered under its own name.
        assert "terminal" in reg, order
        assert await reg.execute("terminal", {"a": 1, "b": 2}) == "3", order


@pytest.mark.asyncio
async def test_re_registering_primary_replaces_its_aliases():
    """Re-registering a tool with the same name does not leave stale aliases."""
    reg = ToolRegistry()
    reg.register(name="terminal", description="t", input_schema={}, fn=_sync_add, aliases=["bash"])
    reg.register(name="terminal", description="t2", input_schema={}, fn=_sync_add)
    # No aliases on the second registration: bash must be gone.
    assert reg.list_names() == ["terminal"]
