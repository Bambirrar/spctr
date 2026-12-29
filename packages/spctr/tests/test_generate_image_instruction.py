"""AC5: generate_image appends the current interface's delivery instruction."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from spctr.interfaces import interface_tools
from spctr.interfaces.discord import interface as _discord_interface  # noqa: F401
from spctr.interfaces.zulip import interface as _zulip_interface  # noqa: F401
from spctr.session_identity import current_interface
from spctr.tools.builtins.generate_image import GenerateImageTool


@pytest.fixture
def generated_image(tmp_path):
    """A successful generation returning one known absolute image path."""
    image_path = tmp_path / "generated.png"
    tool = GenerateImageTool(output_dir=str(tmp_path))
    tool.client.is_available = AsyncMock(return_value=True)
    tool.client.generate = AsyncMock(return_value=image_path)
    return tool, image_path


async def _generate(tool: GenerateImageTool, interface: str | None) -> str:
    token = current_interface.set(interface)
    try:
        return await tool(intent="a cat sitting on a wall")
    finally:
        current_interface.reset(token)


@pytest.mark.parametrize(
    ("interface", "expected_instruction"),
    [
        pytest.param(
            "discord",
            "deliver via the `discord_send_file` tool, or place the absolute "
            "path in your final reply where the image should appear (the "
            "interface auto-attaches it)",
            id="ac5-r1-discord-registered-tool",
        ),
        pytest.param(
            "zulip",
            "deliver via `zulip_upload_file`, include the returned URL in your reply",
            id="ac5-r2-zulip-registered-tool",
        ),
        pytest.param(
            "repl", "tell the user the file path", id="ac5-r2-repl"
        ),
        pytest.param("tui", "tell the user the file path", id="ac5-r2-tui"),
        pytest.param(
            None,
            "state the absolute path in your reply",
            id="ac5-r2-unset-generic",
        ),
        pytest.param(
            "unknown",
            "state the absolute path in your reply",
            id="ac5-r2-unknown-generic",
        ),
    ],
)
async def test_result_has_path_first_line_and_interface_instruction_last(
    generated_image, interface, expected_instruction
):
    """AC5: the complete successful result is path + exact instruction."""
    tool, image_path = generated_image

    result = await _generate(tool, interface)

    assert result.splitlines() == [str(image_path), expected_instruction]


async def test_unregistered_tool_falls_back_to_generic_path_instruction(
    generated_image, monkeypatch
):
    """AC5: a Discord turn without its registered contract names no tool."""
    tool, image_path = generated_image
    monkeypatch.delitem(interface_tools._INTERFACE_TOOLS, "discord")

    result = await _generate(tool, "discord")

    assert result.splitlines() == [
        str(image_path),
        "state the absolute path in your reply",
    ]
