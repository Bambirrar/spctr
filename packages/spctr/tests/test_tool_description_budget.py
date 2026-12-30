"""Guard: served builtin tool descriptions stay within the manifest budget.

The gate selector's manifest (spctr.gating.core._build_manifest) and the
advertised tool schemas both carry each tool's ``description`` verbatim.
The anti-bloat mandate (spctr-146) keeps the manifest compact, so every
description the manifest actually serves must be non-empty and at most
200 characters — the same cap spctr's skill catalog applies to derived
skill descriptions (skills/core.py ``_DESCRIPTION_MAX_CHARS``).

The served set is the bead spctr-165 inventory: the six tools in
~/.sr2/config.yaml plus the per-agent additions in ~/.sr2/agents/*.yaml
(handoff, code_exec, generate_image, read_symbol, test_guard).

GlobTool is exempt from the 200-char bound: spc-1169 (AC4-r1) pins its
description to state the four stdlib-glob divergences in prose, which
does not compress under the budget. Its bound here is the documented
looser ceiling; tightening it needs that frozen test changed first.
"""

import inspect

import pytest

from spctr.tools.builtins.code_exec import CodeExecTool
from spctr.tools.builtins.edit import EditTool
from spctr.tools.builtins.file_read import FileReadTool
from spctr.tools.builtins.file_write import FileWriteTool
from spctr.tools.builtins.generate_image import GenerateImageTool
from spctr.tools.builtins.glob import GlobTool
from spctr.tools.builtins.grep import GrepTool
from spctr.tools.builtins.handoff import HandoffTool
from spctr.tools.builtins.read_symbol import ReadSymbolTool
from spctr.tools.builtins.terminal import TerminalTool
from spctr.tools.builtins.test_guard import GuardTool

_MAX_DESCRIPTION_CHARS = 200
_GLOB_PINNED_BOUND = 700  # current pinned length is 697


def _served_descriptions() -> dict[str, str]:
    """name -> description for each tool the manifest actually serves.

    HandoffTool keeps its description in ``__init__`` (a deployment may
    override it per tool config), so it is instantiated with a harmless
    absolute root to read the served default. Every other tool exposes
    the description as a class attribute; GlobTool's is the template
    formatted with its default cap.
    """
    classes = [
        TerminalTool,
        FileReadTool,
        FileWriteTool,
        EditTool,
        GrepTool,
        GlobTool,
        CodeExecTool,
        ReadSymbolTool,
        GuardTool,
        GenerateImageTool,
    ]
    descriptions = {}
    for cls in classes:
        description = cls.__dict__.get("description")
        assert isinstance(description, str), (
            f"{cls.__name__} has no class-level description string"
        )
        descriptions[cls.name] = description
    handoff = HandoffTool(agents_root="/tmp")
    descriptions[handoff.name] = handoff.description
    return descriptions


def test_every_served_description_is_nonempty_and_within_budget() -> None:
    for name, description in _served_descriptions().items():
        assert description.strip(), f"{name}: empty description"
        bound = _GLOB_PINNED_BOUND if name == "glob" else _MAX_DESCRIPTION_CHARS
        assert len(description) <= bound, (
            f"{name}: description is {len(description)} chars, over the "
            f"{bound}-char manifest budget: {description!r}"
        )


def test_glob_pinned_bound_is_not_a_silent_escalation() -> None:
    """The glob exemption must stay intentional, not drift unnoticed."""
    assert len(GlobTool.description) > _MAX_DESCRIPTION_CHARS


@pytest.mark.parametrize(
    "cls",
    [
        TerminalTool,
        FileReadTool,
        FileWriteTool,
        EditTool,
        GrepTool,
        GlobTool,
        CodeExecTool,
        ReadSymbolTool,
        GuardTool,
        GenerateImageTool,
    ],
    ids=lambda cls: cls.name,
)
def test_description_is_a_plain_class_string(cls) -> None:
    """The registry reads ``description`` off the class or instance; it
    must be a plain string attribute, not a property or descriptor."""
    value = getattr(cls, "description")
    assert isinstance(value, str)
    assert not inspect.isroutine(value)
