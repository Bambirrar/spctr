"""spctr — SR2 agent runtime.

spctr owns agent identity, conversation history, the tool registry, interfaces, and sessions. SR2 owns the tool execution loop.
All LLM calls flow through sr2-relay — spctr never imports sr2 core directly.
"""

from importlib.metadata import version

# The release tag sets the version, so read what is installed instead of repeating a number here.
__version__ = version("spctr")
