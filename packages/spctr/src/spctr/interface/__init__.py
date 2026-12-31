"""OpenAI-compatible endpoint — spctr agent as a chat-completions model.

``POST /v1/chat/completions`` (afterlife-54, FR-1): a request drives one
full spctr agent turn (tool use included) and the response body carries the
agent's final message in OpenAI response shape. Companion markup
(``[[name:intensity]]``) is stripped before the response leaves
(dec-1378); the optional ``X-Session-Id`` header selects the conversation
(FR-2). Auth is a static bearer token (dec-1374).
"""
