"""Bearer-token auth for the endpoint (dec-1374)."""
from __future__ import annotations

import hmac
from collections.abc import Mapping

from spctr.interface.config import ServeConfig

_AUTH_HEADER = "Authorization"
_BEARER_SCHEME = "Bearer "


def is_authorized(config: ServeConfig, headers: Mapping[str, str]) -> bool:
    """Constant-time check of the Authorization bearer token.

    An unconfigured token denies everything (fail closed): the endpoint
    must not serve unauthenticated traffic just because no token was set.
    """
    if not config.token:
        return False
    header = headers.get(_AUTH_HEADER, "")
    return hmac.compare_digest(
        header.encode("utf-8"), (_BEARER_SCHEME + config.token).encode("utf-8")
    )
