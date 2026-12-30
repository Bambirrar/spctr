"""Read workspace images for delivery to a vision model."""

from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any

from spctr.config import ImageReadConfig
from spctr.interfaces.media import is_image_content_type
from spctr.tools.workspace_floor import WorkspaceFloor


class ImageReadTool:
    """Validate workspace image paths for the image-injection transformer."""

    name = "image_read"
    input_schema = {
        "type": "object",
        "properties": {
            "paths": {
                "type": "array",
                "items": {"type": "string"},
            },
        },
        "required": ["paths"],
    }

    def __init__(
        self,
        max_bytes: int = 1_000_000,
        max_count: int = 4,
        workspace_root: str | None = None,
        texts: ImageReadConfig | None = None,
    ) -> None:
        self.max_bytes = max_bytes
        self.max_count = max_count
        self.texts = texts or ImageReadConfig()
        self.description = self.texts.tool_description
        self.input_schema["properties"]["paths"]["description"] = (
            self.texts.paths_description
        )
        self.floor = WorkspaceFloor(workspace_root)

    async def __call__(self, paths: list[str]) -> str:
        """Return an image envelope; invalid input raises a tool error."""
        if not isinstance(paths, list) or not all(
            isinstance(path, str) for path in paths
        ):
            raise ValueError(self.texts.paths_error)
        if len(paths) > self.max_count:
            raise ValueError(
                self.texts.too_many_error.format(max_count=self.max_count)
            )
        accepted: list[dict[str, Any]] = []
        for path in paths:
            effective = Path(self.floor.checked(path)).resolve()
            if not effective.is_file():
                raise FileNotFoundError(
                    self.texts.missing_error.format(path=effective)
                )
            size = effective.stat().st_size
            if size > self.max_bytes:
                raise ValueError(
                    self.texts.too_large_error.format(
                        path=effective, size=size, max_bytes=self.max_bytes
                    )
                )
            media_type = mimetypes.guess_type(effective.name)[0] or ""
            if not is_image_content_type(media_type):
                raise ValueError(
                    self.texts.not_image_error.format(path=effective)
                )
            accepted.append(
                {
                    "path": str(effective),
                    "media_type": media_type,
                    "size": size,
                }
            )
        return json.dumps(
            {"tool": self.name, "images": accepted}, separators=(",", ":")
        )
