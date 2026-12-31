"""Inject workspace images accepted by ``image_read`` into an SR2 turn."""

from __future__ import annotations

import base64
import json
import mimetypes
from pathlib import Path

from sr2.config.models import TransformerConfig
from sr2.models import ImageBlock, Message, ToolResultBlock
from sr2.orchestrator import SR2
from sr2.pipeline.dependencies import Dependencies
from sr2.pipeline.events import Event, EventPhase, EventSubscription
from sr2.pipeline.models import TransformationResult
from sr2.pipeline.utils import PHASE_MAP, build_subscriptions

from spctr.interfaces.media import is_image_content_type
from spctr.tools.workspace_floor import WorkspaceFloor


class SpctrSR2(SR2):
    """SR2 with spctr-owned image-transformer dependency installation."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from spctr.pipeline.image_injection import ImageInjectionTransformer
        from sr2.pipeline.resolvers.session import SessionResolver

        for layer in self._engine.layers:
            resolvers = [r for r in layer.resolvers if isinstance(r, SessionResolver)]
            for transformer in layer.transformers:
                if isinstance(transformer, ImageInjectionTransformer):
                    transformer._resolvers = resolvers
                    transformer._archivist = self._turn_archivist


class ImageInjectionTransformer:
    """Load accepted images and archive them for later-turn replay."""

    name = "image_injection"
    subscriptions = [
        EventSubscription(event_name="tool_result_received", phase=EventPhase.COMPLETED)
    ]

    def __init__(self, config: TransformerConfig) -> None:
        self._config = config
        self._resolvers: list = []
        self._archivist = None
        self.max_executions = config.max_executions
        self.execution_count = 0
        self.subscriptions = build_subscriptions(
            config.subscriptions, PHASE_MAP, self.subscriptions
        )
        settings = config.config
        self.max_bytes = int(settings.get("max_bytes", 1_000_000))
        self.max_count = int(settings.get("max_count", 4))
        self.enabled = bool(settings.get("enabled", True))
        self.floor = WorkspaceFloor(settings.get("workspace_root"))

    @classmethod
    def build(cls, config: TransformerConfig, deps: Dependencies):
        return cls(config)

    async def transform(self, content, events):
        self.execution_count += 1
        if not self.enabled:
            return self._noop()
        messages: list[Message] = []
        for event in events:
            if event.name != "tool_result_received":
                continue
            for result in event.data or []:
                if not isinstance(result, ToolResultBlock) or result.is_error:
                    continue
                for image in self._accepted_images(result.content):
                    try:
                        messages.append(
                            Message(role="user", content=[self._image_block(image)])
                        )
                    except (OSError, TypeError, ValueError):
                        continue
        if not messages:
            return self._noop()

        for resolver in self._resolvers:
            resolver.history.extend(messages)
        if self._archivist is not None:
            from sr2.pipeline.provenance import ContextAuthority, ContextReason

            for message in messages:
                await self._archivist.archive(
                    message,
                    ContextReason.USER_INPUT,
                    ContextAuthority.USER,
                    author="user",
                )
        return TransformationResult(
            transformer_name=self.name,
            source_layer="conversation",
            content=[*content, *messages],
        )

    def _noop(self) -> TransformationResult:
        return TransformationResult(
            transformer_name=self.name, source_layer="conversation"
        )

    def _accepted_images(self, content) -> list[dict]:
        if not isinstance(content, str):
            return []
        try:
            envelope = json.loads(content)
        except (TypeError, ValueError):
            return []
        if not isinstance(envelope, dict) or envelope.get("tool") != "image_read":
            return []
        if envelope.get("error") is not None:
            return []
        images = envelope.get("images")
        if not isinstance(images, list) or len(images) > self.max_count:
            return []
        return [
            image
            for image in images
            if isinstance(image, dict)
            and isinstance(image.get("path"), str)
            and isinstance(image.get("media_type"), str)
        ]

    def _image_block(self, image: dict) -> ImageBlock:
        path = Path(self.floor.checked(image["path"])).resolve()
        if not path.is_file() or path.stat().st_size > self.max_bytes:
            raise ValueError("Image is missing or exceeds the byte cap")
        media_type = mimetypes.guess_type(path.name)[0] or ""
        if not is_image_content_type(media_type):
            raise ValueError("Not an image")
        data = path.read_bytes()
        return ImageBlock(
            media_type=media_type,
            data=base64.b64encode(data).decode("ascii"),
        )
