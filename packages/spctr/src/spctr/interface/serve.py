"""``spctr-serve`` entry point — the endpoint as a process.

Usage: spctr-serve config.yaml

The agent tiers of the config go to the shared Runtime; the ``serve:``
block configures the endpoint (token, bind address, messages, session
keys). The bearer token may also come from the environment via a
``${VAR}`` reference in the config.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import yaml
from aiohttp import web

from spctr.cli import resolve_config
from spctr.interface.agent_adapter import RuntimeSessionFactory, RuntimeTurnRunner
from spctr.interface.config import ServeConfig
from spctr.interface.server import create_app


def load_serve_config(config_path: str | Path) -> ServeConfig:
    """Read the ``serve:`` block of the deployment's YAML config."""
    with open(config_path, encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    block = data.get("serve") if isinstance(data, dict) else None
    return ServeConfig(**block) if isinstance(block, dict) else ServeConfig()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="spctr-serve",
        description=(
            "Serve a spctr agent as an OpenAI-compatible chat-completions "
            "endpoint."
        ),
    )
    parser.add_argument(
        "config",
        help="Path to the spctr YAML config (agent tiers plus the serve: block).",
    )
    args = parser.parse_args(argv)

    spctr_config = resolve_config(args.config, cwd=Path.cwd())
    serve_config = load_serve_config(args.config)
    factory = RuntimeSessionFactory(spctr_config)
    runner = RuntimeTurnRunner()

    async def _start(app: web.Application) -> None:
        await factory.start()

    async def _stop(app: web.Application) -> None:
        await factory.stop()

    app = create_app(serve_config, session_factory=factory, runner=runner)
    app.on_startup.append(_start)
    app.on_cleanup.append(_stop)
    # A streaming client that walks away must cancel the in-flight run
    # server-side (afterlife-55, AC2) instead of leaving the handler
    # writing into a dead socket.
    web.run_app(app, host=serve_config.host, port=serve_config.port,
                handler_cancellation=True)


if __name__ == "__main__":  # pragma: no cover
    main()
