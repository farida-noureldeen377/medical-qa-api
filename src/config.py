"""Configuration loading and validation.

Loads environment variables from a local ``.env`` file and validates that the
required settings are present. Importing this module is enough to guarantee a
valid configuration — if anything is missing, the process exits immediately
with a clear message rather than failing later in a confusing way.
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass

from dotenv import load_dotenv

# Load variables from .env into the environment (does not override real env vars).
load_dotenv()

# Environment variables this application requires.
_REQUIRED_VARS: tuple[str, ...] = ("HF_TOKEN", "MODEL_NAME", "PORT")


@dataclass(frozen=True)
class Config:
    """Validated application configuration."""

    hf_token: str
    model_name: str
    port: int


def _fail(message: str) -> "None":
    """Print a clear error and exit the process."""
    print(f"[config] ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def load_config() -> Config:
    """Read and validate configuration from the environment.

    Exits the process with a clear message if any required variable is missing
    or invalid.
    """
    missing: list[str] = [name for name in _REQUIRED_VARS if not os.getenv(name)]
    if missing:
        _fail(
            "Missing required environment variable(s): "
            f"{', '.join(missing)}. "
            "Copy .env.example to .env and fill in the values."
        )

    raw_port: str = os.environ["PORT"]
    try:
        port: int = int(raw_port)
    except ValueError:
        _fail(f"PORT must be an integer, got: {raw_port!r}")

    return Config(
        hf_token=os.environ["HF_TOKEN"],
        model_name=os.environ["MODEL_NAME"],
        port=port,
    )


# Singleton config, validated at import time.
config: Config = load_config()
