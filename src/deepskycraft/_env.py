"""Read DeepSkyCraft environment settings."""

import os


def setting(name: str, default: str | None = None) -> str | None:
    return os.getenv(f"DEEPSKYCRAFT_{name}", default)
