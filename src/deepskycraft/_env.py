"""Use the new settings first while keeping existing installations usable."""

import os


def setting(name: str, default: str | None = None) -> str | None:
    return os.getenv(f"DEEPSKYCRAFT_{name}", os.getenv(f"DEEPSPACE3D_{name}", default))
