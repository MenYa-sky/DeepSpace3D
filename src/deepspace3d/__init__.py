"""Compatibility for scripts written before the DeepSkyCraft rename."""

from importlib.util import find_spec
import sys

import deepskycraft as _app

__all__ = _app.__all__
__version__ = _app.__version__

# Project loading imports the pipeline lazily. Register the same config
# types even when the legacy package is imported first on a render host.
if find_spec("wgpu") and find_spec("moderngl"):
    from deepskycraft import batch_queue, pipeline, stereo_export, web_export

# Keep the local CLI wrapper first for python -m deepspace3d.cli.
__path__.extend(_app.__path__)
for _name, _module in tuple(sys.modules.items()):
    if _name.startswith("deepskycraft.") and _name != "deepskycraft.cli":
        sys.modules[_name.replace("deepskycraft.", __name__ + ".", 1)] = _module


def __getattr__(name: str):
    return getattr(_app, name)
