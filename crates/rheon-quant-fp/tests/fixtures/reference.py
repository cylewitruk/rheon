"""DeepSeek-V4.1's public `inference/` code, its TileLang kernels replaced by `kernels.py`, for the fixture generators.

The folder at the revision below is downloaded, or read from `$DEEPSEEK_V41_INFERENCE`. `load()` returns the `model` and `convert`
modules.
"""

import os
import sys
from pathlib import Path

REPO = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
REVISION = "08c8657f02291e11b6f6b63e0e16014f8e748518"
FILES = ["model.py", "engram.py", "image_processor.py", "vision.py", "convert.py"]
HERE = Path(__file__).parent


def folder() -> Path:
    if path := os.environ.get("DEEPSEEK_V41_INFERENCE"):
        return Path(path)
    from huggingface_hub import hf_hub_download

    paths = [hf_hub_download(REPO, f"inference/{name}", revision=REVISION) for name in FILES]
    return Path(paths[0]).parent


def load():
    sys.path.insert(0, str(HERE))
    import kernels

    sys.modules["kernel"] = kernels
    sys.path.insert(0, str(folder()))
    import convert
    import model

    return model, convert
