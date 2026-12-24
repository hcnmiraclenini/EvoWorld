"""Runtime paths for the source checkout and an installed package.

The release keeps the large frozen weight bundle outside the wheel. A caller
can point to it with ``EVOWORLD_WEIGHTS`` or pass ``weights=`` to the public
facade. This makes the executable location explicit instead of relying on a
current working directory.
"""

import os
from pathlib import Path
from typing import Optional

PACKAGE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_ROOT.parent


def resolve_weights() -> Path:
    override = os.environ.get("EVOWORLD_WEIGHTS")
    candidates = ([Path(override)] if override else []) + [
        REPO_ROOT / "weights",
        PACKAGE_ROOT / "weights",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return candidates[0].resolve()


def resolve_config() -> Optional[Path]:
    override = os.environ.get("EVOWORLD_CONFIG")
    candidates = ([Path(override)] if override else []) + [
        REPO_ROOT / "configuration.json",
        PACKAGE_ROOT / "configuration.json",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None
