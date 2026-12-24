"""Runtime configuration for the frozen source-checkout model."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configuration.json"
CONFIG = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
RUNTIME_POLICY = CONFIG.get("runtime_policy", "Dual")
VARIANT_NAME = CONFIG.get("variant_name", CONFIG.get("name", "unknown"))

if RUNTIME_POLICY != "Dual":
    raise ValueError(f"Unsupported runtime_policy {RUNTIME_POLICY!r}. Expected 'Dual'.")
