"""Runtime configuration for the frozen model."""

import json
from .paths import resolve_config

CONFIG_PATH = resolve_config()
CONFIG = (json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
          if CONFIG_PATH is not None else {
              "runtime_policy": "Dual",
              "variant_name": "unknown",
          })
RUNTIME_POLICY = CONFIG.get("runtime_policy", "Dual")
VARIANT_NAME = CONFIG.get("variant_name", CONFIG.get("name", "unknown"))

if RUNTIME_POLICY != "Dual":
    raise ValueError(f"Unsupported runtime_policy {RUNTIME_POLICY!r}. Expected 'Dual'.")
