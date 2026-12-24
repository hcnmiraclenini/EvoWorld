"""Public EvoWorld entry point for single histories and batches of independent histories."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import torch

from .adapters import Balance, Episode
from .calibration import predictE, roadfields, updateT
from .events import Crest, Hazard, PeakState, Pulse
from .extrapolation import apply6
from .features import hist
from .readout import V, advanced, branches, ect, evaluate, road
from .runtime import Runtime
from .student import Student
from .policy import LevelPolicy, correct
from .state8 import apply8
from .world import Restored, stabilize


LEVEL_GAIN = 1.4
WEIGHTS = Path(__file__).resolve().parents[3] / "weights" / "EvoWorld.pt"
CHANNELS = {
    "ETTh1": 7,
    "ETTh2": 7,
    "ETTm1": 7,
    "ETTm2": 7,
    "Weather": 21,
    "Electricity": 321,
    "Traffic": 862,
    "PEMS03": 358,
    "PEMS08": 170,
}
HORIZONS = {task: (48,) if task.startswith("PEMS") else (96, 192, 336, 720) for task in CHANNELS}


class EvoWorld:
    """一个实例按顺序处理不同任务。并发调用时每个工作进程使用自己的实例。"""

    def __init__(self, file: str | Path = WEIGHTS, device: str = "cpu"):
        self.device = torch.device(device)
        # Only move the active task's tensors to the accelerator.
        archive = torch.load(file or WEIGHTS, map_location="cpu", weights_only=True)
        if (archive["release"], archive["seed"]) != ("EvoWorld", 0):
            raise ValueError("Expected EvoWorld, seed 0")
        self.release = archive["release"]
        self.policy = self._load(LevelPolicy(), archive["level_policy"])
        self.panels = archive["tasks"]
        if set(self.panels) != set(CHANNELS):
            raise ValueError("The checkpoint must contain all nine EvoWorld tasks")
        self.active = None

    def _to_device(self, x):
        if isinstance(x, torch.Tensor):
            return x.to(self.device)
        if isinstance(x, dict):
            return {k: self._to_device(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return type(x)(self._to_device(v) for v in x)
        return x

    def _load(self, module, state):
        module.load_state_dict(state, strict=True)
        return module.to(self.device).eval()

    def _activate(self, task):
        if self.active == task:
            return
        self.active = None
        p = self.params = self._to_device(self.panels[task])
        if task in ("ETTh1", "ETTh2"):
            # The checkpoint stores the trained 0.24 scale. Apply the fixed gain once
            # on the active task copy, including when switching tasks repeatedly.
            p["decision"]["weight"] *= LEVEL_GAIN
        self.runtime = Runtime.unpack(io.BytesIO(p["backbone"]), self.device)
        if self.runtime.n != task or self.runtime.base.d.c != CHANNELS[task]:
            raise ValueError("Inconsistent task metadata")
        self.adapter = self.episode = self.cycle = self.ridge = None
        self.bank = self.local = self.crest = self.student = None
        if task in ("Traffic", "ETTh1"):
            state = p["adapter"]
            module = Episode(state["week"]) if task == "Traffic" else Balance()
            self.adapter = self._load(module, state), p["adapter_cfg"]
        if task == "Traffic":
            self.episode = self._load(PeakState(), p["episode"]["model"]), p["episode"]
            self.cycle = (
                self._load(Pulse(), p["cycle"]["model"]),
                p["cycle"]["G"],
                p["cycle"]["tab"],
            )
            self.bank = p["profiles"]
            self.local = self._load(Hazard(), p["hazard"]["model"]), p["hazard"]
            self.crest = self._load(Crest(), p["head5"]["model"]), p["head5"]
        elif task in V:
            self.episode, self.local = p["episode"], p["local"]
            if task == "ETTh1":
                self.cycle = self._load(Restored(self.runtime.base.d), p["restored"])
                self.ridge = p["ridge"]
            else:
                self.student = self._load(Student(), p["student"])
        self.active = task

    def _read_state(self, origins, past, horizon):
        """主干、候选轨迹和已有的按任务读出。"""
        n, r, p = self.active, self.runtime, self.params
        if n not in V:
            return r.pathways(origins)[p["version"]]
        state = evaluate(r.x, r, origins, self.adapter, self.episode, self.bank, p["first"])[1]
        if n == "ETTh2":
            y = state
            core = local = r.base.outputs(origins)[0]
        else:
            if n == "ETTh1":
                self.cycle.set_h(horizon)
                stabilize(self.cycle, 336)
            outputs, _ = branches(
                r.x, origins, state, r, self.cycle, self.ridge, p["second"], self.bank
            )
            y = outputs[1]
            if n == "ETTh1":
                core, local = outputs[3], state
        if n == "Traffic":
            corrections, confidence = road(past, y, self.local, self.bank)
        else:
            corrections, confidence = ect(past, y, core, local, self.local)
        return advanced(n, y, corrections, confidence, past, self.local, p["readout"])[0]

    def _calibrate(self, past, state):
        """返回单个 EvoWorld 实例的结果。推理时没有教师平均或按分数选版。"""
        n, p = self.active, self.params
        if "head5" not in p:
            return state
        if n == "Traffic":
            fields, ratio, _ = roadfields(past, state, self.crest)
            return updateT(state, fields, ratio, p["new_params"])
        baseline = predictE(n, past, state, p["head5"], p["new_params"])
        result = apply6(
            n, past, state, baseline, p["head5"], p["new_params"], p["rule6"], self.student
        )
        if "rule8" in p:
            result = apply8(past, result, result-baseline, p["rule8"])
            return correct(past, result, self.policy, p["decision"])
        return result

    @torch.inference_mode()
    def predict_batch(self, name: str, histories, H: int, raw: bool = False) -> np.ndarray:
        """输入 [B, 96, C]，返回 [B, H, C]。raw=True 时输入输出均为原始单位。"""
        if name not in CHANNELS:
            raise ValueError(f"Unknown task {name!r}")
        if not isinstance(H, (int, np.integer)) or H not in HORIZONS[name]:
            raise ValueError(f"{name} supports {HORIZONS[name]}")
        x = np.asarray(histories)
        if x.ndim != 3 or not len(x) or x.shape[1:] != (96, CHANNELS[name]):
            raise ValueError(f"Expected [batch, 96, {CHANNELS[name]}] for {name}")
        if x.dtype.kind not in "fiu" or not np.isfinite(x).all():
            raise ValueError("Expected finite, real-valued histories")
        self._activate(name)
        r = self.runtime
        if raw:
            x = (x - r.base.mean) / r.base.std
        windows = torch.as_tensor(np.ascontiguousarray(x, dtype=np.float32), device=self.device)
        if not torch.isfinite(windows).all():
            raise ValueError("History is outside the representable float32 range")
        origins = r.set_histories(windows)
        result = self._forecast(origins, int(H))
        if raw:
            result = result * r.base.std + r.base.mean
        if result.shape != (len(x), H, CHANNELS[name]) or not np.isfinite(result).all():
            raise ArithmeticError("Invalid forecast")
        return result

    def _forecast(self, origins, horizon):
        self.runtime.resize(horizon)
        past = hist(self.runtime.x, origins)
        state = self._read_state(origins, past, horizon)
        return self._calibrate(past, state).transpose(1, 2).cpu().numpy()

    def __call__(self, name: str, history, H: int, raw: bool = False) -> np.ndarray:
        """输入 [96, C]，返回 [H, C]。默认输入按训练集统计量标准化。"""
        return self.predict_batch(name, np.asarray(history)[None], H, raw)[0]
