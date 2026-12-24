"""Build fusion, S34 and learned long-context experts from the frozen tensor files."""

from types import SimpleNamespace
import torch
from torch.nn import functional as F

from .base import EvoWorld, HORIZONS
from .base.features import PER, clock, hist
from .base.world import WorldModel, Scene, stabilize
from .iir import SpecInitIIRPlugin
from .predictors import Direct, Phase, Reliability, candidates, forecast
from . import fusion


def restore(net, state):
    net.load_state_dict(state, strict=True)
    return net.eval()


def locate(x, scene, origins):
    idx = torch.zeros(len(x) + 1, dtype=torch.long, device=x.device)
    if scene.wide:
        lag = scene.lag if scene.n in ("Traffic", "Electricity") else scene.lag[::6]
        k = torch.arange(len(scene.tab), device=x.device)
        ref = scene.tab[(k[:, None] + lag) % len(k)].flatten(1)
        obs = x[origins[:, None] + lag].clamp(-5, 5).flatten(1)
        idx[origins] = (2 * obs @ ref.T - ref.square().sum(1)).argmax(1)
    return idx


class Experts:
    def __init__(self, task, folder, device="cpu"):
        self.device = torch.device(device)
        if task not in HORIZONS:
            raise ValueError(f"Unknown task {task!r}")
        self.hs = tuple(HORIZONS[task])
        self.api = EvoWorld(file=folder / "EvoWorld.pt", device=self.device)
        self.api._activate(task)
        self.api.panels = {}
        self.api.runtime.resize(max(self.hs))
        params = torch.load(folder / (task + ".pt"), map_location="cpu", weights_only=True)
        self.p = params
        scene = params["scene"]
        cuda_scene = folder / (task + ".scene.pt")
        if self.device.type == "cuda" and cuda_scene.is_file():
            scene = torch.load(cuda_scene, map_location="cpu", weights_only=True)
        s = self.scene = SimpleNamespace(**self.api._to_device(scene))
        self.std = params["std"].to(self.device)
        if s.n != task:
            raise ValueError("Mismatched task weights")
        self.keys = {k for k, w, l in params["policy"]["P"] if k != "O"}
        self.residual_only = self.keys == {"RP"}
        self.joint = {}
        for seed in range(3):
            if self.residual_only:
                # RP uses the IIR correction alone. Neither rollout enters this path.
                mem = SpecInitIIRPlugin()
                state = {k[4:]: v for k, v in params["P" + str(seed)].items() if k.startswith("mem.")}
                restore(mem, state)
                self.joint[seed, "P"] = SimpleNamespace(mem=mem.to(self.device))
                continue
            for k in ("B", "P"):
                net = WorldModel(s)
                del net.c
                if k == "P":
                    net.mem = SpecInitIIRPlugin()
                restore(net, params[k + str(seed)])
                net.to(self.device)
                net.set_h(max(self.hs))
                stabilize(net, s.h)
                self.joint[seed, k] = net
        w = 7 * PER[task]
        self.d = d = SimpleNamespace(
            n=task,
            c=s.c,
            week=w,
            day=PER[task],
            a=params["a"],
            L=max(336, min(2 * w, 2016)),
            nw=3 if 5 * w > params["a"] // 2 else 5,
            h=max(self.hs),
            modal=params["modal"].to(self.device),
            models={},
            nets=[],
        )
        for seed in range(3):
            for k in set(params["need"]) & {"Phase", "Absolute", "Square"}:
                d.models[k, seed] = restore(
                    (Phase if k == "Phase" else Direct)(d), params[k + str(seed)]
                )
            d.nets.append(restore(Reliability(d), params["reliability" + str(seed)]))

        for net in d.models.values():
            net.to(self.device)

    def states(self, history, t):
        return [self.joint[s, "P"].mem.warmup(history[: t - 96]) for s in range(3)]

    def advance(self, states, value):
        return [
            net.iir_step(state, value, net.coefficients())
            for state, net in zip(states, [self.joint[s, "P"].mem for s in range(3)])
        ]

    def primary(self, raw, x, i, states):
        """Produce A, including the formal rollout, duration, level and calibration paths."""
        s = self.scene
        rt = self.api.runtime
        rt.x = x
        for ctx in ((rt.base.d,) if self.residual_only else (s, rt.base.d)):
            ctx.x = x
            if getattr(ctx, "_observations", None) is not x:
                ctx.neigh = x @ ctx.G.T
                ctx._observations = x
            if self.device.type == "cuda" and ctx.wide:
                if getattr(ctx, "_idx_for", None) is not x:
                    ctx.idx = torch.zeros(len(x) + 1, dtype=torch.long, device=x.device)
                    for group in torch.arange(96, len(x) + 1, device=x.device).split(128):
                        ctx.idx[group] = locate(x, ctx, group)[group]
                    ctx._idx_for = x
            else:
                ctx.idx = locate(x, ctx, i)
        if self.device.type == "cuda" and rt.base.d.wide:
            if getattr(rt, "_phase_for", None) is not x:
                rt.phase = torch.zeros(len(x) + 1, dtype=torch.long, device=x.device)
                for group in torch.arange(96, len(x) + 1, device=x.device).split(192):
                    rt.phase[group] = clock(hist(x, group), rt.tab, s.n)
                rt._phase_for = x
        else:
            rt.phase = torch.zeros(len(x) + 1, dtype=torch.long, device=x.device)
            if rt.base.d.wide:
                rt.phase[i] = clock(hist(x, i), rt.tab, s.n)
        inp = None if self.residual_only else Scene.inputs(s, i, max(self.hs))
        joint, only = {}, {}
        for (seed, k), net in self.joint.items():
            if not self.residual_only:
                y = net(inp)
            if k == "P":
                f, scale = net.mem.iir_features(raw[i[:, None] + s.lag], states[seed])
                v = 0.25 * torch.tanh(net.mem.head(f)) * (scale / self.std).unsqueeze(-1)
                v = F.interpolate(v, size=s.h, mode="linear", align_corners=True)
                if s.h < max(self.hs):
                    period = 168 if s.n in ("Traffic", "Electricity") else PER[s.n]
                    ix = s.h - period + torch.arange(max(self.hs) - s.h, device=x.device) % period
                    v = torch.cat((v, v[..., ix]), -1)
                only[seed, k] = v
                if self.residual_only:
                    continue
                y = y + v
            joint[seed, k] = y
        cur = fusion.calibrated_candidates(self.api, i, joint, only, self.keys)
        return fusion.enhanced(s.n, x, i, cur, self.p["policy"], self.p["fixed"])

    def other(self, x, i, a):
        """Compute M minus A and the Median and Absolute candidates."""
        d = self.d
        d.x = x.T
        d.ids = i
        d.N = len(x)
        cur = candidates(d, i, a.flatten(0, 1), self.p["need"])

        def get(k):
            return forecast(cur, self.p["mae"], k, "").reshape_as(a)

        return (get("MAEonly") - a.double()).float(), get("Median"), get("Absolute")
