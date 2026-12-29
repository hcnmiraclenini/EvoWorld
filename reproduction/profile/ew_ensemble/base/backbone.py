"""装入九项标准时序任务的主干和持续时间参数。只从随包权重读取。"""

import torch
from .world import Scene, WorldModel, stabilize
from .features import recent, context, spec34
from .duration import step_size, Duration, Offset, Agreement
from .propagation import apply


def memory(d, i, h):
    hist = d.x[i[:, None] + d.lag]
    cyc = recent(hist, d.idx[i], d.tab, h)
    t = (d.idx[i, None] + d.lag) % 168
    m = (hist - d.tab[t]).mean(1)
    return cyc, m


def adjust(pred, inp, mem, rule, base_only=False):
    if rule is None or base_only:
        return pred
    (s, ptr, ix, states), mu = mem
    g = (1 - (rule["threshold"] / s).square()).clamp_min(0)[..., None]
    a, b, c = rule["weights"]
    base, scale, _, offset = inp[3:]
    local = states[rule["kind"]][:, ix].transpose(1, 2)
    wave = pred - offset - base
    return pred + g * (
        a * (local + offset - pred)
        + b * (mu[..., None] - base)
        + c * (s[..., None] / scale - 1) * wave
    )


def core(d, i, h, mods, gain, serial=False):
    net, lev, rule = mods
    inp = d.inputs(i, h)
    c, r, _ = net(inp, True, serial=serial)
    mem = memory(d, i, h) if rule else None
    c, r = [adjust(p, inp, mem, rule) for p in (c, r)]
    x, a, _ = context(d, i)
    g = lev(x, a, serial=serial).repeat_interleave(12, -1)
    return torch.stack([c, r], 2), g * gain


class Base:
    def __init__(self, path, device="cpu"):
        self.device = device
        p = torch.load(path, map_location=device, weights_only=True)
        d = self.d = Scene()
        for k in ("n", "c", "L", "h", "wide", "tau", "G", "U", "P", "K", "W", "tab"):
            setattr(d, k, p[k])
        d.kind = "real"
        d.dyn = False
        d.nt = d.tab @ d.G.T
        d.ks = torch.tensor([1, 4, 12, 24], device=device)
        d.lag = torch.arange(-d.L, 0, device=device)
        d.bank, d.iv = [v.to(device) for v in spec34(d.L, p["welch"])]
        self.field = p.get("field")
        self.rule = p.get("rule")
        self.mean, self.std = p["mean"].cpu().numpy(), p["std"].cpu().numpy()
        net = WorldModel(d).to(device)
        self.graph, self.coeff = p["graph"], p["coeff"]
        net.load_state_dict(p["net"], strict=True)
        self.net = net.eval()
        self.extension = None
        if "duration" in p:
            a = p["duration"]
            self.gain = a["gain"]
            self.extension = {"first": Duration, "second": Offset, "third": Agreement}[
                a["prefix"]
            ](d.h, a["kind"]).to(device)

            self.extension.load_state_dict(a["state"])
            self.extension.eval()
        else:
            raise ValueError("This predictor requires a duration checkpoint")

    def resize(self, h):
        step_size(self.net, self.extension, h)
        stabilize(self.net, self.d.h)
        self.H = h

    def outputs(self, i):
        a, b = core(self.d, i, self.H, (self.net, self.extension, self.rule), self.gain)
        p = a + b
        z = apply(self.d, i, self.H, p, self.graph, self.coeff)
        return z[:, :, 1], z[:, :, 0], p[:, :, 1], p[:, :, 0]
