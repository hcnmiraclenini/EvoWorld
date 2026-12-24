"""加载候选分支，估计周期位置，生成主干和逐层融合轨迹。"""

import io
import torch
from .backbone import Base
from .features import hist, clock
from .candidates import Flow, Diurnal, Response, Projected
from .fusion import daily, local_basis, read1, adjust3, impulse, peak_prior, inferred, align


def make_net(n, typ, w, device):
    tab = w["tab"]
    if typ in [0, 1]:
        net = Projected(n, tab, typ)
    elif typ == 2:
        net = Flow(n, tab, w["G"])
    elif typ == 3:
        net = Diurnal(n, tab, w["G"])
    elif typ == 4:
        net = Response(n, tab)
    net = net.to(device)
    net.load_state_dict(w)
    return net.eval()


def _used(pair, j):
    """read1 consumes this candidate only if at least one endpoint is nonzero."""
    return bool(pair[0][j] != 0 or pair[1][j] != 0)


class Runtime:
    def predict(self, i):
        x = hist(self.x, i)
        p = self.phase[i]
        d, c, raw, rawc = self.base.outputs(i)
        med = [net(x, p) if net is not None else None for net in self.nn]
        other = (
            daily(self.n, x, self.tab, p, self.h)
            if self.n in ["Traffic", "Electricity"]
            else local_basis(self.n, x, self.h)
        )
        return x, p, [d, raw] + med + other, [c, rawc] + med + other

    def generate(self, i):
        x, p, ds, cs = self.predict(i)
        a = read1(self.n, x, ds, self.first)
        b = read1(self.n, x, cs, self.first)
        D = [a]
        C = [b]
        # Keep indices stable for the fixed readouts, especially Traffic's priors.
        plus = impulse(self.n, x, p, self.tab, self.h, self.kernel) if self.use_impulse else [None, None]
        if self.has_day:
            plus.append(self.day(x, p) if self.day is not None else None)
        D += plus
        C += plus
        if self.n == "Traffic":
            gate, priors = peak_prior(x, p, self.tab, self.h)
            D += [a + gate * (v - a) for v in priors]
            C += [b + gate * (v - b) for v in priors]
        return x, D, C, ds[0], cs[0]

    def phase4(self, x, p, y):
        a = inferred(self.n, x, p, self.tab, self.h, y, self.mem)
        return a + align(self.n, x, p, self.tab, self.h, y)

    def pathways(self, i, both=False):
        x, D, C, base, ref = self.generate(i)
        p = self.phase[i]
        pred = self.response(x, p) if self.response is not None else None
        one = D[0]
        arr = adjust3(self.n, x, p, self.tab, read1(self.n, x, D, self.second), one, base, pred)
        if both:
            oth = adjust3(
                self.n, x, p, self.tab, read1(self.n, x, C, self.second), C[0], ref, pred
            )

        def paths(arr, one, base):
            z = read1(self.n, x, arr, self.third)
            v4 = z
            if self.fourth:
                all4 = self.phase4(x, self.phase[i], z)
                v4 = read1(self.n, x, all4, self.fourth)
            return [base, one, arr[0], z, v4]

        stack = paths(arr, one, base)
        if not both:
            return stack
        # The other arm has its own base, phase and duration readout. All external-to-head parts are identical.
        a = C[0]
        other = paths(oth, a, ref)
        return stack, other

    @classmethod
    def unpack(cls, path, device):
        a = torch.load(path, weights_only=True, map_location=device)
        self = cls.__new__(cls)
        n = a["n"]
        self.n = n
        self.s = 0
        self.device = device
        self.base = Base(io.BytesIO(a["original"]), device)
        self.nn = [
            make_net(n, j, w, device) if _used(a["first"], j + 2) else None
            for j, w in enumerate(a["branch"])
        ]
        # The shared phase table is needed even if the first net is inactive.
        self.tab = self.nn[0].tab if self.nn[0] is not None else a["branch"][0]["tab"].to(device)
        self.use_impulse = any(_used(a["second"], j) for j in (1, 2))
        self.has_day = a["day"] is not None
        self.day = make_net(n, 3, a["day"], device) if self.has_day and _used(a["second"], 3) else None
        self.response = make_net(n, 4, a["response"], device) if _used(a["third"], 1) else None
        for k in ["kernel", "mem", "first", "second", "third", "fourth", "version"]:
            setattr(self, k, a[k])
        return self

    def resize(self, h):
        self.h = h
        self.base.resize(h)
        for branch in self.nn:
            if branch is not None:
                branch.resize(h)
        if self.day is not None:
            self.day.resize(h)
        if self.response is not None:
            self.response.resize(h)

    def set_histories(self, windows):
        # 串接独立的 96 步历史，每个起点只索引自己那一段。
        batch, _, channels = windows.shape
        d = self.base.d
        self.x = d.x = windows.reshape(-1, channels)
        d.neigh = self.x @ d.G.T
        origins = torch.arange(1, batch + 1, device=self.device) * 96
        d.idx = torch.zeros(len(self.x) + 1, dtype=torch.long, device=self.device)
        if d.wide:
            lag = d.lag if self.n in ["Traffic", "Electricity"] else d.lag[::6]
            q = torch.arange(len(d.tab), device=self.device)
            table = d.tab[(q[:, None] + lag) % len(d.tab)].flatten(1)
            score = 2 * windows[:, lag].clamp(-5, 5).flatten(1) @ table.T - table.square().sum(1)
            d.idx[origins] = score.argmax(1)
        self.phase = torch.zeros_like(d.idx)
        self.phase[origins] = clock(windows.transpose(1, 2), self.tab, self.n)
        return origins
