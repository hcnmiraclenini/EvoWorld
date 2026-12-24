"""R6 的单次推理读出。训练目标为当前实例和教师平均轨迹的归一化差。"""

from torch import nn
import torch


def sfeat(x, y):
    # y is the internal R5 estimate, never true future.
    mu = x.mean(-1, True)
    sc = (x.var(-1, keepdim=True) + 0.012).sqrt()
    z = ((x - mu) / sc).clamp(-5, 5)
    d = z.unflatten(-1, (4, 24))
    first = ((y[..., :96] - mu) / sc).clamp(-4, 4)
    m = d.mean(-1)
    own = torch.cat(
        [
            z,
            0.56 * z.abs(),
            0.77 * first,
            d.mean(-2),
            m,
            first.unflatten(-1, (8, 12)).mean(-1),
            mu.clamp(-3, 3),
            sc.log().clamp(-3, 2),
            z[..., -4:],
            z.diff(dim=-1).abs().mean(-1, True),
        ],
        -1,
    )
    return own, sc


class Student(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(1, 7, 331))
        self.register_buffer("std", torch.ones(1, 7, 331))
        self.embed = nn.Parameter(0.08 * torch.randn(1, 7, 24))
        self.observe = nn.Linear(331 + 24, 224)
        self.msg = nn.Linear(224, 32)
        self.receive = nn.Linear(32 * 7, 96)
        self.inj = nn.Linear(96, 224)
        self.admit = nn.Linear(224, 224)
        self.f = nn.Sequential(
            nn.LayerNorm(224), nn.Linear(224, 320), nn.SiLU(), nn.Linear(320, 224)
        )
        self.g = nn.Sequential(
            nn.LayerNorm(224), nn.Linear(224, 320), nn.SiLU(), nn.Linear(320, 224)
        )
        self.decode = nn.Sequential(
            nn.LayerNorm(224), nn.Linear(224, 256), nn.SiLU(), nn.Linear(256, 336)
        )
        self.skip = nn.Linear(224, 336)

    def forward(self, z):
        z = ((z - self.center) / self.std).clamp(-4.5, 4.5)
        h = self.observe(torch.cat([z, self.embed.expand(len(z), -1, -1)], -1))
        msg = self.receive(self.msg(h).flatten(1)).tanh()
        h = h + self.inj(msg)[:, None] * self.admit(h).sigmoid()
        h = h + self.f(h)
        h = h + self.g(h)
        return 0.047 * (self.decode(h) + 0.40 * self.skip(h))


def correction(X, baseline, model):
    a, sc = sfeat(X, baseline)
    t = torch.arange(baseline.size(-1), device=X.device)
    slot = torch.where(t < 336, t, 168 + t % 168)
    return ((sc + 0.13) * model(a)[..., slot]).clamp(-0.34, 0.34)
