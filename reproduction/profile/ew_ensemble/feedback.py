"""Shared forecast logic. Past losses must be timestamped at the end of the observed block."""

from .calibration import segment, refs, selected, weight, gate, correct, decomp, references


def combine(model, q, limits, observed, local, pooled, seasonal):
    """Return all candidate segments from one set of feedback statistics."""
    l, r = limits
    d = model.d
    ids, _, bank = seasonal
    year = model.p["annual"]
    if ids != year["ids"]:
        raise ValueError("Training prefix does not match the fitted seasonal channels")
    for j, rule in enumerate(model.p["trust"]):
        u, h = rule["u"], rule["h"]
        ps, bias = segment(q, u, h, observed[u])
        ref = refs(q, u, h, bias)
        ref.update(Base=ps["A"], Direct=ps["M"])
        out = {k: ps[k] for k in ("A", "M", "Trust")}
        for k in ("Local", "Full"):
            out[k] = selected(ps["Trust"], ref, rule[k], l, r)
        factor = gate(0.55 * weight(local[u]) + 0.45 * weight(pooled[u]))
        el, ew = decomp(q.delta[:, :, u:h].contiguous())
        out["Safe"] = ps["A"] + (
            el * factor[:, :, 0, None, None] + ew * factor[:, :, 1, None, None]
        ).flatten(2)
        if ids:
            annual = {
                c - l: references(d, bank, u, h, ix) for ix, c in enumerate(ids) if l <= c < r
            }
            plan = {c: year["policy"][str(c + l)][j][1:] for c in annual}
            for k in ("Safe", "M"):
                out["Annual" + k] = correct(out[k], annual, plan)
        yield u, h, out
