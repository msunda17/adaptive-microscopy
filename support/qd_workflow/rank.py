"""Rank the picked frames by value per minute of slow-scan time, from the survey alone (no map is read).
value = chance it shows x information / minutes.  Settings below are choices (marked), to be checked on a new sample."""
import numpy as np, pandas as pd
from report import SPEED

CONFIRM = {"confident": .79, "check": .41, "zoom the SEM first": .20}   # how often AFM confirmed each size tag (all samples, earlier version)
CLEAR, FULL = 4., 8.                     # clue score that counts as clear; score at which the clue is taken at full strength (setting)
WEIGHT = dict(alone=1., together=1., unit=1., typical=.5, overview=2., faint=1., both_clues=1.5)   # information (setting)
OVERHEAD_S = 60.                         # moving the stage and landing the tip, per frame (setting: not measured in this data)
VARIETY = .7                             # each earlier pick of the same kind multiplies a frame's value by this (setting)

def _tool_z(r):
    c = r.get("clues") or {}; t = r["tools"]
    if "AFM" in t or "FIRE" in t: return abs(c.get("z_shape", 0.))
    if "EDS" in t: return abs(c.get("z_bright", 0.))
    return 0.
def _box(r, P):
    b = P["overview"] if r["kind"] == "overview" else r.get("box")
    return None if b is None else [int(round(v)) for v in b]
def score(P, sample, weight=None, overhead_s=None):
    """Greedy: at each step take the frame with the most value per minute, where minutes count only the part of the frame
    that earlier picks of the same tool have not already scanned (overlaps are scanned once)."""
    w = dict(WEIGHT, **(weight or {})); oh = OVERHEAD_S if overhead_s is None else overhead_s; rows = []
    n = int(round(P["um"]/P["px"])); px2 = P["px"]**2
    for r in P["frames"]:
        kind = r["kind"]; tools = [t for t in r["tools"] if t in SPEED]
        if kind == "faint areas":
            chance = CONFIRM.get(r.get("confidence"), .41); info = w["faint"]; tool = "EDS"
        elif kind == "overview":
            chance = CONFIRM["confident"]; info = w["overview"]; tool = "AFM"
        else:
            if not tools: continue
            z = _tool_z(r); chance = CONFIRM.get(r.get("confidence"), .41)*min(1., max(z, 0.)/FULL)
            c = r.get("clues") or {}; both = abs(c.get("z_shape", 0)) > CLEAR and abs(c.get("z_bright", 0)) > CLEAR
            info = w.get(kind, 1.)*(w["both_clues"] if both else 1.); tool = tools[0]
        rows.append(dict(label=r["label"], kind=kind, tool=tool, chance=chance, information=info, box=None if kind == "faint areas" else _box(r, P)))
    cover = {t: np.zeros((n, n), bool) for t in SPEED}; left = list(rows); order = []; seen = {}
    def minutes(x):
        sp = SPEED[x["tool"]].get(sample, SPEED[x["tool"]]["default"])
        if x["box"] is None: area = 20.                                        # faint areas: 10 spots in each kind, about 1 µm² each
        else: y, xx, h = x["box"]; area = (~cover[x["tool"]][max(y, 0):y+h, max(xx, 0):xx+h]).sum()*px2
        return (area*sp + oh)/60
    while left:
        vals = [(x["chance"]*x["information"]/minutes(x)*VARIETY**seen.get(x["kind"], 0), x) for x in left]
        v, x = max(vals, key=lambda t: t[0]); m = minutes(x)
        order.append(dict(label=x["label"], kind=x["kind"], tool=x["tool"], chance=x["chance"], information=x["information"], minutes=m, value=v))
        if x["box"] is not None: y, xx, h = x["box"]; cover[x["tool"]][max(y, 0):y+h, max(xx, 0):xx+h] = True
        seen[x["kind"]] = seen.get(x["kind"], 0)+1; left.remove(x)
    R = pd.DataFrame(order); R.insert(0, "rank", range(1, len(R)+1)); R["cumulative_min"] = R.minutes.cumsum()
    return R.round(dict(chance=2, information=2, minutes=1, value=3, cumulative_min=1))

def sensitivity(P, sample):
    """How much the order moves when each setting is halved or doubled: Spearman correlation with the default order, and whether the top 3 stay the same."""
    base = score(P, sample); b = base.set_index("label")["rank"]; out = []
    tests = [(f"{k} x{f}", dict(weight={k: WEIGHT[k]*f})) for k in WEIGHT for f in (.5, 2)] + [(f"overhead {s:.0f} s", dict(overhead_s=s)) for s in (15, 240)]
    for name, kw in tests:
        r = score(P, sample, **kw).set_index("label")["rank"].reindex(b.index)
        out.append(dict(change=name, spearman=round(float(pd.Series(b).corr(r, method="spearman")), 2), same_top3=set(base.label[:3]) == set(score(P, sample, **kw).label[:3])))
    return pd.DataFrame(out)
