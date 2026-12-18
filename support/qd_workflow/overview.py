"""Overview frame: one survey-sized frame that holds every kind of typical spot plus flat background. Chosen from SE + four-quadrant BSD only; ground-truth maps are used only to check afterwards."""
import numpy as np, pandas as pd
import areas3, areas5, explain, rules2, truth as T_
def choose_frame(spots, n, W, min_each=2, min_flat=.3, step=25):
    """spots: list of dict(y, x, size, group) in pixels. Returns (y, x, table of candidate windows)."""
    sy, sx, ss, sg = [np.array([o[k] for o in spots]) for k in ("y", "x", "size", "group")]; gl = sorted(set(sg.tolist()))
    Y, X = np.ogrid[:n, :n]; near = np.zeros((n, n), bool)
    for o in spots: near |= (Y-o["y"])**2+(X-o["x"])**2 < (1.5*o["size"])**2
    bg = ~near; rows = []
    for y in range(0, n-W+1, step):
        for x in range(0, n-W+1, step):
            ins = (sy-ss/2 > y) & (sy+ss/2 < y+W) & (sx-ss/2 > x) & (sx+ss/2 < x+W); cnt = [int(((sg == g) & ins).sum()) for g in gl]
            rows.append((y, x, sum(c >= min_each for c in cnt), min(cnt) if cnt else 0, bg[y:y+W, x:x+W].mean(), cnt))
    R = pd.DataFrame(rows, columns=["y", "x", "kinds", "least", "flat", "cnt"]); top = R.kinds.max(); C = R[(R.kinds == top) & (R.flat >= min_flat)]
    if not len(C): C = R[R.kinds == top]
    C = C.sort_values(["least", "flat"], ascending=False); return int(C.iloc[0].y), int(C.iloc[0].x), C, bg
def overview(se, quads, um, material, maps, frame_um=10, **kw):
    """material: dict(parts=[...], kv_eds). maps: {name: array} used only to check each spot afterwards."""
    se = np.asarray(se, float); n = len(se); px = um/n; W = int(round(frame_um/px))
    P = areas3.pick_both(se, quads); total = sum(np.asarray(v, float) for v in quads.values()); rel = areas5.relief(quads); slope = P["channels"]["slope"]
    spots = P["spots"]; grp = {g["group"]: g for g in P["groups"]}; fy, fx, C, bg = choose_frame(spots, n, W, **kw)
    ok = np.any([np.isfinite(v) for v in maps.values()], 0) if maps else np.zeros((n, n), bool); mat = rules2.material_rules(material); Y, X = np.ogrid[:n, :n]; out = []
    for o in spots:
        if not (o["y"]-o["size"]/2 > fy and o["y"]+o["size"]/2 < fy+W and o["x"]-o["size"]/2 > fx and o["x"]+o["size"]/2 < fx+W): continue
        r0 = max(o["size"]/2, 3); M = (Y-o["y"])**2+(X-o["x"])**2 < r0**2; f = explain.look(rel, total, slope, M, px); f["slope"] = o["slope"]; j = rules2.judge(f, mat)
        ys, xs = np.nonzero(M); sh = (ys.min(), xs.min(), M[ys.min():ys.max()+1, xs.min():xs.max()+1]); on = ok[M].mean() > .8
        rec = dict(g=grp[o["group"]]["label"], kind=grp[o["group"]]["why"], size=o["size"]*px, y=o["y"], x=o["x"], on=on, **{t: j[t][0] for t in j})
        for m, v in maps.items(): rec["z "+m] = T_.truth(v, sh, um)["z"] if on else np.nan
        out.append(rec)
    return dict(frame=(fy, fx, W), px=px, J=pd.DataFrame(out), groups={g["label"]: g["why"] for g in P["groups"]}, candidates=len(C), frame_on_map=float(ok[fy:fy+W, fx:fx+W].mean()), candidates_on_map=float(np.mean([ok[int(a):int(a)+W, int(b):int(b)+W].mean() > .5 for a, b in zip(C.y, C.x)])), counts=C.iloc[0].cnt, flat=float(C.iloc[0].flat))
