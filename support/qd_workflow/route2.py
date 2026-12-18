"""Route 2 adapter. Our frames go in; the Gemini planner (route2_llm, the user's notebook code) chooses a tool, a written
prediction and a rank for each; the answer comes back in the same shape as route 1's plan, so W.check grades both alike.
Order of sources for route 2's answer: a live Gemini reply (needs GEMINI_API_KEY), else the saved report from an earlier
live run, else the planner's own local rule (the fallback in its run_roi, which writes no prediction)."""
import copy, json
from pathlib import Path
import numpy as np, pandas as pd
import route2_llm as R2
import report as RP

PRED = {"higher": ("AFM", +1), "lower": ("AFM", -1), "richer": ("EDS", +1), "poorer": ("EDS", -1), "softer": ("FIRE", -1)}
NOTE = ("\nIn this run the stats are clue scores from the survey, not percentiles: bsd and material are how strongly the "
        "outline's BSD brightness stands out (robust SDs; above 4 is clear, the sign of material says darker or brighter); "
        "slope is the BSD slope inside the outline.")

def target(sample, label): return f"{sample} Area {label}"

def to_results(P, sample):
    """Our frames as the picker records route 2 reads. The overview frame and the faint areas are not single regions: route 2 does not judge them."""
    picks = []
    for r in P["frames"]:
        if r["kind"] in ("overview", "faint areas") or r.get("box") is None: continue
        c = r.get("clues") or {}
        ev = {k: float(v) for k, v in (("bsd", abs(c.get("z_bright", np.nan))), ("material", c.get("z_bright", np.nan)), ("slope", c.get("slope", np.nan))) if np.isfinite(v)}
        ev["sign"] = "dark" if c.get("bright", 0) < 0 else "bright" if c.get("bright", 0) > 0 else ""
        kind = "repeating unit, grains against gaps" if r["kind"] == "unit" else r["why"]
        picks.append(dict(label=str(r["label"]), type=kind, box=tuple(float(v) for v in r["box"]), evidence=ev))
    return {sample: {"picks": picks, "groups": []}}

def local_rule(kind):
    """The planner's own fallback in run_roi (plan AUTO, no model): AFM for shape or steep, EDS for brightness, else STOP."""
    k = kind.lower()
    if "shape" in k or "steep" in k: return "AFM"
    if any(s in k for s in ("brightness", "bsd", "bright", "dark")): return "EDS"
    return "STOP"

async def choose(P, sample, survey, tag, client=None, folder="results"):
    """Route 2's choices for our frames: {label: dict(action, prediction, rank, why, source)}. A live reply is saved and reused."""
    saved = Path(folder) / f"route2_report_{tag}.json"; res = to_results(P, sample)
    R2.data = {sample: dict(se=survey["se"], q=survey["q"], um=P["um"])}
    if client is not None:
        R2.GOAL = R2.GOAL.rstrip() + NOTE; R2.PREDICTIONS.clear()
        rep = await R2.funnel(res, client)
        out = {"source": "Gemini " + R2.MODEL, "status": rep.get("status", []), "papers": {k: {f: p.get(f) for f in ("title", "doi", "url")} for k, p in rep.get("papers", {}).items()},
               "choices": {str(d["target"]).split(" Area ")[-1]: dict(action=d["action"], prediction=R2.PREDICTIONS.get(d["target"], "none"), rank=d.get("rank"), why=d.get("why"), test=d.get("test"), then=d.get("then"), key=d.get("key"))
                           for d in rep.get("decisions", [])}}
        if out["choices"]:
            saved.parent.mkdir(exist_ok=True); saved.write_text(json.dumps(out, indent=1, default=str)); return out
        print("Gemini gave no ranking:", "; ".join(out["status"]))
    if client is None:
        print("Gemini not called: no GEMINI_API_KEY found. In Colab: key icon on the left, a secret named exactly GEMINI_API_KEY, "
              "and 'Notebook access' switched on for THIS notebook (an uploaded copy needs it switched on again).")
    if saved.exists():
        out = json.loads(saved.read_text()); out["source"] = f"saved reply ({saved.name}): " + out["source"]; return out
    picks = res[sample]["picks"]
    return {"source": "local rule (no Gemini reply yet)", "status": [], "papers": {},
            "choices": {p["label"]: dict(action=local_rule(p["type"]), prediction="none", rank=i, why="planner's local rule: " + p["type"]) for i, p in enumerate(picks, 1)}}

def apply(P, ch):
    """Route 2's plan in route 1's shape: same frames, route 2's tools, predictions and reasons. Frames route 2 did not judge are left out."""
    P2 = copy.copy(P); P2["overview"] = None; P2["faint"] = None; frames = []
    for r in P["frames"]:
        c = ch["choices"].get(str(r["label"]))
        if c is None: continue
        r2 = dict(r); a = c["action"]; tool, sign = PRED.get(c.get("prediction") or "none", (None, None))
        r2.update(tools=[a] if a in ("AFM", "EDS", "FIRE") else ["wait"], pred={tool: sign} if tool == a else {}, reason=c.get("why") or "", route2_action=a, route2_rank=c.get("rank"), first="")
        frames.append(r2)
    P2["frames"] = frames; return P2

def compare(C1, C2, ch):
    """One row per frame both routes judged: each route's tool, prediction and verdict."""
    v2 = {str(r["label"]): r for r in C2}; rows = []
    for r in C1:
        if r["kind"] in ("overview", "spot kind", "faint areas") or str(r["label"]) not in v2: continue
        s = v2[str(r["label"])]; c = ch["choices"][str(r["label"])]; a = c["action"]
        verdict2 = s["verdict"][1] if a in ("AFM", "EDS", "FIRE") else ("Stopped" if a == "STOP" else a)
        if verdict2 == "Right" and (c.get("prediction") or "none") == "none": verdict2 = "Shows it (no prediction)"   # without a written prediction the sign cannot be checked
        t1 = [t for t in r["tools"] if t in ("AFM", "EDS", "FIRE")]
        rows.append({"frame": r["label"], "kind": r["kind"], "route 1 tool": ", ".join(t1) or "none", "route 1 prediction": RP._pred_text(r.get("pred", {})) or "-", "route 1 verdict": r["verdict"][1],
                     "route 2 rank": c.get("rank"), "route 2 tool": a, "route 2 prediction": c.get("prediction") or "none", "route 2 verdict": verdict2,
                     "same tool": (t1[:1] == [a]) if t1 else a not in ("AFM", "EDS", "FIRE")})
    return pd.DataFrame(rows)
