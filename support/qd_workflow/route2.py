"""Route 2 adapter. Our frames go in; the Gemini planner (route2_llm, the user's notebook code) chooses a tool, a written
prediction and a rank for each; the answer comes back in the same shape as route 1's plan, so W.check grades both alike.
Order of sources for route 2's answer: a live Gemini reply (needs GEMINI_API_KEY), else the saved report from an earlier
live run, else the planner's own local rule (the fallback in its run_roi, which writes no prediction)."""
import copy, html, json
from pathlib import Path
import numpy as np, pandas as pd
try:
    from IPython.display import HTML, display
except ImportError:
    HTML = str; display = print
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
        out = {"source": "Gemini " + R2.MODEL, "status": rep.get("status", []),
               "search_log": rep.get("search_log", []),
               "papers": {k: {f: p.get(f) for f in ("title", "doi", "url", "year", "id", "abstract")} for k, p in rep.get("papers", {}).items()},
               "reviews": rep.get("reviews", []),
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

def _paper_url(p):
    """Best clickable URL for a paper dict (explicit URL, or DOI resolver)."""
    url = str((p or {}).get("url") or "").strip()
    if url.startswith(("http://", "https://")): return url
    doi = str((p or {}).get("doi") or "").strip()
    if doi:
        doi = doi.removeprefix("https://doi.org/").removeprefix("http://doi.org/").removeprefix("doi:").strip()
        return "https://doi.org/" + doi
    return ""

def _cite_html(key, papers, short=False):
    """Clickable citation HTML for a paper key, or '—' when no paper was cited."""
    key = str(key or "").strip()
    if not key: return "&mdash;"
    p = (papers or {}).get(key) or {}
    title = str(p.get("title") or key).strip()
    label = f"[{key}] " + (title[:55] + "…" if short and len(title) > 55 else title)
    if not short and p.get("year"): label += f" ({p['year']})"
    url = _paper_url(p)
    esc_label = html.escape(label)
    if url:
        return f'<a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{esc_label}</a>'
    return esc_label

def render_choices_html(ch):
    """HTML ranking table with cited source links plus expandable literature review excerpts and full abstracts."""
    papers = ch.get("papers") or {}
    reviews = ch.get("reviews") or []
    reviews_by_target = {}
    for r in reviews:
        lbl = str(r.get("target") or "").split(" Area ")[-1]
        reviews_by_target.setdefault(lbl, []).append(r)
    rows = sorted((ch.get("choices") or {}).items(), key=lambda kv: (kv[1].get("rank") is None, kv[1].get("rank") or 999))
    tr = []
    for frame, v in rows:
        key = str(v.get("key") or "").strip()
        if key:
            cite = _cite_html(key, papers, short=True)
        elif reviews_by_target.get(str(frame)):
            cite = "<br>".join(_cite_html(r.get("key"), papers, short=True) for r in reviews_by_target[str(frame)])
            cite = f'<span style="opacity:.75;font-size:.9em">related: </span>{cite}'
        else:
            cite = "&mdash;"
        tr.append(
            "<tr>"
            f"<td><b>{html.escape(str(frame))}</b></td>"
            f"<td>{html.escape(str(v.get('rank') or ''))}</td>"
            f"<td>{html.escape(str(v.get('action') or ''))}</td>"
            f"<td>{html.escape(str(v.get('prediction') or ''))}</td>"
            f"<td>{html.escape(str(v.get('why') or ''))}</td>"
            f"<td>{cite}</td>"
            "</tr>"
        )
    parts = [
        '<div style="font-family:system-ui,-apple-system,sans-serif;font-size:13px;line-height:1.45">',
        '<table style="border-collapse:collapse;width:100%;text-align:left;margin:6px 0 12px 0">',
        '<thead><tr style="border-bottom:2px solid #888">'
        '<th style="padding:4px 8px">frame</th>'
        '<th style="padding:4px 8px">rank</th>'
        '<th style="padding:4px 8px">tool</th>'
        '<th style="padding:4px 8px">prediction</th>'
        '<th style="padding:4px 8px">why</th>'
        '<th style="padding:4px 8px">source</th>'
        '</tr></thead><tbody>'
        + "".join(r.replace("<td>", '<td style="padding:5px 8px;border-bottom:1px solid #ddd;vertical-align:top">') for r in tr)
        + "</tbody></table>"
    ]
    if reviews:
        parts.append(f'<details open style="margin-top:8px"><summary style="cursor:pointer;font-weight:600">Literature review referred to ({len(reviews)} verified excerpt{"s" if len(reviews) != 1 else ""})</summary><div style="margin-top:6px">')
        for r in reviews:
            k = str(r.get("key") or "").strip()
            p = papers.get(k) or {}
            url = _paper_url(p)
            doi = str(p.get("doi") or "").strip()
            link_html = f' &middot; <a href="{html.escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">Open reference &#8599;</a>' if url else ""
            doi_html = f' &middot; <span style="opacity:.75">DOI: {html.escape(doi)}</span>' if doi else ""
            abstract = str(p.get("abstract") or "").strip()
            parts.append(
                '<div style="border-left:3px solid #4a90e2;padding:6px 10px;margin:8px 0">'
                f'<div><b>{_cite_html(k, papers, short=False)}</b>{link_html}{doi_html}</div>'
                f'<div style="opacity:.8;font-size:12px;margin:2px 0 4px 0">Target: <b>{html.escape(str(r.get("target") or ""))}</b> &middot; Scope: {html.escape(str(r.get("scope") or ""))}</div>'
                f'<blockquote style="margin:4px 0;padding:4px 8px;border-left:2px solid #bbb;font-style:italic">“{html.escape(str(r.get("excerpt") or ""))}”</blockquote>'
                f'<div><b>Finding:</b> {html.escape(str(r.get("finding") or ""))}</div>'
                f'<div><b>Relation:</b> {html.escape(str(r.get("relation") or ""))}</div>'
                f'<div><b>Comparison:</b> {html.escape(str(r.get("comparison") or ""))}</div>'
                f'<div><b>Transfer limit:</b> {html.escape(str(r.get("limit") or ""))}</div>'
                + (f'<details style="margin-top:4px"><summary style="cursor:pointer;font-size:12px">Expand full abstract</summary><p style="margin:4px 0;white-space:pre-wrap;font-size:12px">{html.escape(abstract)}</p></details>' if abstract else "")
                + '</div>'
            )
        parts.append('</div></details>')
    if papers:
        unrev = [(k, p) for k, p in papers.items() if not any(str(r.get("key") or "") == k for r in reviews)]
        if unrev:
            parts.append(f'<details style="margin-top:6px"><summary style="cursor:pointer">Other cited papers ({len(unrev)})</summary><ul>')
            for k, p in unrev:
                abstract = str(p.get("abstract") or "").strip()
                parts.append(f'<li>{_cite_html(k, papers, short=False)}' + (f'<details><summary style="cursor:pointer;font-size:12px">Expand abstract</summary><p style="font-size:12px;white-space:pre-wrap">{html.escape(abstract)}</p></details>' if abstract else '') + '</li>')
            parts.append('</ul></details>')
    elif not reviews:
        log = ch.get("search_log") or []
        parts.append('<details style="margin-top:6px"><summary style="cursor:pointer">Literature review (no verified excerpts returned)</summary>'
                     + (f'<pre style="font-size:12px;white-space:pre-wrap">{html.escape(json.dumps(log, indent=2))}</pre>' if log else '<p style="font-size:12px">No search log recorded.</p>')
                     + '</details>')
    parts.append('</div>')
    return "\n".join(parts)

def display_choices(ch):
    """Display Route 2's ranking table with clickable source citations and expandable literature review details."""
    display(HTML(render_choices_html(ch)))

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
