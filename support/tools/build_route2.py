"""Build route2_llm.py from the user's Gemini + Valency notebook: their code, minus the cells' run statements, plus three changes:
replies saved to disk, a written prediction per target, keys read from the environment (or Colab Secrets)."""
import json, ast, sys
nb = json.load(open(sys.argv[1])); cell = lambda i: '\n'.join(l for l in ''.join(nb['cells'][i]['source']).split('\n') if not l.lstrip().startswith(('%', '!')))
out = ['"""Route 2: Gemini planner with Valency literature (from Brass_orchestrator_updated.ipynb, cells 21, 22, 25 to 31).',
       'Their code, unchanged in logic, except: every model reply is saved in route2_cache.json, the ranking also asks for a written',
       'prediction per target, keys come from the environment or Colab Secrets, and image panels are off unless SEND_IMAGES is set."""',
       'import json, os, hashlib, re, time, random, asyncio, io, base64, math, html, zipfile',
       'from pathlib import Path',
       'import numpy as np, pandas as pd',
       'from scipy import ndimage as ndi',
       'import matplotlib.pyplot as plt',
       'try:\n    from IPython.display import HTML, Markdown, display\nexcept ImportError:\n    HTML = Markdown = str; display = print',
       'try:\n    import httpx\n    from mcp import ClientSession\n    from mcp.client.streamable_http import streamable_http_client\nexcept ImportError:\n    import types as _types\n    class _NoHttpx(Exception): pass\n    httpx = _types.SimpleNamespace(TimeoutException=_NoHttpx, ConnectError=_NoHttpx, AsyncClient=None)\n    ClientSession = streamable_http_client = None',
       '']
SKIP_IMPORT = {'httpx', 'mcp', 'mcp.client.streamable_http', 'IPython.display'}
def keep(i, drop_names=()):
    t = ast.parse(cell(i)); body = []
    for n in t.body:
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module]
            if any(m in SKIP_IMPORT or (m or '').startswith('mcp') or m == 'google.colab' for m in mods): continue
            body.append(ast.unparse(n)); continue
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n.name in drop_names: continue
            body.append(ast.unparse(n)); continue
        if isinstance(n, ast.Assign) or isinstance(n, ast.If) and 'globals()' in ast.unparse(n.test):
            src = ast.unparse(n)
            if any(w in src for w in ('summarize(res)', 'await funnel', "survey_report['decisions']", 'publish(survey_report)', 'get_secret(', 'gemini_client =')): continue
            body.append(src)
    return body
c21 = ast.parse(cell(21))
for n in c21.body:
    if isinstance(n, ast.Assign) and n.targets[0].id in ('MODEL', 'GOAL'): out.append(ast.unparse(n))
out.append("HYDROGEN_THINKING = 'low'")
out += keep(22, drop_names={'publish'})
for i in (25, 27, 29, 31): out += keep(i)
src = '\n\n'.join(out)
# ---- change 1: images off unless asked for
src = src.replace("SEND_IMAGES = globals().get('SEND_IMAGES', True)", "SEND_IMAGES = False   # off unless Quantum Design has agreed that survey images may go to Gemini; set route2_llm.SEND_IMAGES = True")
# ---- change 2: every reply saved to disk, read back on reruns
src = src.replace("if '_review_cache' not in globals():\n    _review_cache = {}",
  "CACHE_FILE = Path(os.environ.get('ROUTE2_CACHE', 'route2_cache.json'))\n_review_cache = json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}\ndef _save_cache():\n    CACHE_FILE.write_text(json.dumps(_review_cache, indent=1))")
old = "            if instructions == REVIEW and isinstance(result, list) and result:\n                _review_cache[cachekey] = response.text"
assert old in src, 'ask cache line'
src = src.replace(old, "            _review_cache[cachekey] = response.text\n            _save_cache()")
# ---- change 3: a written prediction per target
old = "    schema = array(['id', 'target', 'image_id', 'visual', 'metric', 'action', 'why', 'test', 'then', 'key'])"
assert old in src, 'schema line'
src = src.replace(old, old.replace("'key']", "'key', 'prediction']") + "\n    schema['items']['properties']['prediction']['enum'] = ['higher', 'lower', 'richer', 'poorer', 'softer', 'none']")
old = "                stopped = item['action'] == 'STOP'"
assert old in src, 'stopped line'
src = src.replace(old, old + "\n                PREDICTIONS[item['target']] = item.get('prediction', 'none')")
src = src.replace("RANK_PROMPT = ", "PREDICTIONS = {}\nRANK_PROMPT = ", 1)
src += '''

RANK_PROMPT += ("\\nFor prediction, before any measurement, write what the chosen action should show at this target: "
                "higher or lower than its surroundings for AFM, richer or poorer in the heavier element for EDS, softer for FIRE, none for STOP or Repeat SE.")

def get_secret(name):
    """A key from the environment, else from Colab Secrets. Never printed or saved."""
    v = os.environ.get(name)
    if not v:
        try:
            from google.colab import userdata; v = userdata.get(name)
        except Exception: v = None
    return v.strip() if v else None
VALENCY_TOKEN = get_secret('VALENCY_TOKEN') or ''
def make_client():
    """Gemini client from GEMINI_API_KEY, or None (route 2 then uses saved replies or its local rule)."""
    key = get_secret('GEMINI_API_KEY')
    if not key: return None
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key, http_options=types.HttpOptions(timeout=120000))
'''
src = src.replace('def inventory(archive):', 'def inventory_archive(archive):   # renamed: cell 25 reused the name of the survey cell\'s inventory(results)')
open('route2_llm.py', 'w').write(src); print(len(src.splitlines()), 'lines')
