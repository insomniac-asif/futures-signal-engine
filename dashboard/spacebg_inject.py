"""Request-time space-background + blackhole chat-avatar injection.

Reads the built SPA index.html and injects a fixed full-screen Three.js star/
planet canvas (z-index:-1, behind the app) plus a CSS reskin that turns the
"Open assistant" chat button into a spinning, glowing black hole. Done at
request time so a Vite rebuild can never wipe it. Idempotent.

Scene per project (brand-new procedural, distinct from ABL & options):
futures = "warp" (teal warp-speed star tunnel).

The renderer + textures live in the optional dashboard/spacebg/ asset directory,
which is not part of every checkout. When it is absent this module injects
nothing at all and the SPA is served untouched -- see _HAS_ASSETS below.
"""
import re
from pathlib import Path
from fastapi.responses import HTMLResponse, FileResponse

# ── optional-asset guard ─────────────────────────────────────────────────────
# The 3D background needs dashboard/spacebg/ (vendored three.js, the scene
# renderer, planet textures). app.py already treats it as optional and only
# serves it when the directory is there:
#     if _SPACEBG_DIR.is_dir(): app.mount("/spacebg", StaticFiles(...))
# Injecting the block anyway in a checkout without it is worse than a no-op:
# the two <script> tags 404, no scene ever draws, and _STYLE's
# `html,body{background:transparent!important}` overrides the SPA's own
# WebGL-off fallback (`html{background:#05070d}` in frontend/src/index.css),
# leaving light-on-white text under a dead soft-light overlay. So mirror the
# mount's condition and inject nothing. Resolved once at import, exactly like
# the mount it mirrors -- adding the assets needs the same restart either way.
_SPACEBG_DIR = Path(__file__).resolve().parent / "spacebg"
_HAS_ASSETS = _SPACEBG_DIR.is_dir() and all(
    (_SPACEBG_DIR / f).is_file() for f in ("three.min.js", "space_bg_3d.js")
)

# Strip ANY pre-existing space-bg block (a baked source template, or a prior
# injection) so the served page always has exactly one correct, current block.
_STRIP = re.compile(
    r'<canvas id="space-bg".*?</canvas>'
    r'|<script>\s*window\.__SPACE_IMG_BASE.*?</script>'
    r'|<script src="/spacebg/[^"]*">\s*</script>'
    r'|<style id="abl-space">.*?</style>',
    re.DOTALL | re.IGNORECASE,
)

SCENE = "warp"   # brand-default; _pick() rotates from _SCENES daily
_BG = "radial-gradient(ellipse at 50% 50%,#06201d 0%,#04100f 45%,#02060a 100%)"

# ── date-based auto-rotation (#40, computed per REQUEST so it changes live) ──
_SCENES = [
    "aurora", "stars", "warp", "nebuladrift",
    "solar", "blackhole", "galaxies", "centauri", "meteors", "vortex",
    "earth", "mars", "moon", "sun", "jupiter", "mercury", "neptune", "saturn", "comet", "asteroids",
    "pulsar", "nebula",
    "crimsondunes", "glassdesert", "alienocean", "biotide", "crystalforest", "fungaljungle",
    "sporemeadow", "frozentundra", "lavaplains", "ringedskyline", "ringrise", "gasgiantdawn",
    "nebulasky", "galacticcore", "auroraworld", "magneticstorm", "binarysunset", "triplesun",
    "bloodmoon", "threemoons", "floatingislands", "cloudsea", "petalstorm", "homealiensky",
    "mountaintwomoons", "campsite", "offworldrain", "tidallock", "loworbit", "orbitalsunrise",
    "beltvista", "nebulafireworks", "auroraice", "alienbloodmoon", "rosebinary", "amberringworld",
    "eclipsediamond",
]
_PROJECT_OFFSET = 0            # futures 0 / options 1 / polymarket 2 — ports differ same-day
_PALETTES = [
    _BG,                                                                          # teal (brand)
    "radial-gradient(ellipse at 50% 40%,#140a2e 0%,#0a0618 50%,#03020a 100%)",    # deep violet
    "radial-gradient(ellipse at 50% 55%,#0a1a2e 0%,#061020 50%,#02050c 100%)",    # deep blue
    "radial-gradient(ellipse at 45% 50%,#241006 0%,#140903 50%,#070301 100%)",    # ember
    "radial-gradient(ellipse at 55% 45%,#0a2214 0%,#05130b 50%,#020804 100%)",    # forest
    "radial-gradient(ellipse at 50% 50%,#220a18 0%,#12050d 50%,#080204 100%)",    # crimson
]
_HOLIDAY_BG = {
    "12-24": "radial-gradient(ellipse at 50% 45%,#0c2412 0%,#1c0808 55%,#040803 100%)",  # xmas eve
    "12-25": "radial-gradient(ellipse at 50% 45%,#0c2412 0%,#1c0808 55%,#040803 100%)",  # christmas
    "12-31": "radial-gradient(ellipse at 50% 40%,#2a2208 0%,#141003 55%,#060402 100%)",  # NYE gold
    "1-1":   "radial-gradient(ellipse at 50% 40%,#2a2208 0%,#141003 55%,#060402 100%)",  # new year
    "10-31": "radial-gradient(ellipse at 50% 50%,#2a1404 0%,#160a02 55%,#070300 100%)",  # halloween
    "2-14":  "radial-gradient(ellipse at 50% 45%,#2a0a1a 0%,#16050e 55%,#080205 100%)",  # valentines
    "7-4":   "radial-gradient(ellipse at 50% 45%,#0a1230 0%,#1c0810 55%,#030510 100%)",  # july 4th
}


def _pick():
    """Today's (scene, background): scene alternates by day-of-year (+project
    offset so the ports don't all match), palette rotates daily with holiday
    pins. Per-request -> rotates live, no restart needed."""
    import datetime as _dt
    d = _dt.date.today()
    md = "%d-%d" % (d.month, d.day)
    doy = d.timetuple().tm_yday
    scene = _SCENES[(doy + _PROJECT_OFFSET) % len(_SCENES)]
    bg = _HOLIDAY_BG.get(md) or _PALETTES[(doy + _PROJECT_OFFSET) % len(_PALETTES)]
    return scene, bg

_STYLE = (
    '<style id="abl-space">html,body{background:transparent!important}'
    '#root{background:transparent!important}'
    'button[title="Open assistant"]{background:radial-gradient(circle at 50% 50%,#000 36%,#1a0f3a 58%,rgba(0,0,0,0) 72%)!important;'
    'box-shadow:0 0 16px 4px rgba(150,120,255,.55),inset 0 0 9px rgba(0,0,0,.95)!important;position:fixed!important;overflow:visible!important}'
    'button[title="Open assistant"] span{font-size:0!important;color:transparent!important}'
    'button[title="Open assistant"]::before{content:"";position:absolute;inset:-3px;border-radius:50%;'
    'background:conic-gradient(from 0deg,#ffe08a,#ff7a3a,#6a3aff,#ffe08a);'
    '-webkit-mask:radial-gradient(circle,transparent 55%,#000 60%);mask:radial-gradient(circle,transparent 55%,#000 60%);'
    'animation:ablspin 3s linear infinite}'
    'button[title="Open assistant"]::after{content:"";position:absolute;inset:30%;border-radius:50%;background:#000;'
    'box-shadow:0 0 8px 2px rgba(120,100,220,.6)}'
    '@keyframes ablspin{to{transform:rotate(360deg)}}</style>'
)


# ── scene/tint controls + HQ link (2026-07-04, Asif: tint options on ALL pages) ──
# Injected between the canvas and proj_space_bg.js so the localStorage scene
# override lands BEFORE the renderer reads data-scene. Tint = client-side
# translucent overlay (persisted per browser). ⌂ HQ links back to :7800.
_TINT_LIST = ["auto", "aurora", "noir", "ember", "ocean", "violet", "forest", "crimson"]
_TINT_CSS = {
    "aurora":  "linear-gradient(180deg,rgba(80,230,190,.55),rgba(70,90,230,.60))",
    "noir":    "linear-gradient(180deg,rgba(12,14,22,.72),rgba(0,0,0,.60))",
    "ember":   "linear-gradient(180deg,rgba(255,140,50,.55),rgba(150,30,70,.62))",
    "ocean":   "linear-gradient(180deg,rgba(40,150,255,.55),rgba(10,40,130,.66))",
    "violet":  "linear-gradient(180deg,rgba(160,90,255,.60),rgba(70,25,140,.62))",
    "forest":  "linear-gradient(180deg,rgba(70,210,130,.55),rgba(20,90,55,.62))",
    "crimson": "linear-gradient(180deg,rgba(255,70,100,.55),rgba(100,12,45,.66))",
}


def _controls() -> str:
    import json as _j
    return (
        '<script id="abl-sbgboot">(function(){'
        'var SC=' + _j.dumps(_SCENES) + ',TL=' + _j.dumps(_TINT_LIST) + ',TC=' + _j.dumps(_TINT_CSS) + ';'
        'var cv=document.getElementById("space-bg");'
        'var s=localStorage.getItem("sbg_scene");'
        'if(cv&&s&&SC.indexOf(s)>=0){cv.setAttribute("data-scene",s);}'
        'function ap(t){var o=document.getElementById("abl-tintov");'
        'if(!t||t==="auto"){if(o)o.remove();return;}'
        'if(!o){o=document.createElement("div");o.id="abl-tintov";'
        'o.style.cssText="position:fixed;inset:0;z-index:2147483000;pointer-events:none;mix-blend-mode:soft-light";'
        'document.body.appendChild(o);}o.style.background=TC[t]||"";}'
        'function ui(){if(document.getElementById("abl-sbgctl"))return;'
        'var d=document.createElement("div");d.id="abl-sbgctl";'
        'd.style.cssText="position:fixed;bottom:10px;right:10px;z-index:9999;display:flex;gap:6px;opacity:.82";'
        'var st="background:#0b0f1acc;color:#cfd8ff;border:1px solid #2a3350;border-radius:8px;padding:3px 6px;font:12px system-ui";'
        'var s1=document.createElement("select");s1.style.cssText=st;'
        'var oa=document.createElement("option");oa.value="";oa.text="scene: auto";s1.add(oa);'
        'SC.forEach(function(n){var o=document.createElement("option");o.value=n;o.text="scene: "+n;'
        'if(n===localStorage.getItem("sbg_scene"))o.selected=true;s1.add(o);});'
        's1.onchange=function(){if(s1.value)localStorage.setItem("sbg_scene",s1.value);'
        'else localStorage.removeItem("sbg_scene");location.reload();};'
        'var s2=document.createElement("select");s2.style.cssText=st;'
        'TL.forEach(function(n){var o=document.createElement("option");o.value=n;o.text="tint: "+n;'
        'if(n===(localStorage.getItem("sbg_tint")||"auto"))o.selected=true;s2.add(o);});'
        's2.onchange=function(){localStorage.setItem("sbg_tint",s2.value);ap(s2.value);};'
        'd.appendChild(s1);d.appendChild(s2);document.body.appendChild(d);'
        'ap(localStorage.getItem("sbg_tint"));}'
        'if(document.readyState==="loading")document.addEventListener("DOMContentLoaded",ui);'
        'else ui();'
        '(function(){var css="html[data-clarity=on] .card{box-shadow:0 10px 34px -14px rgba(0,0,0,.6);border-color:rgba(140,170,220,.22)!important}html[data-clarity=on] table,html[data-clarity=on] td,html[data-clarity=on] th{font-variant-numeric:tabular-nums}html[data-clarity=on] h1,html[data-clarity=on] h2,html[data-clarity=on] h3{letter-spacing:.012em}html[data-clarity=on] body{-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}html[data-clarity=on] .sub,html[data-clarity=on] .muted{filter:brightness(1.14)}html[data-clarity=on] .pill{backdrop-filter:blur(3px)}";var st=document.createElement("style");st.id="abl-clarity";st.textContent=css;document.head.appendChild(st);function setC(v){document.documentElement.dataset.clarity=v?"on":"off";try{localStorage.setItem("abl_clarity",v?"1":"0");}catch(e){}}setC(localStorage.getItem("abl_clarity")==="1");function addBtn(){var bar=document.getElementById("abl-sbgctl");if(!bar){setTimeout(addBtn,300);return;}if(document.getElementById("abl-clarity-btn"))return;var b=document.createElement("button");b.id="abl-clarity-btn";b.textContent="\\u2728";b.title="premium clarity on/off";b.style.cssText="background:#0b0f1acc;color:#cfd8ff;border:1px solid #2a3350;border-radius:8px;padding:3px 8px;font:12px system-ui;cursor:pointer";b.onclick=function(){setC(document.documentElement.dataset.clarity!=="on");};bar.appendChild(b);}addBtn();})();'
        '})();</script>'
    )


def _block() -> str:
    scene, bg = _pick()                     # date-rotated, holiday-aware (#40)
    return (
        '<canvas id="space-bg" data-scene="%s" data-scene-offset="%d" style="position:fixed;inset:0;width:100vw;'
        'height:100vh;z-index:2147483000;pointer-events:none;mix-blend-mode:soft-light;background:%s"></canvas>' % (scene, _PROJECT_OFFSET, bg)
        + _controls()
        + '<script>window.__SPACE_IMG_BASE="/spacebg/planets/";</script>'
        '<script src="/spacebg/three.min.js"></script>'
        '<script src="/spacebg/space_bg_3d.js?v=330e6c13"></script>'
    )


# ── #16 premium-clarity variations (Asif judges A vs B, then one rolls out) ──
# Switch: :8090/?ui=a | ?ui=b | ?ui=off — persisted in a cookie so it sticks.
# Levers chosen to be SAFE on a built Tailwind SPA (no fragile class guessing):
# rem scaling via html font-size, tabular numerals (aligned P&L/prices),
# font smoothing, and small-text bumps via [class*=...] attribute selectors.
_CLARITY = {
    "a": (
        '<style id="abl-clarity" data-variant="A">'
        'html{font-size:17px}'
        'body{-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}'
        '*{font-variant-numeric:tabular-nums}'
        '[class*="text-xs"]{font-size:.79rem;line-height:1.45}'
        '</style>'
    ),
    "b": (
        '<style id="abl-clarity" data-variant="B">'
        'html{font-size:18px}'
        'body{-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility;line-height:1.5}'
        '*{font-variant-numeric:tabular-nums}'
        '[class*="text-xs"]{font-size:.84rem;line-height:1.5;font-weight:450;letter-spacing:.01em}'
        '[class*="text-sm"]{font-size:.94rem;line-height:1.5}'
        '</style>'
    ),
}


def render(idx_path, headers=None, ui=None):
    headers = headers or {"Cache-Control": "no-store"}
    try:
        h = Path(idx_path).read_text("utf-8")
    except Exception:
        return FileResponse(str(idx_path), headers=headers)
    # Strip unconditionally -- with the assets it dedupes; without them it is
    # what stops a baked-in template block from 404ing on its own.
    h = _STRIP.sub("", h)
    inj = (_STYLE + _block()) if _HAS_ASSETS else ""
    clarity = _CLARITY.get((ui or "").lower())
    if clarity:
        inj += clarity
    h = h.replace("</body>", inj + "</body>", 1) if "</body>" in h else h + inj
    resp = HTMLResponse(h, headers=headers)
    # persist the choice (?ui=a/b sticks; ?ui=off clears)
    if ui is not None:
        if (ui or "").lower() in _CLARITY:
            resp.set_cookie("abl_ui", ui.lower(), max_age=60 * 60 * 24 * 90)
        else:
            resp.delete_cookie("abl_ui")
    return resp
