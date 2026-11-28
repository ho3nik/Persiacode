"""
Watershed monitoring — shareable raster heatmap webviewer.

Turns a cloud-masked ImageCollection (from bands.ipynb's build_s2) into a
SELF-CONTAINED, OFFLINE-CAPABLE HTML file with a working time slider — the
spatial, pixel-level counterpart to the zonal-mean time series. Renders ANY
band (NDVI, OPTRAM 'W', ...), for ONE or MANY watersheds with a zone selector.

Why this design (read before changing it):
  - The slider is hand-rolled Leaflet, NOT geemap.add_time_slider. add_time_slider
    is an ipywidget bound to a live Python kernel; it DIES the moment you save to
    HTML. This bakes each scene to a PNG and swaps them client-side, so the file
    works after you email it, with the kernel long gone.
  - Frames are baked PNGs, NOT live Earth Engine tile layers. EE tile URLs are
    signed and EXPIRE after a few days — a "shareable" file backed by them rots.
    Baked PNGs are permanent and need no EE access to view.
  - PNG (not JPG) so cloud-masked pixels render TRANSPARENT instead of black.
  - Frames render in PARALLEL (thread pool): each get_image_thumbnail is a
    network-bound EE round-trip, so concurrency ~ linear speedup up to EE's
    request quota. Tune with max_workers.
  - cadence="scene": one frame per satellite day. cadence="month": monthly median
    composites (~12 clean, gap-filled frames) — the default for multi-zone since
    month labels line up across zones.

For live, per-pixel band VALUES (hover/click to read all bands), use
interactive_inspector() — that's a notebook widget, not a shareable file.

Caveats:
  - The HTML loads Leaflet + a basemap from CDNs, so VIEWING needs internet (the
    frames themselves are local). basemap="satellite" (Esri, default), "light"
    (CARTO), or False (none).
  - Thumbnails are rendered in lat/lon and placed by bounding box; over a ~10 km
    box at 15°N the Web-Mercator stretch is sub-pixel. Negligible here.

Requires: earthengine-api, geemap   (your `mlx` conda env has both)
Usage (in bands.ipynb, after `s2`/`s2w` and `aoi` exist):
    from ndvi_webviewer import (build_ndvi_webviewer,
                                build_soil_moisture_webviewer,
                                interactive_inspector)
    # one zone or many — field_id accepts a str OR a list:
    build_soil_moisture_webviewer(s2w, aoi, field_id=["ws_01", "ws_02"],
                                  start="2024-01-01", end="2025-01-01",
                                  out_dir="sm_web", cadence="month")
    interactive_inspector(s2w, aoi, "ws_01", date="2024-08-13")  # click pixels
"""

import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed

import ee
import geemap

# Classic NDVI palette: bare/soil -> sparse -> dense canopy.
NDVI_PALETTE = [
    "#bc2424", "#b38935", "#c6b94a", "#9bc63c",
    "#74c043", "#3aa539", "#1d7a2f", "#0b4d1f",
]

# Soil-moisture palette: dry (tan) -> wet (deep blue).
W_PALETTE = [
    "#8a6d1f", "#c9a94e", "#e8dca0", "#bfe0d8",
    "#6fb6d6", "#2f7fc0", "#1560bd", "#0b3a86",
]

GRAY_PALETTE = ["#111111", "#f5f5f5"]   # single-band reflectance (dark->bright)

# Layers offered in the explorer dropdown. Each is a colorized view of a band
# (or 3 bands for true color). Layers whose bands aren't in the collection are
# dropped automatically (e.g. 'W' if you didn't run optram.add_bands).
DEFAULT_LAYERS = [
    {"key": "NDVI", "slug": "ndvi", "bands": ["NDVI"],
     "palette": NDVI_PALETTE, "min": 0.0, "max": 0.8},
    {"key": "Soil moisture (W)", "slug": "w", "bands": ["W"],
     "palette": W_PALETTE, "min": 0.0, "max": 1.0},
    {"key": "True color", "slug": "rgb", "bands": ["B4", "B3", "B2"],
     "palette": None, "min": 0.0, "max": 0.3},
    {"key": "Red", "slug": "red", "bands": ["B4"],
     "palette": GRAY_PALETTE, "min": 0.0, "max": 0.3},
    {"key": "Green", "slug": "green", "bands": ["B3"],
     "palette": GRAY_PALETTE, "min": 0.0, "max": 0.3},
    {"key": "Blue", "slug": "blue", "bands": ["B2"],
     "palette": GRAY_PALETTE, "min": 0.0, "max": 0.3},
]

# VCI: red (worst-on-record / drought) -> green (best). 0..1.
VCI_PALETTE = ["#a50026", "#f46d43", "#fee08b", "#d9ef8b", "#66bd63", "#006837"]
# Standardized anomaly: brown (below normal) -> white (normal) -> green (above).
Z_PALETTE = ["#8c510a", "#d8b365", "#f6e8c3", "#f5f5f5",
             "#c7eae5", "#5ab4ac", "#01665e"]

# Anomaly layers — only render if the collection carries these bands, which it
# does when you feed build_explorer an anomaly.monthly_stack(...) collection.
ANOMALY_LAYERS = [
    {"key": "Veg condition (VCI)", "slug": "vci", "bands": ["VCI"],
     "palette": VCI_PALETTE, "min": 0.0, "max": 1.0},
    {"key": "NDVI anomaly (z)", "slug": "ndviz", "bands": ["NDVI_z"],
     "palette": Z_PALETTE, "min": -2.0, "max": 2.0},
]

# Extra indices (core.add_indices). Water indices: dry/land (tan) -> water (blue),
# centred so ~0, the usual land/water threshold, sits at the pale midpoint.
WATER_PALETTE = ["#8c510a", "#d8b365", "#f6e8c3", "#c7eae5", "#5ab4ac",
                 "#2166ac", "#053061"]
INDEX_LAYERS = [
    {"key": "SAVI (soil-adjusted)", "slug": "savi", "bands": ["SAVI"],
     "palette": NDVI_PALETTE, "min": 0.0, "max": 0.6},
    {"key": "NDMI (canopy water)", "slug": "ndmi", "bands": ["NDMI"],
     "palette": W_PALETTE, "min": -0.3, "max": 0.4},
    {"key": "NDWI (open water)", "slug": "ndwi", "bands": ["NDWI"],
     "palette": WATER_PALETTE, "min": -0.6, "max": 0.4},
    {"key": "MNDWI (open water)", "slug": "mndwi", "bands": ["MNDWI"],
     "palette": WATER_PALETTE, "min": -0.6, "max": 0.4},
]

# SAR wetness anomaly: brown (drier than normal) -> white -> blue (wetter).
SAR_PALETTE = ["#8c510a", "#d8b365", "#f6e8c3", "#f5f5f5",
               "#c7eae5", "#67a9cf", "#2166ac"]
SAR_LAYERS = [
    {"key": "SAR wetness (VV anom)", "slug": "sarz", "bands": ["SAR_z"],
     "palette": SAR_PALETTE, "min": -2.0, "max": 2.0},
]
# Cropland (WorldCereal) — static mask, green where temporary crops.
CROP_LAYERS = [
    {"key": "Cropland (WorldCereal)", "slug": "crop", "bands": ["cropland"],
     # Blue, not green: on a satellite basemap a green cropland mask reads as
     # "vegetation", which is exactly what the NDVI layers already show. Blue
     # separates "this is mapped as farmland" from "this is growing".
     "palette": ["#1f78b4", "#1f78b4"], "min": 0.0, "max": 1.0},
]


# ---------------------------------------------------------------------------
# Per-zone frame planning + parallel rendering
# ---------------------------------------------------------------------------
def _frame_plan(band_coll, geom, cadence, start, end):
    """[(label, ee.Image), ...] for one zone, WITHOUT a heavy server call.

    Each frame is built lazily and rendered one at a time, so EE never holds all
    mosaics/composites at once (that's what triggers "User memory limit exceeded").
    """
    if cadence == "scene":
        b = band_coll.map(lambda i: i.set("day", i.date().format("YYYY-MM-dd")))
        days = ee.List(b.aggregate_array("day")).distinct().sort().getInfo()
        return [(d, b.filter(ee.Filter.eq("day", d)).mosaic().clip(geom))
                for d in days]

    if cadence == "month":
        start_d = ee.Date(start)
        n_months = int(ee.Date(end).difference(start_d, "month").ceil().getInfo())
        plan = []
        for m in range(n_months):
            t0 = start_d.advance(m, "month")
            label = t0.format("YYYY-MM").getInfo()
            sub = band_coll.filterDate(t0, t0.advance(1, "month"))
            if sub.size().getInfo() == 0:        # skip months with no clear scenes
                continue
            plan.append((label, sub.median().clip(geom)))
        return plan

    raise ValueError("cadence must be 'scene' or 'month'")


def _render_frames(plan, zone_dir, vis, dimensions, geom, max_workers):
    """Render every frame PNG concurrently. Returns ordered list of labels that
    succeeded (one bad scene is skipped, not fatal)."""
    os.makedirs(zone_dir, exist_ok=True)
    n = len(plan)
    ok = [None] * n

    def work(i, label, img):
        geemap.get_image_thumbnail(
            img, os.path.join(zone_dir, f"{label}.png"), vis,
            dimensions=dimensions, region=geom, format="png",
        )
        return i, label

    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(work, i, l, im): (i, l)
                for i, (l, im) in enumerate(plan)}
        done = 0
        for fut in as_completed(futs):
            i, label = futs[fut]
            done += 1
            try:
                fut.result()
                ok[i] = label
                print(f"  [{done}/{n}] {label}")
            except Exception as e:
                print(f"  [{done}/{n}] {label}  SKIPPED ({str(e)[:60]})")
    return [l for l in ok if l]


def _zone_geom(region_fc, field_id):
    feat = ee.Feature(region_fc.filter(ee.Filter.eq("field_id", field_id)).first())
    return feat.geometry()


def _bounds(geom):
    """[[south, west], [north, east]] for Leaflet from an ee.Geometry."""
    coords = ee.List(geom.bounds().coordinates().get(0)).getInfo()
    lons = [c[0] for c in coords]
    lats = [c[1] for c in coords]
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


# ---------------------------------------------------------------------------
# Main builder — one or many zones, selector when many
# ---------------------------------------------------------------------------
def build_webviewer(coll, region_fc, field_id, start, end, out_dir,
                    band="NDVI", palette=None, vmin=0.0, vmax=0.8,
                    legend=None, cadence="scene", dimensions=900,
                    basemap="satellite", max_workers=8):
    """Bake per-frame PNGs of `band` + one standalone slider HTML into `out_dir`.

    field_id : a zone id ("ws_01") OR a list of ids -> a zone <select> is added.
    Each zone's frames go under out_dir/<field_id>/. Returns path to index.html.
    """
    palette = palette or (W_PALETTE if band == "W" else NDVI_PALETTE)
    legend = legend or band
    field_ids = [field_id] if isinstance(field_id, str) else list(field_id)
    vis = {"min": vmin, "max": vmax, "palette": palette}
    os.makedirs(out_dir, exist_ok=True)

    zones = []
    for fid in field_ids:
        geom = _zone_geom(region_fc, fid)
        plan = _frame_plan(coll.select(band), geom, cadence, start, end)
        if not plan:
            print(f"{fid}: no frames in {start}..{end} — skipping")
            continue
        print(f"{fid}: {len(plan)} {cadence} '{band}' frames "
              f"(×{max_workers} parallel)…")
        labels = _render_frames(plan, os.path.join(out_dir, fid), vis,
                                dimensions, geom, max_workers)
        if labels:
            zones.append({"id": fid, "labels": labels,
                          "files": [f"{fid}/{l}.png" for l in labels],
                          "bounds": _bounds(geom)})
    if not zones:
        raise RuntimeError("No frames rendered for any zone.")

    html_path = os.path.join(out_dir, "index.html")
    with open(html_path, "w") as f:
        f.write(_html(legend, zones, vmin, vmax, palette, basemap, legend))
    print(f"\n✓ {html_path}\n  open it, or zip `{out_dir}/` to share "
          f"({len(zones)} zone(s)).")
    return html_path


def build_ndvi_webviewer(coll, region_fc, field_id, start, end, out_dir,
                         cadence="scene", dimensions=900, vmin=0.0, vmax=0.8,
                         basemap="satellite", max_workers=8):
    """NDVI heatmap slider (thin wrapper over build_webviewer)."""
    return build_webviewer(coll, region_fc, field_id, start, end, out_dir,
                           band="NDVI", palette=NDVI_PALETTE, vmin=vmin,
                           vmax=vmax, legend="NDVI", cadence=cadence,
                           dimensions=dimensions, basemap=basemap,
                           max_workers=max_workers)


def build_soil_moisture_webviewer(coll, region_fc, field_id, start, end, out_dir,
                                  cadence="month", dimensions=900, vmin=0.0,
                                  vmax=1.0, basemap="satellite", max_workers=8):
    """OPTRAM soil-moisture (W) heatmap slider. `coll` must contain band 'W'
    (run it through optram.add_bands first). Monthly cadence by default."""
    return build_webviewer(coll, region_fc, field_id, start, end, out_dir,
                           band="W", palette=W_PALETTE, vmin=vmin, vmax=vmax,
                           legend="Soil moisture W", cadence=cadence,
                           dimensions=dimensions, basemap=basemap,
                           max_workers=max_workers)


# ---------------------------------------------------------------------------
# Explorer: ONE shareable HTML with satellite base + time slider + a LAYER
# dropdown (NDVI, W, true color, R/G/B) + a zone dropdown. Built for handing to
# a non-technical person. Frames are CACHED on disk, so re-runs skip EE.
# ---------------------------------------------------------------------------
def _multiband_plan(coll, geom, cadence, start, end):
    """[(label, multiband ee.Image), ...] for one zone. Kept multi-band so every
    layer reuses the SAME per-date composite (one EE compute path per frame,
    sliced per layer) instead of recomputing per band."""
    if cadence == "scene":
        c = coll.map(lambda i: i.set("day", i.date().format("YYYY-MM-dd")))
        days = ee.List(c.aggregate_array("day")).distinct().sort().getInfo()
        return [(d, c.filter(ee.Filter.eq("day", d)).mosaic().clip(geom))
                for d in days]
    if cadence == "month":
        start_d = ee.Date(start)
        n = int(ee.Date(end).difference(start_d, "month").ceil().getInfo())
        plan = []
        for m in range(n):
            t0 = start_d.advance(m, "month")
            label = t0.format("YYYY-MM").getInfo()
            sub = coll.filterDate(t0, t0.advance(1, "month"))
            if sub.size().getInfo() == 0:
                continue
            plan.append((label, sub.median().clip(geom)))
        return plan
    raise ValueError("cadence must be 'scene' or 'month'")


def _render_tasks(tasks, vis, dimensions, geom, max_workers, overwrite, tag):
    """Render (label, img, out_png) tasks in parallel, SKIPPING any PNG that
    already exists (unless overwrite) — that's the 'don't re-hit EE' guarantee."""
    todo = [t for t in tasks if overwrite or not os.path.exists(t[2])]
    cached = len(tasks) - len(todo)

    def work(label, img, out_png):
        geemap.get_image_thumbnail(img, out_png, vis, dimensions=dimensions,
                                   region=geom, format="png")

    fails = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = {ex.submit(work, *t): t for t in todo}
        for fut in as_completed(futs):
            label, _, out_png = futs[fut]
            try:
                fut.result()
                # geemap swallows transient EE download errors without raising,
                # leaving no file — treat a missing PNG as a failure so it's
                # retried on the next (cached) run rather than 404-ing silently.
                if not os.path.exists(out_png):
                    raise RuntimeError("no file written (transient EE error)")
            except Exception as e:
                fails += 1
                print(f"    SKIP {label} ({str(e)[:50]})")
    print(f"  {tag}: {len(todo) - fails} rendered, {cached} cached"
          + (f", {fails} failed — re-run the cell to retry" if fails else ""))


def build_explorer(coll, region_fc, field_id, start, end, out_dir,
                   layers=None, cadence="month", dimensions=900,
                   basemap="satellite", max_workers=8, overwrite=False):
    """One self-contained HTML: satellite base + time slider + layer dropdown
    + zone dropdown. Hand the whole `out_dir/` folder to anyone.

    field_id : one id or a LIST of ids (zone dropdown).
    coll     : an ImageCollection, OR a callable fid -> ImageCollection.

               Pass a CALLABLE for multi-zone builds. One shared collection
               covering every watershed makes a computation graph spanning the
               union of all the polygons — for these twelve, most of Eritrea —
               and Earth Engine answers with "User memory limit exceeded" on the
               first evaluation, before a single frame renders. Scoping the
               collection to one zone at a time keeps each graph small; the
               viewer is still one HTML with a zone dropdown.
    layers   : list of layer dicts (see DEFAULT_LAYERS); those needing bands not
               present in `coll` are dropped (pass s2w to get 'W').
    overwrite: re-render even if a PNG already exists (default False = cache).
    """
    field_ids = [field_id] if isinstance(field_id, str) else list(field_id)
    per_zone = callable(coll)
    layers = layers or DEFAULT_LAYERS
    probe = coll(field_ids[0]) if per_zone else coll
    avail = set(probe.first().bandNames().getInfo())
    layers = [L for L in layers if all(b in avail for b in L["bands"])]
    if not layers:
        raise RuntimeError("None of the requested layers' bands are in the "
                           "collection (run optram.add_bands for 'W').")
    need = sorted({b for L in layers for b in L["bands"]})
    os.makedirs(out_dir, exist_ok=True)
    print(f"layers: {[L['key'] for L in layers]}")

    zones = []
    for fid in field_ids:
        geom = _zone_geom(region_fc, fid)
        czone = coll(fid) if per_zone else coll
        plan = _multiband_plan(czone.select(need), geom, cadence, start, end)
        if not plan:
            print(f"{fid}: no frames — skipping")
            continue
        labels = [l for l, _ in plan]
        print(f"{fid}: {len(labels)} {cadence} frames × {len(layers)} layers")
        files = {}
        for L in layers:
            zdir = os.path.join(out_dir, fid, L["slug"])
            os.makedirs(zdir, exist_ok=True)
            vis = {"min": L["min"], "max": L["max"]}
            if L["palette"]:
                vis["palette"] = L["palette"]
            if L.get("static"):
                # Terrain, soil, land cover and the erosion map do not change
                # month to month. Rendering 12 identical PNGs per static layer
                # was ~44% of the frames in an 18-layer build, for zero extra
                # information. Render one and point every timestep at it.
                lab0, img0 = plan[0]
                _render_tasks([(lab0, img0.select(L["bands"]),
                                os.path.join(zdir, f"{lab0}.png"))],
                              vis, dimensions, geom, max_workers, overwrite,
                              tag=f"{fid}/{L['slug']} (static)")
                files[L["slug"]] = [f"{fid}/{L['slug']}/{lab0}.png"] * len(labels)
                continue
            tasks = [(lab, img.select(L["bands"]),
                      os.path.join(zdir, f"{lab}.png")) for lab, img in plan]
            _render_tasks(tasks, vis, dimensions, geom, max_workers, overwrite,
                          tag=f"{fid}/{L['slug']}")
            files[L["slug"]] = [f"{fid}/{L['slug']}/{lab}.png" for lab in labels]
        zones.append({"id": fid, "bounds": _bounds(geom),
                      "labels": labels, "files": files})
    if not zones:
        raise RuntimeError("No frames rendered for any zone.")

    meta = [{"slug": L["slug"], "key": L["key"], "min": L["min"], "max": L["max"],
             "grad": (", ".join(L["palette"]) if L["palette"] else None)}
            for L in layers]
    html_path = os.path.join(out_dir, "index.html")
    with open(html_path, "w") as f:
        f.write(_html_explorer("Watershed explorer", zones, meta, basemap))
    print(f"\n✓ {html_path}\n  send the whole `{out_dir}/` folder — "
          f"{len(zones)} zone(s) × {len(layers)} layer(s), time slider.")
    return html_path


def _html_explorer(title, zones, layers, basemap):
    base_layer = _basemap_js(basemap)
    multi = len(zones) > 1
    zopts = "".join(f"<option value='{i}'>{z['id']}</option>"
                    for i, z in enumerate(zones))
    lopts = "".join(f"<option value='{i}'>{L['key']}</option>"
                    for i, L in enumerate(layers))
    zone_sel = (f"<label class='ctl'>Zone&nbsp;<select id='zone'>{zopts}"
                f"</select></label>" if multi else "")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title}</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{{height:100%;margin:0;font-family:system-ui,sans-serif}}
 #map{{position:absolute;top:0;bottom:0;left:0;right:0}}
 #panel{{position:absolute;z-index:1000;left:12px;bottom:12px;right:12px;
   background:rgba(255,255,255,.94);border-radius:10px;padding:10px 14px;
   box-shadow:0 2px 10px rgba(0,0,0,.3);max-width:840px}}
 #row{{display:flex;align-items:center;gap:10px;flex-wrap:wrap}}
 .ctl{{font-size:13px;color:#333}}
 #date{{font-weight:600;min-width:92px}} #slider{{flex:1;min-width:180px}}
 select{{border:1px solid #bbb;border-radius:6px;padding:5px 8px;font-size:14px}}
 button{{border:0;background:#1d7a2f;color:#fff;border-radius:6px;
   padding:6px 11px;cursor:pointer;font-size:14px}}
 #legend{{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:12px;color:#333}}
 #ramp{{flex:1;height:12px;border-radius:4px;background:#ddd}}
 #opacity{{width:90px}}
</style></head>
<body><div id="map"></div>
<div id="panel">
 <div id="row">
   {zone_sel}
   <label class="ctl">Layer&nbsp;<select id="layer">{lopts}</select></label>
   <button id="play">▶</button>
   <span id="date"></span>
   <input id="slider" type="range" min="0" value="0" step="1">
   <span id="count" class="ctl"></span>
   <label class="ctl">opacity&nbsp;<input id="opacity" type="range" min="0.2" max="1" step="0.05" value="0.85"></label>
 </div>
 <div id="legend"><span id="legmin"></span><div id="ramp"></div><span id="legmax"></span></div>
</div>
<script>
 const zones={json.dumps(zones)}, layers={json.dumps(layers)};
 const map=L.map('map');
 {base_layer}
 let zi=0, li=0, fi=0, op=0.85;
 let overlay=L.imageOverlay(zones[0].files[layers[0].slug][0],zones[0].bounds,
                            {{opacity:op}}).addTo(map);
 const $=id=>document.getElementById(id);
 const slider=$('slider'),dateEl=$('date'),countEl=$('count'),playBtn=$('play'),
       zoneSel=$('zone'),layerSel=$('layer'),ramp=$('ramp'),
       legmin=$('legmin'),legmax=$('legmax'),opac=$('opacity');
 function legend(){{const L=layers[li];
   if(L.grad){{ramp.style.background='linear-gradient(to right,'+L.grad+')';
     legmin.textContent=L.key+' '+L.min; legmax.textContent=L.max;}}
   else{{ramp.style.background='linear-gradient(to right,#3a2a1a,#c8b28a,#eef)';
     legmin.textContent=L.key+' (R/G/B)'; legmax.textContent='';}}}}
 function show(){{const z=zones[zi],slug=layers[li].slug;
   overlay.setUrl(z.files[slug][fi]); overlay.setBounds(z.bounds);
   overlay.setOpacity(op);
   dateEl.textContent=z.labels[fi]; countEl.textContent=(fi+1)+'/'+z.labels.length;
   slider.value=fi; legend();}}
 function loadZone(i){{zi=i; const z=zones[zi]; fi=Math.min(fi,z.labels.length-1);
   slider.max=z.labels.length-1; map.fitBounds(z.bounds); show();}}
 slider.addEventListener('input',e=>{{fi=+e.target.value; show();}});
 layerSel.addEventListener('change',e=>{{li=+e.target.value; show();}});
 if(zoneSel) zoneSel.addEventListener('change',e=>{{stop(); loadZone(+e.target.value);}});
 opac.addEventListener('input',e=>{{op=+e.target.value; overlay.setOpacity(op);}});
 let timer=null;
 function stop(){{if(timer){{clearInterval(timer);timer=null;playBtn.textContent='▶';}}}}
 playBtn.addEventListener('click',()=>{{if(timer){{stop();return;}}
   playBtn.textContent='⏸';
   timer=setInterval(()=>{{fi=(fi+1)%zones[zi].labels.length; show();}},700);}});
 loadZone(0);
</script></body></html>"""


# ---------------------------------------------------------------------------
# Live per-pixel inspector (notebook widget — NOT a shareable file)
# ---------------------------------------------------------------------------
def interactive_inspector(coll, region_fc, field_id, date=None,
                          vis_band="NDVI", vmin=0.0, vmax=0.8, palette=None):
    """Interactive geemap map: click any pixel to read ALL band values (raw
    bands + indices + W). Live notebook widget backed by EE — NOT saved to HTML.

    field_id : one zone id OR a list — ALL requested zones go on the SAME map
               (they're at different locations; click whichever you want). One
               map holds many zones, so there's no need to loop one-by-one.
    date     : "YYYY-MM-DD" for that day's mosaic; None -> median over the window.
    """
    ids = [field_id] if isinstance(field_id, str) else list(field_id)
    region = region_fc.filter(ee.Filter.inList("field_id", ids))
    geom = region.geometry()                       # union of the requested zones

    if date:
        d = ee.Date(date)
        img = coll.filterDate(d, d.advance(1, "day")).mosaic().clip(geom)
        tag = date
    else:
        img = coll.median().clip(geom)
        tag = "median"
    title = f"{'+'.join(ids)} — {tag}"

    palette = palette or (W_PALETTE if vis_band == "W" else NDVI_PALETTE)
    m = geemap.Map()
    m.centerObject(geom)                           # auto-fit to ALL zones
    m.addLayer(img, {"bands": [vis_band], "min": vmin, "max": vmax,
                     "palette": palette}, f"{vis_band} · {tag}")
    m.addLayer(img, {"bands": ["B4", "B3", "B2"], "min": 0.0, "max": 0.3},
               f"true color · {tag}", False)        # RGB reference (off by default)
    m.addLayer(region.style(color="white", fillColor="00000000", width=1),
               {}, "zone outlines")                 # so you can see where to click
    m.add_inspector()          # click a pixel -> panel lists every band value
    print(f"Click any pixel in {', '.join(ids)} to read all band values "
          "(bands + NDVI/W/STR).")
    return m


# ---------------------------------------------------------------------------
# HTML template (multi-zone; selector hidden when a single zone)
# ---------------------------------------------------------------------------
_IMAGERY = ("L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/"
            "World_Imagery/MapServer/tile/{z}/{y}/{x}',"
            "{maxZoom:19,attribution:'Tiles © Esri'}).addTo(map);")

# Labels sit on a high-z pane so they stay legible above the 0.85-opacity data.
_PANE = ("map.createPane('lbl');map.getPane('lbl').style.zIndex=650;"
         "map.getPane('lbl').style.pointerEvents='none';")

# Roads only — verified to carry no political boundaries.
_ROADS = ("L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/"
          "Reference/World_Transportation/MapServer/tile/{z}/{y}/{x}',"
          "{pane:'lbl',maxZoom:19,attribution:''}).addTo(map);")

# Place names only — no boundary lines of any kind.
_PLACES = ("L.tileLayer('https://{s}.basemaps.cartocdn.com/rastertiles/"
           "light_only_labels/{z}/{x}/{y}.png',{subdomains:'abcd',pane:'lbl',"
           "maxZoom:19,attribution:'© OpenStreetMap © CARTO'}).addTo(map);")

# Esri's places layer, which ALSO draws international boundaries.
_ADMIN = ("L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/"
          "Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}',"
          "{pane:'lbl',maxZoom:19,attribution:''}).addTo(map);")


def _basemap_js(basemap):
    """Basemap options.

    'satellite' (default) — imagery + roads + PLACE NAMES ONLY. Deliberately
        draws no international boundaries. Esri's World_Boundaries_and_Places
        renders the Eritrea-Ethiopia line as a dash-dot "indefinite/disputed"
        boundary running past Badme, which is a political statement this product
        has no reason to make: the unit of analysis is the watershed, soil
        erosion does not respect borders, and the deliverable goes to Eritrea's
        own ministry. Orientation is preserved — towns on both sides are still
        labelled — without asserting anything about the line.
    'satellite_admin' — the previous behaviour, with Esri's boundary layer, for
        anyone who explicitly wants administrative context.
    'imagery' — bare satellite, nothing on top.
    'light'  — CARTO light basemap. NOTE: its own cartography includes national
        boundaries, so it carries the same caveat as 'satellite_admin'.
    """
    if basemap in (False, None, "none"):
        return ""
    if basemap == "imagery":
        return _IMAGERY
    if basemap == "light":
        return ("L.tileLayer('https://{s}.basemaps.cartocdn.com/light_all/"
                "{z}/{x}/{y}{r}.png',{subdomains:'abcd',maxZoom:20,"
                "attribution:'© OpenStreetMap © CARTO'}).addTo(map);")
    if basemap == "satellite_admin":
        return _IMAGERY + _PANE + _ADMIN + _ROADS
    return _IMAGERY + _PANE + _PLACES + _ROADS


def _html(title, zones, vmin, vmax, palette, basemap, legend):
    grad = ", ".join(palette)
    base_layer = _basemap_js(basemap)
    multi = len(zones) > 1
    options = "".join(f"<option value='{i}'>{z['id']}</option>"
                      for i, z in enumerate(zones))
    selector = (f"<select id='zone'>{options}</select>" if multi else "")
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>{title} over time</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"/>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
 html,body{{height:100%;margin:0;font-family:system-ui,sans-serif}}
 #map{{position:absolute;top:0;bottom:0;left:0;right:0}}
 #panel{{position:absolute;z-index:1000;left:12px;bottom:12px;right:12px;
   background:rgba(255,255,255,.92);border-radius:10px;padding:10px 14px;
   box-shadow:0 2px 10px rgba(0,0,0,.25);max-width:720px}}
 #row{{display:flex;align-items:center;gap:10px}}
 #date{{font-weight:600;min-width:96px}} #slider{{flex:1}}
 select{{border:1px solid #bbb;border-radius:6px;padding:5px 8px;font-size:14px}}
 button{{border:0;background:#1d7a2f;color:#fff;border-radius:6px;
   padding:6px 10px;cursor:pointer;font-size:14px}}
 #legend{{display:flex;align-items:center;gap:8px;margin-top:8px;font-size:12px;color:#333}}
 #ramp{{flex:1;height:12px;border-radius:4px;background:linear-gradient(to right,{grad})}}
</style></head>
<body><div id="map"></div>
<div id="panel">
 <div id="row">
   {selector}
   <button id="play">▶</button>
   <span id="date"></span>
   <input id="slider" type="range" min="0" value="0" step="1">
   <span id="count"></span>
 </div>
 <div id="legend"><span>{legend} {vmin}</span><div id="ramp"></div><span>{vmax}</span></div>
</div>
<script>
 const zones={json.dumps(zones)};
 const map=L.map('map');
 {base_layer}
 let zi=0, overlay=L.imageOverlay(zones[0].files[0],zones[0].bounds,
                                  {{opacity:0.85}}).addTo(map);
 map.fitBounds(zones[0].bounds);
 const slider=document.getElementById('slider'),
       dateEl=document.getElementById('date'),
       countEl=document.getElementById('count'),
       playBtn=document.getElementById('play'),
       zoneSel=document.getElementById('zone');
 function show(fi){{const z=zones[zi];
   overlay.setUrl(z.files[fi]); overlay.setBounds(z.bounds);
   dateEl.textContent=z.labels[fi];
   countEl.textContent=(fi+1)+'/'+z.files.length; slider.value=fi;}}
 function loadZone(i){{zi=i; const z=zones[zi];
   slider.max=z.files.length-1; slider.value=0;
   map.fitBounds(z.bounds); show(0);}}
 slider.addEventListener('input',e=>show(+e.target.value));
 if(zoneSel) zoneSel.addEventListener('change',e=>{{stop(); loadZone(+e.target.value);}});
 let timer=null;
 function stop(){{if(timer){{clearInterval(timer);timer=null;playBtn.textContent='▶';}}}}
 playBtn.addEventListener('click',()=>{{
   if(timer){{stop();return;}}
   playBtn.textContent='⏸';
   timer=setInterval(()=>{{let i=(+slider.value+1)%zones[zi].files.length;show(i);}},700);
 }});
 loadZone(0);
</script></body></html>"""
