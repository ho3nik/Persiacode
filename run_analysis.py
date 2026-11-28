#!/usr/bin/env python
"""
Watershed analysis — one runnable step per analysis element.

Region: Iran by default; `REGION=eritrea python run_analysis.py ...` for the
original setup. In Iran "--year 2026" means WATER year 2026 (Oct 2025 - Sep
2026) and the growing season is Nov-May; see region.py.

Each subcommand is independent: it builds only what it needs, writes one CSV,
and exits. Nothing here depends on bands.ipynb, and no step depends on another
step's output, so you can run them one at a time, in any order, and re-run a
single one after changing an assumption.

    python run_analysis.py check                  # auth + assets + polygons (30 s)

    python run_analysis.py terrain                # elevation, slope, TWI, HAND
    python run_analysis.py landcover              # WorldCover class areas
    python run_analysis.py soil                   # texture, carbon, K factor
    python run_analysis.py erosion                # RUSLE soil loss + siltation
    python run_analysis.py erosion --practice     # ... with terracing credited

    python run_analysis.py crosstab               # VCI/soil loss BY slope & cover
    python run_analysis.py hotspots               # Gi* + Moran's I per watershed
    python run_analysis.py timeseries             # monthly NDVI/VCI distributions
    python run_analysis.py cropsplit              # rainfed / irrigated / winter-cereal shares (Iran)

    python run_analysis.py explorer --overwrite   # multi-zone viewer, all themes
    python run_analysis.py all                    # every table (not the explorer)

Common flags:
    --zones ws_001,hb2100543210  restrict to a subset, ids or names (default: all)
    --year 2026             analysis year (water year in Iran)
    --scale 30              reduction scale in metres (30 is a sane default;
                            10 is S2-native but ~9x the pixels)
    --out-dir analysis      where CSVs land

Outputs are plain CSVs, one per step, so they open in Excel/ArcGIS directly.
"""

import argparse
import os
import sys
import time

import ee
import pandas as pd

import core
import region
import terrain as terrain_mod
import landcover as lc_mod
import soil as soil_mod
import erosion as erosion_mod
import spatial as spatial_mod

BASE_START = "2019-01-01"      # anomaly baseline start (S2 L2A is global ~2019+)
BASE_END = "2026-01-01"        # baseline end. FIXED, and deliberately not "the
                               # target year start": with a moving end, target
                               # 2021 would be scored against 2 years and 2025
                               # against 6, so the years would not be comparable.
                               # Fixed window + leave-one-out keeps them so.
GS_MONTHS = region.GS_MONTHS   # Eritrea (6, 11) kremti; Iran (11, 5), wraps


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _write(df, out_dir, name):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, name)
    df.to_csv(path, index=False)
    print(f"  -> {path}  ({len(df)} rows)")
    return path


# Expensive objects shared across steps. Computing the 2019-> climatology, the
# RUSLE stack and the terrain image once per PROCESS instead of once per STEP is
# the single biggest speed-up available, which is why --steps exists: running
# eight steps as eight `python run_analysis.py ...` calls rebuilds all of this
# eight times over.
_CACHE = {}


def _memo(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def _zones_arg(args):
    return [z.strip() for z in args.zones.split(",")] if args.zones else None


def _aoi(args):
    return _memo(("aoi", args.zones, args.label),
                 lambda: core.watersheds(zones=_zones_arg(args),
                                         label=args.label))


def _terrain(args, aoi):
    return _memo(("terrain", args.zones, args.dem, args.label),
                 lambda: terrain_mod.image(aoi, source=args.dem))


def _soil(args, aoi):
    return _memo(("soil", args.zones, args.label), lambda: soil_mod.image(aoi))


def _rusle(args, aoi, practice=False):
    key = ("rusle", args.zones, args.year, args.label, practice, args.dem,
           args.c_source)
    return _memo(key, lambda: erosion_mod.rusle(
        aoi, year=args.year, terr=_terrain(args, aoi), soils=_soil(args, aoi),
        lc=lc_mod.image(aoi), practice=practice, c_source=args.c_source))


def _s2_long(aoi, start, end):
    """S2 over the baseline AND the target. The baseline is 2019-01-01 ..
    2026-01-01, but a target such as Iran's water year 2026 runs to 2026-10-01,
    and water year 2019 starts in October 2018. Building only over the
    baseline would silently drop those months."""
    return core.build_s2(aoi, min(BASE_START, start), max(BASE_END, end))


def _vci(args, aoi):
    return _memo(("vci", args.zones, args.year, args.label),
                 lambda: vci_growing_season(aoi, args.year))


def _order(df):
    """Stable, readable row order."""
    if "field_id" in df.columns:
        cols = ["field_id"] + [c for c in df.columns if c != "field_id"]
        df = df[cols].sort_values("field_id")
    return df.reset_index(drop=True)


def _drop_geo(df):
    return df.drop(columns=[c for c in ("system:index", ".geo", "groups",
                                        "area_groups") if c in df.columns])


def vci_growing_season(aoi, year):
    """Mean growing-season VCI for `year` against the 2019-> baseline.

    The analysis year comes from region.year_window (water year in Iran) and
    the target window is left out of the baseline. The season months are
    taken by date (region.season_window), so a season that wraps New Year
    (Nov-May) is handled without relying on calendarRange wrap-around.
    """
    import anomaly
    start, end = region.year_window(year)
    s2 = _s2_long(aoi, start, end)
    stack = anomaly.monthly_stack(s2, start, end, BASE_START, BASE_END,
                                  index="NDVI", exclude_window=(start, end))
    gs = stack.filterDate(*region.season_window(year))
    return gs.select("VCI").mean().rename("VCI")


def scene_stack(aoi, year, index="NDVI", with_optram=False):
    """PER-SCENE collection carrying VCI and z, for maximum temporal detail.

    anomaly.monthly_stack composites to months, which is the right default but
    throws away the ~5-day revisit. Here each individual S2 overpass keeps its
    own date and is compared against the climatology for ITS calendar month, so
    you see every clear acquisition instead of 12 medians.

    Trade-off worth stating: a single scene is noisier than a monthly median —
    residual haze and view-angle effects survive into the anomaly. Read the
    per-scene series as a cloud-gapped sampling of the season, and prefer the
    monthly product when quoting a number.
    """
    import anomaly
    start, end = region.year_window(year)
    long = _s2_long(aoi, start, end)
    if with_optram:
        import optram
        # OPTRAM window: the target plus two years before, never before the
        # baseline start (same as the original Eritrea code).
        coeffs = optram.calibrate(
            long.filterDate(max(BASE_START, region.year_window(year - 2)[0]),
                            end),
            aoi, plot=False)
        long = optram.add_bands(long, coeffs)
    clim = anomaly._climatology(long, index, BASE_START, BASE_END,
                                exclude_window=(start, end))

    def add_anom(img):
        c = ee.Image(clim.filter(ee.Filter.eq("month", img.date().get("month")))
                     .first())
        idx = img.select(index)
        z = idx.subtract(c.select("mean")).divide(c.select("std")) \
               .rename(f"{index}_z")
        rng = c.select("max").subtract(c.select("min"))
        vci = (idx.subtract(c.select("min")).divide(rng)
               .updateMask(rng.gt(0)).clamp(0, 1).rename("VCI"))
        return img.addBands([z, vci])

    return long.filterDate(start, end).map(add_anom)


# ---------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------
def step_check(args):
    """Fast pre-flight: is auth alive, do the assets resolve, are polygons sane."""
    print("polygons:")
    ids = core.zone_ids(zones=_zones_arg(args), label=args.label)
    print(f"  {len(ids)} zone(s): {', '.join(ids)}")
    aoi = _aoi(args)
    n = aoi.size().getInfo()
    print(f"  EE ingested {n} feature(s)")

    areas = aoi.map(lambda f: f.set(
        "ee_ha", f.geometry().area(maxError=1).divide(1e4))).getInfo()
    rows = [{"field_id": f["properties"]["field_id"],
             "zone_id": f["properties"].get("zone_id", ""),
             "ee_area_ha": round(f["properties"]["ee_ha"], 1),
             "geojson_area_ha": f["properties"].get("digitized_area_ha")}
            for f in areas["features"]]
    df = _order(pd.DataFrame(rows))
    print(df.to_string(index=False))

    print("\nassets:")
    checks = [
        ("Copernicus DEM", lambda: terrain_mod.dem().bandNames()),
        ("MERIT Hydro", lambda: ee.Image(terrain_mod.MERIT).bandNames()),
        ("ESA WorldCover", lambda: lc_mod.image().bandNames()),
        ("OpenLandMap soil", lambda: soil_mod.image().bandNames()),
        ("CHIRPS", lambda: ee.ImageCollection(erosion_mod.CHIRPS).first().bandNames()),
        ("CHIRPS latest day", lambda: ee.ImageCollection(erosion_mod.CHIRPS)
            .sort("system:time_start", False).first().date()
            .format("YYYY-MM-dd")),
        ("Sentinel-2 L2A", lambda: core.build_s2(aoi, f"{args.year}-04-01",
                                                 f"{args.year}-05-01").size()),
    ]
    if region.R_METHOD == "renard_freimund_liquid":
        checks.append(("ERA5-Land monthly", lambda: ee.ImageCollection(
            erosion_mod.ERA5_LAND).first().select(
            ["total_precipitation_sum", "snowfall_sum"]).bandNames()))
    if region.IRRIGATION_SPLIT:
        import cropmask
        checks.append(("WorldCereal irrigation", lambda: ee.ImageCollection(
            cropmask.WORLDCEREAL).filter(ee.Filter.eq("product", "irrigation"))
            .filterBounds(aoi.geometry()).size()))
        checks.append(("WorldCereal winter cereals", lambda: ee.ImageCollection(
            cropmask.WORLDCEREAL).filter(ee.Filter.eq("product",
                                                      "wintercereals"))
            .filterBounds(aoi.geometry()).size()))
    start, end = region.year_window(args.year)
    print(f"region {region.TITLE}: year {args.year} = {start} .. {end} "
          f"(end exclusive), growing season "
          f"{' .. '.join(region.season_window(args.year))}")
    ok = True
    for label, fn in checks:
        try:
            v = fn().getInfo()
        except Exception as e:
            ok = False
            print(f"  FAIL {label}: {str(e)[:120]}")
            continue
        if label.startswith("WorldCereal") and v == 0:
            print(f"  WARN {label}: no tile touches these watersheds, so it "
                  f"reads as 0% (= not mapped, not 'none')")
        else:
            print(f"  ok   {label}: {v}")
    print("\n  CHIRPS must reach the end of the rainfall window "
          f"({erosion_mod._window(args.year, 5)[1]}, exclusive) or the "
          "erosion R factor runs low.")
    print("\nall good — run any other step" if ok else
          "\nsome assets failed; fix those before running the dependent steps")
    return df


def step_terrain(args):
    aoi = _aoi(args)
    t = _terrain(args, aoi)
    df = _drop_geo(core.to_df(terrain_mod.zonal(aoi, t, scale=args.scale)))
    _write(_order(df), args.out_dir, "terrain_zonal.csv")

    grouped = terrain_mod.slope_class_area(aoi, t, scale=args.scale).getInfo()
    labels = dict(enumerate(terrain_mod.SLOPE_LABELS, start=1))
    rows = []
    for ft in grouped["features"]:
        p = ft["properties"]
        groups = p.get("groups") or []
        total = sum(g["sum"] for g in groups) or 1.0
        for g in groups:
            code = int(g["slope_class"])
            rows.append({"field_id": p["field_id"], "name": p.get("name", ""),
                         "slope_class": code,
                         "slope_label": labels.get(code, str(code)),
                         "ha": round(g["sum"], 2),
                         "pct": round(100 * g["sum"] / total, 2)})
    return _write(_order(pd.DataFrame(rows)), args.out_dir, "terrain_slope_classes.csv")


def step_landcover(args):
    aoi = _aoi(args)
    info = lc_mod.fractions(aoi, scale=max(args.scale, 10)).getInfo()
    rows = lc_mod.tidy(info, names=core.zone_names())
    return _write(_order(pd.DataFrame(rows)), args.out_dir, "landcover_classes.csv")


def step_soil(args):
    aoi = _aoi(args)
    df = _drop_geo(core.to_df(soil_mod.zonal(aoi, scale=max(args.scale, 250))))
    return _write(_order(df), args.out_dir, "soil_zonal.csv")


def step_erosion(args):
    aoi = _aoi(args)
    a = _rusle(args, aoi, practice=args.practice)

    suffix = "_with_practice" if args.practice else ""
    df = _drop_geo(core.to_df(erosion_mod.zonal(aoi, a, scale=args.scale)))
    for c in ("soil_loss_t_ha_yr", "gross_erosion_t_yr", "sediment_yield_t_yr",
              "area_ha", "sdr", "soil_loss_p90"):
        if c in df.columns:
            df[c] = df[c].astype(float).round(3)
    _write(_order(df), args.out_dir, f"erosion_zonal{suffix}_{args.year}.csv")

    grouped = erosion_mod.severity_area(aoi, a, scale=args.scale).getInfo()
    labels = dict(enumerate(erosion_mod.SEVERITY_LABELS, start=1))
    rows = []
    for ft in grouped["features"]:
        p = ft["properties"]
        groups = p.get("groups") or []
        total = sum(g["sum"] for g in groups) or 1.0
        for g in groups:
            code = int(g["severity"])
            rows.append({"field_id": p["field_id"], "name": p.get("name", ""),
                         "severity_class": code,
                         "severity": labels.get(code, str(code)),
                         "ha": round(g["sum"], 2),
                         "pct": round(100 * g["sum"] / total, 2)})
    return _write(_order(pd.DataFrame(rows)), args.out_dir,
                  f"erosion_severity{suffix}_{args.year}.csv")


def step_crosstab(args):
    """The overlay tables: a value grouped by a theme."""
    aoi = _aoi(args)
    t = _terrain(args, aoi)
    lc = lc_mod.image(aoi)
    print("  building growing-season VCI (baseline 2019 -> this takes a minute)")
    vci = _vci(args, aoi)
    loss = _rusle(args, aoi).select("soil_loss")

    slope_labels = dict(enumerate(terrain_mod.SLOPE_LABELS, start=1))
    jobs = [
        ("VCI", vci, "slope_class", t.select("slope_class"), slope_labels,
         f"crosstab_vci_by_slope_{args.year}.csv"),
        ("VCI", vci, "landcover", lc, lc_mod.CLASSES,
         f"crosstab_vci_by_landcover_{args.year}.csv"),
        ("soil_loss", loss, "slope_class", t.select("slope_class"), slope_labels,
         f"crosstab_soilloss_by_slope_{args.year}.csv"),
        ("soil_loss", loss, "landcover", lc, lc_mod.CLASSES,
         f"crosstab_soilloss_by_landcover_{args.year}.csv"),
    ]
    if region.IRRIGATION_SPLIT:
        # Irrigated land greens on groundwater whatever the rain does, so a
        # watershed-wide VCI mixes two different signals. Read them apart.
        import cropmask
        cc = cropmask.crop_class_at(aoi.geometry(), args.scale, region.crs())
        jobs.append(("VCI", vci, "crop_class", cc, cropmask.CROP_CLASSES,
                     f"crosstab_vci_by_irrigation_{args.year}.csv"))
    out = None
    for vname, vimg, cname, cimg, labels, fname in jobs:
        print(f"  {vname} by {cname}")
        info = spatial_mod.crosstab(aoi, vimg, cimg, vname, cname,
                                    scale=args.scale).getInfo()
        rows = spatial_mod.tidy_groups(info, class_labels=labels,
                                       value_name=vname)
        if cname == "crop_class":
            # Per zone: where WorldCereal has no irrigation product, class 1
            # is all cropland, not rainfed cropland. Say so in the row.
            import cropmask
            mapped = cropmask.irrigation_mapped_by_zone(aoi)
            unmapped = cropmask.crop_labels(False)
            for r in rows:
                ok = mapped.get(r["field_id"], True)
                r["irrigation_mapped"] = ok
                if not ok:
                    r["class"] = unmapped.get(r["class_code"], r["class"])
        out = _write(_order(pd.DataFrame(rows)), args.out_dir, fname)
    return out


def step_cropsplit(args):
    """Share of each watershed that is cropland, irrigated cropland, rainfed
    cropland and winter cereals (WorldCereal 2021), always at 10 m.

    irrigation_mapped = False means WorldCereal has no irrigation product
    here: the 'rainfed' share is then all cropland, not a measurement."""
    import cropmask
    aoi = _aoi(args)
    df = _drop_geo(core.to_df(cropmask.split_fractions(aoi, scale=10)))
    mapped = cropmask.irrigation_mapped_by_zone(aoi)
    df["irrigation_mapped"] = df["field_id"].map(mapped)
    for c in ("cropland", "irrigated_cropland", "rainfed_cropland",
              "wintercereals"):
        if c in df.columns:
            df[f"{c}_pct"] = (100 * df.pop(c).astype(float)).round(2)
    if {"irrigated_cropland_pct", "cropland_pct"} <= set(df.columns):
        crop = df["cropland_pct"].where(df["cropland_pct"] > 0)
        df["irrigated_share_of_cropland_pct"] = \
            (100 * df["irrigated_cropland_pct"] / crop).round(1)
    return _write(_order(df), args.out_dir, "crop_split.csv")


def step_hotspots(args):
    """Getis-Ord Gi* areas + global Moran's I, per watershed."""
    aoi = _aoi(args)
    ids = core.zone_ids(zones=_zones_arg(args), label=args.label)
    names = {i: i for i in ids}

    if args.metric == "vci":
        print("  building growing-season VCI (baseline 2019 -> takes a minute)")
        img = _vci(args, aoi)
    elif args.metric == "soil_loss":
        img = _rusle(args, aoi).select("soil_loss")
    else:
        img = core.growing_season_ndvi(aoi, args.year, *GS_MONTHS)

    rows = []
    for fid in ids:
        geom = core.zone_geom(aoi, fid)
        print(f"  {fid} …", end="", flush=True)
        t0 = time.time()
        try:
            gi = spatial_mod.getis_ord(img, geom, scale=args.scale,
                                       radius=args.radius)
            areas = spatial_mod.hotspot_area(gi, geom, scale=args.scale).getInfo()
            mi = spatial_mod.morans_i(img, geom, scale=args.scale, radius=1)
            rows.append({
                "field_id": fid, "name": names.get(fid, ""),
                "metric": args.metric,
                "morans_i": mi["morans_i"], "expected_i": mi["expected_i"],
                "z_score": mi["z_score"], "p_value": mi["p_value"],
                "pattern": mi["pattern"], "n_pixels": mi["n"],
                "hot_ha_95": areas.get("hot_ha"),
                "cold_ha_95": areas.get("cold_ha"),
            })
            print(f" {mi['pattern']} (I={mi['morans_i']:.3f})"
                  f" [{time.time() - t0:.0f}s]")
        except Exception as e:
            print(f" FAILED: {str(e)[:100]}")
            rows.append({"field_id": fid, "name": names.get(fid, ""),
                         "metric": args.metric, "error": str(e)[:200]})
    return _write(_order(pd.DataFrame(rows)), args.out_dir,
                  f"hotspots_{args.metric}_{args.year}.csv")


def step_timeseries(args):
    """Monthly NDVI distribution per watershed — the aspatial mean, fixed.

    Monthly composites rather than per-scene, because the point here is the
    distribution WITHIN each watershed, and a monthly median is the cleaner
    surface to take percentiles off.
    """
    import anomaly
    aoi = _aoi(args)
    start, end = region.year_window(args.year)

    if args.cadence == "scene":
        stack = scene_stack(aoi, args.year)
    else:
        s2 = _s2_long(aoi, start, end)
        stack = anomaly.monthly_stack(s2, start, end, BASE_START, BASE_END,
                                      index="NDVI",
                                      exclude_window=(start, end))

    n = stack.size().getInfo()
    if n == 0:
        raise RuntimeError(f"no {args.cadence} composites for {args.year}")
    available = set(ee.Image(stack.first()).bandNames().getInfo())
    bands = [b for b in ("NDVI", "SAVI", "EVI2", "GCVI", "NDMI", "NDRE",
                         "NDWI", "MNDWI", "VCI", "NDVI_z")
             if b in available]
    print(f"  {n} {args.cadence}(s), bands: {', '.join(bands)}")

    # Reduce server-side, but in CHUNKS. One getInfo for all ~100 scenes is far
    # fewer round trips than a per-image loop, and that was the original reason
    # for doing it in one pass — but at 10 m over a 7,100 ha catchment with 7
    # bands and a 9-output reducer it overshoots Earth Engine's synchronous
    # compute limit and dies with "Computation timed out". Chunking keeps the
    # round trips low AND each request small; on a timeout we halve the chunk
    # and retry, so it degrades instead of failing.
    red = spatial_mod.distribution_reducer()
    scale = args.scale
    imgs = stack.toList(n)

    def per_image(img):
        date = img.date().format("YYYY-MM-dd")
        stats = img.select(bands).reduceRegions(collection=aoi, reducer=red,
                                                scale=scale)
        return stats.map(lambda f: f.set("date", date))

    frames, i, chunk = [], 0, 10
    while i < n:
        k = min(chunk, n - i)
        sub = ee.ImageCollection(imgs.slice(i, i + k))
        try:
            frames.append(_drop_geo(core.to_df(sub.map(per_image).flatten())))
            i += k
            print(f"  {i}/{n}", end="\r", flush=True)
        except Exception as e:
            msg = str(e)
            if "timed out" not in msg.lower() and "too large" not in msg.lower():
                raise
            if k == 1:
                raise RuntimeError(
                    f"a single scene timed out at scale={scale} m. This zone is "
                    f"too big for per-scene distributions at that resolution — "
                    f"rerun with --scale 30, or --cadence month.") from e
            chunk = max(1, k // 2)
            print(f"  chunk {k} timed out; retrying at {chunk}")
    print()
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    if "date" in df.columns:
        cols = ["field_id", "date"] + [c for c in df.columns
                                       if c not in ("field_id", "date")]
        df = df[cols].sort_values(["field_id", "date"])
    name = f"timeseries_{args.cadence}_distribution_{args.year}.csv"
    return _write(df.reset_index(drop=True), args.out_dir, name)


def step_explorer(args):
    """The multi-zone viewer, now carrying the thematic layers too.

    SIZE WARNING, learned the hard way from the last hand-off: the shipped
    watershed_explorer_full.zip was 134 MB for ONE zone x 10 layers x 12 months,
    i.e. ~1.1 MB per baked PNG at dimensions=900. Twelve zones and eighteen
    layers is ~2.8 GB, which nobody can email. Hence --dimensions (default 640,
    roughly half the bytes) and --layer-set, and the estimate printed below.
    Trim with --zones / --layer-set before rendering, not after.
    """
    import anomaly
    import optram
    import sar
    import cropmask
    from ndvi_webviewer import (build_explorer, DEFAULT_LAYERS, ANOMALY_LAYERS,
                                INDEX_LAYERS, SAR_LAYERS, CROP_LAYERS)

    aoi = _aoi(args)
    ids = core.zone_ids(zones=_zones_arg(args), label=args.label)
    start, end = region.year_window(args.year)

    # Per-zone stack factory. A single collection spanning all 12 polygons
    # blows EE's memory before any frame renders (the union covers most of the
    # country, and the graph carries a 1,825-image CHIRPS sum plus clipped
    # terrain/soil). Scoping per zone keeps each graph small; build_explorer
    # still emits ONE viewer with a zone dropdown.
    shared_coeffs = {}

    def stack_for(fid):
        z = core.watersheds(zones=[fid], label=args.label)
        crop = cropmask.cropland(z.geometry())
        if args.cadence == "scene":
            st = scene_stack(z, args.year, with_optram=True)
            st = st.map(lambda im: im.addBands(crop))
        else:
            s2_long = _s2_long(z, start, end)
            if "c" not in shared_coeffs:
                # OPTRAM edges are ~time- and space-invariant regionally, so fit
                # once on the first zone and reuse — refitting per zone would
                # cost a pixel-sampling getInfo twelve times over.
                shared_coeffs["c"] = optram.calibrate(
                    s2_long.filterDate(
                        max(BASE_START, region.year_window(args.year - 2)[0]),
                        end), z, plot=False)
            s2w = optram.add_bands(s2_long, shared_coeffs["c"])
            s1 = sar.sentinel1(z, min(BASE_START, start), max(BASE_END, end))
            st = anomaly.monthly_stack(
                s2w, target_start=start, target_end=end,
                base_start=BASE_START, base_end=BASE_END, index="NDVI",
                exclude_window=(start, end),
                extras=[{"coll": s1, "band": "VV", "out": "SAR"}], crop_img=crop)
        t = terrain_mod.image(z, source=args.dem)
        so = soil_mod.image(z)
        a = erosion_mod.rusle(z, year=args.year, terr=t, soils=so,
                              c_source=args.c_source)
        static = ee.Image.cat([
            t.select(["elevation", "slope_pct", "twi", "hand"]),
            lc_mod.display_image(z),
            so.select(["clay", "k_factor"]),
            a.select("soil_loss"),
        ])
        return st.map(lambda im: im.addBands(static))

    multi = len(ids) > 1
    if multi:
        # Never materialise a whole-AOI stack: evaluating it is exactly what
        # exceeds EE's memory. Probe ONE zone for the frame count instead.
        print(f"  {len(ids)} zones -> building one stack per zone")
        probe = stack_for(ids[0])
    else:
        probe = stack_for(ids[0])
    stack = probe

    dynamic = (DEFAULT_LAYERS + ANOMALY_LAYERS + INDEX_LAYERS + SAR_LAYERS
               + CROP_LAYERS)
    themes = (terrain_mod.LAYERS + lc_mod.LAYERS + soil_mod.LAYERS
              + erosion_mod.LAYERS)
    layers = {"dynamic": dynamic, "themes": themes,
              "all": dynamic + themes}[args.layer_set]
    if args.layers:
        want = {s.strip() for s in args.layers.split(",")}
        layers = [L for L in layers if L["slug"] in want]
        missing = want - {L["slug"] for L in layers}
        if missing:
            print(f"  note: unknown layer slug(s) ignored: {sorted(missing)}")
        if not layers:
            raise SystemExit("--layers matched nothing; slugs are the 'slug' keys of the LAYERS lists in the modules")

    n_frames_per_zone = stack.size().getInfo()
    n_static = sum(1 for L in layers if L.get("static"))
    n_dyn = len(layers) - n_static
    # static layers are rendered once per zone, not once per timestep
    total = len(ids) * (n_dyn * n_frames_per_zone + n_static)
    mb = 1.1 * (args.dimensions / 900.0) ** 2      # ~1.1 MB/frame at 900 px
    est = total * mb
    size = f"~{est / 1024:.1f} GB" if est > 1024 else f"~{est:.0f} MB"
    print(f"  {len(ids)} zone(s) x ({n_dyn} dynamic x {n_frames_per_zone} "
          f"{args.cadence} + {n_static} static) = {total} frames, {size}")
    if est > 500 and not args.yes:
        print("  that is large to share. Re-run with --yes to proceed, or trim "
              "with --zones / --layer-set / --layers / --dimensions.")
        return None

    source = stack_for if multi else stack
    return build_explorer(source, aoi, field_id=ids, start=start, end=end,
                          out_dir=args.out_explorer, layers=layers,
                          cadence=args.cadence, dimensions=args.dimensions,
                          basemap=args.basemap, max_workers=args.workers,
                          overwrite=args.overwrite)


ALL_TABLE_STEPS = ["terrain", "landcover", "soil", "erosion", "crosstab",
                   "hotspots", "timeseries"] + \
                  (["cropsplit"] if region.IRRIGATION_SPLIT else [])


def _run_sequence(args, names, years):
    """Run several steps, over several years, in ONE process.

    The point is the shared cache: terrain, soil, the RUSLE stack and the
    2019-> climatology get built once and reused, instead of being rebuilt by
    every separate command-line invocation. Across years, only the target-year
    work repeats — the baseline is the same for all of them.
    """
    STATIC = {"terrain", "landcover", "soil", "check",
              "cropsplit"}                              # year-independent
    results, done_static = {}, set()
    for year in years:
        args.year = year
        for name in names:
            if name in STATIC:
                if name in done_static:
                    continue
                done_static.add(name)
            key = f"{name} {year}"
            print(f"\n=== {key} ===")
            t0 = time.time()
            try:
                STEPS[name](args)
                results[key] = f"ok ({time.time() - t0:.0f}s)"
            except Exception as e:
                results[key] = f"FAILED: {str(e)[:150]}"
                print(f"  !! {results[key]}")
    print("\n=== summary ===")
    for k, v in results.items():
        print(f"  {k:26s} {v}")
    return results


def step_all(args):
    return _run_sequence(args, ALL_TABLE_STEPS, _years(args))


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------
STEPS = {
    "check": step_check, "terrain": step_terrain, "landcover": step_landcover,
    "soil": step_soil, "erosion": step_erosion, "crosstab": step_crosstab,
    "hotspots": step_hotspots, "timeseries": step_timeseries,
    "cropsplit": step_cropsplit,
    "explorer": step_explorer, "all": step_all,
}


def _years(args):
    """--years 2021-2025 or 2021,2023 ; falls back to the single --year."""
    if not getattr(args, "years", None):
        return [args.year]
    spec = args.years.strip()
    if "-" in spec and "," not in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def main(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=sorted(STEPS) + ["steps"],
                   help="one step, or 'steps' with --steps a,b,c")
    p.add_argument("--steps", default=None,
                   help="comma list of steps to run IN ONE PROCESS (shares the "
                        "cached baseline/terrain/RUSLE — much faster than "
                        "separate invocations). 'table' = all CSV steps.")
    p.add_argument("--zones", default=None,
                   help="comma list of ids OR names, e.g. ws_001,hb2100543210")
    p.add_argument("--label", default="name", choices=["name", "id", "both"],
                   help="how zones are named in tables/folders (default: name)")
    p.add_argument("--year", type=int, default=region.DEFAULT_YEAR,
                   help="analysis year; in Iran the WATER year ending in it "
                        f"(default {region.DEFAULT_YEAR})")
    p.add_argument("--years", default=None,
                   help="multi-year, e.g. 2021-2025. Baseline stays fixed, so "
                        "only per-year work repeats.")
    p.add_argument("--scale", type=int, default=30, help="metres")
    p.add_argument("--dem", default="copernicus", choices=["copernicus", "srtm"])
    p.add_argument("--out-dir", default="analysis")
    p.add_argument("--c-source", default="landcover",
                   choices=["landcover", "ndvi"],
                   help="erosion cover factor: land-cover table (default, "
                        "regional values) or NDVI (Van der Knijff, hot here)")
    p.add_argument("--practice", action="store_true",
                   help="erosion: credit contour/terrace practice on cropland")
    p.add_argument("--metric", default="ndvi",
                   choices=["ndvi", "vci", "soil_loss"],
                   help="hotspots: what to run the statistics on")
    p.add_argument("--radius", type=int, default=3,
                   help="hotspots: Gi* window radius in pixels")
    p.add_argument("--out-explorer", default="watershed_explorer_v2")
    p.add_argument("--layer-set", default="dynamic",
                   choices=["dynamic", "themes", "all"],
                   help="explorer: time-varying layers, static themes, or both")
    p.add_argument("--layers", default=None,
                   help="explorer: comma list of slugs to keep, e.g. ndvi,vci,rgb")
    p.add_argument("--cadence", default="month", choices=["month", "scene"],
                   help="timeseries/explorer: monthly composites, or every "
                        "individual Sentinel-2 overpass (~170/yr)")
    p.add_argument("--basemap", default="satellite",
                   choices=["satellite", "satellite_admin", "imagery",
                            "light", "none"],
                   help="explorer basemap. 'satellite' (default) = imagery + "
                        "roads + place names, NO international boundaries; "
                        "'satellite_admin' adds Esri's boundary layer.")
    p.add_argument("--dimensions", type=int, default=640,
                   help="explorer: frame size in px (900 was ~1.1 MB/frame)")
    p.add_argument("--yes", action="store_true",
                   help="explorer: proceed past the output-size warning")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--overwrite", action="store_true",
                   help="explorer: re-render cached PNGs (needed after the AOI change)")
    p.add_argument("--project", default=None,
                   help="Earth Engine project id; default: EE_PROJECT env var "
                        "or `earthengine set_project`")
    args = p.parse_args(argv)

    t0 = time.time()
    core.init(args.project)
    years = _years(args)
    print(f"[{args.step}] region={region.NAME} zones={args.zones or 'all'} "
          f"year(s)={','.join(map(str, years))} scale={args.scale}m "
          f"label={args.label}")

    if args.step == "steps" or args.steps:
        names = args.steps or "table"
        names = ALL_TABLE_STEPS if names == "table" else \
            [n.strip() for n in names.split(",")]
        bad = [n for n in names if n not in STEPS]
        if bad:
            raise SystemExit(f"unknown step(s): {bad}. Valid: {sorted(STEPS)}")
        _run_sequence(args, names, years)
    elif len(years) > 1:
        _run_sequence(args, [args.step], years)
    else:
        STEPS[args.step](args)
    print(f"\ndone in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
