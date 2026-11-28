#!/usr/bin/env python
"""
Build iran_watersheds.geojson: the polygons every other script runs on.

Eritrea had 12 watersheds digitized from ministry map sheets
(digitize_watershed_maps.py). Iran has no such file here, so this cuts basins
out of HydroBASINS (WWF HydroSHEDS v1, already in Earth Engine). HydroBASINS
nests basins in 12 levels; level 1 is a continent, level 12 is the finest
(about 130 km2 on average worldwide, per hydrosheds.org). A basin is kept when
its centroid falls inside the area you name.

Step 1 — see what sizes each level gives for your area (one quick EE query
per level, nothing written):

    python make_watersheds.py --province razavi --survey

Step 2 — write the file at the level you picked, optionally a subset:

    python make_watersheds.py --province razavi --level 12 --limit 3
    python make_watersheds.py --province razavi --level 12 --max-km2 150
    python make_watersheds.py --province razavi --level 12 --ids 2120543210,2120543220
    python make_watersheds.py --bbox 58.5,35.5,60.0,36.8 --level 12

--province matches GAUL province names loosely (case, spaces and hyphens
ignored), so "razavi" finds Khorasan-Razavi. An ambiguous match such as
"khorasan" (North, South, Razavi) lists the candidates and stops.

SIZE: the rest of the pipeline was built on watersheds of 2-70 km2 and works at
10 m. Even level 12 is bigger than that, so start at level 12 with a handful of
basins (--limit or --ids). A 500 km2 basin is ~5 million Sentinel-2 pixels per
band: fine for the tables, heavy for the GIS package and the explorer.
Earth Engine returns at most 5,000 features per request; above 4,000 this
script stops and asks you to narrow the selection.

Each basin is named hb<HYBAS_ID>, e.g. hb2100543210. The name is stable across
reruns, and it matters: gis_package.py caches downloads by name, so a name that
pointed at a different polygon would silently reuse the wrong cache.

Requires: earthengine-api, and `earthengine authenticate` done once.
"""

import argparse
import json
import os
import statistics
import sys

import ee

import core
import region

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(HERE, "iran_watersheds.geojson")
HYBAS = "WWF/HydroSHEDS/v1/Basins/hybas_{}"


def _admin_sources():
    """Province layers to try, in order: (asset, Iran filter, name field).
    GAUL 2015 is deprecated in the catalog; it stays last as a fallback."""
    return [
        ("FAO/GAUL/2025/level1",
         ee.Filter.eq("ISO3_CODE", "IRN"), "GAUL1_NAME"),
        ("WM/geoLab/geoBoundaries/600/ADM1",
         ee.Filter.eq("shapeGroup", "IRN"), "shapeName"),
        ("FAO/GAUL/2015/level1",
         ee.Filter.stringContains("ADM0_NAME", "Iran"), "ADM1_NAME"),
    ]


def _norm(s):
    return "".join(ch for ch in s.lower() if ch.isalnum())


def provinces():
    errors = []
    for asset, flt, field in _admin_sources():
        try:
            fc = ee.FeatureCollection(asset).filter(flt)
            names = fc.aggregate_array(field).getInfo()
            if names:
                return fc, field, sorted(set(names)), asset
            errors.append(f"{asset}: no Iranian provinces found")
        except ee.EEException as e:
            errors.append(f"{asset}: {str(e)[:120]}")
    raise SystemExit("could not load Iranian province boundaries:\n  "
                     + "\n  ".join(errors))


def area_from_args(args):
    """(ee.Geometry, human-readable label) for --province / --bbox / --country."""
    if args.bbox:
        w, s, e, n = (float(v) for v in args.bbox.split(","))
        if not (w < e and s < n):
            raise SystemExit("--bbox is west,south,east,north")
        return ee.Geometry.Rectangle([w, s, e, n]), f"bbox {args.bbox}"
    fc, field, names, asset = provinces()
    if args.country:
        return fc.geometry(), "all of Iran"
    q = _norm(args.province)
    hits = [n for n in names if q in _norm(n)]
    if len(hits) != 1:
        what = "matches several" if hits else "matches none"
        listing = "\n  ".join(hits or names)
        raise SystemExit(f"--province {args.province!r} {what} of the "
                         f"{len(names)} provinces in {asset}:\n  {listing}")
    print(f"province: {hits[0]}  ({asset})")
    return fc.filter(ee.Filter.eq(field, hits[0])).geometry(), hits[0]


def basins_in(geom, level):
    """HydroBASINS features at `level` whose centroid lies inside `geom`."""
    b = ee.FeatureCollection(HYBAS.format(level)).filterBounds(geom)

    def flag(f):
        c = f.geometry().centroid(maxError=100)
        return f.set("inside", geom.contains(c, maxError=100))

    return b.map(flag).filter(ee.Filter.eq("inside", True))


def survey(geom):
    print(f"\n{'level':>5} {'basins':>7} {'min km2':>9} {'median':>9} "
          f"{'max km2':>9} {'total km2':>10}")
    for level in range(6, 13):
        areas = basins_in(geom, level).aggregate_array("SUB_AREA").getInfo()
        if not areas:
            print(f"{level:>5} {0:>7}")
            continue
        print(f"{level:>5} {len(areas):>7} {min(areas):>9.0f} "
              f"{statistics.median(areas):>9.0f} {max(areas):>9.0f} "
              f"{sum(areas):>10.0f}")
    print("\nLevel 12 is the finest. Rerun with --level N, and --limit 3 or "
          "--ids for a first test.")


def _round(c, nd=6):
    if isinstance(c, (list, tuple)):
        return [_round(x, nd) for x in c]
    return round(float(c), nd)


def write(geom, label, args):
    fc = basins_in(geom, args.level)
    if args.min_km2 is not None:
        fc = fc.filter(ee.Filter.gte("SUB_AREA", args.min_km2))
    if args.max_km2 is not None:
        fc = fc.filter(ee.Filter.lte("SUB_AREA", args.max_km2))
    if args.ids:
        ids = [int(x) for x in args.ids.split(",")]
        fc = fc.filter(ee.Filter.inList("HYBAS_ID", ids))
    fc = fc.sort("HYBAS_ID")
    if args.limit:
        fc = fc.limit(args.limit)
    n = fc.size().getInfo()
    if n > 4000:
        raise SystemExit(f"{n} basins match; Earth Engine returns at most 5,000 "
                         f"features per request and the pipeline is not meant "
                         f"for that many. Narrow with --province, --bbox, "
                         f"--max-km2, --ids or --limit.")
    fc = fc.map(lambda f: f.set(
        "ee_area_ha", f.geometry().area(maxError=1).divide(1e4)))
    info = fc.select(["HYBAS_ID", "SUB_AREA", "UP_AREA", "ee_area_ha"]).getInfo()
    feats = info["features"]
    if not feats:
        raise SystemExit("no basins matched; loosen --min-km2/--max-km2/--ids "
                         "or try another --level")
    if args.ids:
        missing = set(ids) - {int(f["properties"]["HYBAS_ID"]) for f in feats}
        if missing:
            print(f"note: these --ids are not at level {args.level} inside "
                  f"{label}: {sorted(missing)}")

    out = []
    for i, ft in enumerate(feats, start=1):
        p = ft["properties"]
        hid = int(p["HYBAS_ID"])
        out.append({
            "type": "Feature",
            "geometry": {"type": ft["geometry"]["type"],
                         "coordinates": _round(ft["geometry"]["coordinates"])},
            "properties": {
                "field_id": f"ws_{i:03d}",
                "name": f"hb{hid}",
                "hybas_id": hid,
                "hybas_level": args.level,
                "area_label": label,
                "map_area_ha": round(float(p["SUB_AREA"]) * 100, 1),
                "digitized_area_ha": round(float(p["ee_area_ha"]), 1),
                "upstream_area_km2": round(float(p["UP_AREA"]), 1),
            },
        })

    path = os.path.abspath(args.out)
    with open(path, "w") as f:
        json.dump({"type": "FeatureCollection", "features": out}, f)

    areas = [o["properties"]["map_area_ha"] / 100 for o in out]
    print(f"wrote {path}: {len(out)} basin(s), {min(areas):.0f}-"
          f"{max(areas):.0f} km2, {sum(areas):.0f} km2 total")
    print(f"projection for rasters: {region.crs_label(region.auto_crs(path))}")
    for o in out[:20]:
        pp = o["properties"]
        print(f"  {pp['field_id']}  {pp['name']}  {pp['map_area_ha'] / 100:.0f} km2")
    if len(out) > 20:
        print(f"  ... and {len(out) - 20} more")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--province", help="Iranian province, loosely matched")
    g.add_argument("--bbox", help="west,south,east,north in degrees")
    g.add_argument("--country", action="store_true", help="all of Iran")
    p.add_argument("--survey", action="store_true",
                   help="print basin counts and sizes for levels 6-12, write nothing")
    p.add_argument("--level", type=int, default=12, choices=range(1, 13),
                   metavar="1-12", help="HydroBASINS level (default 12, finest)")
    p.add_argument("--min-km2", type=float, default=None)
    p.add_argument("--max-km2", type=float, default=None)
    p.add_argument("--ids", default=None, help="comma list of HYBAS_IDs to keep")
    p.add_argument("--limit", type=int, default=None,
                   help="keep only the first N basins (by HYBAS_ID)")
    p.add_argument("--out", default=DEFAULT_OUT)
    p.add_argument("--force", action="store_true", help="replace an existing file")
    p.add_argument("--project", default=None,
                   help="Earth Engine project id; default: EE_PROJECT env var "
                        "or `earthengine set_project`")
    args = p.parse_args(argv)

    if os.path.abspath(args.out).endswith("eritrea_watersheds_12.geojson"):
        raise SystemExit("refusing to overwrite the digitized Eritrea file")

    if not args.survey and os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{os.path.abspath(args.out)} exists; pass --force "
                         "to replace it (and delete gis_cache/ and analysis/ "
                         "outputs for basins you dropped)")

    core.init(args.project)
    geom, label = area_from_args(args)
    if args.survey:
        survey(geom)
        return 0
    write(geom, label, args)
    print("\nnext:  python run_analysis.py check")
    return 0


if __name__ == "__main__":
    sys.exit(main())
