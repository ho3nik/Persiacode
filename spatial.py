"""
Watershed monitoring — spatial statistics WITHIN each watershed.

Spatial analysis of each watershed. Digitizing the real polygons fixed WHERE
the analysis happens, but not this: the pipeline reduced every watershed to ONE number per date (ee.Reducer.mean), which
is aspatial by construction. A single catchment mean cannot answer "which part of
this watershed is failing", which is the only question that leads to an action.

This module supplies the three things a GIS office means by spatial analysis, in
the vocabulary they already use — their own deck carries an ArcGIS Spatial
Autocorrelation report (Moran's I 0.787, z 12.88, p 0.000, "clustered"):

  1. DISTRIBUTION  — mean/std/percentiles instead of a lone mean, so you can see
                     the spread and the tail, not just the centre.
  2. CROSS-TABS    — a value (VCI, soil loss) grouped BY a theme (slope class,
                     land cover). This is the thematic overlay: it says "the low-VCI ground is the 15-30% slopes under
                     shrubland", which is a targeting statement.
  3. AUTOCORRELATION — Getis-Ord Gi* hotspots per pixel, and global Moran's I per
                     watershed, computed the same way ArcGIS computes them so the
                     numbers are comparable to what they produce in-house.

Method notes, since these will be checked:
  - Weights are a square moving window of `radius` pixels, binary for Gi* and
    row-standardised for Moran's I, with neighbour counts computed per pixel via
    reduceNeighborhood — so edge pixels get the right number of neighbours
    instead of being silently padded with zeros.
  - Moran's variance uses the normality assumption with interior-pixel weight
    sums; near the boundary that's a mild approximation, so treat the z-score as
    accurate to a fraction of a unit, not to three decimals. The sign and the
    order of magnitude are solid.
  - Gi* uses EE's sample standard deviation where the textbook uses the
    population one; the difference is negligible at these pixel counts.

Usage:
    import core, spatial
    core.init(); aoi = core.watersheds()
    d = spatial.distribution(aoi, img, ["VCI"])            # EE FeatureCollection
    x = spatial.crosstab(aoi, vci, slope_class, "VCI", "slope_class")
    g = spatial.getis_ord(vci, geom, scale=30)             # Gi* z-score image
    m = spatial.morans_i(vci, geom, scale=30)              # dict of I, z, p

Requires: earthengine-api
"""

import math

import ee

DEFAULT_PERCENTILES = [10, 25, 50, 75, 90]


# ---------------------------------------------------------------------------
# 1. Distribution — replaces the single zonal mean
# ---------------------------------------------------------------------------
def distribution_reducer(percentiles=None):
    p = percentiles if percentiles is not None else DEFAULT_PERCENTILES
    return (ee.Reducer.mean()
            .combine(ee.Reducer.stdDev(), sharedInputs=True)
            .combine(ee.Reducer.minMax(), sharedInputs=True)
            .combine(ee.Reducer.percentile(p), sharedInputs=True)
            .combine(ee.Reducer.count(), sharedInputs=True))


def distribution(aoi, img, bands=None, scale=30, percentiles=None):
    """Per-watershed distribution of each band: mean, std, min/max, percentiles.

    The direct answer to "one number per watershed is not analysis".
    """
    im = img.select(bands) if bands else img
    return im.reduceRegions(collection=aoi,
                            reducer=distribution_reducer(percentiles),
                            scale=scale)


# ---------------------------------------------------------------------------
# 2. Cross-tabulation — value BY theme (the overlay)
# ---------------------------------------------------------------------------
def crosstab(aoi, value_img, class_img, value_name, class_name, scale=30):
    """Mean of `value_img` and hectares, grouped by `class_img` class, per zone.

    e.g. mean VCI by slope class; mean soil loss by land-cover class. Returns an
    ee.FeatureCollection whose 'groups' property holds the per-class rows — pass
    it to `tidy_groups()` for a flat table.
    """
    px_ha = ee.Image.pixelArea().divide(1e4)
    stacked = (value_img.rename("value")
               .addBands(class_img.rename("class"))
               .addBands(px_ha.rename("ha")))
    # band order: value=0, class=1, ha=2  -> group on band 1
    red = (ee.Reducer.mean()
           .combine(ee.Reducer.count(), sharedInputs=True)
           .group(groupField=1, groupName="class"))
    # mean/count over value; area summed separately to keep the reducer simple
    area_red = ee.Reducer.sum().group(groupField=1, groupName="class")

    def per_zone(f):
        g = f.geometry()
        d = stacked.select(["value", "class"]).reduceRegion(
            reducer=red, geometry=g, scale=scale, maxPixels=1e10, bestEffort=True)
        a = stacked.select(["ha", "class"]).reduceRegion(
            reducer=area_red, geometry=g, scale=scale, maxPixels=1e10,
            bestEffort=True)
        return f.set({"groups": d.get("groups"), "area_groups": a.get("groups"),
                      "value_name": value_name, "class_name": class_name})

    return aoi.map(per_zone)


def tidy_groups(fc_info, class_labels=None, value_name="value"):
    """Grouped output -> flat rows [field_id, class, label, mean, count, ha]."""
    rows = []
    for ft in fc_info["features"]:
        p = ft["properties"]
        fid = p["field_id"]
        area = {int(g["class"]): g["sum"] for g in (p.get("area_groups") or [])}
        for g in (p.get("groups") or []):
            code = int(g["class"])
            rows.append({
                "field_id": fid,
                "name": p.get("name", ""),
                "class_code": code,
                "class": (class_labels or {}).get(code, str(code)),
                f"{value_name}_mean": g.get("mean"),
                "pixels": g.get("count"),
                "ha": round(area.get(code, 0.0), 2),
            })
    return rows


# ---------------------------------------------------------------------------
# 3. Spatial autocorrelation — hotspots and clustering
# ---------------------------------------------------------------------------
def _kernel(radius):
    """Square window with UNIT weights.

    normalize=False is load-bearing and was a real bug once. ee.Kernel.square
    normalizes weights to sum to 1 by DEFAULT, so Reducer.sum() over it returns
    a weighted MEAN, not a sum. That silently broke both statistics: Gi*'s
    numerator became (local_mean - xbar*m) ~ -48*xbar, which reported 99.6% of
    every catchment as a significant cold spot, and Moran's I collapsed to ~0
    even for elevation. See selftest().
    """
    return ee.Kernel.square(radius=radius, units="pixels", normalize=False)


def _neighbourhood(img, geom, scale, radius):
    """Local sum and neighbour count over a square window, mask-aware."""
    k = _kernel(radius)
    x = img.rename("v")
    local_sum = x.reduceNeighborhood(ee.Reducer.sum(), k).rename("sum")
    local_cnt = x.reduceNeighborhood(ee.Reducer.count(), k).rename("cnt")
    return x, local_sum, local_cnt


def getis_ord(img, geom, scale=30, radius=3):
    """Getis-Ord Gi* z-score image — the ArcGIS 'Hot Spot Analysis' statistic.

    Positive = cluster of HIGH values, negative = cluster of LOW values.
    |z| > 1.96 is significant at 95%, > 2.58 at 99%.

    On a VCI or NDVI-anomaly image this is the "which corner of the watershed is
    in trouble" map; on soil loss it's "where does the sediment come from".
    """
    x, local_sum, local_cnt = _neighbourhood(img, geom, scale, radius)
    stats = x.reduceRegion(
        reducer=(ee.Reducer.mean()
                 .combine(ee.Reducer.stdDev(), sharedInputs=True)
                 .combine(ee.Reducer.count(), sharedInputs=True)),
        geometry=geom, scale=scale, maxPixels=1e10, bestEffort=True)
    xbar = ee.Number(stats.get("v_mean"))
    s = ee.Number(stats.get("v_stdDev"))
    n = ee.Number(stats.get("v_count"))

    m = local_cnt                                   # weights are binary -> Sw = m
    num = local_sum.subtract(m.multiply(xbar))
    # denominator: S * sqrt( (m*(n-m)) / (n-1) )
    inner = m.multiply(ee.Image(n).subtract(m)).divide(n.subtract(1)).max(1e-9)
    den = inner.sqrt().multiply(s)
    return num.divide(den).rename("gi_star")


def morans_i(img, geom, scale=30, radius=1):
    """Global Moran's I for one band over one watershed.

    Returns {'morans_i', 'expected_i', 'z_score', 'p_value', 'n', 'pattern'} —
    the same five numbers as the ArcGIS Spatial Autocorrelation report, so the
    output can sit next to theirs. Row-standardised contiguity weights;
    radius=1 is the queen-contiguity equivalent (8 neighbours).

    This call does a getInfo (it has to — the variance needs n), so it is the one
    genuinely blocking function in this module. Budget a few seconds per zone.
    """
    x = img.rename("v")
    stats = x.reduceRegion(
        reducer=ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
        geometry=geom, scale=scale, maxPixels=1e10, bestEffort=True)
    xbar = ee.Number(stats.get("v_mean"))
    z = x.subtract(xbar).rename("v")

    k = _kernel(radius)
    lag_sum = z.reduceNeighborhood(ee.Reducer.sum(), k).rename("v")
    lag_cnt = z.reduceNeighborhood(ee.Reducer.count(), k).rename("v")
    # exclude self from both, then row-standardise
    lag = (lag_sum.subtract(z)).divide(lag_cnt.subtract(1).max(1)).rename("v")

    terms = z.multiply(lag).rename("num").addBands(z.pow(2).rename("den"))
    agg = terms.reduceRegion(reducer=ee.Reducer.sum(), geometry=geom,
                             scale=scale, maxPixels=1e10, bestEffort=True)

    got = ee.Dictionary({
        "num": agg.get("num"), "den": agg.get("den"), "n": stats.get("v_count"),
    }).getInfo()

    num, den, n = got["num"], got["den"], got["n"]
    if not den or not n or n < 3:
        return {"morans_i": None, "expected_i": None, "z_score": None,
                "p_value": None, "n": n, "pattern": "insufficient data"}

    I = num / den
    n = float(n)
    kn = (2 * radius + 1) ** 2 - 1                  # neighbours per interior cell
    e_i = -1.0 / (n - 1)
    var = (2 * n / kn - 1) / (n * n - 1) - e_i ** 2
    if var <= 0:
        return {"morans_i": I, "expected_i": e_i, "z_score": None,
                "p_value": None, "n": int(n), "pattern": "undefined variance"}
    zsc = (I - e_i) / math.sqrt(var)
    p = math.erfc(abs(zsc) / math.sqrt(2))          # two-tailed

    if p >= 0.05:
        pattern = "random"
    elif zsc > 0:
        pattern = "clustered"
    else:
        pattern = "dispersed"
    return {"morans_i": I, "expected_i": e_i, "z_score": zsc, "p_value": p,
            "n": int(n), "pattern": pattern}


def hotspot_area(gi, geom, scale=30, threshold=1.96):
    """Hectares of significant hot and cold cluster at a confidence threshold."""
    px_ha = ee.Image.pixelArea().divide(1e4)
    hot = px_ha.updateMask(gi.gt(threshold)).rename("hot_ha")
    cold = px_ha.updateMask(gi.lt(-threshold)).rename("cold_ha")
    return hot.addBands(cold).reduceRegion(
        reducer=ee.Reducer.sum(), geometry=geom, scale=scale,
        maxPixels=1e10, bestEffort=True)


def selftest(verbose=True):
    """Control test on a signal with a KNOWN answer. Run after touching this
    module — the failure mode here is plausible-looking numbers, not an error.

    Terrain elevation at 30 m is very smooth, so Moran's I must come out near 1.
    A random field must come out near 0. Gi* on elevation must find BOTH hot and
    cold clusters (high ground and low ground), not 99% of one kind.

        import spatial; spatial.selftest()
    """
    import core
    import terrain as terrain_mod
    aoi = core.watersheds(zones=["Qetina"])
    geom = core.zone_geom(aoi, "Qetina")
    elev = terrain_mod.image(aoi).select("elevation")
    noise = ee.Image.random(42).rename("elevation").clip(geom)

    out, ok = {}, True
    m = morans_i(elev, geom, scale=30, radius=1)
    out["morans_elevation"] = m["morans_i"]
    ok &= (m["morans_i"] or 0) > 0.85

    r = morans_i(noise, geom, scale=30, radius=1)
    out["morans_random"] = r["morans_i"]
    ok &= abs(r["morans_i"] or 1) < 0.15

    gi = getis_ord(elev, geom, scale=30, radius=3)
    a = hotspot_area(gi, geom, scale=30).getInfo()
    tot = geom.area(maxError=1).divide(1e4).getInfo()
    hot, cold = 100 * (a.get("hot_ha") or 0) / tot, 100 * (a.get("cold_ha") or 0) / tot
    out["gi_hot_pct"], out["gi_cold_pct"] = hot, cold
    ok &= hot > 1 and cold > 1 and (hot + cold) < 90

    if verbose:
        print(f"  Moran's I, elevation : {out['morans_elevation']:+.4f}  (expect > +0.85)")
        print(f"  Moran's I, random    : {out['morans_random']:+.4f}  (expect ~0)")
        print(f"  Gi* elevation        : {hot:.1f}% hot / {cold:.1f}% cold "
              f"(expect both > 1%, sum < 90%)")
        print("  PASS" if ok else "  FAIL — spatial statistics are wrong")
    out["pass"] = ok
    return out


# Gi* display: ArcGIS-style red hot / blue cold divergent ramp.
GI_PALETTE = ["#2166ac", "#67a9cf", "#d1e5f0", "#f7f7f7",
              "#fddbc7", "#ef8a62", "#b2182b"]

LAYERS = [
    {"key": "VCI hotspots (Gi*)", "slug": "gistar", "bands": ["gi_star"],
     "palette": GI_PALETTE, "min": -3.0, "max": 3.0},
]
