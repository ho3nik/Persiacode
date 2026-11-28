"""
Watershed monitoring — soil theme.

Third missing theme. Soil matters here for one concrete reason beyond
description: the RUSLE soil-erodibility factor K is a soil property, and
erosion/siltation is the question a watershed-treatment and check-dam programme
is actually asking. Texture also sets infiltration, which is what makes the
OPTRAM wetness signal mean different things in different parts of a catchment.

Source: OpenLandMap (250 m, global, in the EE catalog). Clay/sand fraction,
organic carbon, and bulk density at standard depths; we use the 0-20 cm horizon
(b0/b10/b30 averaged) because that's the layer erosion detaches.

SCALING — read this before trusting absolute numbers. OpenLandMap stores scaled
integers and the factors differ per product; they're isolated in SCALES below so
a correction is a one-line edit. Verify against the catalog page before
publishing absolute values. The K factor is a ratio built from these, so it is
sensitive to the SOC scaling in particular.

Big honest caveat: 250 m soil over a 172 ha watershed (Adi_Tsenaf) is roughly
three pixels. These are regional-context values, not a soil survey. If MoA/EMIC
hold a national soil map — and their map sheets cite EMIC as a data source —
that map should replace this module wholesale; `ingest_local()` is the hook.

Usage:
    import core, soil
    core.init()
    aoi = core.watersheds()
    s = soil.image(aoi)                 # clay/sand/silt/soc/bd/k_factor
    t = soil.zonal(aoi)                 # per-watershed means

Requires: earthengine-api
"""

import ee

CLAY = "OpenLandMap/SOL/SOL_CLAY-WFRACTION_USDA-3A1A1A_M/v02"
SAND = "OpenLandMap/SOL/SOL_SAND-WFRACTION_USDA-3A1A1A_M/v02"
SOC = "OpenLandMap/SOL/SOL_ORGANIC-CARBON_USDA-6A1C_M/v02"
BULK = "OpenLandMap/SOL/SOL_BULKDENS-FINEEARTH_USDA-4A1H_M/v02"

# Multiply raw band values by these to reach the stated physical units.
# soc was VERIFIED empirically against known-truth sites (2026-08-30) rather than
# read off the catalog blurb, because the blurb's "x 5 g/kg" is ambiguous about
# direction and getting it backwards silently distorts the RUSLE K factor:
#   raw   x5 g/kg              x0.2 g/kg
#   33.0  165  peat bog  OK    6.6   absurd for peat
#    3.3   16  Iowa      OK    0.7   absurd for mollisols
#    0.0    0  Sahara    OK    0.0
# So one stored unit = 5 g/kg, i.e. MULTIPLY by 5.
SCALES = {
    "clay": 1.0,     # % w/w, stored direct
    "sand": 1.0,     # % w/w, stored direct
    "soc": 5.0,      # stored in units of 5 g/kg -> g/kg   (verified, see above)
    "bd": 10.0,      # stored as 10 x kg/m3 -> kg/m3 (1350 kg/m3 checks out)
}

# 0-20 cm horizon: OpenLandMap depth bands at 0, 10, 30 cm.
TOPSOIL_BANDS = ["b0", "b10", "b30"]


def _topsoil(asset, name, scale):
    img = ee.Image(asset).select(TOPSOIL_BANDS)
    return img.reduce(ee.Reducer.mean()).multiply(scale).rename(name)


def image(aoi=None):
    """Bands: clay, sand, silt (%), soc (g/kg), bd (kg/m3), k_factor."""
    clay = _topsoil(CLAY, "clay", SCALES["clay"])
    sand = _topsoil(SAND, "sand", SCALES["sand"])
    soc = _topsoil(SOC, "soc", SCALES["soc"])
    bd = _topsoil(BULK, "bd", SCALES["bd"])
    silt = ee.Image(100).subtract(clay).subtract(sand).max(0).rename("silt")
    k = k_factor(clay, silt, sand, soc)
    out = ee.Image.cat([clay, sand, silt, soc, bd, k])
    return out.clip(aoi.geometry()) if aoi is not None else out


def k_factor(clay, silt, sand, soc):
    """RUSLE soil erodibility K (t ha h / ha MJ mm), Williams (1995) EPIC form.

    K = fcsand * fcl-si * forgc * fhisand, the standard texture+carbon estimator
    used when no measured K exists — which is the situation here. SOC is
    converted from g/kg to % organic carbon inside.
    """
    oc = soc.divide(10)                                  # g/kg -> % C
    # Written out term by term for auditability rather than one dense expression.
    f1 = ee.Image(0.2).add(
        ee.Image(0.3).multiply(
            sand.multiply(-0.0256).multiply(ee.Image(1).subtract(silt.divide(100))).exp()))
    f2 = silt.divide(clay.add(silt).max(0.001)).pow(0.3)
    f3 = ee.Image(1).subtract(
        oc.multiply(0.25).divide(oc.add(oc.multiply(-2.95).add(3.72).exp())))
    sn = ee.Image(1).subtract(sand.divide(100))
    f4 = ee.Image(1).subtract(
        sn.multiply(0.7).divide(sn.add(sn.multiply(22.9).add(-5.51).exp())))
    return f1.multiply(f2).multiply(f3).multiply(f4).rename("k_factor")


def zonal(aoi, scale=250):
    """Per-watershed soil means."""
    return image().reduceRegions(collection=aoi, reducer=ee.Reducer.mean(),
                                 scale=scale)


def ingest_local(path, id_property=None):
    """Hook for a real MoA/EMIC soil polygon layer.

    Give it a GeoJSON of soil polygons and it returns an EE FeatureCollection you
    can rasterize (`.reduceToImage`) and pass anywhere this module's image() goes.
    Preferred over the 250 m global product the moment MoA shares their map.
    """
    import json
    with open(path) as f:
        gj = json.load(f)
    feats = []
    for i, ft in enumerate(gj["features"]):
        props = dict(ft.get("properties", {}))
        if id_property and id_property in props:
            props["soil_id"] = props[id_property]
        feats.append(ee.Feature(ee.Geometry(ft["geometry"]), props))
    return ee.FeatureCollection(feats)


CLAY_PALETTE = ["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"]
K_PALETTE = ["#ffffd4", "#fee391", "#fe9929", "#d95f0e", "#993404"]

LAYERS = [
    {"key": "Clay content (%)", "slug": "clay", "bands": ["clay"],
     "palette": CLAY_PALETTE, "min": 10, "max": 60, "static": True},
    {"key": "Soil erodibility (K)", "slug": "kfac", "bands": ["k_factor"],
     "palette": K_PALETTE, "min": 0.0, "max": 0.4, "static": True},
]
