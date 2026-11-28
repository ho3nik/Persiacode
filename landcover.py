"""
Watershed monitoring — land cover theme.

`cropmask.py` gives a BINARY cropland mask and, as its own docstring warns, it
reads ~1-15% over these watersheds because they're largely rangeland, shrub, and
smallholder terraces below WorldCereal's detection. That binary answer can't say
what the other 85% actually is — which is exactly the "no other thematic layers"
complaint. ESA WorldCover fills it in: 11 classes at 10 m, so a watershed
resolves into tree cover / shrubland / grassland / cropland / bare / built-up.

Why this matters beyond description: the RUSLE cover factor, the support-practice
factor, and any "where do we intervene" conversation are all keyed to land cover
class, and the VCI cross-tabs are only interpretable once you can say whether a
low-VCI block is failing cropland or simply bare rock.

Caveat: WorldCover is a 2021 epoch product. Treat it as the static backdrop, not
as change detection — for change, difference the NDVI anomalies instead.

Usage:
    import core, landcover
    core.init()
    aoi = core.watersheds()
    lc  = landcover.image(aoi)                  # 'landcover' band, class codes
    tbl = landcover.fractions(aoi)              # ha + % per class per watershed

Requires: earthengine-api
"""

import ee

WORLDCOVER = "ESA/WorldCover/v200"     # 2021 epoch, 10 m

CLASSES = {
    10: "Tree cover",
    20: "Shrubland",
    30: "Grassland",
    40: "Cropland",
    50: "Built-up",
    60: "Bare / sparse vegetation",
    70: "Snow and ice",
    80: "Permanent water",
    90: "Herbaceous wetland",
    95: "Mangroves",
    100: "Moss and lichen",
}

# Official WorldCover colours, so the viewer matches every other WorldCover map.
CLASS_COLORS = {
    10: "#006400", 20: "#ffbb22", 30: "#ffff4c", 40: "#f096ff", 50: "#fa0000",
    60: "#b4b4b4", 70: "#f0f0f0", 80: "#0064c8", 90: "#0096a0", 95: "#00cf75",
    100: "#fae6a0",
}


def image(aoi=None):
    """Single-band 'landcover' image of WorldCover class codes."""
    img = ee.ImageCollection(WORLDCOVER).first().select("Map").rename("landcover")
    return img.clip(aoi.geometry()) if aoi is not None else img


def fractions(aoi, scale=10):
    """Hectares and percent per land-cover class, per watershed.

    Returns an ee.FeatureCollection with a 'groups' list per zone; run it
    through `landcover.tidy()` for a flat table.
    """
    lc = image()
    px_ha = ee.Image.pixelArea().divide(1e4)
    img = px_ha.addBands(lc)
    red = ee.Reducer.sum().group(groupField=1, groupName="class")

    def per_zone(f):
        d = img.reduceRegion(reducer=red, geometry=f.geometry(), scale=scale,
                             maxPixels=1e10, bestEffort=True)
        return f.set("groups", d.get("groups"))

    return aoi.map(per_zone)


def tidy(fc_info, names=None):
    """Grouped reduceRegion output -> tidy rows [field_id, class, name, ha, pct].

    `fc_info` is the .getInfo() dict of the collection returned by fractions().
    """
    rows = []
    for ft in fc_info["features"]:
        p = ft["properties"]
        fid = p["field_id"]
        groups = p.get("groups") or []
        total = sum(g["sum"] for g in groups) or 1.0
        for g in groups:
            code = int(g["class"])
            rows.append({
                "field_id": fid,
                "name": (names or {}).get(fid, p.get("name", "")),
                "class_code": code,
                "class": CLASSES.get(code, f"class_{code}"),
                "ha": round(g["sum"], 2),
                "pct": round(100 * g["sum"] / total, 2),
            })
    return rows


# Viewer layer. Class codes are non-contiguous (10..100), so remap to 1..11 and
# hand build_explorer a matching discrete palette.
_CODES = sorted(CLASSES)
_PALETTE = [CLASS_COLORS[c] for c in _CODES]


def display_image(aoi=None):
    """Land cover remapped to 1..N for display with LAYERS' palette."""
    lc = image(aoi)
    return lc.remap(_CODES, list(range(1, len(_CODES) + 1))).rename("landcover_d")


LAYERS = [
    {"key": "Land cover (WorldCover)", "slug": "lcov", "bands": ["landcover_d"],
     "palette": _PALETTE, "min": 1, "max": len(_CODES), "static": True},
]
