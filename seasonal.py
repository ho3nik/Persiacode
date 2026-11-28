"""
Watershed monitoring — six-monthly (April / October) composites.

The ask was "2020 to today, one image every six months, October and April".
What the two months mean depends on the region (region.EPOCH_NOTES):

  Eritrea  April = end of the long dry season; October = end of the kremti
           rains, near peak green.
  Iran     April = near the peak of the rainfed winter-cereal season;
           October = end of the dry season, before sowing, so whatever is
           green is irrigated, riparian or orchard. The roles are reversed.

Each epoch is a ONE-MONTH median, not a single scene: one scene is a gamble on
haze and cloud, a monthly median is stable and still squarely "April" or
"October". `n_obs` records how many clear observations went into each pixel, so
a thin composite is visible rather than silently trusted.

VCI and NDVI_z come from the same machinery as everything else (anomaly.py):
each epoch is scored against the same calendar month over the fixed 2019-2025
baseline, leave-one-out. So April 2023 is compared with the other Aprils.

Dynamic World `dw_label` (the most frequent class that month) is carried too,
because it is the only free 10 m land-cover product with a TIME axis — the
WorldCover layer used elsewhere is a single 2021 snapshot and cannot show change.

Usage:
    import core, seasonal
    core.init()
    z = core.watersheds(zones=["Qetina"])
    img = seasonal.composite(z, 2025, 10)        # one ee.Image, float bands
"""

import datetime as _dt

import ee

import core

EPOCH_MONTHS = (4, 10)
FIRST_YEAR = 2020
BASE_START = "2019-01-01"       # same fixed baseline as run_analysis.py
BASE_END = "2026-01-01"

INDEX_BANDS = ["NDVI", "SAVI", "NDMI", "NDWI", "MNDWI"]
ANOM_BANDS = ["VCI", "NDVI_z"]
RGB_BANDS = ["B4", "B3", "B2"]
EXTRA_BANDS = ["n_obs", "dw_label"]
BANDS = INDEX_BANDS + ANOM_BANDS + EXTRA_BANDS + RGB_BANDS

DYNAMIC_WORLD = "GOOGLE/DYNAMICWORLD/V1"
DW_CLASSES = {0: "Water", 1: "Trees", 2: "Grass", 3: "Flooded vegetation",
              4: "Crops", 5: "Shrub and scrub", 6: "Built", 7: "Bare",
              8: "Snow and ice"}

NODATA = -9999.0


def epochs(first_year=FIRST_YEAR, today=None, months=EPOCH_MONTHS):
    """['2020-04', '2020-10', ...] through the last COMPLETE epoch month."""
    today = today or _dt.date.today()
    out = []
    for y in range(first_year, today.year + 1):
        for m in months:
            # a month is complete once we are past it
            if (y, m) < (today.year, today.month):
                out.append(f"{y}-{m:02d}")
    return out


def _finish(img, aoi):
    """Float32, clipped to the watershed, NODATA outside it or where masked."""
    return img.toFloat().clip(aoi.geometry()).unmask(NODATA, sameFootprint=False)


def _window(year, month):
    t0 = ee.Date.fromYMD(year, month, 1)
    return t0, t0.advance(1, "month")


def composite(aoi, year, month):
    """One epoch as a single float image, clipped to `aoi`, masked = NODATA.

    Bands, in order: seasonal.BANDS. All float32, because a single
    computePixels request has to be one type; the GIS writer casts n_obs and
    dw_label back to integers.
    """
    import anomaly
    t0, t1 = _window(year, month)
    end = max(BASE_END, f"{year}-{month:02d}-01")
    s2 = (core.build_s2(aoi, BASE_START, ee.Date(end).advance(1, "month"))
          .select(INDEX_BANDS + RGB_BANDS))
    stack = anomaly.monthly_stack(s2, t0, t1, BASE_START, BASE_END,
                                  index="NDVI", exclude_year=year)
    comp = ee.Image(stack.first()).select(INDEX_BANDS + ANOM_BANDS + RGB_BANDS)

    n_obs = s2.filterDate(t0, t1).select("NDVI").count().rename("n_obs")
    dw = (ee.ImageCollection(DYNAMIC_WORLD).filterBounds(aoi.geometry())
          .filterDate(t0, t1).select("label").mode().rename("dw_label"))

    img = ee.Image.cat([comp, n_obs, dw]).select(BANDS)
    return _finish(img, aoi).set("epoch", f"{year}-{month:02d}")


# ---------------------------------------------------------------------------
# Static themes, for the GIS package (same sources as the analysis tables)
# ---------------------------------------------------------------------------
STATIC_30M = ["elevation", "slope_pct", "aspect", "twi", "hand", "clay", "sand",
              "silt", "soc", "k_factor", "soil_loss", "severity"]


def static_30m(aoi, year=None, dem="copernicus"):
    """Terrain + soil + RUSLE at 30 m (soil is natively 250 m, HAND/TWI 90 m;
    resampled, not improved). `year` sets the RUSLE rainfall
    window; defaults to region.DEFAULT_YEAR."""
    import region, terrain, soil, erosion
    year = year or region.DEFAULT_YEAR
    t = terrain.image(aoi, source=dem)
    s = soil.image(aoi)
    a = erosion.rusle(aoi, year=year, terr=t, soils=s)
    img = ee.Image.cat([t.select(["elevation", "slope_pct", "aspect", "twi",
                                  "hand"]),
                        s.select(["clay", "sand", "silt", "soc", "k_factor"]),
                        a.select(["soil_loss", "severity"])])
    return _finish(img, aoi)


def landcover_10m(aoi):
    """ESA WorldCover 2021 class codes (10..100), native 10 m."""
    import landcover
    return _finish(landcover.image(aoi), aoi)
