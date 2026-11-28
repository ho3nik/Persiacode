"""
Watershed monitoring — soil loss (RUSLE) and reservoir siltation.

This is the module that makes the other themes earn their place. MoA is siting
dams and check dams and treating watersheds; the operative question is not "how
green is it" but "how much soil leaves this catchment, from where, and how fast
does it fill the proposed reservoir". That question is multi-thematic by
construction — rainfall x soil x slope x cover.

A = R * K * LS * C * P     [t / ha / yr]

  R  rainfall erosivity   — chosen by region.R_METHOD:
                            'hurni' (Eritrea): Hurni (1985) Ethiopian-highlands
                            regression, R = -8.12 + 0.562*P.
                            'renard_freimund_liquid' (Iran): Renard & Freimund
                            (1994) on annual LIQUID precipitation, see r_factor.
  K  soil erodibility     — soil.k_factor (Williams/EPIC from texture + carbon).
  LS slope length-steepness — Moore & Burch (1986) from MERIT upstream area and
                            slope; the standard GIS formulation.
  C  cover management     — Van der Knijff (2000) from NDVI:
                            C = exp(-a * NDVI / (b - NDVI)), a=2, b=1.
  P  support practice     — 1.0 by default (no conservation credited). Set
                            `practice=True` to apply the slope-and-cropland table,
                            which is how you show the BENEFIT of terracing.

Then sediment yield at the outlet = A * area * SDR, with a delivery ratio from
catchment area (Vanoni), and a reservoir half-life given a design capacity.

HONESTY, because these numbers get quoted in proposals:
  - Absolute t/ha/yr from a global-input RUSLE is uncertain to a factor of ~2.
    The RELATIVE map (which sub-areas dominate the loss) is far more reliable
    than the absolute total, and that ranking is what targeting needs.
  - LS uses 90 m MERIT drainage area; on the smallest watersheds it is coarse.
  - Nothing here is calibrated against measured sediment. If MoA has survey data
    from an existing reservoir, calibrating SDR against it would be the single
    highest-value upgrade.

Usage:
    import core, terrain, soil, erosion
    core.init(); aoi = core.watersheds()
    a = erosion.rusle(aoi, year=2025)          # 'soil_loss' + factor bands
    t = erosion.zonal(aoi, a)                  # per-watershed t/ha/yr + t/yr

Requires: earthengine-api
"""

import ee

import core
import region
import soil as soil_mod
import terrain as terrain_mod

CHIRPS = "UCSB-CHG/CHIRPS/DAILY"
ERA5_LAND = "ECMWF/ERA5_LAND/MONTHLY_AGGR"
# Fixed period for the rain/snow split climatology. ERA5-Land runs about three
# months behind real time, so a per-year split would leave recent months blank.
LIQUID_CLIM = ("2001-01-01", "2021-01-01")

# FAO/USLE support-practice factor P by slope class, contour+terrace on cropland.
P_CROP_BY_SLOPE = [(2, 0.11), (5, 0.12), (8, 0.14), (15, 0.22),
                   (30, 0.31), (50, 0.43), (999, 0.55)]

# Severity classes (t/ha/yr) — the FAO/Ethiopian convention used in SWC reports.
SEVERITY_BREAKS = [5, 11, 20, 30, 50]
SEVERITY_LABELS = ["Very low <5", "Low 5-11", "Moderate 11-20",
                   "High 20-30", "Very high 30-50", "Severe >50"]


def _window(year, years_back):
    """`years_back` analysis years ending with `year` (region.year_window):
    calendar years for Eritrea, water years for Iran. Each calendar month
    appears exactly `years_back` times in it."""
    start = region.year_window(year - years_back + 1)[0]
    end = region.year_window(year)[1]
    return start, end


def liquid_fraction(month):
    """Share of month `month`'s precipitation that falls as rain, 0..1.

    From ERA5-Land (about 9 km): 1 - snowfall / total precipitation, summed
    over LIQUID_CLIM. Snow does not hit the ground as rain drops do, and its
    melt is slow, so it adds little to the splash and sheet erosion that RUSLE's
    R factor measures. Where ERA5-Land has no data (open sea) the share is 1.
    """
    e = (ee.ImageCollection(ERA5_LAND).filterDate(*LIQUID_CLIM)
         .filter(ee.Filter.calendarRange(month, month, "month")))
    tp = e.select("total_precipitation_sum").sum()
    sf = e.select("snowfall_sum").sum()
    lf = ee.Image(1).subtract(sf.divide(tp.max(1e-6))).clamp(0, 1)
    return lf.unmask(1)


def annual_precip(year, years_back=5, liquid_only=False):
    """Mean annual CHIRPS precipitation (mm) over the window, optionally with
    the snow share removed month by month."""
    start, end = _window(year, years_back)
    ch = ee.ImageCollection(CHIRPS).filterDate(start, end).select("precipitation")
    if not liquid_only:
        return ch.sum().divide(years_back)
    months = []
    for m in range(1, 13):
        pm = (ch.filter(ee.Filter.calendarRange(m, m, "month")).sum()
              .divide(years_back))
        months.append(pm.multiply(liquid_fraction(m)))
    return ee.ImageCollection(months).sum()


def r_factor(aoi, year, years_back=5, method=None):
    """Rainfall erosivity, MJ mm ha-1 h-1 yr-1, averaged over `years_back`
    analysis years ending at `year` so one wet or dry year doesn't drive the map.

    'hurni': Hurni (1985), R = -8.12 + 0.562 P, P = annual rainfall (mm).
        Fitted to the Ethiopian highlands; the Eritrea default.
    'renard_freimund_liquid': Renard & Freimund (1994, J. Hydrology 157),
        R = 0.0483 P^1.61                       for P <= 850 mm
        R = 587.8 - 1.219 P + 0.004105 P^2      for P >  850 mm
        with P = annual LIQUID precipitation (snow removed with ERA5-Land).
        The two branches meet at 850 mm (both ~2,510), unlike the
        Fournier-index version of the same paper. Fitted on US stations, so
        it is a transfer, not a local calibration: Iranian RUSLE studies use it
        widely, but if you have R values from Iranian rain-gauge intensity data
        for your province, compare against them. Only the Caspian coast exceeds
        850 mm.

    CHIRPS covers 50S-50N, which includes all of Iran. It is known to be weak
    over high mountains; PERSIANN-CDR is the alternative if a watershed sits in
    the high Alborz or Zagros.
    """
    method = method or region.R_METHOD
    if method == "hurni":
        p = annual_precip(year, years_back)
        r = p.multiply(0.562).subtract(8.12).max(0)
    elif method == "renard_freimund_liquid":
        p = annual_precip(year, years_back, liquid_only=True)
        low = p.pow(1.61).multiply(0.0483)
        high = (ee.Image(587.8).subtract(p.multiply(1.219))
                .add(p.pow(2).multiply(0.004105)))
        r = low.where(p.gt(850), high).max(0)
    else:
        raise ValueError(f"unknown R method {method!r}")
    r = r.rename("R")
    return r.clip(aoi.geometry()) if aoi is not None else r


# Maximum hillslope length fed to the LS factor, in metres. THIS CAP IS NOT
# OPTIONAL — see ls_factor. 100 m is the common choice in GIS-RUSLE practice;
# some studies use up to 300 m. Raising it raises soil loss steeply.
MAX_SLOPE_LENGTH_M = 100.0

# Cover-management factor by ESA WorldCover class, using the values the
# Ethiopian/Eritrean highland SWC literature works with (Hurni lineage). These
# are generic enough to use in Iran, with one caution: irrigated cropland there
# is covered for more of the year than rainfed land, so 0.15 overstates its loss
# and understates rainfed fallow. Treat the cropland number as a middle value.
C_BY_LANDCOVER = {
    10: 0.003,   # tree cover
    20: 0.014,   # shrubland
    30: 0.05,    # grassland
    40: 0.15,    # cropland
    50: 0.0,     # built-up
    60: 0.45,    # bare / sparse vegetation
    70: 0.0,     # snow and ice
    80: 0.0,     # permanent water
    90: 0.01,    # herbaceous wetland
    95: 0.01,    # mangroves
    100: 0.05,   # moss and lichen
}


def ls_factor(terr, max_length_m=MAX_SLOPE_LENGTH_M):
    """Moore & Burch (1986): LS = (As/22.13)^0.4 * (sin(beta)/0.0896)^1.3.

    As is SPECIFIC CATCHMENT AREA (m2 per m of contour), which in this form is
    numerically the hillslope length contributing to a cell.

    The cap is the important part. MERIT `upa` is TOTAL ROUTED drainage area —
    70 km2 at the outlet of Mehandus — so As becomes hundreds of thousands of
    metres in valley cells and LS explodes (p99 of 94 before this cap, against a
    published range of about 0.5-25). Those cells are channels, where RUSLE's
    sheet-and-rill model does not apply at all. Capping As at a real hillslope
    length keeps the factor inside the range the empirical fit was derived for.
    """
    a_s = (terr.select("upa").multiply(1e6).divide(90)
           .clamp(1, max_length_m))                         # m2 per m contour
    beta = terr.select("slope").multiply(3.141592653589793 / 180)
    ls = (a_s.divide(22.13).pow(0.4)
          .multiply(beta.sin().max(0.0001).divide(0.0896).pow(1.3)))
    return ls.rename("LS")


def c_factor_landcover(lc):
    """Cover factor from land-cover class — the default, and the approach the
    regional literature uses. Needs `lc` with a 'landcover' band (WorldCover)."""
    codes = sorted(C_BY_LANDCOVER)
    vals = [C_BY_LANDCOVER[c] for c in codes]
    return (lc.select("landcover")
            .remap(codes, [int(v * 10000) for v in vals], 0)
            .divide(10000).rename("C"))


def c_factor(ndvi):
    """Van der Knijff (2000) NDVI -> cover factor, clamped to [0,1].

    Kept as an option, but NOT the default: calibrated for Europe, it returns
    C ~0.4 for the NDVI ~0.3 typical of this semi-arid rangeland, which is a
    bare-soil value for ground that is actually shrub and grass. On Mehandus it
    inflated mean soil loss by roughly an order of magnitude. Use it only when
    you want cover to track the actual season rather than a 2021 land-cover
    epoch, and expect systematically higher numbers.
    """
    n = ndvi.clamp(-0.99, 0.99)
    c = n.multiply(-2).divide(ee.Image(1).subtract(n)).exp()
    return c.clamp(0, 1).rename("C")


def p_factor(terr, lc=None, practice=False):
    """Support practice. Default 1.0 (nothing credited).

    With practice=True, cropland gets the slope-dependent contour/terrace factor
    and everything else stays 1.0 — run it both ways to quantify what treating
    the cultivated land would buy.
    """
    if not practice:
        return ee.Image(1).rename("P")
    slope_pct = terr.select("slope_pct")
    p = ee.Image(1.0)
    prev = 0
    for brk, val in P_CROP_BY_SLOPE:
        band = slope_pct.gte(prev).And(slope_pct.lt(brk))
        p = p.where(band, val)
        prev = brk
    if lc is not None:
        p = p.where(lc.select("landcover").neq(40), 1.0)    # non-cropland
    return p.rename("P")


def rusle(aoi, year=None, terr=None, soils=None, ndvi=None, lc=None,
          practice=False, c_source="landcover"):
    """Annual soil loss image. Bands: R, K, LS, C, P, soil_loss, severity.
    `year` defaults to region.DEFAULT_YEAR.

    c_source: 'landcover' (default, regional C table) or 'ndvi' (Van der Knijff).
    """
    import landcover as lc_mod
    year = year or region.DEFAULT_YEAR
    t = terr if terr is not None else terrain_mod.image(aoi)
    s = soils if soils is not None else soil_mod.image(aoi)
    if lc is None:
        lc = lc_mod.image(aoi)

    R = r_factor(aoi, year)
    K = s.select("k_factor").rename("K")
    LS = ls_factor(t)
    if c_source == "ndvi":
        n = ndvi if ndvi is not None else core.growing_season_ndvi(aoi, year)
        C = c_factor(n)
    else:
        C = c_factor_landcover(lc)
    P = p_factor(t, lc, practice)

    a = R.multiply(K).multiply(LS).multiply(C).multiply(P).rename("soil_loss")

    sev = ee.Image(len(SEVERITY_BREAKS) + 1)
    for i, b in enumerate(reversed(SEVERITY_BREAKS)):
        sev = sev.where(a.lt(b), len(SEVERITY_BREAKS) - i)
    sev = sev.rename("severity").toInt()

    out = ee.Image.cat([R, K, LS, C, P, a, sev])
    return out.clip(aoi.geometry()) if aoi is not None else out


def sdr(area_km2):
    """Sediment delivery ratio from catchment area (Vanoni 1975): SDR = 0.42*A^-0.125.
    `area_km2` is an ee.Number or ee.Image."""
    if isinstance(area_km2, ee.Image):
        return area_km2.max(0.01).pow(-0.125).multiply(0.42).min(1.0)
    return ee.Number(area_km2).max(0.01).pow(-0.125).multiply(0.42).min(1.0)


def zonal(aoi, a=None, scale=30):
    """Per-watershed mean soil loss (t/ha/yr), total (t/yr), and sediment
    delivered to the outlet (t/yr) after SDR."""
    img = a if a is not None else rusle(aoi)
    loss = img.select("soil_loss")
    stats = loss.reduceRegions(
        collection=aoi,
        reducer=ee.Reducer.mean().combine(ee.Reducer.percentile([90]),
                                          sharedInputs=True),
        scale=scale)

    def _get(f, *keys):
        """reduceRegions names a multi-output reducer's results '<band>_<out>'
        on some paths and '<out>' on others; accept either rather than guess."""
        out = f.get(keys[0])
        for k in keys[1:]:
            out = ee.Algorithms.If(out, out, f.get(k))
        return ee.Number(out)

    def finish(f):
        area_ha = f.geometry().area(maxError=1).divide(1e4)
        area_km2 = area_ha.divide(100)
        mean = _get(f, "soil_loss_mean", "mean")
        gross = mean.multiply(area_ha)                     # t/yr off the slopes
        ratio = sdr(area_km2)
        return f.set({
            "area_ha": area_ha,
            "soil_loss_t_ha_yr": mean,
            "soil_loss_p90": _get(f, "soil_loss_p90", "p90"),
            "gross_erosion_t_yr": gross,
            "sdr": ratio,
            "sediment_yield_t_yr": gross.multiply(ratio),
        })

    return stats.map(finish)


def severity_area(aoi, a=None, scale=30):
    """Hectares per severity class per watershed — the targeting table."""
    img = a if a is not None else rusle(aoi)
    px_ha = ee.Image.pixelArea().divide(1e4)
    stacked = px_ha.addBands(img.select("severity"))
    red = ee.Reducer.sum().group(groupField=1, groupName="severity")

    def per_zone(f):
        d = stacked.reduceRegion(reducer=red, geometry=f.geometry(), scale=scale,
                                 maxPixels=1e10, bestEffort=True)
        return f.set("groups", d.get("groups"))

    return aoi.map(per_zone)


def reservoir_life(sediment_t_yr, capacity_m3, bulk_density_t_m3=1.3,
                   trap_efficiency=0.9):
    """Years to fill a design capacity, and to lose half of it.

    Plain Python — feed it the sediment_yield_t_yr from zonal() and the design
    capacity of the proposed dam. Trap efficiency 0.9 is a normal small-reservoir
    assumption; deposited bulk density 1.3 t/m3 suits silty highland sediment.
    """
    vol_yr = sediment_t_yr * trap_efficiency / bulk_density_t_m3   # m3/yr
    if vol_yr <= 0:
        return {"m3_per_year": 0.0, "years_to_fill": None, "years_to_half": None}
    return {
        "m3_per_year": vol_yr,
        "years_to_fill": capacity_m3 / vol_yr,
        "years_to_half": (capacity_m3 / 2) / vol_yr,
    }


LOSS_PALETTE = ["#1a9850", "#a6d96a", "#ffffbf", "#fdae61", "#d73027", "#7f0000"]

LAYERS = [
    {"key": "Soil loss (t/ha/yr)", "slug": "loss", "bands": ["soil_loss"],
     "palette": LOSS_PALETTE, "min": 0, "max": 50, "static": True},
]
