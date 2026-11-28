"""
Watershed monitoring — vegetation anomalies (yield/drought).

The no-ground-truth workhorse. Instead of absolute NDVI/W (whose absolute values
and seasonal timing are unreliable here — see the OPTRAM diagnostic), we ask the
robust question: "is this month greener / more stressed than a NORMAL version of
this month?" That comparison-to-baseline is exactly what operational drought &
relative-yield monitoring (FEWS NET, FAO) runs on.

Two standard products, per calendar month, per pixel, vs a multi-year baseline:
  - VCI  (Vegetation Condition Index) = (NDVI - NDVI_min) / (NDVI_max - NDVI_min)
         in [0,1]; low = worst-on-record for that month (drought/poor yield).
  - z    (standardized anomaly)       = (NDVI - mean) / std ; 0 = normal,
         negative = worse than usual, positive = better. Symmetric, interpretable.

Peak-of-season VCI / integral-of-season z are the strongest yield proxies you can
get without field data, and they're what to calibrate against FAOSTAT/WaPOR later.

`monthly_stack` returns ONE monthly ImageCollection carrying the display bands
(NDVI, W, B2/B3/B4, ...) PLUS 'VCI' and '<index>_z', so it drops straight into
ndvi_webviewer.build_explorer as extra layers (see ndvi_webviewer.ANOMALY_LAYERS).

Requires: earthengine-api. `coll` must SPAN the baseline AND target windows
(e.g. build s2 over 2019-01-01..2026-01-01, add OPTRAM W, then call this).
"""

import ee


def _climatology(coll, index, base_start, base_end, exclude_year=None,
                 exclude_window=None):
    """Per-calendar-month mean/std/min/max of `index` over the baseline years.
    Returns a 12-image collection, each tagged with property 'month' (1-12).

    exclude_year: drop that calendar year from the baseline (leave-one-out).
    Needed when the baseline window CONTAINS the target year — otherwise the
    year is compared against a climatology it helped define, which pulls its own
    anomaly toward zero. Only matters for multi-year runs over a fixed baseline.

    exclude_window: (start, end) dates to drop instead of a calendar year. Use
    it when the target is a WATER year (Iran: Oct 2025 - Sep 2026), which
    spans two calendar years; dropping calendar 2026 alone would leave
    Oct-Dec 2025 of the target inside its own baseline.
    """
    base = coll.filterDate(base_start, base_end).select(index)
    if exclude_window is not None:
        base = base.filter(ee.Filter.date(*exclude_window).Not())
    elif exclude_year is not None:
        base = base.filter(ee.Filter.calendarRange(exclude_year, exclude_year,
                                                   "year").Not())

    def per(m):
        m = ee.Number(m)
        mc = base.filter(ee.Filter.calendarRange(m, m, "month"))
        return (mc.mean().rename("mean")
                .addBands(mc.reduce(ee.Reducer.stdDev()).rename("std"))
                .addBands(mc.min().rename("min"))
                .addBands(mc.max().rename("max"))
                .set("month", m))

    return ee.ImageCollection(ee.List.sequence(1, 12).map(per))


def monthly_stack(coll, target_start, target_end, base_start, base_end,
                  index="NDVI", extras=None, crop_img=None, exclude_year=None,
                  exclude_window=None):
    """Monthly composites over [target_start, target_end) with anomaly bands.

    Each image = median of all `coll` bands for that month + 'VCI' + '<index>_z',
    computed against the per-calendar-month baseline climatology. Feed straight to
    build_explorer (cadence irrelevant — it's already one image per month).

    extras   : optional list of {"coll": ic, "band": "VV", "out": "SAR"} — for
               each, adds the monthly median (named `out`) and its z-anomaly
               (`out`_z) vs its own baseline. Used to fold in Sentinel-1 SAR.
    crop_img : optional single-band image (e.g. WorldCereal cropland) added as a
               constant band on every month.
    exclude_year : drop this year from the baseline climatology (leave-one-out).
               Use it whenever [base_start, base_end) contains the target year,
               which is how multi-year runs keep a FIXED baseline so that 2021
               and 2025 are scored against the same reference period.
    exclude_window : (start, end) to drop instead; takes precedence. See
               _climatology — needed for water-year targets.
    """
    extras = extras or []
    clim = _climatology(coll, index, base_start, base_end, exclude_year,
                        exclude_window)
    eclim = [(_climatology(e["coll"], e["band"], base_start, base_end,
                           exclude_year, exclude_window), e)
             for e in extras]
    start = ee.Date(target_start)
    n = int(ee.Date(target_end).difference(start, "month").ceil().getInfo())

    # Month emptiness used to be one getInfo per month (plus one per extra per
    # month) — up to 24 blocking round trips per call, and this function is
    # called from most analysis steps. Ask once instead; identical result.
    sizes = ee.List([coll.filterDate(start.advance(k, "month"),
                                     start.advance(k + 1, "month")).size()
                     for k in range(n)]).getInfo()
    esizes = [ee.List([e["coll"].filterDate(start.advance(k, "month"),
                                            start.advance(k + 1, "month")).size()
                       for k in range(n)]).getInfo() for e in extras]

    imgs = []
    for k in range(n):
        t0 = start.advance(k, "month")
        t1 = t0.advance(1, "month")
        sub = coll.filterDate(t0, t1)
        if sizes[k] == 0:
            continue
        comp = sub.median()
        c = ee.Image(clim.filter(ee.Filter.eq("month", t0.get("month"))).first())
        idx = comp.select(index)
        z = (idx.subtract(c.select("mean"))
             .divide(c.select("std")).rename(f"{index}_z"))
        rng = c.select("max").subtract(c.select("min"))
        vci = (idx.subtract(c.select("min")).divide(rng)
               .updateMask(rng.gt(0)).clamp(0, 1).rename("VCI"))
        out = comp.addBands([z, vci])

        for ei, (ecl, e) in enumerate(eclim):
            esub = e["coll"].filterDate(t0, t1)
            if esizes[ei][k] == 0:
                continue
            ec = ee.Image(ecl.filter(ee.Filter.eq("month", t0.get("month"))).first())
            em = esub.select(e["band"]).median()
            ez = (em.subtract(ec.select("mean"))
                  .divide(ec.select("std")).rename(f"{e['out']}_z"))
            out = out.addBands([em.rename(e["out"]), ez])

        if crop_img is not None:
            out = out.addBands(crop_img)
        imgs.append(out.set("system:time_start", t0.millis()))
    return ee.ImageCollection(imgs)
