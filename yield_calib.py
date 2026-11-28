"""
Cropland monitoring — VCI -> yield calibration (illustrative scaffold).

The reference table comes from region.YIELD_REF. For Iran it is empty on
purpose: put provincial cereal yields (kg/ha) for your watersheds' province in
region.py, keyed by WATER year, or pass `yield_by_year` directly. Rainfed and
irrigated wheat yields differ several-fold in Iran, so calibrate VCI over
rainfed cropland against RAINFED yields (cropmask.crop_class == 1).

Turns the relative peak-season VCI into an ABSOLUTE yield estimate by regressing
an EO metric (peak-season VCI, or NDVI season-integral) against reference yields.

READ THIS FIRST — the honest limitation:
  The only readily available reference is FAOSTAT *national annual* cereal yield,
  which for Eritrea is ~640 kg/ha and NEARLY FLAT (FAO-estimated; Eritrea reports
  sparsely). A flat, national reference cannot calibrate spatial or interannual
  yield — the regression degenerates to a constant "anchor". So with today's data
  this converts VCI to a rough national-scale number, NOT a per-field yield.
  The RELATIVE product (VCI / z-anomaly) remains the operational signal.

  This module is built so that the moment you get better labels — sub-national
  (zoba) statistics, WaPOR yield, or field measurements — you pass them as
  `yield_by_year` (or a per-zone table) and the SAME regression produces a real,
  spatially-varying yield model. That's the upgrade path.

Requires: numpy, pandas
"""

import numpy as np

import region

# FAOSTAT / World Bank Eritrea NATIONAL cereal yield, kg/ha. Recent years are
# FAO estimates and effectively flat — see the caveat above. Verify/replace at
# https://www.fao.org/faostat/en/#data/QCL (Eritrea, Cereals, Yield).
FAOSTAT_ERITREA_CEREAL_YIELD = {
    2019: 640, 2020: 640, 2021: 640, 2022: 640, 2023: 640,
}


def calibrate(eo_metric_by_year, yield_by_year=None):
    """Fit yield = a + b * metric on annual (metric, yield) pairs.

    eo_metric_by_year : {year: EO metric} (e.g. national mean peak-season VCI).
    Returns dict {a, b, r, n, degenerate}. If the reference has no spread
    (the FAOSTAT case), returns the mean yield as a flat anchor (b=0).
    """
    yld = yield_by_year or region.YIELD_REF
    if not yld:
        raise ValueError(
            f"no reference yields for region {region.NAME!r} "
            f"({region.YIELD_REF_SOURCE}). Pass yield_by_year={{year: kg_ha}} "
            f"or fill YIELD_REF in region.py.")
    yrs = sorted(set(eo_metric_by_year) & set(yld))
    x = np.array([eo_metric_by_year[y] for y in yrs], float)
    y = np.array([yld[y] for y in yrs], float)
    if len(yrs) < 2 or np.std(x) == 0 or np.std(y) == 0:
        a = float(np.mean(y)) if len(y) else float("nan")
        return {"a": a, "b": 0.0, "r": float("nan"), "n": len(yrs),
                "degenerate": True}
    b, a = np.polyfit(x, y, 1)
    r = float(np.corrcoef(x, y)[0, 1])
    return {"a": float(a), "b": float(b), "r": r, "n": len(yrs),
            "degenerate": False}


def apply(metric, model):
    """Map an EO metric (scalar or array) to yield (kg/ha) via a calibrate() model."""
    return model["a"] + model["b"] * np.asarray(metric, float)
