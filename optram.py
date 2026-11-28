"""
Watershed monitoring — OPTRAM surface soil moisture.

Adds a physically-independent variable to the pipeline: surface soil moisture
(W, normalized 0-1) from the OPtical TRApezoid Model (Sadeghi et al. 2017, RSE),
computed from NDVI + a SWIR band — no thermal band, so it works on Sentinel-2.

Why this exists (and why it's built the way it is):
  - Your other indices (NDVI/EVI2/GCVI/NDRE, NDMI) are all *greenness* / canopy
    water. OPTRAM gives *soil* moisture, which for rainfed kremti-driven systems
    is the binding constraint on yield and a LEADING indicator (it moves before
    the NDVI response). It's an additive covariate, not a redundant one.
  - Edge fitting is the make-or-break step, especially in drylands. We use the
    binned-quantile wet/dry-edge recipe from Chen et al. 2024 (GIScience & RS,
    Hetao arid irrigation district) rather than Sadeghi's 2017 visual fitting:
    it's automatable, GEE-native, and hardened against oversaturation artifacts.
  - Two dryland levers ported from the rOPTRAM R package (ropensci):
      * veg_index="SAVI": soil-adjusted VI for sparse canopy over bright soil,
        where NDVI is contaminated by soil brightness — much of the Eritrea AOI.
      * method="poly2"/"exp": non-linear edges. Sadeghi's own Fig. 4 notes the
        STR-NDVI edges "are not perfectly linear"; in sparse-veg drylands they
        curve, and a linear edge biases W.

Honest limitation (no method fixes this): OPTRAM's wet edge needs saturated
pixels to anchor STR_wet. Chen's district is flood-irrigated (guaranteed
saturation); rainfed Eritrea may rarely saturate. So absolute volumetric moisture
stays uncertain without in-situ theta. The robust product here is NORMALIZED
wetness W and its temporal anomalies — a strong yield/drought covariate, not
calibrated cm^3/cm^3. Pool across all zones AND multiple years so peak-kremti
wet pixels anchor the wet edge as well as possible.

    STR   = (1 - R_swir)^2 / (2 * R_swir)                     [Sadeghi Eq. 7]
    W     = (STR - STR_dry) / (STR_wet - STR_dry)             [Sadeghi Eq. 6]

Requires: earthengine-api, geemap, pandas, numpy, scipy   (your `mlx` env has all)

Typical use (in bands.ipynb, after `s2` and `aoi` exist):
    import optram
    coeffs = optram.calibrate(s2, aoi, veg_index="NDVI", plot=True)
    s2w = optram.add_bands(s2, coeffs)          # adds 'STR' and 'W' bands
    # -> feed 'W' to extract_timeseries and to the webviewer
"""

import ee
import geemap
import numpy as np
import pandas as pd

# Default SWIR band. Sadeghi found 2190/2210 nm best; Chen used S2 B12 (~2190 nm).
DEFAULT_SWIR = "B12"
SAVI_L = 0.5                    # soil-adjustment factor for SAVI


# ---------------------------------------------------------------------------
# Per-image feature bands: STR + the chosen vegetation index
# ---------------------------------------------------------------------------
def veg_band(img, veg_index="NDVI"):
    """NDVI (B8,B4) or SAVI (soil-adjusted) on scaled reflectance, named `veg_index`."""
    nir, red = img.select("B8"), img.select("B4")
    if veg_index == "NDVI":
        return img.normalizedDifference(["B8", "B4"]).rename("NDVI")
    if veg_index == "SAVI":
        return (nir.subtract(red).multiply(1 + SAVI_L)
                .divide(nir.add(red).add(SAVI_L)).rename("SAVI"))
    raise ValueError("veg_index must be 'NDVI' or 'SAVI'")


def str_band(img, swir=DEFAULT_SWIR):
    """Shortwave-infrared Transformed Reflectance, STR = (1-R)^2 / (2R)."""
    r = img.select(swir)
    return (ee.Image(1).subtract(r).pow(2)
            .divide(r.multiply(2)).rename("STR"))


def _prep(img, veg_index, swir):
    """Image of two bands: [veg_index, STR]. Assumes scaled reflectance."""
    return ee.Image.cat(veg_band(img, veg_index), str_band(img, swir))


# ---------------------------------------------------------------------------
# Sampling: pool (veg, STR) pixels across all zones + all dates -> DataFrame
# ---------------------------------------------------------------------------
def sample_edges(coll, aoi, veg_index="NDVI", swir=DEFAULT_SWIR,
                 scale=20, n_per_image=150, max_images=90,
                 max_pixels=15000, seed=42, batch_images=25):
    """Random (veg_index, STR) pixel sample pooled over the collection.

    Memory-safe by CHUNKING: sampling every image across many zones/years in one
    computeFeatures call exceeds EE's per-request memory. So we thin to
    <= max_images, then pull the sample in batches of `batch_images` images and
    concatenate client-side — each request stays small. scale=20 matches SWIR
    native resolution. OPTRAM edges are time-invariant, so you do NOT need to
    sample every year — calibrate on a 1-3 year window and apply everywhere.
    """
    geom = aoi.geometry() if hasattr(aoi, "geometry") else aoi
    size = coll.size().getInfo()

    # Thin the image stack with a timestamp hash (keeps element type Image and
    # spreads the subsample across dates so wet-season scenes reach the wet edge).
    sub = coll
    if max_images and size > max_images:
        frac = max_images / size
        sub = (coll.map(lambda i: i.set(
                   "_rh", ee.Number(i.get("system:time_start")).mod(997).divide(997)))
               .filter(ee.Filter.lte("_rh", frac)))

    ids = sub.aggregate_array("system:index").getInfo()
    if not ids:
        return pd.DataFrame(columns=[veg_index, "STR"])

    def samp(img):
        return _prep(img, veg_index, swir).sample(
            region=geom, scale=scale, numPixels=n_per_image,
            seed=seed, dropNulls=True, tileScale=8, geometries=False,
        )

    frames = []
    for i in range(0, len(ids), batch_images):
        chunk = ids[i:i + batch_images]
        bc = coll.filter(ee.Filter.inList("system:index", chunk))
        fc = ee.FeatureCollection(bc.map(samp)).flatten()
        try:
            df = geemap.ee_to_df(fc)
        except Exception as e:                 # one heavy batch shouldn't kill it
            print(f"  sample batch {i // batch_images} skipped ({str(e)[:45]})")
            continue
        if not df.empty:
            frames.append(df[[veg_index, "STR"]])
    if not frames:
        return pd.DataFrame(columns=[veg_index, "STR"])

    out = pd.concat(frames, ignore_index=True).dropna()
    if len(out) > max_pixels:                  # cap the pooled sample
        out = out.sample(max_pixels, random_state=seed).reset_index(drop=True)
    return out


# ---------------------------------------------------------------------------
# Edge fitting: binned-quantile wet/dry edges (Chen et al. 2024)
# ---------------------------------------------------------------------------
def _fit(x, y, method):
    """Fit an edge y(x). Returns (params, predict_fn). Falls back to linear."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if method == "linear":
        s, i = np.polyfit(x, y, 1)                 # y = i + s*x
        return {"kind": "linear", "coef": [float(i), float(s)]}, \
            lambda xx: i + s * xx
    if method == "poly2":
        c2, c1, c0 = np.polyfit(x, y, 2)           # y = c0 + c1*x + c2*x^2
        return {"kind": "poly2", "coef": [float(c0), float(c1), float(c2)]}, \
            lambda xx: c0 + c1 * xx + c2 * xx ** 2
    if method == "exp":
        from scipy.optimize import curve_fit
        f = lambda xx, a, b, c: a + b * np.exp(c * xx)   # noqa: E731
        try:
            # Bound c so the edge can't blow up in GEE's .exp(); reject the
            # large-coefficient cancellation solutions curve_fit sometimes finds.
            p, _ = curve_fit(f, x, y, p0=[float(np.min(y)), 1.0, 1.0],
                             bounds=([-1e3, -1e3, -8], [1e3, 1e3, 8]),
                             maxfev=20000)
            a, b, c = (float(v) for v in p)
            if not np.all(np.isfinite(p)) or max(abs(a), abs(b)) > 500:
                return _fit(x, y, "linear")
            return {"kind": "exp", "coef": [a, b, c]}, lambda xx: f(xx, a, b, c)
        except Exception:
            return _fit(x, y, "linear")            # graceful fallback
    raise ValueError("method must be 'linear', 'poly2', or 'exp'")


def fit_edges(df, veg_index="NDVI", swir=DEFAULT_SWIR, method="linear",
              ndvi_min=0.1, ndvi_max=0.95, bin_width=0.01,
              dry_pct=5, wet_pct=95, min_per_bin=20, trim=(1, 99)):
    """Binned-quantile edge fit -> coeffs dict consumable by add_bands().

    Recipe (Chen et al. 2024): drop global STR outliers, restrict to
    veg_index >= ndvi_min (kills oversaturation), bin the VI at `bin_width`, take
    the wet_pct/dry_pct percentile of STR per bin as the wet/dry edge points, and
    fit `method` through them.
    """
    v = df[veg_index].to_numpy()
    s = df["STR"].to_numpy()
    lo, hi = np.percentile(s, trim)
    keep = (s >= lo) & (s <= hi) & (v >= ndvi_min) & (v <= ndvi_max)
    v, s = v[keep], s[keep]

    edges = np.arange(ndvi_min, ndvi_max + bin_width, bin_width)
    xc, wet_y, dry_y = [], [], []
    for e in edges:
        m = (v >= e) & (v < e + bin_width)
        if m.sum() < min_per_bin:
            continue
        xc.append(e + bin_width / 2)
        wet_y.append(np.percentile(s[m], wet_pct))
        dry_y.append(np.percentile(s[m], dry_pct))
    if len(xc) < 4:
        raise RuntimeError(
            f"Only {len(xc)} usable VI bins — too few to fit edges. "
            "Widen the date range/zones, lower min_per_bin, or raise n_per_image."
        )

    wet_p, wet_f = _fit(xc, wet_y, method)
    dry_p, dry_f = _fit(xc, dry_y, method)

    def _r2(f, xx, yy):
        yy = np.asarray(yy, float)
        ss_res = np.sum((yy - f(np.asarray(xx, float))) ** 2)
        ss_tot = np.sum((yy - yy.mean()) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot else float("nan")

    return {
        "veg_index": veg_index, "swir": swir, "method": method,
        "ndvi_range": [ndvi_min, ndvi_max], "n_bins": len(xc),
        "wet": wet_p, "dry": dry_p,
        "wet_r2": round(_r2(wet_f, xc, wet_y), 3),
        "dry_r2": round(_r2(dry_f, xc, dry_y), 3),
        "_bins": {"x": xc, "wet": wet_y, "dry": dry_y},   # for the diagnostic plot
    }


def calibrate(coll, aoi, veg_index="NDVI", swir=DEFAULT_SWIR, method="linear",
              scale=20, n_per_image=200, max_images=150, max_pixels=20000,
              seed=42, plot=False, save=None, **fit_kw):
    """Sample + fit in one call. Set plot=True to eyeball the trapezoid."""
    df = sample_edges(coll, aoi, veg_index, swir, scale,
                      n_per_image, max_images, max_pixels, seed)
    if df.empty:
        raise RuntimeError("No pixels sampled — check AOI/date range/cloud mask.")
    coeffs = fit_edges(df, veg_index, swir, method, **fit_kw)
    print(f"OPTRAM edges ({veg_index}, {swir}, {method}): "
          f"{coeffs['n_bins']} bins | wet R²={coeffs['wet_r2']} "
          f"dry R²={coeffs['dry_r2']}")
    print(f"  wet {coeffs['wet']['kind']} coef={np.round(coeffs['wet']['coef'],4)}")
    print(f"  dry {coeffs['dry']['kind']} coef={np.round(coeffs['dry']['coef'],4)}")
    if plot or save:
        plot_edges(df, coeffs, save=save)
    return coeffs


# ---------------------------------------------------------------------------
# Apply: add STR + W bands to every image in the collection
# ---------------------------------------------------------------------------
def _edge_image(v, params):
    """ee.Image of an edge STR value from the VI image `v` and fitted params."""
    kind, c = params["kind"], params["coef"]
    if kind == "linear":
        return v.multiply(c[1]).add(c[0])
    if kind == "poly2":
        return v.pow(2).multiply(c[2]).add(v.multiply(c[1])).add(c[0])
    if kind == "exp":
        return v.multiply(c[2]).exp().multiply(c[1]).add(c[0])
    raise ValueError(kind)


def add_bands(coll, coeffs):
    """Return `coll` with 'STR' and 'W' (normalized soil moisture, 0-1) added.

    W is clamped to [0,1]; pixels where the trapezoid collapses (wet<=dry) are
    masked out rather than reported as spurious extremes.
    """
    veg_index, swir = coeffs["veg_index"], coeffs["swir"]

    def _add(img):
        v = veg_band(img, veg_index)
        s = str_band(img, swir)
        dry = _edge_image(v, coeffs["dry"])
        wet = _edge_image(v, coeffs["wet"])
        denom = wet.subtract(dry)
        w = (s.subtract(dry).divide(denom)
             .updateMask(denom.gt(0)).clamp(0, 1).rename("W"))
        return img.addBands([s, w])

    return coll.map(_add)


# ---------------------------------------------------------------------------
# Diagnostic plot — the single most useful thing to look at before trusting W
# ---------------------------------------------------------------------------
def plot_edges(df, coeffs, save=None, sample=6000):
    """Scatter the STR-VI cloud with the fitted wet/dry edges overlaid."""
    import matplotlib.pyplot as plt

    veg_index = coeffs["veg_index"]
    d = df.sample(min(sample, len(df)), random_state=0)
    x = np.linspace(*coeffs["ndvi_range"], 100)
    _, wet_f = _fit(coeffs["_bins"]["x"], coeffs["_bins"]["wet"], coeffs["method"])
    _, dry_f = _fit(coeffs["_bins"]["x"], coeffs["_bins"]["dry"], coeffs["method"])

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(d[veg_index], d["STR"], s=3, alpha=0.25, color="#c33", label="pixels")
    ax.scatter(coeffs["_bins"]["x"], coeffs["_bins"]["wet"], s=12, color="#1560bd",
               label="wet edge pts")
    ax.scatter(coeffs["_bins"]["x"], coeffs["_bins"]["dry"], s=12, color="#8a6d1f",
               label="dry edge pts")
    ax.plot(x, wet_f(x), color="#1560bd", lw=2,
            label=f"wet fit (R²={coeffs['wet_r2']})")
    ax.plot(x, dry_f(x), color="#8a6d1f", lw=2,
            label=f"dry fit (R²={coeffs['dry_r2']})")
    ax.set_xlabel(veg_index)
    ax.set_ylabel("STR")
    ax.set_title(f"OPTRAM trapezoid — {coeffs['method']} edges "
                 f"({veg_index}, {coeffs['swir']})")
    ax.set_ylim(0, np.percentile(d["STR"], 99))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    if save:
        fig.savefig(save, dpi=130)
        print(f"saved -> {save}")
    return ax
