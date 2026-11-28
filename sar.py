"""
Watershed monitoring — Sentinel-1 SAR wetness.

The cloud-proof complement to optical OPTRAM. Radar backscatter (VV) rises with
surface soil moisture (wet soil is more reflective to microwaves), and — unlike
optical — Sentinel-1 sees THROUGH the clouds that censor the wet season (kremti in Eritrea, winter storms in Iran).
So a SAR wetness ANOMALY tracks the rain pulse that optical W misses.

Honest scope: this is a RELATIVE wetness anomaly, not absolute soil moisture
(m^3/m^3). Raw VV also responds to vegetation and surface roughness; taking the
z-anomaly vs a per-month baseline cancels the static roughness, but residual
vegetation sensitivity remains. Full quantitative retrieval (TU-Wien change
detection / a roughness+veg model) is a much bigger build — this is the useful
80/20 version, meant to be read as a monthly wet/dry departure map.

We fix a single orbit pass (default DESCENDING) so the viewing geometry is
constant across the series, and monthly-median to suppress speckle.

Usage (feeds anomaly.monthly_stack as an "extra"):
    import sar
    s1 = sar.sentinel1(aoi, "2019-01-01", end)     # baseline + target
    stack = anomaly.monthly_stack(s2w_long, start, end, "2019-01-01", start,
                                  extras=[{"coll": s1, "band": "VV", "out": "SAR"}])
    # -> 'SAR' (monthly VV, dB) and 'SAR_z' (wetness anomaly) bands
"""

import ee


def sentinel1(aoi, start, end, orbit="DESCENDING", polar="VV"):
    """Sentinel-1 GRD, IW mode, one polarization + one orbit pass, over aoi/time.

    Returns an ImageCollection with a single band named `polar` (VV, in dB).
    Fixing the orbit pass keeps the incidence geometry constant so month-to-month
    VV differences reflect surface change, not look-angle change.
    """
    return (ee.ImageCollection("COPERNICUS/S1_GRD")
            .filterBounds(aoi)
            .filterDate(start, end)
            .filter(ee.Filter.eq("instrumentMode", "IW"))
            .filter(ee.Filter.listContains(
                "transmitterReceiverPolarisation", polar))
            .filter(ee.Filter.eq("orbitProperties_pass", orbit))
            .select(polar))
