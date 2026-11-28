"""
Watershed monitoring — WorldCereal cropland, irrigation and winter-cereal masks.

ESA WorldCereal (10 m, 2021) is the best global crop map. Use it to (a) show
WHERE cropland is as an explorer layer, and (b) optionally restrict anomalies to
cropland so the yield signal isn't diluted by rangeland/bare soil.

BIG caveat for these AOIs: WorldCereal flags only a small fraction of these
watershed boxes as temporary crops (they're largely rangeland/shrub, or the
smallholder terraces are below WorldCereal's detection). Always check
`fraction()` before hard-masking — if it's ~1%, masking leaves almost nothing,
and NDVI/anomaly over the FULL box (natural + cultivated vegetation) is the more
honest product. Treat the mask as information, not a default filter.

Iran adds two products from the same 2021 WorldCereal release. Both are
binary (classification 100 = yes):
  irrigation     active irrigation, in any season, on land WorldCereal saw
                 cultivated that season. Orchards and other permanent crops are
                 outside it. Much of Iran's cropland is
                 irrigated from groundwater, and greenness there tracks pumping,
                 not rainfall, so a VCI "drought" signal only means drought on
                 RAINFED land. crop_class() splits the two so they can be read
                 separately. WorldCereal leaves irrigation blank in some
                 agro-ecological zones (no thermal Landsat there). Such areas
                 read as 0 here, not as an error, so `run_analysis.py check`
                 warns when no irrigation tile touches the watersheds and a
                 0% irrigated share may mean "not mapped".
  wintercereals  wheat and barley, Iran's main rainfed crops.

Usage:
    import cropmask
    crop = cropmask.cropland(aoi.geometry())        # 1 where cropland, else masked
    print(cropmask.fraction(aoi))                   # per-zone cropland %
"""

import ee

WORLDCEREAL = "ESA/WorldCereal/2021/MODELS/v100"


def cropland(aoi, min_conf=0, dilate_m=0):
    """Cropland mask (1 where temporary crops, masked elsewhere) over aoi.

    min_conf : keep only pixels with WorldCereal confidence >= this (0-100).
    dilate_m : grow the mask by this radius (meters) to catch field edges /
               smallholder terraces WorldCereal clips.
    """
    wc = (ee.ImageCollection(WORLDCEREAL)
          .filter(ee.Filter.eq("product", "temporarycrops"))
          .filterBounds(aoi))
    # Constant-0 fallback BEHIND the real tiles (mosaic puts the last image on
    # top), so an AOI with no tile gives "no cropland" instead of a 0-band
    # image. WorldCereal treats unprocessed tiles as having no temporary crops.
    zero = ee.Image.constant(0).toUint8()
    cls = ee.ImageCollection([zero.rename("classification")]).merge(
        wc.select("classification").map(lambda i: i.toUint8())).mosaic()
    m = cls.eq(100)
    if min_conf > 0:
        conf = ee.ImageCollection([zero.rename("confidence")]).merge(
            wc.select("confidence").map(lambda i: i.toUint8())).mosaic()
        m = m.And(conf.gte(min_conf))
    if dilate_m > 0:
        m = m.focalMax(dilate_m, "circle", "meters")
    return m.selfMask().rename("cropland")


def _product(aoi, product):
    """1 where WorldCereal `product` detects its class, 0 elsewhere (unmasked),
    mosaicked across seasons.

    A constant-0 image is merged in so that an AOI with no tile of this
    product (an unmapped agro-ecological zone) gives zeros instead of a
    0-band image that breaks every band operation downstream.
    """
    wc = (ee.ImageCollection(WORLDCEREAL)
          .filter(ee.Filter.eq("product", product))
          .filterBounds(aoi)
          .select("classification")
          .map(lambda i: i.toUint8()))     # one pixel type for max()
    zero = ee.ImageCollection([ee.Image.constant(0).toUint8()
                               .rename("classification")])
    return wc.merge(zero).max().eq(100).unmask(0)


def irrigated(aoi):
    """1 where WorldCereal saw active irrigation in any 2021 season, else 0."""
    return _product(aoi, "irrigation").rename("irrigated")


def winter_cereals(aoi):
    """1 where WorldCereal mapped winter cereals (wheat/barley), else 0."""
    return _product(aoi, "wintercereals").rename("wintercereals")


CROP_CLASSES = {0: "Not cropland", 1: "Rainfed cropland", 2: "Irrigated cropland"}


def irrigation_mapped_by_zone(aoi_fc):
    """{field_id: True/False} — is any irrigation tile under each zone?
    One getInfo for all zones."""
    coll = (ee.ImageCollection(WORLDCEREAL)
            .filter(ee.Filter.eq("product", "irrigation")))
    fc = aoi_fc.map(lambda f: ee.Feature(None, {
        "field_id": f.get("field_id"),
        "m": coll.filterBounds(f.geometry()).size().gt(0)}))
    return {f["properties"]["field_id"]: bool(f["properties"]["m"])
            for f in fc.getInfo()["features"]}


def irrigation_mapped(aoi):
    """True if any WorldCereal irrigation tile touches `aoi` (one getInfo).
    False means the irrigated/rainfed split is NOT available there."""
    return (ee.ImageCollection(WORLDCEREAL)
            .filter(ee.Filter.eq("product", "irrigation"))
            .filterBounds(aoi).size().getInfo()) > 0


def crop_labels(mapped):
    """Class labels for crop_class(); class 1 is only 'rainfed' if mapped."""
    if mapped:
        return CROP_CLASSES
    return {0: "Not cropland", 1: "Cropland (irrigation not mapped)",
            2: "Irrigated cropland"}


def crop_class(aoi):
    """0 not cropland, 1 rainfed cropland, 2 irrigated cropland (WorldCereal).

    Where WorldCereal has no irrigation product, every cropland pixel lands in
    class 1; label it with crop_labels(irrigation_mapped(aoi)).
    """
    crop = cropland(aoi).unmask(0)
    irr = irrigated(aoi)
    return (ee.Image(0).where(crop.eq(1), 1)
            .where(crop.eq(1).And(irr.eq(1)), 2)
            .rename("crop_class").toInt())


def crop_class_at(aoi, scale, crs):
    """crop_class() read at WorldCereal's native 10 m, then aggregated to
    `scale` by majority (mode). Lets a 30 m crosstab use the crop split
    without reading a resampled pyramid of the 0/100 maps and without pushing
    the heavy VCI image down to 10 m. `crs`: a projected CRS, e.g. region.crs().
    """
    cc = crop_class(aoi)
    if scale <= 10:
        return cc
    p10 = ee.Projection(crs).atScale(10)
    n = int(scale // 10 + 1) ** 2
    return (cc.setDefaultProjection(p10)
            .reduceResolution(ee.Reducer.mode(), maxPixels=n)
            .reproject(ee.Projection(crs).atScale(scale))
            .rename("crop_class").toInt())


def split_fractions(aoi_fc, scale=10):
    """Per-zone shares (0-1 of zone area): cropland, irrigated cropland,
    rainfed cropland, winter cereals. Run at 10 m, WorldCereal's native grid:
    at coarser scales EE may read a resampled pyramid level of the 0/100
    class band and undercount field edges."""
    geom = aoi_fc.geometry()
    cc = crop_class(geom)
    img = ee.Image.cat([
        cc.gte(1).rename("cropland"),
        cc.eq(2).rename("irrigated_cropland"),
        cc.eq(1).rename("rainfed_cropland"),
        winter_cereals(geom),
    ])
    return img.reduceRegions(collection=aoi_fc, reducer=ee.Reducer.mean(),
                             scale=scale, tileScale=4)


def fraction(aoi_fc, scale=10):
    """Per-zone cropland fraction (0-1) as a plain dict {field_id: frac}."""
    m = cropland(aoi_fc.geometry()).unmask(0)
    fc = m.reduceRegions(aoi_fc, ee.Reducer.mean(), scale)
    feats = fc.getInfo()["features"]
    return {f["properties"].get("field_id", i): round(f["properties"]["mean"], 4)
            for i, f in enumerate(feats)}
