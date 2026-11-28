# axumitecode

Watershed and cropland monitoring on Google Earth Engine. It runs from the command line on free satellite and global datasets, with no field data. It is set up for Iran by default and for Eritrea with `REGION=eritrea`.

## What it computes

Per watershed:

- **Terrain:** elevation, slope classes, wetness index and height above the nearest stream.
- **Land cover:** the 2021 snapshot of land-cover classes, and the change between epochs.
- **Soil:** texture, organic carbon and erodibility.
- **Erosion:** soil loss (RUSLE), sediment delivered to the outlet, and how fast it fills a reservoir.
- **Vegetation condition:** NDVI and VCI, monthly, scored against a 2019–2025 baseline for the same month.
- **Hotspots:** where within a watershed conditions cluster.
- **Cropland (Iran):** rainfed vs irrigated cropland, and winter cereals.
- **Viewer:** an HTML viewer with a time slider.
- **Offline GIS package:** GeoTIFF rasters and shapefiles.

## Data

Sentinel-2, Sentinel-1, Copernicus DEM, MERIT Hydro, CHIRPS, ERA5-Land, ESA WorldCover, Dynamic World, ESA WorldCereal, OpenLandMap soil, HydroBASINS and FAO GAUL. All are in the Earth Engine catalog.

## Setup

```bash
pip install -r requirements.txt
earthengine authenticate
earthengine set_project YOUR_PROJECT_ID
```

You need an Earth Engine project registered at https://code.earthengine.google.com/register (noncommercial use is free).

## Quick start (Iran)

```bash
python make_watersheds.py --province razavi --survey
python make_watersheds.py --province razavi --level 12 --limit 3
python run_analysis.py check
./run_one_watershed.sh
```

- `make_watersheds.py` cuts basins from HydroBASINS for a province (`--province`) or a bounding box (`--bbox`).
- `run_one_watershed.sh` runs every step for one basin and writes CSVs to `analysis/<basin>/`.

For all basins at once:

```bash
python run_analysis.py steps --steps table --out-dir analysis/all
python gis_package.py all
```

`python run_analysis.py --help` lists the individual steps.

## Regions

All region settings are in `region.py`.

| | Iran (default) | Eritrea |
|---|---|---|
| Watersheds | HydroBASINS, via `make_watersheds.py` | 12 digitized ministry maps |
| Year | water year, Oct–Sep | calendar year |
| Growing season | Nov–May | Jun–Nov |
| Rainfall erosivity | Renard & Freimund (1994), rain only | Hurni (1985) |
| Snow mask | on | off |
| Irrigated/rainfed split | on | off |
| Projection | UTM zone picked from location | UTM 37N |

In Iran, `--year 2026` means October 2025 to September 2026.

## Limits

- **Erosion:** the inputs are global and the model is not calibrated, so absolute soil loss can be off by about a factor of two. The ranking between areas is more reliable.
- **Basin size:** HydroBASINS level 12 basins average about 130 km². Start with a few.
- **Yield:** `yield_calib.py` needs local yield statistics in `region.py` before it runs.
- **Rainfall:** CHIRPS is weak over high mountains.
- **Earth Engine access:** it is not available from inside Iran.
