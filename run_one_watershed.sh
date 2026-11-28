#!/usr/bin/env bash
#
# Everything, for ONE watershed, by name.
#
# Region comes from region.py: Iran by default, REGION=eritrea for the original.
# In Iran a year is a WATER year: 2026 = Oct 2025 - Sep 2026.
#
#   ./run_one_watershed.sh                                  # default watershed + year
#   ./run_one_watershed.sh hb2100543210 2026
#   ./run_one_watershed.sh hb2100543210 2022-2026           # five water years
#   ./run_one_watershed.sh hb2100543210 2026 --basemap satellite_admin
#   ./run_one_watershed.sh --basemap imagery                # flags only; defaults kept
#   REGION=eritrea ./run_one_watershed.sh Mehandus 2025     # the Eritrea setup
#
# Positional args are optional and order-sensitive: [WATERSHED] [YEAR(S)].
# Anything starting with '-' is passed straight through to run_analysis.py, so
# --basemap / --dimensions / --workers / --dem all work here.
#
# Valid names: whatever is in the region's watershed file (Iran:
# iran_watersheds.geojson from make_watersheds.py). ws_001-style ids work too;
# the id stays in every table as 'zone_id'.
#
# WHY THIS IS FASTER THAN THE FIRST VERSION (~30 min -> ~3 min of tables)
#   1. All table steps run in ONE process via `--steps`, so the 2019-2025
#      climatology, the terrain image and the RUSLE stack are built once and
#      cached instead of being rebuilt by each of thirteen separate commands.
#   2. anomaly.monthly_stack asks EE for month sizes in one round trip, not 24.
#   3. --scale 30 rather than 10 wherever the SOURCE is coarser than 10 m (DEM
#      30 m, MERIT Hydro 90 m, soil 250 m). Land cover IS native 10 m and gets
#      its own pass at 10 m.
# The remaining cost is the explorer: baking PNG frames is most of the clock.

set -uo pipefail

usage() { awk 'NR>1 && /^#/ {sub(/^# ?/, ""); print; next} NR>1 {exit}' "$0"; exit 0; }

ZONE=""; YEARS=""; EXTRA=()
for a in "$@"; do
  case "$a" in
    -h|--help) usage ;;
  esac
done
# Leading non-flag args are positional; from the first flag onward it's pass-through.
while [ $# -gt 0 ]; do
  case "$1" in
    -*) EXTRA+=("$1"); shift ;;
    *)  if [ ${#EXTRA[@]} -gt 0 ]; then EXTRA+=("$1")            # flag's value
        elif [ -z "$ZONE" ]; then ZONE="$1"
        elif [ -z "$YEARS" ]; then YEARS="$1"
        else EXTRA+=("$1"); fi
        shift ;;
  esac
done
cd "$(dirname "$0")"
# Python of the active environment; override with PY="conda run -n myenv python".
PY="${PY:-python}"
# Defaults come from the region config, not hard-coded names.
if [ -z "$ZONE" ] || [ -z "$YEARS" ]; then
  # Eritrea defaults to Mehandus as before; Iran to the first basin in the file.
  DEFAULTS="$($PY -c 'import json, region
p = json.load(open(region.WATERSHEDS_GEOJSON))["features"][0]["properties"]
print(region.DEFAULT_ZONE or p.get("name") or p["field_id"], region.DEFAULT_YEAR)')" || {
    echo "error: could not load region.py or the watershed file (see above)." >&2
    echo "       For Iran, build the file first:" >&2
    echo "       python make_watersheds.py --province <name> --level 12 --limit 3" >&2
    exit 2; }
  ZONE="${ZONE:-${DEFAULTS% *}}"
  YEARS="${YEARS:-${DEFAULTS##* }}"
fi

if [[ "$YEARS" =~ ^[0-9]{4}([-,][0-9]{4})*$ ]]; then :; else
  echo "error: year(s) must look like 2025, 2021-2025 or 2021,2023 — got '$YEARS'" >&2
  echo "hint: flags go AFTER the positional args, e.g." >&2
  echo "      ./run_one_watershed.sh $ZONE 2026 --basemap satellite_admin" >&2
  exit 2
fi

OUT="analysis/${ZONE}"
EXPLORER="explorer_${ZONE}"
LAST_YEAR="${YEARS##*-}"; LAST_YEAR="${LAST_YEAR##*,}"

mkdir -p "$OUT"

declare -a NAMES=() STATUS=()
run() {
  local label="$1"; shift
  echo ""; echo "=============================================================="
  echo "  $label"; echo "=============================================================="
  local t0=$SECONDS
  if $PY run_analysis.py "$@" ${EXTRA[@]+"${EXTRA[@]}"}; then
    NAMES+=("$label"); STATUS+=("ok $((SECONDS - t0))s"); return 0
  else
    NAMES+=("$label"); STATUS+=("FAILED after $((SECONDS - t0))s")
    echo "  !! $label failed"; return 1
  fi
}

echo "watershed=$ZONE  years=$YEARS  out=$OUT"
[ ${#EXTRA[@]} -gt 0 ] && echo "extra flags: ${EXTRA[*]}"

# --- 0. pre-flight. If this fails, everything downstream fails the same way,
#        so stop rather than burn time repeating the error six times.
if ! run "check" check --zones "$ZONE" --year "$LAST_YEAR"; then
  echo ""
  echo "aborting: pre-flight failed. Nothing else would have worked either."
  echo "  - bad watershed name?  the error above lists the valid ones"
  echo "  - expired Earth Engine auth?  run:  earthengine authenticate"
  exit 1
fi

# --- 1. all tables, one process, shared cache ------------------------------
STEPS="terrain,soil,erosion,crosstab,hotspots,timeseries"
[ "$($PY -c 'import region; print(int(region.IRRIGATION_SPLIT))')" = "1" ] && \
  STEPS="$STEPS,cropsplit"
run "tables ($STEPS)" \
    steps --steps "$STEPS" \
    --zones "$ZONE" --years "$YEARS" --scale 30 --out-dir "$OUT" --metric vci

# --- 2. land cover at its native 10 m --------------------------------------
run "landcover (10 m)" landcover --zones "$ZONE" --year "$LAST_YEAR" \
    --scale 10 --out-dir "$OUT"

# --- 3. erosion WITH conservation practice ---------------------------------
# Difference against step 1's erosion output = quantified benefit of terracing.
run "erosion + practice" erosion --zones "$ZONE" --year "$LAST_YEAR" \
    --scale 30 --out-dir "$OUT" --practice

# --- 4. per-scene series (finest temporal detail, numbers not pictures) -----
# 10 m for Eritrea's small watersheds; 30 m for Iran's larger basins, where
# 10 m per-scene distributions time out (region.SCENE_SCALE_M).
SCENE_SCALE="$($PY -c 'import region; print(region.SCENE_SCALE_M)')"
run "timeseries per-scene" timeseries --zones "$ZONE" --year "$LAST_YEAR" \
    --scale "$SCENE_SCALE" --out-dir "$OUT" --cadence scene

# --- 5. the viewer to send: every layer, monthly ---------------------------
# Basemap defaults to place names + roads with NO international boundaries;
# pass --basemap satellite_admin to this script to get boundaries back.
run "explorer (all layers, monthly)" \
    explorer --zones "$ZONE" --year "$LAST_YEAR" \
             --out-explorer "${EXPLORER}_monthly" \
             --layer-set all --dimensions 900 --cadence month --overwrite --yes

# --- 6. OPTIONAL per-scene viewer. Slowest thing here (~680 frames); the
#        per-scene CSV from step 4 already has this information as numbers.
# run "explorer (scene cadence)" \
#     explorer --zones "$ZONE" --year "$LAST_YEAR" \
#              --out-explorer "${EXPLORER}_scene" --layer-set all \
#              --layers ndvi,vci,rgb,w --dimensions 640 --cadence scene \
#              --overwrite --yes

echo ""; echo "=============================================================="
echo "  summary — $ZONE $YEARS"
echo "=============================================================="
for i in "${!NAMES[@]}"; do printf "  %-52s %s\n" "${NAMES[$i]}" "${STATUS[$i]}"; done
echo ""; echo "  tables : $OUT/"
ls -1 "$OUT" 2>/dev/null | sed 's/^/           /'
echo "  viewer : ${EXPLORER}_monthly/index.html"
echo ""
echo "  NOTE: hotspots writes an 'error' column instead of failing — check it."
echo "        Moran's I over ~50k pixels flags tiny effects as 'significant';"
echo "        read the I value, not just the verdict."
