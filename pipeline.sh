#!/usr/bin/env bash
set -euo pipefail

# Resolve repository root (directory containing this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Optional: load environment variables from .env if present
if [[ -f ".env" ]]; then
    # shellcheck disable=SC1091
    source ".env"
fi

# Optional flags
CLEAN=false
for arg in "$@"; do
    case "$arg" in
        --clean)
            CLEAN=true
            ;;
        -h|--help)
            echo "Usage: ./pipeline.sh [--clean]"
            echo "  --clean   Remove cached GeoTIFFs and reprojected rasters before running."
            exit 0
            ;;
        *)
            echo "Unknown option: $arg"
            echo "Usage: ./pipeline.sh [--clean]"
            exit 1
            ;;
    esac
done

# 1. Verify required tools
for cmd in python gdalwarp gdalbuildvrt gdal_translate gdaladdo; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "[ERROR] Required command '$cmd' not found on PATH."
        echo "        Make sure your Conda environment with GDAL is active (conda install -c conda-forge gdal)."
        exit 1
    fi
done

if [[ -z "${CM_API_TOKEN:-}" ]]; then
    echo "[WARN] CM_API_TOKEN is not set. Proceeding without Bearer auth header."
fi

# 2. Optional cleanup
if [[ "$CLEAN" == true ]]; then
    echo "[INFO] Cleaning cached raster and generated asset directories..."
    rm -rf data/rasters data/rasters_4326 data/geojson openspace/carbonmapper.asset
fi

# 3. Fetch Carbon Mapper plumes & download GeoTIFFs
echo "=== Step 1/2: Fetching CH4/CO2 plumes and GeoTIFFs ==="
python pipeline/fetch_plumes.py

# 4. Reproject, merge into tiled GeoTIFF with overviews, and generate OpenSpace asset
echo "=== Step 2/2: Merging rasters and building OpenSpace asset ==="
python pipeline/build_assets.py

# 5. Summary
ASSET_PATH="$SCRIPT_DIR/openspace/carbonmapper.asset"
echo ""
echo "=== Pipeline complete! ==="
echo "Asset generated: $ASSET_PATH"
echo ""
echo "Load in OpenSpace v0.22 Lua console:"
echo "  openspace.asset.add("$ASSET_PATH")"
echo "Fly to a Permian Basin plume:"
echo "  openspace.navigation.flyToGeo("Earth", 32.004135, -102.002286, 15000)"
