#!/usr/bin/env bash

# Resolve repository root (directory containing this script)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Optional: load environment variables from .env if present
if [[ -f ".env" ]]; then
    # shellcheck disable=SC1091
    source ".env"
fi

echo "Fetching plumes..."
python pipeline/fetch_plumes.py
echo "Building asset..."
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
