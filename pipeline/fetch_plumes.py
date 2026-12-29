import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests

# Configure via environment variables or replace defaults
API_BASE_URL = os.getenv("CM_API_BASE_URL", "https://api.carbonmapper.org/api/v1")
API_TOKEN = os.getenv("CM_API_TOKEN", "")

# Output paths
GEOJSON_PATH = Path("data/geojson/plumes.geojson")
RASTER_DIR = Path("data/rasters")

# Cap how many GeoTIFFs to download per run (set to None for all fetched items)
MAX_RASTERS = 25

# Color palette for OpenSpace GeoJSON point styling
GAS_COLORS = {
    "CH4": "#ff6b35",  # Orange-red for methane
    "CO2": "#00b4d8",  # Cyan-blue for carbon dioxide
}


def _headers() -> Dict[str, str]:
    headers = {"Accept": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    return headers


def fetch_plumes_rest(
    bbox: Optional[List[float]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    gases: tuple = ("CH4", "CO2"),
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """
    Fetch annotated plumes from the Carbon Mapper Data API (REST).
    bbox format: [min_lon, min_lat, max_lon, max_lat] (sent as repeated query params).
    """
    endpoint = f"{API_BASE_URL.rstrip('/')}/catalog/plumes/annotated"
    all_items: List[Dict[str, Any]] = []

    for gas in gases:
        params: Dict[str, Any] = {
            "gas": gas,
            "limit": limit,
            "offset": 0,
        }
        if bbox and len(bbox) == 4:
            params["bbox"] = bbox  # Encodes as ?bbox=...&bbox=...
        if start_date:
            params["datetime_min"] = start_date
        if end_date:
            params["datetime_max"] = end_date

        resp = requests.get(endpoint, params=params, headers=_headers(), timeout=30)
        if not resp.ok:
            print(f"Status {resp.status_code} for {gas}: {resp.text}")
            resp.raise_for_status()

        payload = resp.json()
        items = payload.get("items", [])
        for item in items:
            item.setdefault("gas", gas)
            all_items.append(item)

    return all_items


def download_raster(url: str, dest_path: Path, overwrite: bool = False) -> Optional[Path]:
    """
    Stream-download a presigned CloudFront GeoTIFF to dest_path.
    Note: Do NOT send the Carbon Mapper Authorization header to presigned S3/CloudFront URLs.
    """
    if not url:
        return None
    if dest_path.exists() and not overwrite:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".tif.part")

    try:
        with requests.get(url, stream=True, timeout=60) as resp:
            resp.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
        tmp_path.replace(dest_path)
        return dest_path
    except requests.RequestException as exc:
        print(f"  [WARN] Failed to download {dest_path.name}: {exc}")
        if tmp_path.exists():
            tmp_path.unlink()
        return None


def to_openspace_geojson(
    raw_items: List[Dict[str, Any]],
    download_tifs: bool = True,
    max_rasters: Optional[int] = MAX_RASTERS,
) -> Dict[str, Any]:
    """
    Normalize Carbon Mapper plume records into an OpenSpace v0.22-ready GeoJSON FeatureCollection,
    optionally downloading each plume's presigned plume_tif raster locally.
    """
    features: List[Dict[str, Any]] = []
    downloaded_count = 0

    for rec in raw_items:
        props = rec.get("properties", rec)

        geom = props.get("geometry_json") or rec.get("geometry") or {}
        coords = geom.get("coordinates")

        if geom.get("type") == "Point" and isinstance(coords, list) and len(coords) >= 2:
            lon, lat = coords[0], coords[1]
        elif props.get("plume_longitude") is not None and props.get("plume_latitude") is not None:
            lon, lat = props["plume_longitude"], props["plume_latitude"]
        else:
            continue

        gas = str(props.get("gas", "CH4")).upper()
        plume_id = props.get("plume_id") or rec.get("id", "plume")
        tif_url = props.get("plume_tif")

        local_tif_str: Optional[str] = None
        if download_tifs and tif_url and (max_rasters is None or downloaded_count < max_rasters):
            safe_id = str(plume_id).replace("/", "_")
            dest = RASTER_DIR / f"{safe_id}.tif"
            print(f"[{downloaded_count + 1}] Downloading {dest.name}...")
            saved = download_raster(tif_url, dest)
            if saved is not None:
                local_tif_str = str(saved.resolve())
                downloaded_count += 1

        feature = {
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(lon), float(lat)],
            },
            "properties": {
                "plume_id": plume_id,
                "gas": gas,
                "datetime": props.get("scene_timestamp") or props.get("datetime", ""),
                "emission_rate_kg_hr": props.get("emission_auto"),
                "emission_uncertainty_kg_hr": props.get("emission_uncertainty_auto"),
                "wind_speed_m_s": props.get("wind_speed_avg_auto"),
                "wind_direction_deg": props.get("wind_direction_avg_auto"),
                "instrument": props.get("instrument", ""),
                "platform": props.get("platform", ""),
                "sector": props.get("sector") or props.get("ipcc_sector", ""),
                "plume_bounds": props.get("plume_bounds"),
                "local_tif": local_tif_str,
                "marker_color": GAS_COLORS.get(gas, "#ffffff"),
                "name": f"{gas} | {plume_id}",
            },
        }
        features.append(feature)

    print(f"Rasters available locally: {downloaded_count} in {RASTER_DIR}")
    return {
        "type": "FeatureCollection",
        "name": "carbonmapper_plumes",
        "features": features,
    }


def main() -> None:
    # Permian Basin example bbox: [min_lon, min_lat, max_lon, max_lat]
    bbox = [-104.5, 31.0, -101.0, 33.5]
    GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    RASTER_DIR.mkdir(parents=True, exist_ok=True)

    print("Fetching CH4 and CO2 plumes from Carbon Mapper...")
    raw_items = fetch_plumes_rest(
        bbox=bbox,
        start_date="2026-01-01T00:00:00Z",
        end_date="2026-12-31T23:59:59Z",
        gases=("CH4", "CO2"),
        limit=250,
    )

    geojson = to_openspace_geojson(raw_items, download_tifs=True, max_rasters=MAX_RASTERS)
    GEOJSON_PATH.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    print(f"Saved {len(geojson['features'])} plume features to {GEOJSON_PATH}")


if __name__ == "__main__":
    main()