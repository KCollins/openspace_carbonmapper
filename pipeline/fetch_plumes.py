import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests

API_BASE_URL = os.getenv("CM_API_BASE_URL", "https://api.carbonmapper.org/api/v1")
API_TOKEN = os.getenv("CM_API_TOKEN", "")

GEOJSON_PATH = Path("data/geojson/plumes.geojson")

# Set to None to fetch ALL available worldwide plumes, or a number for quick testing
MAX_PLUMES_PER_GAS: Optional[int] = None
PAGE_SIZE = 1000


def _headers() -> Dict[str, str]:
    headers = {"Accept": "application/json"}
    if API_TOKEN:
        headers["Authorization"] = f"Bearer {API_TOKEN}"
    return headers


def fetch_all_plumes(
    gases: tuple = ("CH4", "CO2"),
    bbox: Optional[List[float]] = None,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    max_per_gas: Optional[int] = MAX_PLUMES_PER_GAS,
) -> List[Dict[str, Any]]:
    """Paginate through Carbon Mapper's annotated plume catalog worldwide."""
    endpoint = f"{API_BASE_URL.rstrip('/')}/catalog/plumes/annotated"
    all_items: List[Dict[str, Any]] = []

    for gas in gases:
        offset = 0
        fetched_for_gas = 0
        total_count: Optional[int] = None

        print(f"Fetching {gas} plumes...")
        while True:
            params: Dict[str, Any] = {
                "gas": gas,
                "limit": PAGE_SIZE,
                "offset": offset,
            }
            if bbox and len(bbox) == 4:
                params["bbox"] = bbox
            if start_date:
                params["datetime_min"] = start_date
            if end_date:
                params["datetime_max"] = end_date

            resp = requests.get(endpoint, params=params, headers=_headers(), timeout=60)
            resp.raise_for_status()
            payload = resp.json()

            if total_count is None:
                total_count = payload.get("total_count")
                print(f"  {gas} total available: {total_count}")

            items = payload.get("items", [])
            if not items:
                break

            for item in items:
                item.setdefault("gas", gas)
                all_items.append(item)

            fetched_for_gas += len(items)
            offset += len(items)
            print(f"  {gas} fetched: {fetched_for_gas} / {total_count or '?'}")

            if max_per_gas is not None and fetched_for_gas >= max_per_gas:
                break
            if total_count is not None and offset >= total_count:
                break
            if len(items) < PAGE_SIZE:
                break

    return all_items


def to_geojson(raw_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Normalize Carbon Mapper plume records into a compact global GeoJSON."""
    features: List[Dict[str, Any]] = []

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
        emission = props.get("emission_auto")
        if emission is None:
            continue

        features.append({
            "type": "Feature",
            "geometry": {
                "type": "Point",
                "coordinates": [float(lon), float(lat)],
            },
            "properties": {
                "plume_id": plume_id,
                "gas": gas,
                "datetime": props.get("scene_timestamp") or props.get("datetime", ""),
                "emission_rate_kg_hr": float(emission),
                "sector": str(props.get("sector") or props.get("ipcc_sector") or "Unknown"),
                "platform": str(props.get("platform", "")),
            },
        })

    return {
        "type": "FeatureCollection",
        "name": "carbonmapper_plumes_global",
        "features": features,
    }


def main() -> None:
    GEOJSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_items = fetch_all_plumes(gases=("CH4", "CO2"), bbox=None)
    geojson = to_geojson(raw_items)
    GEOJSON_PATH.write_text(json.dumps(geojson), encoding="utf-8")
    print(f"Saved {len(geojson['features'])} global plume features to {GEOJSON_PATH}")


if __name__ == "__main__":
    main()