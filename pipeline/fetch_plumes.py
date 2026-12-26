import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import requests

# Configure via environment variables or replace defaults after registering at data.carbonmapper.org
API_BASE_URL = os.getenv("CM_API_BASE_URL", "https://api.carbonmapper.org/api/v1")
STAC_SEARCH_URL = os.getenv("CM_STAC_SEARCH_URL", "https://api.carbonmapper.org/stac/search")
API_TOKEN = os.getenv("CM_API_TOKEN", "")  # Bearer token from your Carbon Mapper account

# Color palette for OpenSpace GeoJSON point styling (RGBA-friendly hex)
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
    bbox format: [min_lon, min_lat, max_lon, max_lat]
    dates: ISO 8601 strings, e.g., "2026-01-01T00:00:00Z"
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
            params["bbox"] = bbox
        if start_date:
            params["datetime_min"] = start_date
        if end_date:
            params["datetime_max"] = end_date

        resp = requests.get(endpoint, params=params, headers=_headers(), timeout=30)
        if not resp.ok:
            print(f"Status {resp.status_code}: {resp.text}")
            resp.raise_for_status()
        resp.raise_for_status()
        payload = resp.json()

        items = payload.get("items", payload.get("features", payload if isinstance(payload, list) else []))
        for item in items:
            item.setdefault("gas", gas)
            all_items.append(item)

    return all_items


def fetch_plumes_stac(
    bbox: Optional[List[float]] = None,
    datetime_range: Optional[str] = None,
    collections: Optional[List[str]] = None,
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """
    Alternative: Query Carbon Mapper's STAC API /search endpoint.
    datetime_range format: "2026-01-01T00:00:00Z/2026-12-31T23:59:59Z"
    """
    body: Dict[str, Any] = {"limit": limit}
    if bbox and len(bbox) == 4:
        body["bbox"] = bbox
    if datetime_range:
        body["datetime"] = datetime_range
    if collections:
        body["collections"] = collections

    resp = requests.post(STAC_SEARCH_URL, json=body, headers=_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json().get("features", [])


def to_openspace_geojson(raw_items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Normalize Carbon Mapper plume records into an OpenSpace v0.22-ready GeoJSON FeatureCollection.
    Matches the live /api/v1/catalog/plumes/annotated response schema.
    """
    features: List[Dict[str, Any]] = []

    for rec in raw_items:
        props = rec.get("properties", rec)

        # Live API returns point geometry under "geometry_json"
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
                "plume_tif": props.get("plume_tif"),
                "plume_png": props.get("plume_png"),
                # Convenience fields for OpenSpace Lua styling / inspection
                "marker_color": GAS_COLORS.get(gas, "#ffffff"),
                "name": f"{gas} | {plume_id}",
            },
        }
        features.append(feature)

    return {
        "type": "FeatureCollection",
        "name": "carbonmapper_plumes",
        "features": features,
    }


def main() -> None:
    # Example: Global/regional filter (set bbox=None for global)
    # Permian Basin example bbox: [-104.5, 31.0, -101.0, 33.5]
    bbox = [-104.5, 31.0, -101.0, 33.5]
    output_path = Path("data/geojson/plumes.geojson")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching CH4 and CO2 plumes from Carbon Mapper...")
    raw_items = fetch_plumes_rest(
        bbox=bbox,
        start_date="2026-01-01T00:00:00Z",
        end_date="2026-12-31T23:59:59Z",
        gases=("CH4", "CO2"),
        limit=250,
    )

    geojson = to_openspace_geojson(raw_items)
    output_path.write_text(json.dumps(geojson, indent=2), encoding="utf-8")
    print(f"Saved {len(geojson['features'])} plume features to {output_path}")


if __name__ == "__main__":
    main()
