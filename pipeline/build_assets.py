import calendar
import json
import math
import struct
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

GEOJSON_PATH = Path("data/geojson/plumes.geojson")
MODELS_DIR = Path("openspace/models")
OUTPUT_ASSET_PATH = Path("openspace/carbonmapper.asset")

# WGS84 ellipsoid radii (meters) — matches OpenSpace Earth
R_EQ = 6378137.0
R_POL = 6356752.314245
E2 = 1.0 - (R_POL ** 2) / (R_EQ ** 2)

# Column base dimensions (meters)
BASE_HALF_WIDTH = 4500.0
ALPHA = 0.85

# Color schemes (R, G, B in 0..1)
GAS_COLORS = {
    "CH4": (1.0, 0.38, 0.18),  # Orange-red
    "CO2": (0.0, 0.72, 0.92),  # Cyan-blue
}

SECTOR_COLORS = {
    "1B2": (1.0, 0.35, 0.15),  # Oil & Gas
    "1B1": (0.75, 0.30, 0.95), # Coal Mining
    "4A":  (0.25, 0.85, 0.40), # Solid Waste
    "4D":  (0.15, 0.75, 0.85), # Wastewater
    "3A":  (0.95, 0.78, 0.15), # Livestock / Ag
}


def rate_color(rate: float) -> Tuple[float, float, float]:
    """Heatmap ramp: yellow -> orange -> red -> magenta."""
    t = min(max((math.log10(max(rate, 10.0)) - 1.5) / 2.5, 0.0), 1.0)
    if t < 0.33:
        k = t / 0.33
        return (1.0, 0.92 - 0.35 * k, 0.15)
    elif t < 0.66:
        k = (t - 0.33) / 0.33
        return (1.0, 0.57 - 0.42 * k, 0.15 * (1.0 - k))
    else:
        k = (t - 0.66) / 0.34
        return (1.0, 0.15, 0.15 + 0.75 * k)


def get_color(feat_props: Dict[str, Any], color_mode: str) -> Tuple[float, float, float, float]:
    if color_mode == "gas":
        rgb = GAS_COLORS.get(feat_props["gas"], (1.0, 1.0, 1.0))
    elif color_mode == "rate":
        rgb = rate_color(feat_props["emission_rate_kg_hr"])
    elif color_mode == "sector":
        sec = feat_props["sector"]
        rgb = (0.75, 0.75, 0.75)
        for prefix, col in SECTOR_COLORS.items():
            if prefix in sec:
                rgb = col
                break
    else:
        rgb = (1.0, 0.4, 0.2)
    return (rgb[0], rgb[1], rgb[2], ALPHA)


def column_height(rate: float, scale_mode: str) -> float:
    """Base height in meters before multiplier."""
    r = max(rate, 1.0)
    if scale_mode == "linear":
        return min(r * 120.0, 1_500_000.0)
    # log scale
    return max(20_000.0, (math.log10(r) - 1.0) * 180_000.0)


def geodetic_to_ecef_and_basis(lat_deg: float, lon_deg: float):
    """Return surface ECEF position and orthonormal (east, north, up) vectors."""
    lat = math.radians(lat_deg)
    lon = math.radians(lon_deg)
    sl, cl = math.sin(lat), math.cos(lat)
    so, co = math.sin(lon), math.cos(lon)

    n = R_EQ / math.sqrt(1.0 - E2 * sl * sl)
    pos = np.array([n * cl * co, n * cl * so, n * (1.0 - E2) * sl], dtype=np.float32)
    up = np.array([cl * co, cl * so, sl], dtype=np.float32)
    east = np.array([-so, co, 0.0], dtype=np.float32)
    north = np.array([-sl * co, -sl * so, cl], dtype=np.float32)
    return pos, east, north, up


# Precompute template unit box (8 corners, 12 triangles = 36 indices)
_BOX_INDICES = np.array([
    0, 1, 2, 0, 2, 3,  # bottom
    4, 6, 5, 4, 7, 6,  # top
    0, 4, 5, 0, 5, 1,  # side 1
    1, 5, 6, 1, 6, 2,  # side 2
    2, 6, 7, 2, 7, 3,  # side 3
    3, 7, 4, 3, 4, 0,  # side 4
], dtype=np.uint32)


def write_glb(out_path: Path, positions: np.ndarray, colors: np.ndarray, indices: np.ndarray) -> None:
    """Write a minimal, valid binary glTF 2.0 (.glb) with POSITION + COLOR_0 + INDICES."""
    pos_bytes = positions.astype(np.float32).tobytes()
    col_bytes = colors.astype(np.float32).tobytes()
    idx_bytes = indices.astype(np.uint32).tobytes()

    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bytes = pad4(pos_bytes)
    col_bytes = pad4(col_bytes)
    idx_bytes = pad4(idx_bytes)

    bin_chunk = pos_bytes + col_bytes + idx_bytes
    p_min = positions.min(axis=0).tolist()
    p_max = positions.max(axis=0).tolist()

    gltf = {
        "asset": {"version": "2.0", "generator": "carbonmapper-openspace-pipeline"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "materials": [{
            "name": "PlumeColumnMaterial",
            "pbrMetallicRoughness": {"metallicFactor": 0.0, "roughnessFactor": 0.6},
            "alphaMode": "BLEND",
            "doubleSided": True,
        }],
        "meshes": [{
            "primitives": [{
                "attributes": {"POSITION": 0, "COLOR_0": 1},
                "indices": 2,
                "material": 0,
            }]
        }],
        "buffers": [{"byteLength": len(bin_chunk)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes), "byteLength": len(col_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(pos_bytes) + len(col_bytes), "byteLength": len(idx_bytes), "target": 34963},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(positions), "type": "VEC3", "min": p_min, "max": p_max},
            {"bufferView": 1, "componentType": 5126, "count": len(colors), "type": "VEC4"},
            {"bufferView": 2, "componentType": 5125, "count": len(indices), "type": "SCALAR"},
        ],
    }

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    rem = len(json_bytes) % 4
    if rem:
        json_bytes += b" " * (4 - rem)

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_chunk)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(json_bytes), 0x4E4F534A))
        f.write(json_bytes)
        f.write(struct.pack("<II", len(bin_chunk), 0x004E4942))
        f.write(bin_chunk)


def build_columns_glb(features: List[Dict[str, Any]], out_path: Path, color_mode: str, scale_mode: str) -> None:
    if not features:
        return
    n = len(features)
    positions = np.zeros((n * 8, 3), dtype=np.float32)
    colors = np.zeros((n * 8, 4), dtype=np.float32)
    indices = np.zeros(n * len(_BOX_INDICES), dtype=np.uint32)

    hw = BASE_HALF_WIDTH
    for i, feat in enumerate(features):
        lon, lat = feat["geometry"]["coordinates"][:2]
        props = feat["properties"]
        h = column_height(props["emission_rate_kg_hr"], scale_mode)
        pos, east, north, up = geodetic_to_ecef_and_basis(lat, lon)

        b0 = pos - hw * east - hw * north
        b1 = pos + hw * east - hw * north
        b2 = pos + hw * east + hw * north
        b3 = pos - hw * east + hw * north
        top = up * h

        v0 = i * 8
        positions[v0:v0 + 8] = [b0, b1, b2, b3, b0 + top, b1 + top, b2 + top, b3 + top]
        colors[v0:v0 + 8] = get_color(props, color_mode)

        idx0 = i * len(_BOX_INDICES)
        indices[idx0:idx0 + len(_BOX_INDICES)] = _BOX_INDICES + v0

    write_glb(out_path, positions, colors, indices)


def month_bounds(ym: str) -> Tuple[str, str]:
    year, month = int(ym[:4]), int(ym[5:7])
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-01T00:00:00", f"{year:04d}-{month:02d}-{last_day:02d}T23:59:59"


def main() -> None:
    if not GEOJSON_PATH.exists():
        raise FileNotFoundError(f"{GEOJSON_PATH} not found. Run pipeline/fetch_plumes.py first.")

    features = json.loads(GEOJSON_PATH.read_text(encoding="utf-8")).get("features", [])
    print(f"Loaded {len(features)} plume features.")

    # Group by YYYY-MM for temporal mission timeline
    by_month: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in features:
        dt_str = feat["properties"].get("datetime", "")
        if len(dt_str) >= 7:
            by_month[dt_str[:7]].append(feat)
    months = sorted(by_month.keys())

    # 1. Build Peak/All-Time GLBs for each (color_mode, scale_mode) combo
    color_modes = ["gas", "rate", "sector"]
    scale_modes = ["log", "linear"]

    for cm in color_modes:
        for sm in scale_modes:
            out_glb = MODELS_DIR / f"peak_{cm}_{sm}.glb"
            print(f"Building {out_glb.name}...")
            build_columns_glb(features, out_glb, cm, sm)

    # 2. Build monthly temporal GLBs (default gas + log for lightweight timeline scrubbing)
    for ym in months:
        out_glb = MODELS_DIR / f"month_{ym}_gas_log.glb"
        build_columns_glb(by_month[ym], out_glb, "gas", "log")
    print(f"Built {len(months)} monthly temporal GLBs.")

    # 3. Generate OpenSpace v0.22 Lua asset
    mission_start = month_bounds(months[0])[0] if months else "2024-01-01T00:00:00"
    mission_end = month_bounds(months[-1])[1] if months else "2026-12-31T23:59:59"

    lua_lines = [
        "-- Auto-generated by pipeline/build_assets.py",
        'local earthAsset = asset.require("scene/solarsystem/planets/earth/globe")',
        'local sunAsset = asset.require("scene/solarsystem/sun/transforms")',
        "",
        'local GuiPath = "/Carbon Mapper"',
        "",
        "local PeakNodes = {",
    ]

    for cm in color_modes:
        for sm in scale_modes:
            enabled = "true" if (cm == "gas" and sm == "log") else "false"
            nid = f"CM_Peak_{cm}_{sm}"
            lua_lines.extend([
                "  {",
                f'    Identifier = "{nid}",',
                "    Parent = earthAsset.Earth.Identifier,",
                "    Renderable = {",
                '      Type = "RenderableModel",',
                f'      GeometryFile = asset.resource("models/peak_{cm}_{sm}.glb"),',
                f"      Enabled = {enabled},",
                "      EnableFaceCulling = false,",
                "      PerformShading = false,",
                '      RenderBinMode = "PostDeferredTransparent"',
                "    },",
                f'    GUI = {{ Name = "Peak ({cm} / {sm})", Path = GuiPath .. "/Peak", Focusable = false }}',
                "  },",
            ])
    lua_lines.append("}")
    lua_lines.append("")

    # Temporal monthly nodes with TimeFrameInterval
    lua_lines.append("local TemporalNodes = {")
    for ym in months:
        t_start, t_end = month_bounds(ym)
        nid = f"CM_Month_{ym.replace('-', '_')}"
        lua_lines.extend([
            "  {",
            f'    Identifier = "{nid}",',
            "    Parent = earthAsset.Earth.Identifier,",
            "    TimeFrame = {",
            '      Type = "TimeFrameInterval",',
            f'      Interval = {{ "{t_start}", "{t_end}" }}',
            "    },",
            "    Renderable = {",
            '      Type = "RenderableModel",',
            f'      GeometryFile = asset.resource("models/month_{ym}_gas_log.glb"),',
            "      Enabled = false,",
            "      EnableFaceCulling = false,",
            "      PerformShading = false,",
            '      RenderBinMode = "PostDeferredTransparent"',
            "    },",
            f'    GUI = {{ Name = "Plumes {ym}", Path = GuiPath .. "/Timeline", Focusable = false }}',
            "  },",
        ])
    lua_lines.append("}")
    lua_lines.append("")

    # Build Action Palette Lua
    hotspots = [
        ("Permian Basin", 32.004, -102.002, 250000),
        ("Turkmenistan", 39.25, 53.85, 300000),
        ("California Central Valley", 36.20, -119.50, 250000),
    ]

    all_peak_ids = [f'"CM_Peak_{c}_{s}"' for c in color_modes for s in scale_modes]
    all_month_ids = [f'"CM_Month_{ym.replace("-", "_")}"' for ym in months]
    all_ids_lua = "{ " + ", ".join(all_peak_ids + all_month_ids) + " }"

    def make_peak_cmd(target_id: str) -> str:
        return (
            f'for _, id in ipairs({all_ids_lua}) do '
            f'openspace.setPropertyValueSingle("Scene." .. id .. ".Renderable.Enabled", id == "{target_id}") '
            f'end'
        )

    def make_temporal_cmd() -> str:
        peak_lua = "{ " + ", ".join(all_peak_ids) + " }"
        month_lua = "{ " + ", ".join(all_month_ids) + " }"
        return (
            f'for _, id in ipairs({peak_lua}) do '
            f'openspace.setPropertyValueSingle("Scene." .. id .. ".Renderable.Enabled", false) '
            f'end '
            f'for _, id in ipairs({month_lua}) do '
            f'openspace.setPropertyValueSingle("Scene." .. id .. ".Renderable.Enabled", true) '
            f'end'
        )

    lua_lines.extend([
        "local Actions = {",
        "  {",
        '    Identifier = "cm.mode.peak_gas_log",',
        '    Name = "Peak: Gas Type (Log)",',
        f'    Command = [[{make_peak_cmd("CM_Peak_gas_log")}]],',
        '    Documentation = "Shows all plumes colored by gas type (CH4/CO2) on a log height scale.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_gas_linear",',
        '    Name = "Peak: Gas Type (Linear)",',
        f'    Command = [[{make_peak_cmd("CM_Peak_gas_linear")}]],',
        '    Documentation = "Shows all plumes colored by gas type (CH4/CO2) on a linear height scale.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_rate_log",',
        '    Name = "Peak: Heatmap Rate (Log)",',
        f'    Command = [[{make_peak_cmd("CM_Peak_rate_log")}]],',
        '    Documentation = "Shows all plumes colored by emission rate heatmap on a log height scale.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_sector_log",',
        '    Name = "Peak: IPCC Sector (Log)",',
        f'    Command = [[{make_peak_cmd("CM_Peak_sector_log")}]],',
        '    Documentation = "Shows all plumes colored by IPCC sector on a log height scale.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.temporal",',
        '    Name = "Temporal: Monthly Mission Timeline",',
        f'    Command = [[{make_temporal_cmd()}]],',
        '    Documentation = "Enables monthly TimeFrameInterval plume layers synchronized with OpenSpace time.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.open_portal",',
        '    Name = "Open View in Carbon Mapper Portal",',
        '    Command = [[',
        '      local lat, lon, alt = openspace.navigation.geoPosition("Earth")',
        '      local zoom = math.max(2, math.min(16, math.floor(18 - math.log(math.max(alt, 500) / 1000, 2))))',
        '      local url = string.format("https://data.carbonmapper.org/#%.2f/%.5f/%.5f", zoom, lat, lon)',
        '      openspace.gui.openUrl(url)',
        '    ]],',
        '    Documentation = "Opens the Carbon Mapper Data Portal in the built-in browser at the current camera location.",',
        "    GuiPath = GuiPath,",
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.time.start",',
        '    Name = "Jump to Mission Start",',
        f'    Command = [[openspace.time.setTime("{mission_start}")]],',
        '    Documentation = "Sets the OpenSpace simulation time to the earliest plume month.",',
        '    GuiPath = GuiPath .. "/Timeline",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.time.latest",',
        '    Name = "Jump to Latest Plume",',
        f'    Command = [[openspace.time.setTime("{mission_end}")]],',
        '    Documentation = "Sets the OpenSpace simulation time to the latest plume month.",',
        '    GuiPath = GuiPath .. "/Timeline",',
        "    IsLocal = false",
        "  },",
    ])

    for name, lat, lon, alt in hotspots:
        safe = name.lower().replace(" ", "_")
        lua_lines.extend([
            "  {",
            f'    Identifier = "cm.fly.{safe}",',
            f'    Name = "Fly to {name}",',
            f'    Command = [[openspace.navigation.flyToGeo("Earth", {lat}, {lon}, {alt})]],',
            f'    Documentation = "Flies the camera directly to the {name} methane hotspot.",',
            '    GuiPath = GuiPath .. "/Hotspots",',
            "    IsLocal = false",
            "  },",
        ])

    lua_lines.extend([
        "}",
        "",
        "local function registerActions()",
        "  for _, action in ipairs(Actions) do",
        "    openspace.action.registerAction(action)",
        "  end",
        "end",
        "",
        "asset.onInitialize(function()",
        "  for _, n in ipairs(PeakNodes) do openspace.addSceneGraphNode(n) end",
        "  for _, n in ipairs(TemporalNodes) do openspace.addSceneGraphNode(n) end",
        "  registerActions()",
        "end)",
        "",
        "asset.onDeinitialize(function()",
        "  for i = #Actions, 1, -1 do",
        "    openspace.action.removeAction(Actions[i])",
        "  end",
        "  for _, n in ipairs(PeakNodes) do",
        "    if openspace.hasSceneGraphNode(n.Identifier) then openspace.removeSceneGraphNode(n.Identifier) end",
        "  end",
        "  for _, n in ipairs(TemporalNodes) do",
        "    if openspace.hasSceneGraphNode(n.Identifier) then openspace.removeSceneGraphNode(n.Identifier) end",
        "  end",
        "end)",
        "",
        "asset.meta = {",
        '  Name = "Carbon Mapper Global Plumes",',
        '  Description = "Global 3D CH4/CO2 emission columns with Peak and Monthly Temporal modes.",',
        '  Author = "Carbon Mapper OpenSpace Pipeline",',
        '  URL = "https://carbonmapper.org",',
        '  License = "Carbon Mapper Data License"',
        "}",
        "",
    ])

    OUTPUT_ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_ASSET_PATH.write_text("\n".join(lua_lines), encoding="utf-8")
    print(f"Generated {OUTPUT_ASSET_PATH} with {len(color_modes) * len(scale_modes)} Peak GLBs and {len(months)} Monthly GLBs.")


if __name__ == "__main__":
    main()