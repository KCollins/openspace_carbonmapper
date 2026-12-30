import calendar
import json
import math
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

GEOJSON_PATH = Path("data/geojson/plumes.geojson")
MODELS_DIR = Path("openspace/models")
OUTPUT_ASSET_PATH = Path("openspace/carbonmapper.asset")

# Timeline cutoff: skip stray/early pre-2022-08 records
MIN_MONTH = "2022-08"

# WGS84 ellipsoid radii (meters) — matches OpenSpace Earth
R_EQ = 6378137.0
R_POL = 6356752.314245
E2 = 1.0 - (R_POL ** 2) / (R_EQ ** 2)

# Column base dimensions (meters) and default 50% opacity
BASE_HALF_WIDTH = 4500.0
ALPHA = 0.50

# Color schemes (R, G, B in 0..1)
GAS_COLORS = {
    "CH4": (1.0, 0.38, 0.18),  # Orange-red
    "CO2": (0.0, 0.72, 0.92),  # Cyan-blue
}

SECTOR_DEFS = [
    ("1B2", "Oil & Gas",      (1.0, 0.35, 0.15)),
    ("1B1", "Coal Mining",    (0.75, 0.30, 0.95)),
    ("4A",  "Solid Waste",    (0.25, 0.85, 0.40)),
    ("4D",  "Wastewater",     (0.15, 0.75, 0.85)),
    ("3A",  "Livestock / Ag", (0.95, 0.78, 0.15)),
    ("Other", "Other",        (0.75, 0.75, 0.75)),
]
SECTOR_COLOR_MAP = {code: rgb for code, _, rgb in SECTOR_DEFS}


def classify_sector(sector_str: str) -> str:
    for code, _, _ in SECTOR_DEFS:
        if code != "Other" and code in sector_str:
            return code
    return "Other"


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
        rgb = SECTOR_COLOR_MAP.get(classify_sector(feat_props["sector"]), (0.75, 0.75, 0.75))
    else:
        rgb = (1.0, 0.4, 0.2)
    return (rgb[0], rgb[1], rgb[2], ALPHA)


def column_height(rate: float, scale_mode: str) -> float:
    """Base height in meters before multiplier."""
    r = max(rate, 1.0)
    if scale_mode == "linear":
        return min(r * 120.0, 1_500_000.0)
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
    def pad4(b: bytes) -> bytes:
        rem = len(b) % 4
        return b + (b"\x00" * (4 - rem) if rem else b"")

    pos_bytes = pad4(positions.astype(np.float32).tobytes())
    col_bytes = pad4(colors.astype(np.float32).tobytes())
    idx_bytes = pad4(indices.astype(np.uint32).tobytes())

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


def build_columns_glb(features: List[Dict[str, Any]], out_path: Path, color_mode: str, scale_mode: str) -> bool:
    if not features:
        return False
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
    return True


def month_bounds(ym: str) -> Tuple[str, str]:
    year, month = int(ym[:4]), int(ym[5:7])
    last_day = calendar.monthrange(year, month)[1]
    return f"{year:04d}-{month:02d}-01T00:00:00", f"{year:04d}-{month:02d}-{last_day:02d}T23:59:59"


def main() -> None:
    if not GEOJSON_PATH.exists():
        raise FileNotFoundError(f"{GEOJSON_PATH} not found. Run pipeline/fetch_plumes.py first.")

    features = json.loads(GEOJSON_PATH.read_text(encoding="utf-8")).get("features", [])
    print(f"Loaded {len(features)} total plume features.")

    # Filter months to >= MIN_MONTH (2022-08)
    by_month: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in features:
        dt_str = feat["properties"].get("datetime", "")
        if len(dt_str) >= 7 and dt_str[:7] >= MIN_MONTH:
            by_month[dt_str[:7]].append(feat)
    months = sorted(by_month.keys())

    # Partition features for individual gas & sector assets
    by_gas: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    by_sector: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for feat in features:
        by_gas[feat["properties"]["gas"]].append(feat)
        by_sector[classify_sector(feat["properties"]["sector"])].append(feat)

    peak_nodes_meta: List[Tuple[str, str, str, str, bool]] = []  # (id, file, name, gui_subpath, enabled)

    # 1a. Individual Gas Type GLBs (log & linear)
    gas_log_ids: List[str] = []
    gas_lin_ids: List[str] = []
    for gas in sorted(GAS_COLORS.keys()):
        for sm in ("log", "linear"):
            fname = f"peak_gas_{gas}_{sm}.glb"
            if build_columns_glb(by_gas[gas], MODELS_DIR / fname, "gas", sm):
                nid = f"CM_Peak_Gas_{gas}_{sm}"
                peak_nodes_meta.append((nid, fname, f"{gas} ({sm})", "/Peak/Gas", sm == "log"))
                if sm == "log":
                    gas_log_ids.append(nid)
                else:
                    gas_lin_ids.append(nid)

    # 1b. Heatmap Rate GLB (unified, log)
    rate_ids: List[str] = []
    if build_columns_glb(features, MODELS_DIR / "peak_rate_log.glb", "rate", "log"):
        nid = "CM_Peak_rate_log"
        peak_nodes_meta.append((nid, "peak_rate_log.glb", "Heatmap Rate (log)", "/Peak", False))
        rate_ids.append(nid)

    # 1c. Individual IPCC Sector GLBs (log)
    sector_ids: List[str] = []
    for code, label, _ in SECTOR_DEFS:
        fname = f"peak_sector_{code}_log.glb"
        if build_columns_glb(by_sector[code], MODELS_DIR / fname, "sector", "log"):
            nid = f"CM_Peak_Sector_{code}_log"
            peak_nodes_meta.append((nid, fname, f"{code} {label} (log)", "/Peak/Sector", False))
            sector_ids.append(nid)

    # 2. Monthly temporal GLBs (starting from 2022-08)
    for ym in months:
        build_columns_glb(by_month[ym], MODELS_DIR / f"month_{ym}_gas_log.glb", "gas", "log")
    print(f"Built {len(peak_nodes_meta)} Peak GLBs and {len(months)} Monthly GLBs (>= {MIN_MONTH}).")

    mission_start = month_bounds(months[0])[0] if months else "2022-08-01T00:00:00"
    mission_end = month_bounds(months[-1])[1] if months else "2026-12-31T23:59:59"

    lua_lines = [
        "-- Auto-generated by pipeline/build_assets.py",
        'local earthAsset = asset.require("scene/solarsystem/planets/earth/globe")',
        'local GuiPath = "/Carbon Mapper"',
        "",
        "local PeakNodes = {",
    ]

    for nid, fname, label, sub, enabled in peak_nodes_meta:
        lua_lines.extend([
            "  {",
            f'    Identifier = "{nid}",',
            "    Parent = earthAsset.Earth.Identifier,",
            "    Renderable = {",
            '      Type = "RenderableModel",',
            f'      GeometryFile = asset.resource("models/{fname}"),',
            f"      Enabled = {'true' if enabled else 'false'},",
            "      Opacity = 0.5,",
            "      EnableFaceCulling = false,",
            "      PerformShading = false,",
            '      RenderBinMode = "PostDeferredTransparent"',
            "    },",
            f'    GUI = {{ Name = "{label}", Path = GuiPath .. "{sub}", Focusable = false }}',
            "  },",
        ])
    lua_lines.append("}\n")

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
            f'      Start = "{t_start}",',
            f'      End = "{t_end}"',
            "    },",
            "    Renderable = {",
            '      Type = "RenderableModel",',
            f'      GeometryFile = asset.resource("models/month_{ym}_gas_log.glb"),',
            "      Enabled = false,",
            "      Opacity = 0.5,",
            "      EnableFaceCulling = false,",
            "      PerformShading = false,",
            '      RenderBinMode = "PostDeferredTransparent"',
            "    },",
            f'    GUI = {{ Name = "Plumes {ym}", Path = GuiPath .. "/Timeline", Focusable = false }}',
            "  },",
        ])
    lua_lines.append("}\n")

    all_peak_ids = [nid for nid, *_ in peak_nodes_meta]
    all_month_ids = [f"CM_Month_{ym.replace('-', '_')}" for ym in months]

    def lua_list(ids: List[str]) -> str:
        return "{ " + ", ".join(f'"{i}"' for i in ids) + " }"

    def show_only_cmd(target_ids: List[str]) -> str:
        t_lua = lua_list(target_ids)
        return (
            f'local targets = {t_lua}; '
            f'local keep = {{}}; for _, id in ipairs(targets) do keep[id] = true end; '
            f'for _, id in ipairs({lua_list(all_peak_ids)}) do '
            f'openspace.setPropertyValueSingle("Scene." .. id .. ".Renderable.Enabled", keep[id] == true) end'
        )

    def set_group_cmd(ids: List[str], enabled: bool) -> str:
        val = "true" if enabled else "false"
        return (
            f'for _, id in ipairs({lua_list(ids)}) do '
            f'openspace.setPropertyValueSingle("Scene." .. id .. ".Renderable.Enabled", {val}) end'
        )

    hotspots = [
        ("Permian Basin", 32.004, -102.002, 250000),
        ("Turkmenistan", 39.25, 53.85, 300000),
        ("California Central Valley", 36.20, -119.50, 250000),
    ]

    lua_lines.extend([
        "local Actions = {",
        # External browser actions
        # "  {",
        # '    Identifier = "cm.open_portal",',
        # '    Name = "Open View in Carbon Mapper Portal (External Browser)",',
        # '    Command = [[',
        # '      local pos = openspace.globebrowsing.geoPositionForCamera()',
        # '      if not pos or not pos[1] or not pos[2] or not pos[3] then',
        # '        openspace.printWarning("Could not read camera geo position.")',
        # '        return',
        # '      end',
        # '      local lat, lon, alt = pos[1], pos[2], pos[3]',
        # '      local zoom = math.max(2, math.min(16, math.floor(18 - math.log(math.max(alt, 500) / 1000, 2))))',
        # '      local url = string.format("https://data.carbonmapper.org/#%.2f/%.5f/%.5f", zoom, lat, lon)',
        # '      openspace.printInfo("Opening: " .. url)',
        # '      os.execute(\'xdg-open "\' .. url .. \'" >/dev/null 2>&1 &\')',
        # '    ]],',
        # '    Documentation = "Opens the Carbon Mapper Data Portal in your external system browser at the current camera lat/lon and approximate zoom.",',
        # "    GuiPath = GuiPath,",
        # "    IsLocal = false",
        # "  },",
        # "  {",
        # '    Identifier = "cm.open_portal_test",',
        # '    Name = "Test: Open data.carbonmapper.org (External Browser)",',
        # '    Command = [[os.execute(\'xdg-open "https://data.carbonmapper.org/" >/dev/null 2>&1 &\')]],',
        # '    Documentation = "Test button that opens https://data.carbonmapper.org/ in your external system browser.",',
        # "    GuiPath = GuiPath,",
        # "    IsLocal = false",
        # "  },",
        # Unified Peak Actions
        "  {",
        '    Identifier = "cm.peak.hide_all",',
        '    Name = "Hide All Peak Plumes",',
        f'    Command = [[{set_group_cmd(all_peak_ids, False)}]],',
        '    Documentation = "Hides all Peak / All-Time plume column assets.",',
        '    GuiPath = GuiPath .. "/Peak",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_gas_log",',
        '    Name = "Show Peak: Gas Type (Log)",',
        f'    Command = [[{show_only_cmd(gas_log_ids)}]],',
        '    Documentation = "Shows individual CH4 and CO2 assets at 50% opacity on a log height scale (20 km min; ~180 km per order of magnitude). Colormap — CH4: Orange-Red, CO2: Cyan-Blue.",',
        '    GuiPath = GuiPath .. "/Peak",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_gas_linear",',
        '    Name = "Show Peak: Gas Type (Linear)",',
        f'    Command = [[{show_only_cmd(gas_lin_ids)}]],',
        '    Documentation = "Shows individual CH4 and CO2 assets at 50% opacity on a linear height scale (120 m per kg/hr, capped at 1,500 km). Colormap — CH4: Orange-Red, CO2: Cyan-Blue.",',
        '    GuiPath = GuiPath .. "/Peak",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_rate_log",',
        '    Name = "Show Peak: Heatmap Rate (Log)",',
        f'    Command = [[{show_only_cmd(rate_ids)}]],',
        '    Documentation = "Shows all plumes at 50% opacity on a log height scale colored by emission rate (kg/hr). Colormap — Yellow (~30 kg/hr) -> Orange -> Red -> Magenta (10,000+ kg/hr).",',
        '    GuiPath = GuiPath .. "/Peak",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.mode.peak_sector_log",',
        '    Name = "Show Peak: IPCC Sector (Log)",',
        f'    Command = [[{show_only_cmd(sector_ids)}]],',
        '    Documentation = "Shows individual IPCC sector assets at 50% opacity on a log height scale. Colormap — 1B2 Oil & Gas: Orange-Red, 1B1 Coal Mining: Purple, 4A Solid Waste: Green, 4D Wastewater: Teal, 3A Livestock/Ag: Yellow, Other: Gray.",',
        '    GuiPath = GuiPath .. "/Peak",',
        "    IsLocal = false",
        "  },",
        # Temporal Actions
        "  {",
        '    Identifier = "cm.timeline.show_all",',
        '    Name = "Show Temporal Plumes",',
        f'    Command = [[{set_group_cmd(all_month_ids, True)}]],',
        '    Documentation = "Enables all monthly TimeFrameInterval plume layers starting August 2022. Uses log height scale and Gas Type colormap — CH4: Orange-Red, CO2: Cyan-Blue.",',
        '    GuiPath = GuiPath .. "/Timeline",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.timeline.hide_all",',
        '    Name = "Hide Temporal Plumes",',
        f'    Command = [[{set_group_cmd(all_month_ids, False)}]],',
        '    Documentation = "Hides all monthly temporal plume layers.",',
        '    GuiPath = GuiPath .. "/Timeline",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.time.start",',
        '    Name = "Jump to Mission Start",',
        f'    Command = [[openspace.time.setTime("{mission_start}")]],',
        f'    Documentation = "Sets simulation time to the start of the timeline ({mission_start}).",',
        '    GuiPath = GuiPath .. "/Timeline",',
        "    IsLocal = false",
        "  },",
        "  {",
        '    Identifier = "cm.time.latest",',
        '    Name = "Jump to Latest Plume",',
        f'    Command = [[openspace.time.setTime("{mission_end}")]],',
        f'    Documentation = "Sets simulation time to the end of the latest plume month ({mission_end}).",',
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
            f'    Documentation = "Flies the camera directly to the {name} methane hotspot ({lat}, {lon}, {alt/1000:.0f} km altitude).",',
            '    GuiPath = GuiPath .. "/Hotspots",',
            "    IsLocal = false",
            "  },",
        ])

    lua_lines.extend([
        "}",
        "",
        "local function registerActions()",
        "  for _, action in ipairs(Actions) do openspace.action.registerAction(action) end",
        "end",
        "",
        "asset.onInitialize(function()",
        "  for _, n in ipairs(PeakNodes) do openspace.addSceneGraphNode(n) end",
        "  for _, n in ipairs(TemporalNodes) do openspace.addSceneGraphNode(n) end",
        "  registerActions()",
        "end)",
        "",
        "asset.onDeinitialize(function()",
        "  for i = #Actions, 1, -1 do openspace.action.removeAction(Actions[i]) end",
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
        '  Description = "Global 3D CH4/CO2 emission columns with individual Gas/Sector Peak assets and Monthly Temporal mode (>= Aug 2022) at 50% opacity.",',
        '  Author = "Carbon Mapper OpenSpace Pipeline",',
        '  URL = "https://carbonmapper.org",',
        '  License = "Carbon Mapper Data License"',
        "}",
        "",
    ])

    OUTPUT_ASSET_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_ASSET_PATH.write_text("\n".join(lua_lines), encoding="utf-8")
    print(f"Generated {OUTPUT_ASSET_PATH}")


if __name__ == "__main__":
    main()