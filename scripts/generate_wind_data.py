import json
import math
import os
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

# Target grids matching Kadalodi RegionalWindService constants
GLOBAL_LAT_MIN, GLOBAL_LAT_STEP, GLOBAL_NUM_LAT = -85.0, 2.5, 69   # -85.0 .. +85.0
GLOBAL_LON_MIN, GLOBAL_LON_STEP, GLOBAL_NUM_LON = -180.0, 2.5, 144 # -180.0 .. +177.5

REG_LAT_MIN, REG_LAT_STEP, REG_NUM_LAT = -10.0, 0.5, 85            # -10.0 .. +32.0
REG_LON_MIN, REG_LON_STEP, REG_NUM_LON = 45.0, 0.5, 121            # 45.0 .. 105.0

FORECAST_DAYS = 5
STEP_HOURS = 3


def fetch_batch(lats, lons, retries=3):
    lat_str = ",".join(f"{x:.2f}" for x in lats)
    lon_str = ",".join(f"{x:.2f}" for x in lons)
    payload = urllib.parse.urlencode({
        "latitude": lat_str,
        "longitude": lon_str,
        "hourly": "wind_speed_10m,wind_direction_10m",
        "wind_speed_unit": "kmh",
        "temporal_resolution": "hourly_3",
        "forecast_days": str(FORECAST_DAYS),
        "timezone": "UTC",
    }).encode("utf-8")

    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(
                OPEN_METEO_URL,
                data=payload,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                if resp.status == 200:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception as exc:
            print(f"Attempt {attempt}/{retries} failed: {exc}", file=sys.stderr)
            if attempt < retries:
                time.sleep(15 * attempt)
    raise RuntimeError("Failed to fetch batch from Open-Meteo after retries")


def speed_dir_to_uv(speed_kmh, dir_deg):
    if speed_kmh is None or dir_deg is None:
        return 0.0, 0.0
    rad = math.radians(float(dir_deg))
    spd = float(speed_kmh)
    # Meteorological convention: direction wind blows FROM -> U (east), V (north)
    u = -spd * math.sin(rad)
    v = -spd * math.cos(rad)
    return u, v


def bilinear_resample(
    src_u, src_v,
    src_lat_min, src_lat_step, src_nlat,
    src_lon_min, src_lon_step, src_nlon,
    dst_lat_min, dst_lat_step, dst_nlat,
    dst_lon_min, dst_lon_step, dst_nlon,
    wrap_lon=False,
):
    out_u = [0] * (dst_nlat * dst_nlon)
    out_v = [0] * (dst_nlat * dst_nlon)

    for r in range(dst_nlat):
        lat = dst_lat_min + r * dst_lat_step
        fy = (lat - src_lat_min) / src_lat_step
        y0 = max(0, min(src_nlat - 2, int(math.floor(fy))))
        y1 = y0 + 1
        wy = max(0.0, min(1.0, fy - y0))

        for c in range(dst_nlon):
            lon = dst_lon_min + c * dst_lon_step
            fx = (lon - src_lon_min) / src_lon_step
            if wrap_lon:
                x0 = int(math.floor(fx)) % src_nlon
                x1 = (x0 + 1) % src_nlon
                wx = fx - math.floor(fx)
            else:
                x0 = max(0, min(src_nlon - 2, int(math.floor(fx))))
                x1 = x0 + 1
                wx = max(0.0, min(1.0, fx - x0))

            i00 = y0 * src_nlon + x0
            i01 = y0 * src_nlon + x1
            i10 = y1 * src_nlon + x0
            i11 = y1 * src_nlon + x1

            u0 = src_u[i00] * (1.0 - wx) + src_u[i01] * wx
            u1 = src_u[i10] * (1.0 - wx) + src_u[i11] * wx
            u_val = u0 * (1.0 - wy) + u1 * wy

            v0 = src_v[i00] * (1.0 - wx) + src_v[i01] * wx
            v1 = src_v[i10] * (1.0 - wx) + src_v[i11] * wx
            v_val = v0 * (1.0 - wy) + v1 * wy

            idx = r * dst_nlon + c
            # Quantize to tenths of km/h (e.g., 142 => 14.2 km/h) for ultra-compact JSON
            out_u[idx] = int(round(u_val * 10.0))
            out_v[idx] = int(round(v_val * 10.0))

    return out_u, out_v


def main():
    # 1. Global grid sample: 18 lats (-85..+85, step 10) x 36 lons (-180..+170, step 10) = 648 pts
    g_src_lat_min, g_src_lat_step, g_src_nlat = -85.0, 10.0, 18
    g_src_lon_min, g_src_lon_step, g_src_nlon = -180.0, 10.0, 36
    g_lats, g_lons = [], []
    for r in range(g_src_nlat):
        for c in range(g_src_nlon):
            g_lats.append(g_src_lat_min + r * g_src_lat_step)
            g_lons.append(g_src_lon_min + c * g_src_lon_step)

    print(f"Fetching Global batch ({len(g_lats)} pts)...")
    g_raw = fetch_batch(g_lats, g_lons)
    time.sleep(3)

    # 2. Regional grid sample: 22 lats (-10..+32, step 2.0) x 25 lons (45..105, step 2.5) = 550 pts
    r_src_lat_min, r_src_lat_step, r_src_nlat = -10.0, 2.0, 22
    r_src_lon_min, r_src_lon_step, r_src_nlon = 45.0, 2.5, 25
    r_lats, r_lons = [], []
    for r in range(r_src_nlat):
        for c in range(r_src_nlon):
            r_lats.append(r_src_lat_min + r * r_src_lat_step)
            r_lons.append(r_src_lon_min + c * r_src_lon_step)

    print(f"Fetching Regional Indian Ocean batch ({len(r_lats)} pts)...")
    r_raw = fetch_batch(r_lats, r_lons)

    times_utc = g_raw[0]["hourly"]["time"]
    num_steps = len(times_utc)

    global_steps = []
    regional_steps = []

    for t in range(num_steps):
        g_u_src = [0.0] * len(g_raw)
        g_v_src = [0.0] * len(g_raw)
        for i, item in enumerate(g_raw):
            spds = item["hourly"]["wind_speed_10m"]
            dirs = item["hourly"]["wind_direction_10m"]
            u, v = speed_dir_to_uv(spds[t], dirs[t])
            g_u_src[i] = u
            g_v_src[i] = v

        gu, gv = bilinear_resample(
            g_u_src, g_v_src,
            g_src_lat_min, g_src_lat_step, g_src_nlat,
            g_src_lon_min, g_src_lon_step, g_src_nlon,
            GLOBAL_LAT_MIN, GLOBAL_LAT_STEP, GLOBAL_NUM_LAT,
            GLOBAL_LON_MIN, GLOBAL_LON_STEP, GLOBAL_NUM_LON,
            wrap_lon=True,
        )
        global_steps.append({"u10": gu, "v10": gv})

        r_u_src = [0.0] * len(r_raw)
        r_v_src = [0.0] * len(r_raw)
        for i, item in enumerate(r_raw):
            spds = item["hourly"]["wind_speed_10m"]
            dirs = item["hourly"]["wind_direction_10m"]
            u, v = speed_dir_to_uv(spds[t], dirs[t])
            r_u_src[i] = u
            r_v_src[i] = v

        ru, rv = bilinear_resample(
            r_u_src, r_v_src,
            r_src_lat_min, r_src_lat_step, r_src_nlat,
            r_src_lon_min, r_src_lon_step, r_src_nlon,
            REG_LAT_MIN, REG_LAT_STEP, REG_NUM_LAT,
            REG_LON_MIN, REG_LON_STEP, REG_NUM_LON,
            wrap_lon=False,
        )
        regional_steps.append({"u10": ru, "v10": rv})

    os.makedirs("public", exist_ok=True)
    out_doc = {
        "schema": "kadalodi-wind-uv-v2",
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "unit": "kmh_x10",
        "stepHours": STEP_HOURS,
        "timesUtc": times_utc,
        "global": {
            "latMin": GLOBAL_LAT_MIN,
            "latStep": GLOBAL_LAT_STEP,
            "numLat": GLOBAL_NUM_LAT,
            "lonMin": GLOBAL_LON_MIN,
            "lonStep": GLOBAL_LON_STEP,
            "numLng": GLOBAL_NUM_LON,
            "wrapsLongitude": True,
            "steps": global_steps,
        },
        "regional": {
            "latMin": REG_LAT_MIN,
            "latStep": REG_LAT_STEP,
            "numLat": REG_NUM_LAT,
            "lonMin": REG_LON_MIN,
            "lonStep": REG_LON_STEP,
            "numLng": REG_NUM_LON,
            "wrapsLongitude": False,
            "steps": regional_steps,
        },
    }

    out_path = os.path.join("public", "global_wind_uv.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out_doc, f, separators=(",", ":"), allow_nan=False)

    # Also write CORS headers file for Cloudflare Pages
    headers_path = os.path.join("public", "_headers")
    with open(headers_path, "w", encoding="utf-8") as f:
        f.write(
            "/global_wind_uv.json\n"
            "  Access-Control-Allow-Origin: *\n"
            "  Cache-Control: public, max-age=1800\n"
        )

    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Successfully generated {out_path} ({size_kb:.1f} KB, {num_steps} steps)")


if __name__ == "__main__":
    main()
