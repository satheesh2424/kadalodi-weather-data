import concurrent.futures
import json
import math
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

# 1. TRUE MULTI-PROVIDER REDUNDANT SOURCE CHAIN
# Primary & Secondary: Open-Meteo (NOAA GFS & DWD ICON)
# Tertiary Independent Backup: Norwegian Meteorological Institute (api.met.no - completely separate infrastructure)
OPEN_METEO_SERVERS = [
    ("NOAA GFS", "https://api.open-meteo.com/v1/gfs"),
    ("DWD ICON", "https://api.open-meteo.com/v1/dwd-icon"),
]

MET_NO_URL = "https://api.met.no/weatherapi/locationforecast/2.0/compact"
MET_NO_USER_AGENT = "KadalodiMarineNav/1.0 (https://github.com/satheesh2424/kadalodi-weather-data)"

# Target grids matching Kadalodi RegionalWindService constants
GLOBAL_LAT_MIN, GLOBAL_LAT_STEP, GLOBAL_NUM_LAT = -85.0, 2.5, 69   # 9,936 pts
GLOBAL_LON_MIN, GLOBAL_LON_STEP, GLOBAL_NUM_LON = -180.0, 2.5, 144

REG_LAT_MIN, REG_LAT_STEP, REG_NUM_LAT = -10.0, 0.5, 85            # 10,285 pts
REG_LON_MIN, REG_LON_STEP, REG_NUM_LON = 45.0, 0.5, 121

FORECAST_DAYS = 5
STEP_HOURS = 3
TARGET_STEPS = 40
MIN_REQUIRED_STEPS = 32
MIN_VALID_FILE_BYTES = 400 * 1024  # 400 KB minimum file size guard


def _post_open_meteo(base_url, payload_dict, timeout=45):
    encoded = urllib.parse.urlencode(payload_dict).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=encoded,
        headers={"Content-Type": "application/x-www-form-urlencoded"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status}")
        return json.loads(resp.read().decode("utf-8"))


def fetch_open_meteo_chunked(server_name, base_url, lats, lons, chunk_size=150, retries=2):
    all_items = []
    total_chunks = (len(lats) + chunk_size - 1) // chunk_size

    for chunk_idx in range(total_chunks):
        start = chunk_idx * chunk_size
        end = min(len(lats), start + chunk_size)
        c_lats = lats[start:end]
        c_lons = lons[start:end]

        base_params = {
            "latitude": ",".join(f"{x:.2f}" for x in c_lats),
            "longitude": ",".join(f"{x:.2f}" for x in c_lons),
            "hourly": "wind_speed_10m,wind_direction_10m",
            "wind_speed_unit": "kmh",
            "forecast_days": str(FORECAST_DAYS),
            "timezone": "UTC",
        }

        chunk_data = None
        for attempt in range(1, retries + 1):
            try:
                params_3h = dict(base_params, temporal_resolution="hourly_3")
                try:
                    data = _post_open_meteo(base_url, params_3h)
                except urllib.error.HTTPError as http_err:
                    if http_err.code == 400:
                        raw_1h = _post_open_meteo(base_url, base_params)
                        for item in raw_1h:
                            h = item["hourly"]
                            h["time"] = h["time"][::3]
                            h["wind_speed_10m"] = h["wind_speed_10m"][::3]
                            h["wind_direction_10m"] = h["wind_direction_10m"][::3]
                        data = raw_1h
                    else:
                        raise

                if isinstance(data, list) and len(data) == len(c_lats):
                    chunk_data = data
                    break
                raise RuntimeError(f"Unexpected chunk length from {server_name}")
            except urllib.error.HTTPError as http_err:
                if http_err.code == 429:
                    retry_after = http_err.headers.get("Retry-After")
                    wait_sec = int(retry_after) + 3 if (retry_after and retry_after.isdigit()) else 65
                    print(
                        f"[{server_name}] Chunk {chunk_idx+1}/{total_chunks} hit HTTP 429. "
                        f"Waiting {wait_sec}s for rate limit reset...",
                        file=sys.stderr,
                    )
                    if attempt < retries:
                        time.sleep(wait_sec)
                else:
                    print(f"[{server_name}] Chunk {chunk_idx+1} HTTP {http_err.code}", file=sys.stderr)
                    if attempt < retries:
                        time.sleep(10 * attempt)
            except Exception as exc:
                print(f"[{server_name}] Chunk {chunk_idx+1} attempt {attempt} failed: {exc}", file=sys.stderr)
                if attempt < retries:
                    time.sleep(10 * attempt)

        if chunk_data is None:
            raise RuntimeError(f"{server_name} failed on chunk {chunk_idx+1}/{total_chunks}")

        all_items.extend(chunk_data)
        if chunk_idx + 1 < total_chunks:
            time.sleep(2.5)

    return all_items


def _parse_iso_utc(ts_str):
    clean = ts_str.strip()
    if clean.endswith("Z"):
        clean = clean[:-1] + "+00:00"
    elif "+" not in clean[10:] and "-" not in clean[10:]:
        clean = clean + "+00:00"
    return datetime.fromisoformat(clean).astimezone(timezone.utc)


def fetch_met_norway_grid(lats, lons, target_dts):
    def fetch_one(idx_lat_lon):
        idx, lat, lon = idx_lat_lon
        url = f"{MET_NO_URL}?lat={lat:.2f}&lon={lon:.2f}"
        req = urllib.request.Request(url, headers={"User-Agent": MET_NO_USER_AGENT})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        ts_list = payload["properties"]["timeseries"]
        parsed_pts = []
        for entry in ts_list:
            dt = _parse_iso_utc(entry["time"])
            det = entry["data"]["instant"]["details"]
            spd_ms = det.get("wind_speed")
            deg = det.get("wind_from_direction")
            if spd_ms is not None and deg is not None:
                parsed_pts.append((dt.timestamp(), float(spd_ms) * 3.6, float(deg)))

        if not parsed_pts:
            raise RuntimeError(f"Empty MET Norway timeseries at ({lat}, {lon})")

        out_spds = []
        out_dirs = []
        for t_dt in target_dts:
            t_sec = t_dt.timestamp()
            # Find surrounding points for temporal interpolation
            prev_p = parsed_pts[0]
            next_p = parsed_pts[-1]
            for p in parsed_pts:
                if p[0] <= t_sec:
                    prev_p = p
                if p[0] >= t_sec:
                    next_p = p
                    break
            if next_p[0] <= prev_p[0]:
                out_spds.append(prev_p[1])
                out_dirs.append(prev_p[2])
            else:
                w = (t_sec - prev_p[0]) / (next_p[0] - prev_p[0])
                spd = prev_p[1] * (1.0 - w) + next_p[1] * w
                # Circular angle interpolation
                diff = ((next_p[2] - prev_p[2] + 540.0) % 360.0) - 180.0
                deg = (prev_p[2] + diff * w) % 360.0
                out_spds.append(spd)
                out_dirs.append(deg)

        return idx, {
            "hourly": {
                "time": [d.strftime("%Y-%m-%dT%H:%M") for d in target_dts],
                "wind_speed_10m": out_spds,
                "wind_direction_10m": out_dirs,
            }
        }

    results = [None] * len(lats)
    tasks = [(i, lats[i], lons[i]) for i in range(len(lats))]
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        for idx, item in pool.map(fetch_one, tasks):
            results[idx] = item
    return results


def speed_dir_to_uv_nullable(speed_kmh, dir_deg):
    if speed_kmh is None or dir_deg is None:
        return None
    try:
        spd = float(speed_kmh)
        deg = float(dir_deg)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(spd) and math.isfinite(deg)):
        return None
    if spd < 0.0 or spd > 300.0:
        return None
    rad = math.radians(deg)
    return (-spd * math.sin(rad), -spd * math.cos(rad))


# 2. TEMPORAL & SPATIAL INTERPOLATION
def build_interpolated_uv_series(raw_items, num_steps, n_lat, n_lon):
    num_pts = len(raw_items)
    grid = [[None] * num_pts for _ in range(num_steps)]

    for i, item in enumerate(raw_items):
        hourly = item.get("hourly") or {}
        spds = hourly.get("wind_speed_10m") or []
        dirs = hourly.get("wind_direction_10m") or []
        limit = min(num_steps, len(spds), len(dirs))
        for t in range(limit):
            grid[t][i] = speed_dir_to_uv_nullable(spds[t], dirs[t])

    interpolated_count = 0
    for i in range(num_pts):
        for t in range(num_steps):
            if grid[t][i] is not None:
                continue
            prev_t = next((p for p in range(t - 1, -1, -1) if grid[p][i] is not None), None)
            next_t = next((n for n in range(t + 1, num_steps) if grid[n][i] is not None), None)
            if prev_t is not None and next_t is not None:
                w = (t - prev_t) / float(next_t - prev_t)
                u0, v0 = grid[prev_t][i]
                u1, v1 = grid[next_t][i]
                grid[t][i] = (u0 * (1.0 - w) + u1 * w, v0 * (1.0 - w) + v1 * w)
                interpolated_count += 1
            elif prev_t is not None:
                grid[t][i] = grid[prev_t][i]
                interpolated_count += 1
            elif next_t is not None:
                grid[t][i] = grid[next_t][i]
                interpolated_count += 1

    for t in range(num_steps):
        for r in range(n_lat):
            for c in range(n_lon):
                idx = r * n_lon + c
                if grid[t][idx] is not None:
                    continue
                neighbors = []
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < n_lat and 0 <= nc < n_lon:
                        val = grid[t][nr * n_lon + nc]
                        if val is not None:
                            neighbors.append(val)
                if neighbors:
                    avg_u = sum(x[0] for x in neighbors) / len(neighbors)
                    avg_v = sum(x[1] for x in neighbors) / len(neighbors)
                    grid[t][idx] = (avg_u, avg_v)
                    interpolated_count += 1
                else:
                    raise RuntimeError(f"Unrecoverable missing wind block at step={t}, idx={idx}")

    if interpolated_count > 0:
        print(f"Repaired {interpolated_count} missing wind points via temporal/spatial interpolation.")
    return grid


def bilinear_resample(
    src_uv,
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

            u00, v00 = src_uv[y0 * src_nlon + x0]
            u01, v01 = src_uv[y0 * src_nlon + x1]
            u10, v10 = src_uv[y1 * src_nlon + x0]
            u11, v11 = src_uv[y1 * src_nlon + x1]

            u_val = (u00 * (1.0 - wx) + u01 * wx) * (1.0 - wy) + (u10 * (1.0 - wx) + u11 * wx) * wy
            v_val = (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy

            idx = r * dst_nlon + c
            out_u[idx] = int(round(u_val * 10.0))
            out_v[idx] = int(round(v_val * 10.0))

    return out_u, out_v


# 3. MULTI-STAGE VALIDATION + DATA QUALITY GUARD
def run_data_quality_guard(doc, staged_file_path):
    file_size = os.path.getsize(staged_file_path)
    if file_size < MIN_VALID_FILE_BYTES:
        raise RuntimeError(f"GUARD FAILED: Staged file too small ({file_size} bytes < {MIN_VALID_FILE_BYTES})")

    times = doc.get("timesUtc") or []
    if len(times) < MIN_REQUIRED_STEPS:
        raise RuntimeError(f"GUARD FAILED: Insufficient forecast steps ({len(times)} < {MIN_REQUIRED_STEPS})")

    g_steps = doc["global"]["steps"]
    r_steps = doc["regional"]["steps"]
    expected_g_len = GLOBAL_NUM_LAT * GLOBAL_NUM_LON
    expected_r_len = REG_NUM_LAT * REG_NUM_LON

    if len(g_steps) != len(times) or len(r_steps) != len(times):
        raise RuntimeError("GUARD FAILED: Step count mismatch between timesUtc and grid arrays")

    check_indices = [0, len(times) // 2, len(times) - 1]
    for t in check_indices:
        gu = g_steps[t]["u10"]
        gv = g_steps[t]["v10"]
        ru = r_steps[t]["u10"]
        rv = r_steps[t]["v10"]

        if len(gu) != expected_g_len or len(gv) != expected_g_len:
            raise RuntimeError(f"GUARD FAILED: Global grid corrupted at step {t}")
        if len(ru) != expected_r_len or len(rv) != expected_r_len:
            raise RuntimeError(f"GUARD FAILED: Regional grid corrupted at step {t}")

        zero_count = 0
        speed_sum = 0.0
        for idx in range(expected_g_len):
            spd = math.hypot(gu[idx] / 10.0, gv[idx] / 10.0)
            if not math.isfinite(spd) or spd > 250.0:
                raise RuntimeError(f"GUARD FAILED: Impossible global wind speed {spd:.1f} km/h at step {t}")
            if gu[idx] == 0 and gv[idx] == 0:
                zero_count += 1
            speed_sum += spd

        zero_ratio = zero_count / float(expected_g_len)
        mean_global_spd = speed_sum / float(expected_g_len)

        if zero_ratio > 0.25:
            raise RuntimeError(f"GUARD FAILED: Dead-ocean anomaly ({zero_ratio*100:.1f}% zero wind points)")
        if not (5.0 <= mean_global_spd <= 85.0):
            raise RuntimeError(f"GUARD FAILED: Abnormal global mean wind speed ({mean_global_spd:.1f} km/h)")

        reg_spd_sum = 0.0
        for idx in range(expected_r_len):
            spd = math.hypot(ru[idx] / 10.0, rv[idx] / 10.0)
            if not math.isfinite(spd) or spd > 250.0:
                raise RuntimeError(f"GUARD FAILED: Impossible regional wind speed {spd:.1f} km/h at step {t}")
            reg_spd_sum += spd
        mean_reg_spd = reg_spd_sum / float(expected_r_len)
        if not (3.0 <= mean_reg_spd <= 85.0):
            raise RuntimeError(f"GUARD FAILED: Abnormal regional mean wind speed ({mean_reg_spd:.1f} km/h)")

    print(
        f"Data Quality Guard PASSED: {file_size/1024:.1f} KB | "
        f"{len(times)} steps | Model={doc.get('model')}"
    )


def main():
    # Optimized source grids (579 points total) to stay well within Open-Meteo rate limits
    g_src_lat_min, g_src_lat_step, g_src_nlat = -85.0, 17.0, 11
    g_src_lon_min, g_src_lon_step, g_src_nlon = -180.0, 15.0, 24
    g_lats, g_lons = [], []
    for r in range(g_src_nlat):
        for c in range(g_src_nlon):
            g_lats.append(g_src_lat_min + r * g_src_lat_step)
            g_lons.append(g_src_lon_min + c * g_src_lon_step)

    r_src_lat_min, r_src_lat_step, r_src_nlat = -10.0, 3.0, 15
    r_src_lon_min, r_src_lon_step, r_src_nlon = 45.0, 3.0, 21
    r_lats, r_lons = [], []
    for r in range(r_src_nlat):
        for c in range(r_src_nlon):
            r_lats.append(r_src_lat_min + r * r_src_lat_step)
            r_lons.append(r_src_lon_min + c * r_src_lon_step)

    active_model = None
    g_raw = None
    r_raw = None

    # Attempt 1 & 2: Open-Meteo servers (NOAA GFS -> DWD ICON) with automatic 65s HTTP-429 backoff
    for server_name, base_url in OPEN_METEO_SERVERS:
        try:
            print(f"Trying weather server: {server_name} ({base_url})...")
            g_candidate = fetch_open_meteo_chunked(server_name, base_url, g_lats, g_lons)
            time.sleep(3)
            r_candidate = fetch_open_meteo_chunked(server_name, base_url, r_lats, r_lons)
            active_model = server_name
            g_raw = g_candidate
            r_raw = r_candidate
            print(f"Successfully fetched raw grids from {server_name}")
            break
        except Exception as exc:
            print(f"Server {server_name} unavailable: {exc}", file=sys.stderr)

    # Attempt 3: Completely independent Norwegian Meteorological Institute (MET Norway) fallback
    if active_model is None:
        try:
            print("Falling back to independent 3rd-party server: MET Norway (api.met.no)...")
            now_utc = datetime.now(timezone.utc)
            base_hour = (now_utc.hour // STEP_HOURS) * STEP_HOURS
            start_dt = now_utc.replace(hour=base_hour, minute=0, second=0, microsecond=0)
            target_dts = [start_dt + timedelta(hours=STEP_HOURS * k) for k in range(TARGET_STEPS)]

            g_src_lat_min, g_src_lat_step, g_src_nlat = -85.0, 34.0, 6
            g_src_lon_min, g_src_lon_step, g_src_nlon = -180.0, 30.0, 12
            g_lats = [g_src_lat_min + r * g_src_lat_step for r in range(g_src_nlat) for _ in range(g_src_nlon)]
            g_lons = [g_src_lon_min + c * g_src_lon_step for _ in range(g_src_nlat) for c in range(g_src_nlon)]

            r_src_lat_min, r_src_lat_step, r_src_nlat = -10.0, 6.0, 8
            r_src_lon_min, r_src_lon_step, r_src_nlon = 45.0, 6.0, 11
            r_lats = [r_src_lat_min + r * r_src_lat_step for r in range(r_src_nlat) for _ in range(r_src_nlon)]
            r_lons = [r_src_lon_min + c * r_src_lon_step for _ in range(r_src_nlat) for c in range(r_src_nlon)]

            g_raw = fetch_met_norway_grid(g_lats, g_lons, target_dts)
            r_raw = fetch_met_norway_grid(r_lats, r_lons, target_dts)
            active_model = "MET Norway"
            print("Successfully fetched raw grids from MET Norway (api.met.no)")
        except Exception as met_exc:
            print(f"MET Norway fallback also failed: {met_exc}", file=sys.stderr)

    if active_model is None or g_raw is None or r_raw is None:
        print("CRITICAL: All weather providers failed. Preserving last known good JSON.", file=sys.stderr)
        sys.exit(1)

    times_utc = g_raw[0]["hourly"]["time"]
    num_steps = len(times_utc)

    g_uv_series = build_interpolated_uv_series(g_raw, num_steps, g_src_nlat, g_src_nlon)
    r_uv_series = build_interpolated_uv_series(r_raw, num_steps, r_src_nlat, r_src_nlon)

    global_steps = []
    regional_steps = []

    for t in range(num_steps):
        gu, gv = bilinear_resample(
            g_uv_series[t],
            g_src_lat_min, g_src_lat_step, g_src_nlat,
            g_src_lon_min, g_src_lon_step, g_src_nlon,
            GLOBAL_LAT_MIN, GLOBAL_LAT_STEP, GLOBAL_NUM_LAT,
            GLOBAL_LON_MIN, GLOBAL_LON_STEP, GLOBAL_NUM_LON,
            wrap_lon=True,
        )
        global_steps.append({"u10": gu, "v10": gv})

        ru, rv = bilinear_resample(
            r_uv_series[t],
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
        "model": active_model,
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

    # 4. STAGING & ATOMIC SWITCH
    tmp_path = os.path.join("public", "global_wind_uv.json.tmp")
    final_path = os.path.join("public", "global_wind_uv.json")

    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(out_doc, f, separators=(",", ":"), allow_nan=False)

        with open(tmp_path, "r", encoding="utf-8") as f:
            reloaded_doc = json.load(f)

        run_data_quality_guard(reloaded_doc, tmp_path)
        os.replace(tmp_path, final_path)
        print(f"Atomic switch completed: {final_path} is now live.")
    except Exception as guard_exc:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        print(f"ABORTED DEPLOYMENT: {guard_exc}", file=sys.stderr)
        sys.exit(1)

    headers_path = os.path.join("public", "_headers")
    with open(headers_path, "w", encoding="utf-8") as f:
        f.write(
            "/global_wind_uv.json\n"
            "  Access-Control-Allow-Origin: *\n"
            "  Cache-Control: public, max-age=1800\n"
        )


if __name__ == "__main__":
    main()
