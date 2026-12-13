import concurrent.futures
import gzip
import json
import os
import time
import urllib.request
from datetime import datetime, timedelta, timezone

import eccodes
import numpy as np

FORECAST_HOURS = list(range(3, 145, 3))
UA = "KadalodiMarineNav-Pipeline/3.0"

# Regional Grid: India & Northern Indian Ocean at 0.25 deg (~27 km)
REG_LAT_MIN, REG_LAT_MAX, REG_LAT_STEP = 6.0, 24.0, 0.25
REG_LON_MIN, REG_LON_MAX, REG_LON_STEP = 68.0, 92.0, 0.25

# Global Grid: Worldwide oceans & coasts at 2.0 deg (~220 km)
GLB_LAT_MIN, GLB_LAT_MAX, GLB_LAT_STEP = -84.0, 84.0, 2.0
GLB_LON_MIN, GLB_LON_MAX, GLB_LON_STEP = -180.0, 178.0, 2.0

# Base weights when all 3 models are available
BASE_WEIGHTS = {
    "ecmwf": 0.50,  # ECMWF IFS 0.1 deg (~9 km)
    "gdps": 0.30,   # Environment Canada CMC GDPS 0.15 deg (~15 km)
    "gfs": 0.20,    # NOAA GFS 0.25 deg (~27 km)
}


def http_get(url, byte_range=None, timeout=45):
    headers = {"User-Agent": UA}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def decode_grib_messages(raw_bytes):
    results = []
    offset = 0
    total = len(raw_bytes)
    while offset < total:
        idx_magic = raw_bytes.find(b"GRIB", offset)
        if idx_magic == -1:
            break
        gid = eccodes.codes_new_from_message(raw_bytes[idx_magic:])
        if gid is None:
            break
        try:
            short_name = eccodes.codes_get(gid, "shortName")
            ni = eccodes.codes_get(gid, "Ni")
            nj = eccodes.codes_get(gid, "Nj")
            j_scans_pos = int(eccodes.codes_get(gid, "jScansPositively"))
            lat_first = float(eccodes.codes_get(gid, "latitudeOfFirstGridPointInDegrees"))
            lat_last = float(eccodes.codes_get(gid, "latitudeOfLastGridPointInDegrees"))
            lon_first = float(eccodes.codes_get(gid, "longitudeOfFirstGridPointInDegrees"))
            msg_len = eccodes.codes_get(gid, "totalLength")
            vals = eccodes.codes_get_values(gid).reshape((nj, ni))

            # Ensure North-to-South orientation (row 0 = northernmost latitude)
            if j_scans_pos == 1 or lat_first < lat_last:
                vals = vals[::-1, :]
                lat_north = max(lat_first, lat_last)
            else:
                lat_north = lat_first

            results.append((short_name, lat_north, lon_first, vals))
            offset = idx_magic + msg_len
        finally:
            eccodes.codes_release(gid)
    return results


def sample_regular_latlon_grid(field_tuple, target_lats, target_lons):
    lat_north, lon_first, field_2d = field_tuple
    nj, ni = field_2d.shape
    dlat = 180.0 / (nj - 1)
    dlon = 360.0 / ni

    lat_grid, lon_grid = np.meshgrid(target_lats, target_lons, indexing="ij")
    fy = np.clip((lat_north - lat_grid) / dlat, 0.0, nj - 1.0001)
    y0 = np.floor(fy).astype(np.int32)
    y1 = np.minimum(y0 + 1, nj - 1)
    wy = fy - y0

    fx = np.mod(lon_grid - lon_first, 360.0) / dlon
    x0 = np.floor(fx).astype(np.int32) % ni
    x1 = (x0 + 1) % ni
    wx = fx - np.floor(fx)

    v00 = field_2d[y0, x0]
    v01 = field_2d[y0, x1]
    v10 = field_2d[y1, x0]
    v11 = field_2d[y1, x1]

    return (v00 * (1.0 - wx) + v01 * wx) * (1.0 - wy) + (v10 * (1.0 - wx) + v11 * wx) * wy


# ---------------------------------------------------------------------------
# MODEL 1: ECMWF IFS 0.1 deg (~9 km)
# ---------------------------------------------------------------------------
def find_latest_ecmwf_run():
    now = datetime.now(timezone.utc)
    for back_hours in range(6, 36, 6):
        cand = now - timedelta(hours=back_hours)
        cycle = 12 if cand.hour >= 12 else 0
        run_dt = cand.replace(hour=cycle, minute=0, second=0, microsecond=0)
        ymd = run_dt.strftime("%Y%m%d")
        hh = f"{cycle:02d}"
        stamp = run_dt.strftime("%Y%m%d%H0000")
        test_idx = f"https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{ymd}/{hh}z/ifs/0p1/oper/{stamp}-144h-oper-fc-sfc.index"
        try:
            http_get(test_idx, timeout=15)
            return run_dt
        except Exception:
            continue
    return None


def fetch_ecmwf_step(run_dt, fhour, prev_accum):
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    stamp = run_dt.strftime("%Y%m%d%H0000")
    base = f"https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com/{ymd}/{hh}z/ifs/0p1/oper/{stamp}-{fhour}h-oper-fc-sfc"
    idx_lines = http_get(base + ".index", timeout=25).decode("utf-8").strip().splitlines()

    wanted_params = {"10u", "10v", "10fg", "tp", "sf", "2t", "tcc", "ssrd"}
    ranges = []
    for line in idx_lines:
        meta = json.loads(line)
        if meta.get("param") in wanted_params:
            s = int(meta["_offset"])
            e = s + int(meta["_length"]) - 1
            ranges.append((s, e))

    if not ranges:
        return {}

    ranges.sort()
    merged = [ranges[0]]
    for s, e in ranges[1:]:
        ps, pe = merged[-1]
        if s <= pe + 65536:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    out = {}
    for s, e in merged:
        chunk = http_get(base + ".grib2", byte_range=(s, e), timeout=45)
        for short_name, lat_n, lon_f, arr in decode_grib_messages(chunk):
            if short_name == "10u":
                out["u10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "10v":
                out["v10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "10fg":
                out["gust"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "tp":
                prev_tp = prev_accum.get("tp", np.zeros_like(arr))
                out["rain"] = (lat_n, lon_f, np.maximum(0.0, (arr - prev_tp) * 1000.0 / 3.0))
                prev_accum["tp"] = arr
            elif short_name == "sf":
                prev_sf = prev_accum.get("sf", np.zeros_like(arr))
                snow_rate = np.maximum(0.0, (arr - prev_sf) * 1000.0 / 3.0)
                out["snow"] = (lat_n, lon_f, (snow_rate > 0.05).astype(np.float32))
                prev_accum["sf"] = arr
            elif short_name == "2t":
                out["temp"] = (lat_n, lon_f, arr - 273.15)
            elif short_name == "tcc":
                out["cloud"] = (lat_n, lon_f, np.clip(arr * 100.0, 0.0, 100.0))
            elif short_name == "ssrd":
                prev_ssrd = prev_accum.get("ssrd", np.zeros_like(arr))
                out["sun"] = (lat_n, lon_f, np.clip((arr - prev_ssrd) / (3.0 * 3600.0), 0.0, 1200.0))
                prev_accum["sun"] = arr
    return out


# ---------------------------------------------------------------------------
# MODEL 2: Environment Canada CMC GDPS 0.15 deg (~15 km)
# ---------------------------------------------------------------------------
def find_latest_gdps_run():
    now = datetime.now(timezone.utc)
    for back_hours in range(5, 36, 6):
        cand = now - timedelta(hours=back_hours)
        cycle = 12 if cand.hour >= 12 else 0
        run_dt = cand.replace(hour=cycle, minute=0, second=0, microsecond=0)
        ymd_h = run_dt.strftime("%Y%m%d%H")
        hh = f"{cycle:02d}"
        test_url = f"https://dd.weather.gc.ca/model_gem_global/15km/grib2/lat_lon/{hh}/144/CMC_glb_UGRD_TGL_10_latlon.15x.15_{ymd_h}_P144.grib2"
        try:
            req = urllib.request.Request(test_url, headers={"User-Agent": UA}, method="HEAD")
            with urllib.request.urlopen(req, timeout=15):
                return run_dt
        except Exception:
            continue
    return None


def fetch_gdps_step(run_dt, fhour, prev_accum):
    ymd_h = run_dt.strftime("%Y%m%d%H")
    hh = f"{run_dt.hour:02d}"
    fh = f"{fhour:03d}"
    base_dir = f"https://dd.weather.gc.ca/model_gem_global/15km/grib2/lat_lon/{hh}/{fh}"

    var_map = {
        "u10": "UGRD_TGL_10",
        "v10": "VGRD_TGL_10",
        "gust": "GUST_TGL_10",
        "rain": "APCP_SFC_0",
        "temp": "TMP_TGL_2",
        "cloud": "TCDC_SFC_0",
        "sun": "DSWRF_SFC_0",
    }

    def fetch_one(item):
        key, gname = item
        url = f"{base_dir}/CMC_glb_{gname}_latlon.15x.15_{ymd_h}_P{fh}.grib2"
        try:
            raw = http_get(url, timeout=25)
            msgs = decode_grib_messages(raw)
            return key, msgs[0] if msgs else None
        except Exception:
            return key, None

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=7) as pool:
        for key, msg in pool.map(fetch_one, var_map.items()):
            if msg is None:
                continue
            _, lat_n, lon_f, arr = msg
            if key in ("u10", "v10", "gust"):
                out[key] = (lat_n, lon_f, arr * 3.6)
            elif key == "rain":
                prev_apcp = prev_accum.get("apcp", np.zeros_like(arr))
                out["rain"] = (lat_n, lon_f, np.maximum(0.0, (arr - prev_apcp) / 3.0))
                prev_accum["apcp"] = arr
            elif key == "temp":
                out["temp"] = (lat_n, lon_f, arr - 273.15)
            elif key == "cloud":
                out["cloud"] = (lat_n, lon_f, np.clip(arr, 0.0, 100.0))
            elif key == "sun":
                prev_dsw = prev_accum.get("dswrf", np.zeros_like(arr))
                out["sun"] = (lat_n, lon_f, np.clip((arr - prev_dsw) / (3.0 * 3600.0), 0.0, 1200.0))
                prev_accum["dswrf"] = arr

    if "rain" in out and "temp" in out:
        lat_n, lon_f, r_arr = out["rain"]
        _, _, t_arr = out["temp"]
        out["snow"] = (lat_n, lon_f, ((r_arr > 0.05) & (t_arr <= 0.5)).astype(np.float32))
    return out


# ---------------------------------------------------------------------------
# MODEL 3: NOAA GFS 0.25 deg (~27 km)
# ---------------------------------------------------------------------------
def find_latest_gfs_run():
    now = datetime.now(timezone.utc)
    for back_hours in range(3, 25, 3):
        cand = now - timedelta(hours=back_hours)
        cycle = (cand.hour // 6) * 6
        run_dt = cand.replace(hour=cycle, minute=0, second=0, microsecond=0)
        ymd = run_dt.strftime("%Y%m%d")
        hh = f"{cycle:02d}"
        test_idx = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f144.idx"
        try:
            http_get(test_idx, timeout=15)
            return run_dt
        except Exception:
            continue
    return None


def fetch_gfs_step(run_dt, fhour):
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhour:03d}"
    idx_lines = http_get(base + ".idx", timeout=25).decode("utf-8").strip().splitlines()

    entries = []
    for line in idx_lines:
        parts = line.split(":")
        if len(parts) >= 6:
            entries.append((int(parts[1]), f"{parts[3]}:{parts[4]}"))

    wanted = {
        "UGRD:10 m above ground",
        "VGRD:10 m above ground",
        "GUST:surface",
        "PRATE:surface",
        "CSNOW:surface",
        "TMP:2 m above ground",
        "TCDC:entire atmosphere",
        "DSWRF:surface",
    }

    ranges = []
    for i, (start_b, key) in enumerate(entries):
        if key in wanted:
            end_b = entries[i + 1][0] - 1 if i + 1 < len(entries) else start_b + 2_000_000
            ranges.append((start_b, end_b))

    if not ranges:
        return {}

    ranges.sort()
    merged = [ranges[0]]
    for s, e in ranges[1:]:
        ps, pe = merged[-1]
        if s <= pe + 65536:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))

    out = {}
    for s, e in merged:
        chunk = http_get(base, byte_range=(s, e), timeout=40)
        for short_name, lat_n, lon_f, arr in decode_grib_messages(chunk):
            if short_name == "10u":
                out["u10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "10v":
                out["v10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "gust":
                out["gust"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "prate":
                out["rain"] = (lat_n, lon_f, np.maximum(0.0, arr * 3600.0))
            elif short_name == "csnow":
                out["snow"] = (lat_n, lon_f, (arr > 0.5).astype(np.float32))
            elif short_name == "2t":
                out["temp"] = (lat_n, lon_f, arr - 273.15)
            elif short_name == "tcc":
                out["cloud"] = (lat_n, lon_f, np.clip(arr, 0.0, 100.0))
            elif short_name == "dswrf":
                out["sun"] = (lat_n, lon_f, np.clip(arr, 0.0, 1200.0))
    return out


# ---------------------------------------------------------------------------
# DYNAMIC WEIGHT RE-BALANCING + CONFIDENCE SCORING
# ---------------------------------------------------------------------------
def build_single_model_step(fields, lats, lons):
    def get_arr(key, default_val=0.0):
        if key in fields:
            return sample_regular_latlon_grid(fields[key], lats, lons)
        return np.full((len(lats), len(lons)), default_val, dtype=np.float32)

    return {
        "u10": np.rint(get_arr("u10") * 10.0).astype(int).flatten().tolist(),
        "v10": np.rint(get_arr("v10") * 10.0).astype(int).flatten().tolist(),
        "gust": np.rint(get_arr("gust") * 10.0).astype(int).flatten().tolist(),
        "rain": np.rint(get_arr("rain") * 10.0).astype(int).flatten().tolist(),
        "snow": np.rint(get_arr("snow")).astype(int).flatten().tolist(),
        "temp": np.rint(get_arr("temp", 27.0) * 10.0).astype(int).flatten().tolist(),
        "cloud": np.rint(get_arr("cloud", 20.0)).astype(int).flatten().tolist(),
        "sun": np.rint(get_arr("sun", 0.0)).astype(int).flatten().tolist(),
    }


def build_blended_step(model_fields_dict, lats, lons):
    shape = (len(lats), len(lons))
    sampled = {}
    for m_name, fields in model_fields_dict.items():
        if not fields:
            continue
        sampled[m_name] = {
            k: sample_regular_latlon_grid(v, lats, lons) for k, v in fields.items()
        }

    def blend_key(key, default_val=0.0):
        avail = [(m, BASE_WEIGHTS[m], sampled[m][key]) for m in sampled if key in sampled[m]]
        if not avail:
            return np.full(shape, default_val, dtype=np.float32)
        total_w = sum(w for _, w, _ in avail)
        acc = np.zeros(shape, dtype=np.float32)
        for _, w, arr in avail:
            acc += (w / total_w) * arr
        return acc

    u10_arr = blend_key("u10", 0.0)
    v10_arr = blend_key("v10", 0.0)
    gust_arr = np.maximum(blend_key("gust", 0.0), np.hypot(u10_arr, v10_arr))
    rain_arr = blend_key("rain", 0.0)
    snow_arr = blend_key("snow", 0.0)
    temp_arr = blend_key("temp", 27.0)
    cloud_arr = blend_key("cloud", 20.0)
    sun_arr = blend_key("sun", 0.0)

    # Confidence Score (0-100): drops when models disagree or heavy overcast disrupts sea breeze
    spd_stack = [
        np.hypot(sampled[m]["u10"], sampled[m]["v10"])
        for m in sampled
        if "u10" in sampled[m] and "v10" in sampled[m]
    ]
    if len(spd_stack) >= 2:
        spread = np.max(spd_stack, axis=0) - np.min(spd_stack, axis=0)
    else:
        spread = np.full(shape, 4.0, dtype=np.float32)

    overcast_penalty = np.where(cloud_arr >= 80.0, (cloud_arr - 75.0) * 0.6, 0.0)
    conf_arr = np.clip(100.0 - (spread * 3.5) - overcast_penalty, 25.0, 100.0)

    return {
        "u10": np.rint(u10_arr * 10.0).astype(int).flatten().tolist(),
        "v10": np.rint(v10_arr * 10.0).astype(int).flatten().tolist(),
        "gust": np.rint(gust_arr * 10.0).astype(int).flatten().tolist(),
        "rain": np.rint(rain_arr * 10.0).astype(int).flatten().tolist(),
        "snow": np.rint(snow_arr).astype(int).flatten().tolist(),
        "temp": np.rint(temp_arr * 10.0).astype(int).flatten().tolist(),
        "cloud": np.rint(cloud_arr).astype(int).flatten().tolist(),
        "sun": np.rint(sun_arr).astype(int).flatten().tolist(),
        "conf": np.rint(conf_arr).astype(int).flatten().tolist(),
    }


def validate_and_compress(payload):
    raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if len(raw_bytes) < 400_000:
        raise RuntimeError(f"Validation failed: payload too small ({len(raw_bytes)} bytes)")
    if len(payload["timesUtc"]) != len(FORECAST_HOURS):
        raise RuntimeError("Validation failed: incomplete timestamps")
    for region_key in ("regional", "global"):
        steps = payload[region_key]["steps"]
        if len(steps) != len(FORECAST_HOURS):
            raise RuntimeError(f"Validation failed: missing steps in {region_key}")
        sample_u = np.array(steps[0]["u10"], dtype=np.float32) / 10.0
        sample_v = np.array(steps[0]["v10"], dtype=np.float32) / 10.0
        spd = np.hypot(sample_u, sample_v)
        if np.isnan(spd).any() or np.max(spd) > 250.0 or np.max(spd) < 5.0:
            raise RuntimeError(f"Validation failed: abnormal wind range in {region_key}")

    gz_bytes = gzip.compress(raw_bytes, compresslevel=6)
    if len(gz_bytes) > 24 * 1024 * 1024:
        raise RuntimeError(f"Validation failed: gzipped payload exceeds 25 MiB KV limit ({len(gz_bytes)} bytes)")
    return gz_bytes


def upload_kv_key(key_name, gz_bytes):
    account_id = os.environ["CF_ACCOUNT_ID"].strip()
    namespace_id = os.environ["CF_KV_NAMESPACE_ID"].strip()
    api_token = os.environ["CF_API_TOKEN"].strip()

    url = (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values/{key_name}"
    )
    req = urllib.request.Request(
        url,
        data=gz_bytes,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": "application/octet-stream",
            "User-Agent": UA,
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        if not result.get("success"):
            raise RuntimeError(f"Workers KV upload failed for {key_name}: {result}")
    print(f"Uploaded '{key_name}' ({len(gz_bytes) / (1024 * 1024):.2f} MB gzipped) to Cloudflare KV.")


def build_payload_envelope(model_label, times_utc, reg_lats, reg_lons, reg_steps, glb_lats, glb_lons, glb_steps):
    return {
        "schemaVersion": 2,
        "model": model_label,
        "generatedAtUtc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "timesUtc": times_utc,
        "regional": {
            "latMin": REG_LAT_MIN,
            "latStep": REG_LAT_STEP,
            "numLat": len(reg_lats),
            "lonMin": REG_LON_MIN,
            "lonStep": REG_LON_STEP,
            "numLng": len(reg_lons),
            "wrapsLongitude": False,
            "steps": reg_steps,
        },
        "global": {
            "latMin": GLB_LAT_MIN,
            "latStep": GLB_LAT_STEP,
            "numLat": len(glb_lats),
            "lonMin": GLB_LON_MIN,
            "lonStep": GLB_LON_STEP,
            "numLng": len(glb_lons),
            "wrapsLongitude": True,
            "steps": glb_steps,
        },
    }


def main():
    t0 = time.time()
    ecmwf_run = find_latest_ecmwf_run()
    gdps_run = find_latest_gdps_run()
    gfs_run = find_latest_gfs_run()

    if not ecmwf_run and not gdps_run and not gfs_run:
        raise RuntimeError("All 3 weather servers unavailable; aborting update safely.")

    active_models = []
    if ecmwf_run:
        active_models.append(f"ECMWF-9km ({ecmwf_run.strftime('%Hz')})")
    if gdps_run:
        active_models.append(f"GDPS-15km ({gdps_run.strftime('%Hz')})")
    if gfs_run:
        active_models.append(f"GFS-27km ({gfs_run.strftime('%Hz')})")

    base_run = ecmwf_run or gdps_run or gfs_run
    print(f"Active 3-Model Blend: {' + '.join(active_models)} | Base Cycle: {base_run.isoformat()}")

    reg_lats = np.arange(REG_LAT_MIN, REG_LAT_MAX + 1e-6, REG_LAT_STEP)
    reg_lons = np.arange(REG_LON_MIN, REG_LON_MAX + 1e-6, REG_LON_STEP)
    glb_lats = np.arange(GLB_LAT_MIN, GLB_LAT_MAX + 1e-6, GLB_LAT_STEP)
    glb_lons = np.arange(GLB_LON_MIN, GLB_LON_MAX + 1e-6, GLB_LON_STEP)

    times_utc = []
    blend_reg, blend_glb = [], []
    ecmwf_reg, ecmwf_glb = [], []
    gdps_reg, gdps_glb = [], []
    gfs_reg, gfs_glb = [], []

    ecmwf_accum, gdps_accum = {}, {}

    for fhour in FORECAST_HOURS:
        valid_dt = base_run + timedelta(hours=fhour)
        times_utc.append(valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))

        e_data, d_data, g_data = {}, {}, {}

        if ecmwf_run:
            e_off = int((valid_dt - ecmwf_run).total_seconds() // 3600)
            if 3 <= e_off <= 144 and e_off % 3 == 0:
                try:
                    e_data = fetch_ecmwf_step(ecmwf_run, e_off, ecmwf_accum)
                except Exception as exc:
                    print(f"Warning: ECMWF +{e_off}h skipped ({exc})")

        if gdps_run:
            d_off = int((valid_dt - gdps_run).total_seconds() // 3600)
            if 3 <= d_off <= 144 and d_off % 3 == 0:
                try:
                    d_data = fetch_gdps_step(gdps_run, d_off, gdps_accum)
                except Exception as exc:
                    print(f"Warning: GDPS +{d_off}h skipped ({exc})")

        if gfs_run:
            g_off = int((valid_dt - gfs_run).total_seconds() // 3600)
            if 3 <= g_off <= 144 and g_off % 3 == 0:
                try:
                    g_data = fetch_gfs_step(gfs_run, g_off)
                except Exception as exc:
                    print(f"Warning: GFS +{g_off}h skipped ({exc})")

        step_models = {"ecmwf": e_data, "gdps": d_data, "gfs": g_data}
        blend_reg.append(build_blended_step(step_models, reg_lats, reg_lons))
        blend_glb.append(build_blended_step(step_models, glb_lats, glb_lons))

        if ecmwf_run:
            ecmwf_reg.append(build_single_model_step(e_data, reg_lats, reg_lons))
            ecmwf_glb.append(build_single_model_step(e_data, glb_lats, glb_lons))
        if gdps_run:
            gdps_reg.append(build_single_model_step(d_data, reg_lats, reg_lons))
            gdps_glb.append(build_single_model_step(d_data, glb_lats, glb_lons))
        if gfs_run:
            gfs_reg.append(build_single_model_step(g_data, reg_lats, reg_lons))
            gfs_glb.append(build_single_model_step(g_data, glb_lats, glb_lons))

    outputs = {
        "global_wind_uv.json": build_payload_envelope(
            "Smart Blend: " + " + ".join(active_models),
            times_utc, reg_lats, reg_lons, blend_reg, glb_lats, glb_lons, blend_glb,
        )
    }
    if ecmwf_run:
        outputs["wind_ecmwf.json"] = build_payload_envelope(
            f"ECMWF IFS 9km ({ecmwf_run.strftime('%Hz')})",
            times_utc, reg_lats, reg_lons, ecmwf_reg, glb_lats, glb_lons, ecmwf_glb,
        )
    if gdps_run:
        outputs["wind_gdps.json"] = build_payload_envelope(
            f"CMC GDPS 15km ({gdps_run.strftime('%Hz')})",
            times_utc, reg_lats, reg_lons, gdps_reg, glb_lats, glb_lons, gdps_glb,
        )
    if gfs_run:
        outputs["wind_gfs.json"] = build_payload_envelope(
            f"NOAA GFS 27km ({gfs_run.strftime('%Hz')})",
            times_utc, reg_lats, reg_lons, gfs_reg, glb_lats, glb_lons, gfs_glb,
        )

    print(f"All models processed in {time.time() - t0:.1f}s. Validating & uploading...")

    for kv_key, payload_obj in outputs.items():
        gz_data = validate_and_compress(payload_obj)
        if os.environ.get("CF_ACCOUNT_ID"):
            upload_kv_key(kv_key, gz_data)
        else:
            out_path = f"/tmp/{kv_key}.gz"
            with open(out_path, "wb") as f:
                f.write(gz_data)
            print(f"Saved locally: {out_path} ({len(gz_data) / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
