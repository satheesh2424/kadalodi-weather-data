import concurrent.futures
import gzip
import hashlib
import json
import os
import random
import re
import struct
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import numpy as np

try:
    import eccodes
except ImportError:  # Allow importing pure KWB3 encoder/benchmark helpers without eccodes
    eccodes = None

FORECAST_HOURS = list(range(3, 145, 3))
STEP_HOURS = 3
D1_STEP_COUNT = 8   # First 24h (indices 0..7)
D2_STEP_COUNT = 40  # Days 2-6 (indices 8..47)
REG_STEP_COUNT = len(FORECAST_HOURS)  # 48
MIN_FETCHED_D1_STEPS = 6    # Require >= 6/8 real non-None steps before frame copying
MIN_FETCHED_D2_STEPS = 24   # Require >= 24/40 real non-None steps before frame copying
MIN_FETCHED_REG_STEPS = 29  # Require >= 29/48 real non-None steps before frame copying
MAX_BASE_CYCLE_LAG_HOURS = 18
UA = "KadalodiMarineNav-Pipeline/4.0"

# Regional Grid: India & Northern Indian Ocean at 0.25 deg (~27 km)
REG_LAT_MIN, REG_LAT_MAX, REG_LAT_STEP = 6.0, 24.0, 0.25
REG_LON_MIN, REG_LON_MAX, REG_LON_STEP = 68.0, 92.0, 0.25

# Global Grid: Worldwide oceans & coasts at 2.0 deg (~220 km)
GLB_LAT_MIN, GLB_LAT_MAX, GLB_LAT_STEP = -84.0, 84.0, 2.0
GLB_LON_MIN, GLB_LON_MAX, GLB_LON_STEP = -180.0, 178.0, 2.0

# KWB3 binary format constants
KWB3_MAGIC = b"KWB3"
KWB3_VERSION = 3
KWB3_FLAG_HAS_CONF = 1 << 0
KWB3_FLAG_WRAPS_LON = 1 << 1
KWB3_FLAG_DELTA_BYTE_SHUFFLE = 1 << 2
KWB3_HEADER_STRUCT = struct.Struct("<4sBBHffHffHHHq")
KWB3_LEN_STRUCT = struct.Struct("<H")
# Fields: int16 LE (x10, -32768=NaN) for u10,v10,gust,rain,temp;
#         uint8 (255=NaN) for snow,cloud;
#         int16 LE (x1, -32768=NaN) for sun (0..1200 W/m2 exceeds uint8!);
#         optional uint8 (255=NaN) for conf when hasConf == 1.
KWB3_INT16_FIELDS = ("u10", "v10", "gust", "rain", "temp")
KWB3_UINT8_FIELDS = ("snow", "cloud")

# Base weights when all 3 models are available
BASE_WEIGHTS = {
    "ecmwf": 0.50,  # ECMWF IFS 0.1 deg (~9 km)
    "gdps": 0.30,   # Environment Canada CMC GDPS 0.15 deg (~15 km)
    "gfs": 0.20,    # NOAA GFS 0.25 deg (~27 km)
}


def http_get(url, byte_range=None, timeout=45, retries=4, pace=0.12):
    headers = {"User-Agent": UA}
    if byte_range:
        headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"

    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = resp.read()
            if pace > 0:
                time.sleep(pace)
            return data
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code == 404:
                raise
            if exc.code in (429, 500, 502, 503, 504) and attempt < retries - 1:
                sleep_s = (1.5 * (2 ** attempt)) + random.uniform(0.1, 0.6)
                time.sleep(sleep_s)
                continue
            raise
        except Exception as exc:
            last_err = exc
            if attempt < retries - 1:
                sleep_s = (1.5 * (2 ** attempt)) + random.uniform(0.1, 0.6)
                time.sleep(sleep_s)
                continue
            raise
    raise last_err


def decode_grib_messages(raw_bytes):
    if eccodes is None:
        raise RuntimeError("eccodes is required to decode GRIB2 messages")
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
ECMWF_BASES = (
    "https://data.ecmwf.int/forecasts",
    "https://ecmwf-forecasts.s3.eu-central-1.amazonaws.com",
)


def _ecmwf_get(rel_path, byte_range=None, timeout=45, retries=3, pace=0.15, preferred_base=None):
    bases = list(ECMWF_BASES)
    if preferred_base in bases:
        bases.remove(preferred_base)
        bases.insert(0, preferred_base)
    last_err = None
    for base_url in bases:
        url = f"{base_url}/{rel_path}"
        try:
            data = http_get(url, byte_range=byte_range, timeout=timeout, retries=retries, pace=pace)
            return data, base_url
        except Exception as exc:
            last_err = exc
            if base_url != bases[-1]:
                print(f"ECMWF fallback from {base_url} for {rel_path}: {exc}", flush=True)
            continue
    raise last_err


def find_latest_ecmwf_run():
    now = datetime.now(timezone.utc)
    seen = set()
    for back_hours in range(7, 37, 6):
        cand = now - timedelta(hours=back_hours)
        cycle = 12 if cand.hour >= 12 else 0
        run_dt = cand.replace(hour=cycle, minute=0, second=0, microsecond=0)
        if run_dt in seen:
            continue
        seen.add(run_dt)
        ymd = run_dt.strftime("%Y%m%d")
        hh = f"{cycle:02d}"
        stamp = run_dt.strftime("%Y%m%d%H0000")
        test_rel = f"{ymd}/{hh}z/ifs/0p1/oper/{stamp}-144h-oper-fc-sfc.index"
        try:
            _, used_base = _ecmwf_get(test_rel, timeout=20, retries=3, pace=0.3)
            print(f"ECMWF probe {ymd}/{hh}z via {used_base} -> OK", flush=True)
            return run_dt
        except Exception as exc:
            print(f"ECMWF probe {ymd}/{hh}z failed: {exc}", flush=True)
            continue
    return None


def fetch_ecmwf_step(run_dt, fhour, prev_accum):
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    stamp = run_dt.strftime("%Y%m%d%H0000")
    rel_base = f"{ymd}/{hh}z/ifs/0p1/oper/{stamp}-{fhour}h-oper-fc-sfc"
    idx_raw, used_base = _ecmwf_get(rel_base + ".index", timeout=25, retries=3, pace=0.12)
    idx_lines = idx_raw.decode("utf-8").strip().splitlines()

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
        chunk, used_base = _ecmwf_get(
            rel_base + ".grib2",
            byte_range=(s, e),
            timeout=45,
            retries=3,
            pace=0.15,
            preferred_base=used_base,
        )
        for short_name, lat_n, lon_f, arr in decode_grib_messages(chunk):
            if short_name == "10u":
                out["u10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "10v":
                out["v10"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "10fg":
                out["gust"] = (lat_n, lon_f, arr * 3.6)
            elif short_name == "tp":
                prev_tp, prev_h = prev_accum.get("tp", (np.zeros_like(arr), 0))
                dt_h = max(3.0, float(fhour - prev_h))
                out["rain"] = (lat_n, lon_f, np.maximum(0.0, (arr - prev_tp) * 1000.0 / dt_h))
                prev_accum["tp"] = (arr, fhour)
            elif short_name == "sf":
                prev_sf, prev_h = prev_accum.get("sf", (np.zeros_like(arr), 0))
                dt_h = max(3.0, float(fhour - prev_h))
                snow_rate = np.maximum(0.0, (arr - prev_sf) * 1000.0 / dt_h)
                out["snow"] = (lat_n, lon_f, (snow_rate > 0.05).astype(np.float32))
                prev_accum["sf"] = (arr, fhour)
            elif short_name == "2t":
                out["temp"] = (lat_n, lon_f, arr - 273.15)
            elif short_name == "tcc":
                out["cloud"] = (lat_n, lon_f, np.clip(arr * 100.0, 0.0, 100.0))
            elif short_name == "ssrd":
                prev_ssrd, prev_h = prev_accum.get("ssrd", (np.zeros_like(arr), 0))
                dt_h = max(3.0, float(fhour - prev_h))
                out["sun"] = (lat_n, lon_f, np.clip((arr - prev_ssrd) / (dt_h * 3600.0), 0.0, 1200.0))
                prev_accum["ssrd"] = (arr, fhour)
    return out


# ---------------------------------------------------------------------------
# MODEL 2: Environment Canada CMC GDPS 0.15 deg (~15 km) - 2026 Datamart
# ---------------------------------------------------------------------------
def find_latest_gdps_run():
    now = datetime.now(timezone.utc)
    for days_back in (0, 1):
        day_dt = now - timedelta(days=days_back)
        ymd = day_dt.strftime("%Y%m%d")
        for hh in ("12", "00"):
            cand_dt = day_dt.replace(hour=int(hh), minute=0, second=0, microsecond=0)
            if cand_dt > now:
                continue
            dir_url = f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_gdps/15km/{hh}/144/"
            try:
                html = http_get(dir_url, timeout=15, retries=2, pace=0.05).decode("utf-8", errors="ignore")
                matches = re.findall(r'(\d{8}T' + hh + r'Z)_MSC_GDPS_[^"\']+_LatLon0\.15_PT144H\.grib2', html)
                if matches:
                    latest_stamp = sorted(set(matches))[-1]
                    run_dt = datetime.strptime(latest_stamp, "%Y%m%dT%HZ").replace(tzinfo=timezone.utc)
                    print(f"GDPS probe {ymd}/{hh}z via WXO-DD -> OK ({latest_stamp})", flush=True)
                    return run_dt, latest_stamp
                print(f"GDPS probe {ymd}/{hh}z via WXO-DD -> no PT144H files", flush=True)
            except Exception as exc:
                print(f"GDPS probe {ymd}/{hh}z via WXO-DD failed: {exc}", flush=True)
                continue
    for hh in ("12", "00"):
        dir_url = f"https://dd.weather.gc.ca/today/model_gdps/15km/{hh}/144/"
        try:
            html = http_get(dir_url, timeout=15, retries=2, pace=0.05).decode("utf-8", errors="ignore")
            matches = re.findall(r'(\d{8}T' + hh + r'Z)_MSC_GDPS_[^"\']+_LatLon0\.15_PT144H\.grib2', html)
            if matches:
                latest_stamp = sorted(set(matches))[-1]
                run_dt = datetime.strptime(latest_stamp, "%Y%m%dT%HZ").replace(tzinfo=timezone.utc)
                print(f"GDPS probe today/{hh}z -> OK ({latest_stamp})", flush=True)
                return run_dt, latest_stamp
        except Exception as exc:
            print(f"GDPS probe today/{hh}z failed: {exc}", flush=True)
            continue
    return None, None


def fetch_gdps_step(run_dt, stamp_str, fhour, prev_accum):
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    fh = f"{fhour:03d}"
    base_dir = None
    all_files = set()
    got_200 = False
    last_err = None
    for cand_dir in (
        f"https://dd.weather.gc.ca/{ymd}/WXO-DD/model_gdps/15km/{hh}/{fh}/",
        f"https://dd.weather.gc.ca/today/model_gdps/15km/{hh}/{fh}/",
    ):
        try:
            html = http_get(cand_dir, timeout=20, retries=3, pace=0.05).decode("utf-8", errors="ignore")
            got_200 = True
            found = set(re.findall(rf'({re.escape(stamp_str)}_MSC_GDPS_[^"\']+_LatLon0\.15_PT{fh}H\.grib2)', html))
            if found:
                base_dir = cand_dir
                all_files = found
                break
        except Exception as exc:
            last_err = exc
            continue
    if not all_files:
        if not got_200 and last_err is not None:
            raise last_err
        return {}

    patterns = {
        "u10": re.compile(r"_(WindU|UGRD)_(AGL-10m|TGL_10)_", re.I),
        "v10": re.compile(r"_(WindV|VGRD)_(AGL-10m|TGL_10)_", re.I),
        "gust": re.compile(r"_(WindGust|GUST)_(AGL-10m|TGL_10|Sfc)_", re.I),
        "rain": re.compile(r"_(Precip-Accum|APCP)_(Sfc|SFC_0)_", re.I),
        "temp": re.compile(r"_(AirTemp|TMP)_(AGL-2m|TGL_2)_", re.I),
        "cloud": re.compile(r"_(CloudCover|TCDC)_(Sfc|SFC_0|Atmosphere)_", re.I),
        "sun": re.compile(r"_(ShortWaveRad|DSWRF)_(Sfc|SFC_0)_", re.I),
    }

    selected = {}
    for fname in all_files:
        for key, pat in patterns.items():
            if key not in selected and pat.search(fname):
                selected[key] = base_dir + fname

    def fetch_one(item):
        key, url = item
        try:
            raw = http_get(url, timeout=25, retries=3, pace=0.05)
            msgs = decode_grib_messages(raw)
            return key, msgs[0] if msgs else None
        except Exception:
            return key, None

    out = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for key, msg in pool.map(fetch_one, selected.items()):
            if msg is None:
                continue
            _, lat_n, lon_f, arr = msg
            if key in ("u10", "v10", "gust"):
                out[key] = (lat_n, lon_f, arr * 3.6)
            elif key == "rain":
                prev_apcp, prev_h = prev_accum.get("apcp", (np.zeros_like(arr), 0))
                dt_h = max(3.0, float(fhour - prev_h))
                out["rain"] = (lat_n, lon_f, np.maximum(0.0, (arr - prev_apcp) / dt_h))
                prev_accum["apcp"] = (arr, fhour)
            elif key == "temp":
                out["temp"] = (lat_n, lon_f, arr - 273.15)
            elif key == "cloud":
                out["cloud"] = (lat_n, lon_f, np.clip(arr, 0.0, 100.0))
            elif key == "sun":
                prev_dsw, prev_h = prev_accum.get("dswrf", (np.zeros_like(arr), 0))
                dt_h = max(3.0, float(fhour - prev_h))
                out["sun"] = (lat_n, lon_f, np.clip((arr - prev_dsw) / (dt_h * 3600.0), 0.0, 1200.0))
                prev_accum["dswrf"] = (arr, fhour)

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
            http_get(test_idx, timeout=15, retries=2, pace=0.05)
            return run_dt
        except Exception:
            continue
    return None


def fetch_gfs_step(run_dt, fhour):
    ymd = run_dt.strftime("%Y%m%d")
    hh = f"{run_dt.hour:02d}"
    base = f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{ymd}/{hh}/atmos/gfs.t{hh}z.pgrb2.0p25.f{fhour:03d}"
    idx_lines = http_get(base + ".idx", timeout=25, retries=4, pace=0.08).decode("utf-8").strip().splitlines()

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
        chunk = http_get(base, byte_range=(s, e), timeout=40, retries=4, pace=0.08)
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
# QUANTIZATION HELPERS (lossless int16 LE / uint8 with NaN sentinels)
# ---------------------------------------------------------------------------
def _quantize_int16(values, scale=1.0, min_val=-32767, max_val=32767):
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, -32768, dtype="<i2")
    finite = np.isfinite(arr)
    if np.any(finite):
        scaled = np.rint(arr[finite] * scale)
        out[finite] = np.clip(scaled, min_val, max_val).astype("<i2")
    return out.ravel()


def _quantize_uint8(values, max_val=254):
    arr = np.asarray(values, dtype=np.float64)
    out = np.full(arr.shape, 255, dtype=np.uint8)
    finite = np.isfinite(arr)
    if np.any(finite):
        rounded = np.rint(arr[finite])
        out[finite] = np.clip(rounded, 0, max_val).astype(np.uint8)
    return out.ravel()


# ---------------------------------------------------------------------------
# DYNAMIC WEIGHT RE-BALANCING + CONFIDENCE SCORING
# ---------------------------------------------------------------------------
def build_single_model_step(fields, lats, lons, fallback_step=None):
    if ("u10" not in fields or "v10" not in fields) and fallback_step is not None:
        return fallback_step

    def get_arr(key, default_val=0.0):
        if key in fields:
            return sample_regular_latlon_grid(fields[key], lats, lons)
        return np.full((len(lats), len(lons)), default_val, dtype=np.float32)

    return {
        "u10": _quantize_int16(get_arr("u10"), scale=10.0),
        "v10": _quantize_int16(get_arr("v10"), scale=10.0),
        "gust": _quantize_int16(get_arr("gust"), scale=10.0),
        "rain": _quantize_int16(get_arr("rain"), scale=10.0),
        "temp": _quantize_int16(get_arr("temp", 27.0), scale=10.0),
        "snow": _quantize_uint8(get_arr("snow")),
        "cloud": _quantize_uint8(get_arr("cloud", 20.0)),
        "sun": _quantize_int16(get_arr("sun", 0.0), scale=1.0, min_val=0, max_val=32767),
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
    raw_snow = blend_key("snow", 0.0)
    snow_arr = np.where(
        np.isfinite(raw_snow),
        (raw_snow >= (0.5 - 1e-6)).astype(np.float32),
        np.nan,
    )
    temp_arr = blend_key("temp", 27.0)
    cloud_arr = blend_key("cloud", 20.0)
    sun_arr = blend_key("sun", 0.0)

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
        "u10": _quantize_int16(u10_arr, scale=10.0),
        "v10": _quantize_int16(v10_arr, scale=10.0),
        "gust": _quantize_int16(gust_arr, scale=10.0),
        "rain": _quantize_int16(rain_arr, scale=10.0),
        "temp": _quantize_int16(temp_arr, scale=10.0),
        "snow": _quantize_uint8(snow_arr),
        "cloud": _quantize_uint8(cloud_arr),
        "sun": _quantize_int16(sun_arr, scale=1.0, min_val=0, max_val=32767),
        "conf": _quantize_uint8(conf_arr),
    }


# ---------------------------------------------------------------------------
# COMPACT BINARY KWB3 ENCODER & DECODER (lossless round-trip)
# ---------------------------------------------------------------------------
def _delta_byte_shuffle_i16(arr_i16):
    u16 = np.ascontiguousarray(arr_i16, dtype="<i2").view("<u2").ravel()
    if u16.size == 0:
        return b""
    d = np.empty_like(u16)
    d[0] = u16[0]
    if u16.size > 1:
        d[1:] = (u16[1:] - u16[:-1]) & np.uint16(0xFFFF)
    lo = (d & np.uint16(0xFF)).astype(np.uint8)
    hi = ((d >> np.uint16(8)) & np.uint16(0xFF)).astype(np.uint8)
    return lo.tobytes() + hi.tobytes()


def _delta_shuffle_u8(arr_u8):
    b = np.ascontiguousarray(arr_u8, dtype=np.uint8).ravel()
    if b.size == 0:
        return b""
    d = np.empty_like(b)
    d[0] = b[0]
    if b.size > 1:
        d[1:] = (b[1:].astype(np.int16) - b[:-1].astype(np.int16)).astype(np.uint8)
    return d.tobytes()


def _pack_kwb3_header(
    lat_min,
    lat_step,
    num_lat,
    lon_min,
    lon_step,
    num_lng,
    num_steps,
    step_hours,
    first_step_epoch_sec,
    model_label,
    generated_at_utc,
    flags,
):
    model_bytes = model_label.encode("utf-8")
    gen_bytes = generated_at_utc.encode("utf-8")
    fixed = KWB3_HEADER_STRUCT.pack(
        KWB3_MAGIC,
        KWB3_VERSION,
        flags,
        0,  # reserved
        float(lat_min),
        float(lat_step),
        int(num_lat),
        float(lon_min),
        float(lon_step),
        int(num_lng),
        int(num_steps),
        int(step_hours),
        int(first_step_epoch_sec),
    )
    return (
        fixed
        + KWB3_LEN_STRUCT.pack(len(model_bytes))
        + model_bytes
        + KWB3_LEN_STRUCT.pack(len(gen_bytes))
        + gen_bytes
    )


def _as_i16_array(values, expected_len):
    arr = np.asarray(values, dtype="<i2").ravel()
    if arr.size != expected_len:
        raise ValueError(f"Expected {expected_len} int16 elements, got {arr.size}")
    return arr


def _as_u8_array(values, expected_len):
    arr = np.asarray(values, dtype=np.uint8).ravel()
    if arr.size != expected_len:
        raise ValueError(f"Expected {expected_len} uint8 elements, got {arr.size}")
    return arr


def validate_chunk_steps(steps, expected_steps, label):
    if len(steps) != expected_steps:
        raise RuntimeError(f"[{label}] expected {expected_steps} steps, got {len(steps)}")
    valid_steps = 0
    for idx, st in enumerate(steps):
        u_arr = np.asarray(st["u10"], dtype="<i2")
        v_arr = np.asarray(st["v10"], dtype="<i2")
        if np.any(u_arr == -32768) or np.any(v_arr == -32768):
            raise RuntimeError(f"[{label}] NaN sentinel in wind step {idx}")
        spd = np.hypot(u_arr.astype(np.float32) / 10.0, v_arr.astype(np.float32) / 10.0)
        if np.isnan(spd).any() or np.max(spd) > 250.0:
            raise RuntimeError(f"[{label}] invalid wind spike/NaN in step {idx}")
        if np.max(spd) >= 5.0:
            valid_steps += 1
    min_valid = max(1, expected_steps // 2)
    if valid_steps < min_valid:
        raise RuntimeError(f"[{label}] too many empty wind steps ({valid_steps}/{expected_steps})")


def encode_kwb3_gzip(
    *,
    lat_min,
    lat_step,
    num_lat,
    lon_min,
    lon_step,
    num_lng,
    steps,
    step_hours,
    first_step_epoch_sec,
    model_label,
    generated_at_utc,
    wraps_longitude,
    expected_steps=None,
    label="chunk",
):
    if expected_steps is not None:
        validate_chunk_steps(steps, expected_steps, label)
    num_steps = len(steps)
    pts_per_step = int(num_lat) * int(num_lng)
    total = num_steps * pts_per_step
    has_conf = bool(steps) and all("conf" in st and st["conf"] is not None for st in steps)

    # Field-major arrays (step -> lat -> lon row-major)
    i16_fields = {}
    for key in KWB3_INT16_FIELDS:
        i16_fields[key] = np.concatenate([_as_i16_array(st[key], pts_per_step) for st in steps])
    u8_fields = {}
    for key in KWB3_UINT8_FIELDS:
        u8_fields[key] = np.concatenate([_as_u8_array(st[key], pts_per_step) for st in steps])
    # sun is stored as int16 LE (scale 1.0, -32768=NaN) so values 0..1200 W/m2 are lossless
    sun_arr = np.concatenate([_as_i16_array(st["sun"], pts_per_step) for st in steps])
    conf_arr = (
        np.concatenate([_as_u8_array(st["conf"], pts_per_step) for st in steps])
        if has_conf
        else None
    )

    ordered_fields = [
        ("i16", i16_fields["u10"]),
        ("i16", i16_fields["v10"]),
        ("i16", i16_fields["gust"]),
        ("i16", i16_fields["rain"]),
        ("i16", i16_fields["temp"]),
        ("u8", u8_fields["snow"]),
        ("u8", u8_fields["cloud"]),
        ("i16", sun_arr),
    ]
    if has_conf and conf_arr is not None:
        ordered_fields.append(("u8", conf_arr))

    base_flags = (KWB3_FLAG_HAS_CONF if has_conf else 0) | (
        KWB3_FLAG_WRAPS_LON if wraps_longitude else 0
    )

    raw_payload = b"".join(arr.tobytes() for _, arr in ordered_fields)
    raw_hdr = _pack_kwb3_header(
        lat_min, lat_step, num_lat, lon_min, lon_step, num_lng,
        num_steps, step_hours, first_step_epoch_sec,
        model_label, generated_at_utc, base_flags,
    )
    gz_raw = gzip.compress(raw_hdr + raw_payload, compresslevel=6)

    shuf_parts = []
    for kind, arr in ordered_fields:
        if kind == "i16":
            shuf_parts.append(_delta_byte_shuffle_i16(arr))
        else:
            shuf_parts.append(_delta_shuffle_u8(arr))
    shuf_payload = b"".join(shuf_parts)
    shuf_hdr = _pack_kwb3_header(
        lat_min, lat_step, num_lat, lon_min, lon_step, num_lng,
        num_steps, step_hours, first_step_epoch_sec,
        model_label, generated_at_utc, base_flags | KWB3_FLAG_DELTA_BYTE_SHUFFLE,
    )
    gz_shuf = gzip.compress(shuf_hdr + shuf_payload, compresslevel=6)

    if len(gz_shuf) < len(gz_raw):
        chosen, mode = gz_shuf, "delta+shuffle"
    else:
        chosen, mode = gz_raw, "raw"

    if len(chosen) > 24 * 1024 * 1024:
        raise RuntimeError(f"[{label}] gzipped KWB3 exceeds 24 MiB KV limit ({len(chosen)} bytes)")
    return chosen, mode


def decode_kwb3_gzip(gz_bytes):
    raw = gzip.decompress(gz_bytes)
    (
        magic, version, flags, reserved,
        lat_min, lat_step, num_lat,
        lon_min, lon_step, num_lng,
        num_steps, step_hours, first_step_epoch_sec,
    ) = KWB3_HEADER_STRUCT.unpack_from(raw, 0)
    if magic != KWB3_MAGIC or version != KWB3_VERSION or reserved != 0:
        raise ValueError(f"Invalid KWB3 header: magic={magic} version={version} reserved={reserved}")

    pos = KWB3_HEADER_STRUCT.size
    (model_len,) = KWB3_LEN_STRUCT.unpack_from(raw, pos)
    pos += 2
    model_label = raw[pos:pos + model_len].decode("utf-8")
    pos += model_len
    (gen_len,) = KWB3_LEN_STRUCT.unpack_from(raw, pos)
    pos += 2
    gen_utc = raw[pos:pos + gen_len].decode("utf-8")
    pos += gen_len

    has_conf = bool(flags & KWB3_FLAG_HAS_CONF)
    wraps_lon = bool(flags & KWB3_FLAG_WRAPS_LON)
    delta_shuf = bool(flags & KWB3_FLAG_DELTA_BYTE_SHUFFLE)
    total = num_steps * num_lat * num_lng

    def read_i16():
        nonlocal pos
        nbytes = total * 2
        chunk = raw[pos:pos + nbytes]
        pos += nbytes
        if len(chunk) != nbytes:
            raise ValueError("Truncated KWB3 int16 field")
        if delta_shuf:
            lo = np.frombuffer(chunk[:total], dtype=np.uint8).astype(np.uint16)
            hi = np.frombuffer(chunk[total:], dtype=np.uint8).astype(np.uint16)
            deltas = lo | (hi << np.uint16(8))
            u16 = np.cumsum(deltas, dtype=np.uint64).astype("<u2")
            return u16.view("<i2")
        return np.frombuffer(chunk, dtype="<i2").copy()

    def read_u8():
        nonlocal pos
        chunk = raw[pos:pos + total]
        pos += total
        if len(chunk) != total:
            raise ValueError("Truncated KWB3 uint8 field")
        if delta_shuf:
            deltas = np.frombuffer(chunk, dtype=np.uint8)
            return np.cumsum(deltas, dtype=np.uint64).astype(np.uint8)
        return np.frombuffer(chunk, dtype=np.uint8).copy()

    fields = {
        "u10": read_i16(),
        "v10": read_i16(),
        "gust": read_i16(),
        "rain": read_i16(),
        "temp": read_i16(),
        "snow": read_u8(),
        "cloud": read_u8(),
        "sun": read_i16(),
    }
    if has_conf:
        fields["conf"] = read_u8()
    if pos != len(raw):
        raise ValueError(f"Trailing bytes in KWB3 payload: {len(raw) - pos}")

    return {
        "flags": flags,
        "hasConf": has_conf,
        "wrapsLongitude": wraps_lon,
        "deltaByteShuffle": delta_shuf,
        "latMin": lat_min,
        "latStep": lat_step,
        "numLat": num_lat,
        "lonMin": lon_min,
        "lonStep": lon_step,
        "numLng": num_lng,
        "numSteps": num_steps,
        "stepHours": step_hours,
        "firstStepEpochSec": first_step_epoch_sec,
        "model": model_label,
        "generatedAtUtc": gen_utc,
        "fields": fields,
    }


def _iso_utc_to_epoch_sec(iso_str):
    dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00")).astimezone(timezone.utc)
    return int(round(dt.timestamp()))


# ---------------------------------------------------------------------------
# CLOUDFLARE KV UPLOAD + MANIFEST MANAGEMENT
# ---------------------------------------------------------------------------
def _cf_kv_url(key_name):
    account_id = os.environ["CF_ACCOUNT_ID"].strip()
    namespace_id = os.environ["CF_KV_NAMESPACE_ID"].strip()
    return (
        f"https://api.cloudflare.com/client/v4/accounts/{account_id}"
        f"/storage/kv/namespaces/{namespace_id}/values/{key_name}"
    )


def fetch_existing_manifest():
    if not os.environ.get("CF_ACCOUNT_ID"):
        return {"schemaVersion": 3, "files": {}}
    api_token = os.environ["CF_API_TOKEN"].strip()
    req = urllib.request.Request(
        _cf_kv_url("manifest.json"),
        headers={"Authorization": f"Bearer {api_token}", "User-Agent": UA},
        method="GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            if isinstance(parsed, dict) and isinstance(parsed.get("files"), dict):
                return parsed
    except urllib.error.HTTPError as exc:
        if exc.code != 404:
            print(f"Warning: could not fetch existing manifest.json (HTTP {exc.code})")
    except Exception as exc:
        print(f"Warning: could not fetch existing manifest.json ({exc})")
    return {"schemaVersion": 3, "files": {}}


def upload_kv_key(key_name, body_bytes, content_type="application/octet-stream"):
    api_token = os.environ["CF_API_TOKEN"].strip()
    req = urllib.request.Request(
        _cf_kv_url(key_name),
        data=body_bytes,
        headers={
            "Authorization": f"Bearer {api_token}",
            "Content-Type": content_type,
            "User-Agent": UA,
        },
        method="PUT",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode("utf-8"))
        if not result.get("success"):
            raise RuntimeError(f"Workers KV upload failed for {key_name}: {result}")
    print(f"Uploaded '{key_name}' ({len(body_bytes) / 1024:.1f} KB) to Cloudflare KV.")


def format_iso_z(dt):
    if dt is None:
        return "none"
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def has_valid_wind_fields(fields):
    return bool(fields) and "u10" in fields and "v10" in fields


def select_base_cycle(ecmwf_run, gdps_run, gfs_run, max_lag_hours=MAX_BASE_CYCLE_LAG_HOURS):
    """Anchor base_cycle to the newest healthy cycle and mark stale models (> max_lag_hours behind).

    Anchoring to the newest healthy cycle prevents a stale/failing model from dragging
    base_cycle backward and causing healthy models' d1 steps (0..7) to miss 3 <= off <= 144.
    Stale models are returned separately so they can be excluded cleanly from d1 blending.
    """
    runs = {
        "ecmwf": ecmwf_run,
        "gdps": gdps_run,
        "gfs": gfs_run,
    }
    available = {m: dt.astimezone(timezone.utc) for m, dt in runs.items() if dt is not None}
    if not available:
        return None, set(), set()

    newest = max(available.values())
    fresh_models = set()
    stale_models = set()
    for m, dt in available.items():
        lag_hours = (newest - dt).total_seconds() / 3600.0
        if lag_hours <= max_lag_hours:
            fresh_models.add(m)
        else:
            stale_models.add(m)

    return newest, fresh_models, stale_models


def count_fetched_steps(flags_list):
    d1_ok = sum(1 for ok in flags_list[:D1_STEP_COUNT] if ok)
    d2_ok = sum(1 for ok in flags_list[D1_STEP_COUNT:] if ok)
    reg_ok = sum(1 for ok in flags_list if ok)
    return d1_ok, d2_ok, reg_ok


def validate_fetched_counts(d1_ok, d2_ok, reg_ok):
    failures = []
    if d1_ok < MIN_FETCHED_D1_STEPS:
        failures.append(f"d1={d1_ok}/{D1_STEP_COUNT} < {MIN_FETCHED_D1_STEPS}")
    if d2_ok < MIN_FETCHED_D2_STEPS:
        failures.append(f"d2={d2_ok}/{D2_STEP_COUNT} < {MIN_FETCHED_D2_STEPS}")
    if reg_ok < MIN_FETCHED_REG_STEPS:
        failures.append(f"reg={reg_ok}/{REG_STEP_COUNT} < {MIN_FETCHED_REG_STEPS}")
    return len(failures) == 0, ", ".join(failures)


def prepare_and_publish_model_atomic(
    *,
    m_id,
    model_label,
    glb_steps,
    reg_steps,
    fetched_d1,
    fetched_d2,
    fetched_reg,
    glb_lats,
    glb_lons,
    reg_lats,
    reg_lons,
    step_epochs,
    gen_utc,
    files_meta,
    use_cf,
    upload_fn=None,
):
    """Validate real fetched counts and encode all 3 KWB3 chunks FIRST.

    Only uploads all 3 chunks and updates all 3 manifest.json entries if ALL 3 pass.
    If any check/chunk fails, skips ALL 3 so the previous matched-time set stays intact.
    """
    print(
        f"[{m_id}] real fetched steps: "
        f"d1={fetched_d1}/{D1_STEP_COUNT}, "
        f"d2={fetched_d2}/{D2_STEP_COUNT}, "
        f"reg={fetched_reg}/{REG_STEP_COUNT}"
    )
    counts_ok, reason = validate_fetched_counts(fetched_d1, fetched_d2, fetched_reg)
    if not counts_ok:
        print(
            f"Warning: skipping ALL 3 chunks for '{m_id}' due to insufficient "
            f"real fetched steps ({reason}); preserving previous KV set."
        )
        return False, 0

    chunk_specs = [
        (
            f"glb_{m_id}_d1.kwb",
            GLB_LAT_MIN, GLB_LAT_STEP, len(glb_lats),
            GLB_LON_MIN, GLB_LON_STEP, len(glb_lons),
            glb_steps[:D1_STEP_COUNT], step_epochs[0], True, D1_STEP_COUNT,
        ),
        (
            f"glb_{m_id}_d2.kwb",
            GLB_LAT_MIN, GLB_LAT_STEP, len(glb_lats),
            GLB_LON_MIN, GLB_LON_STEP, len(glb_lons),
            glb_steps[D1_STEP_COUNT:], step_epochs[D1_STEP_COUNT], True, D2_STEP_COUNT,
        ),
        (
            f"reg_{m_id}.kwb",
            REG_LAT_MIN, REG_LAT_STEP, len(reg_lats),
            REG_LON_MIN, REG_LON_STEP, len(reg_lons),
            reg_steps, step_epochs[0], False, REG_STEP_COUNT,
        ),
    ]

    encoded = []
    for kv_key, lat_min, lat_step, num_lat, lon_min, lon_step, num_lng, steps, first_epoch, wraps, expected_n in chunk_specs:
        try:
            gz_data, mode = encode_kwb3_gzip(
                lat_min=lat_min,
                lat_step=lat_step,
                num_lat=num_lat,
                lon_min=lon_min,
                lon_step=lon_step,
                num_lng=num_lng,
                steps=steps,
                step_hours=STEP_HOURS,
                first_step_epoch_sec=first_epoch,
                model_label=model_label,
                generated_at_utc=gen_utc,
                wraps_longitude=wraps,
                expected_steps=expected_n,
                label=kv_key,
            )
            ver = hashlib.sha256(gz_data).hexdigest()[:16]
            encoded.append((kv_key, gz_data, mode, ver, len(steps), first_epoch))
        except Exception as exc:
            print(
                f"Warning: skipping ALL 3 chunks for '{m_id}' because '{kv_key}' "
                f"failed validation/encoding ({exc}); preserving previous KV set."
            )
            return False, 0

    uploader = upload_fn or upload_kv_key
    staged_meta = {}
    try:
        for kv_key, gz_data, mode, ver, step_count, first_epoch in encoded:
            if use_cf:
                uploader(kv_key, gz_data, content_type="application/octet-stream")
            else:
                out_path = f"/tmp/{kv_key}"
                with open(out_path, "wb") as f:
                    f.write(gz_data)
                print(f"Saved locally: {out_path} ({len(gz_data) / 1024:.1f} KB, {mode}, ver={ver})")
            staged_meta[kv_key] = {
                "ver": ver,
                "bytes": len(gz_data),
                "model": model_label,
                "generatedAtUtc": gen_utc,
                "steps": step_count,
                "firstEpochSec": first_epoch,
            }
    except Exception as exc:
        print(
            f"Warning: upload failed for '{m_id}' ({exc}); "
            f"leaving manifest entries for '{m_id}' unchanged."
        )
        return False, 0

    files_meta.update(staged_meta)
    return True, len(encoded)


def main():
    if eccodes is None:
        raise RuntimeError("eccodes Python package is required to run the pipeline.")

    t0 = time.time()
    ecmwf_run = find_latest_ecmwf_run()
    gdps_run, gdps_stamp = find_latest_gdps_run()
    gfs_run = find_latest_gfs_run()

    if not ecmwf_run and not gdps_run and not gfs_run:
        raise RuntimeError("All 3 weather servers unavailable; aborting update safely.")

    base_run, fresh_models, stale_models = select_base_cycle(ecmwf_run, gdps_run, gfs_run)
    print(
        f"Model Runs: ecmwf_run={format_iso_z(ecmwf_run)} "
        f"gdps_run={format_iso_z(gdps_run)} "
        f"gfs_run={format_iso_z(gfs_run)} "
        f"| base_cycle={format_iso_z(base_run)}"
    )
    if stale_models:
        print(
            f"Excluding stale model(s) from d1 blend (>{MAX_BASE_CYCLE_LAG_HOURS}h lag): "
            f"{', '.join(sorted(stale_models))}"
        )

    active_models = []
    if ecmwf_run and "ecmwf" in fresh_models:
        active_models.append(f"ECMWF-9km ({format_iso_z(ecmwf_run)})")
    if gdps_run and "gdps" in fresh_models:
        active_models.append(f"GDPS-15km ({format_iso_z(gdps_run)})")
    if gfs_run and "gfs" in fresh_models:
        active_models.append(f"GFS-27km ({format_iso_z(gfs_run)})")

    print(f"Active Blend Sources: {' + '.join(active_models)} | Base Cycle: {format_iso_z(base_run)}")

    reg_lats = np.arange(REG_LAT_MIN, REG_LAT_MAX + 1e-6, REG_LAT_STEP)
    reg_lons = np.arange(REG_LON_MIN, REG_LON_MAX + 1e-6, REG_LON_STEP)
    glb_lats = np.arange(GLB_LAT_MIN, GLB_LAT_MAX + 1e-6, GLB_LAT_STEP)
    glb_lons = np.arange(GLB_LON_MIN, GLB_LON_MAX + 1e-6, GLB_LON_STEP)

    times_utc = []
    step_epochs = []
    blend_reg, blend_glb = [], []
    ecmwf_reg, ecmwf_glb = [], []
    gdps_reg, gdps_glb = [], []
    gfs_reg, gfs_glb = [], []

    fetched_flags = {
        "blend": [],
        "ecmwf": [],
        "gdps": [],
        "gfs": [],
    }

    ecmwf_accum, gdps_accum = {}, {}

    for step_idx, fhour in enumerate(FORECAST_HOURS):
        valid_dt = base_run + timedelta(hours=fhour)
        times_utc.append(valid_dt.strftime("%Y-%m-%dT%H:%M:%SZ"))
        step_epochs.append(int(round(valid_dt.timestamp())))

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
                    d_data = fetch_gdps_step(gdps_run, gdps_stamp, d_off, gdps_accum)
                except Exception as exc:
                    print(f"Warning: GDPS +{d_off}h skipped ({exc})")

        if gfs_run:
            g_off = int((valid_dt - gfs_run).total_seconds() // 3600)
            if 3 <= g_off <= 144 and g_off % 3 == 0:
                try:
                    g_data = fetch_gfs_step(gfs_run, g_off)
                except Exception as exc:
                    print(f"Warning: GFS +{g_off}h skipped ({exc})")

        if step_idx < D1_STEP_COUNT:
            # Exclude stale models cleanly from d1 blending
            step_models = {
                "ecmwf": {} if "ecmwf" in stale_models else e_data,
                "gdps": {} if "gdps" in stale_models else d_data,
                "gfs": {} if "gfs" in stale_models else g_data,
            }
        else:
            step_models = {"ecmwf": e_data, "gdps": d_data, "gfs": g_data}

        # Track real fetched (non-None / valid u10+v10) steps BEFORE frame copying
        fetched_flags["blend"].append(
            any(has_valid_wind_fields(fields) for fields in step_models.values())
        )
        if ecmwf_run:
            fetched_flags["ecmwf"].append(has_valid_wind_fields(e_data))
        if gdps_run:
            fetched_flags["gdps"].append(has_valid_wind_fields(d_data))
        if gfs_run:
            fetched_flags["gfs"].append(has_valid_wind_fields(g_data))

        blend_reg.append(build_blended_step(step_models, reg_lats, reg_lons))
        blend_glb.append(build_blended_step(step_models, glb_lats, glb_lons))

        if ecmwf_run:
            ecmwf_reg.append(build_single_model_step(e_data, reg_lats, reg_lons, ecmwf_reg[-1] if ecmwf_reg else None))
            ecmwf_glb.append(build_single_model_step(e_data, glb_lats, glb_lons, ecmwf_glb[-1] if ecmwf_glb else None))
        if gdps_run:
            gdps_reg.append(build_single_model_step(d_data, reg_lats, reg_lons, gdps_reg[-1] if gdps_reg else None))
            gdps_glb.append(build_single_model_step(d_data, glb_lats, glb_lons, gdps_glb[-1] if gdps_glb else None))
        if gfs_run:
            gfs_reg.append(build_single_model_step(g_data, reg_lats, reg_lons, gfs_reg[-1] if gfs_reg else None))
            gfs_glb.append(build_single_model_step(g_data, glb_lats, glb_lons, gfs_glb[-1] if gfs_glb else None))

    gen_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    model_sets = [
        ("blend", "Smart Blend: " + " + ".join(active_models), blend_glb, blend_reg),
    ]
    if ecmwf_run:
        model_sets.append(("ecmwf", f"ECMWF IFS 9km ({ecmwf_run.strftime('%Hz')})", ecmwf_glb, ecmwf_reg))
    if gdps_run:
        model_sets.append(("gdps", f"CMC GDPS 15km ({gdps_run.strftime('%Hz')})", gdps_glb, gdps_reg))
    if gfs_run:
        model_sets.append(("gfs", f"NOAA GFS 27km ({gfs_run.strftime('%Hz')})", gfs_glb, gfs_reg))

    print(f"All models processed in {time.time() - t0:.1f}s. Validating & encoding KWB3 chunks atomically...")

    manifest = fetch_existing_manifest()
    manifest["schemaVersion"] = 3
    manifest["updatedAtUtc"] = gen_utc
    files_meta = manifest.setdefault("files", {})

    use_cf = bool(os.environ.get("CF_ACCOUNT_ID"))
    uploaded_count = 0

    for m_id, model_label, glb_steps, reg_steps in model_sets:
        f_d1, f_d2, f_reg = count_fetched_steps(fetched_flags[m_id])
        _, model_uploaded = prepare_and_publish_model_atomic(
            m_id=m_id,
            model_label=model_label,
            glb_steps=glb_steps,
            reg_steps=reg_steps,
            fetched_d1=f_d1,
            fetched_d2=f_d2,
            fetched_reg=f_reg,
            glb_lats=glb_lats,
            glb_lons=glb_lons,
            reg_lats=reg_lats,
            reg_lons=reg_lons,
            step_epochs=step_epochs,
            gen_utc=gen_utc,
            files_meta=files_meta,
            use_cf=use_cf,
        )
        uploaded_count += model_uploaded

    if uploaded_count == 0:
        raise RuntimeError("No valid KWB3 weather chunks could be uploaded.")

    manifest_bytes = json.dumps(manifest, separators=(",", ":")).encode("utf-8")
    if use_cf:
        upload_kv_key("manifest.json", manifest_bytes, content_type="application/json")
    else:
        out_path = "/tmp/manifest.json"
        with open(out_path, "wb") as f:
            f.write(manifest_bytes)
        print(f"Saved locally: {out_path} ({len(manifest_bytes)} bytes)")


if __name__ == "__main__":
    main()
