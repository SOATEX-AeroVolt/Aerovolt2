import math
from datetime import datetime, timedelta, timezone
import numpy as np
import requests

IST = timezone(timedelta(hours=5, minutes=30))

CLUSTERS = {
    "Patia": {"lat": 20.3533, "lon": 85.8189, "installed_pv_kw": 2400.0, "base_load_kw": 1800.0, "type": "IT_Mixed"},
    "Chandrasekharpur": {"lat": 20.3268, "lon": 85.8189, "installed_pv_kw": 2800.0, "base_load_kw": 1650.0, "type": "High_PV_Res"},
    "Saheed_Nagar": {"lat": 20.2906, "lon": 85.8456, "installed_pv_kw": 1500.0, "base_load_kw": 2200.0, "type": "Commercial"},
}


def compute_clear_sky_ghi(dt: datetime, lat: float, lon: float) -> tuple[float, float]:
    doy = dt.timetuple().tm_yday
    local_hours = dt.hour + dt.minute / 60.0
    solar_time = local_hours + (4.0 * (lon - 82.5)) / 60.0

    decl_rad = math.radians(23.45 * math.sin(math.radians(360.0 * (doy - 81) / 365.0)))
    lat_rad = math.radians(lat)
    hour_angle_rad = math.radians(15.0 * (solar_time - 12.0))

    sin_elev = math.sin(lat_rad) * math.sin(decl_rad) + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle_rad)
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_elev))))
    ghi_clear = 1098.0 * sin_elev * math.exp(-0.057 / max(sin_elev, 0.05)) if sin_elev > 0.05 else 0.0
    return elev_deg, ghi_clear


def _fetch_open_meteo_current(lat: float, lon: float) -> dict | None:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "precipitation",
            "cloud_cover", "shortwave_radiation", "wind_speed_10m", "wind_direction_10m",
        ]),
        "hourly": "precipitation_probability",
        "forecast_days": 1,
        "timezone": "Asia/Kolkata",
    }
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        data = resp.json()
        cur = data["current"]
        now_hr = datetime.now(IST).hour
        rain_probs = data.get("hourly", {}).get("precipitation_probability", [])
        rain_prob = float(rain_probs[now_hr]) if now_hr < len(rain_probs) and rain_probs[now_hr] is not None else 10.0
        return {
            "temp_c": float(cur.get("temperature_2m", 28.0)),
            "humidity_pct": float(cur.get("relative_humidity_2m", 68.0)),
            "rain_mm": float(cur.get("precipitation", 0.0)),
            "cloud_pct": float(cur.get("cloud_cover", 20.0)),
            "ghi_wm2": float(cur.get("shortwave_radiation", 520.0)),
            "wind_speed_kmh": float(cur.get("wind_speed_10m", 8.5)),
            "wind_dir_deg": float(cur.get("wind_direction_10m", 135.0)),
            "rain_prob_pct": rain_prob,
            "live_api": True,
        }
    except Exception:
        return None


def _synthetic_current(dt: datetime, lat: float, lon: float) -> dict:
    _, ghi_clear = compute_clear_sky_ghi(dt, lat, lon)
    hr = dt.hour + dt.minute / 60.0
    kt = 0.76
    ghi = ghi_clear * kt if ghi_clear > 10.0 else 0.0
    temp = 27.5 + 5.0 * math.sin(2.0 * math.pi * (hr - 9.0) / 24.0)
    hum = max(35.0, min(95.0, 72.0 - 16.0 * math.sin(2.0 * math.pi * (hr - 9.0) / 24.0)))
    return {
        "temp_c": round(temp, 1),
        "humidity_pct": round(hum, 1),
        "rain_mm": 0.0,
        "cloud_pct": 22.0,
        "ghi_wm2": round(ghi, 1),
        "wind_speed_kmh": 8.4,
        "wind_dir_deg": 135.0,
        "rain_prob_pct": 8.0,
        "live_api": False,
    }


def _calc_pv_and_load(cfg: dict, ghi_wm2: float, temp_c: float, dt: datetime) -> tuple[float, float]:
    cell_temp = temp_c + (ghi_wm2 / 800.0) * 25.0
    thermal_eff = 1.0 - 0.004 * max(0.0, cell_temp - 25.0)
    pv_kw = float(np.clip(cfg["installed_pv_kw"] * (ghi_wm2 / 1000.0) * thermal_eff * 0.95, 0.0, cfg["installed_pv_kw"]))

    hr = dt.hour + dt.minute / 60.0
    cdh = max(0.0, temp_c - 26.0)
    is_weekend = 1.0 if dt.weekday() >= 5 else 0.0
    base = cfg["base_load_kw"]
    if cfg["type"] == "Commercial":
        profile = 0.45 + 0.45 * math.exp(-((hr - 14.0) ** 2) / 14.0) * (1.0 - 0.25 * is_weekend)
    else:
        profile = 0.48 + 0.20 * math.exp(-((hr - 9.5) ** 2) / 5.0) + 0.42 * math.exp(-((hr - 20.5) ** 2) / 6.0)
    load_kw = base * profile + cdh * (base * 0.022)
    return pv_kw, load_kw


def forecast_cluster_snapshot(cluster_name: str, scenario: str = "live") -> dict:
    cfg = CLUSTERS[cluster_name]
    now_ist = datetime.now(IST).replace(tzinfo=None)
    wx = _fetch_open_meteo_current(cfg["lat"], cfg["lon"]) or _synthetic_current(now_ist, cfg["lat"], cfg["lon"])

    _, ghi_clear = compute_clear_sky_ghi(now_ist, cfg["lat"], cfg["lon"])
    ghi_wm2 = wx["ghi_wm2"]
    cloud_pct = wx["cloud_pct"]
    temp_c = wx["temp_c"]
    kt = round(min(1.25, ghi_wm2 / ghi_clear), 2) if ghi_clear > 40.0 else 0.0

    pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, now_ist)
    pred_p10_15m = pv_kw * (0.86 if cloud_pct < 35 else 0.68)

    if scenario == "sunny":
        noon_dt = now_ist.replace(hour=12, minute=15, second=0, microsecond=0)
        _, noon_clear = compute_clear_sky_ghi(noon_dt, cfg["lat"], cfg["lon"])
        ghi_wm2 = max(745.0, noon_clear * 0.88)
        cloud_pct = 10.0
        temp_c = 29.2
        kt = 0.88
        pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, noon_dt)
        pred_p10_15m = pv_kw * 0.90
    elif scenario == "cloud":
        ghi_wm2 = max(ghi_wm2 * 0.42, 185.0)
        cloud_pct = 78.0
        kt = round(min(kt * 0.45, 0.35), 2) if kt > 0 else 0.28
        pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, now_ist)
        pv_kw = max(pv_kw, 380.0)
        pred_p10_15m = pv_kw * 0.42

    nowcast_series = []
    for i in range(4):
        lead_dt = now_ist + timedelta(minutes=i * 5)
        if scenario == "sunny":
            c_i = 10.0 + i * 1.5
            g_i = ghi_wm2 * (1.0 - 0.01 * i)
            p50_i = pv_kw * (1.0 - 0.015 * i)
            p10_i = p50_i * 0.92
        elif scenario == "cloud":
            drop = max(0.35, 1.0 - 0.16 * i)
            c_i = min(96.0, 52.0 + i * 12.0)
            g_i = ghi_wm2 * drop
            p50_i = pv_kw * drop
            p10_i = p50_i * 0.78
        else:
            c_i = min(100.0, max(0.0, cloud_pct + i * 2.5))
            att = max(0.25, 1.0 - 0.65 * ((c_i / 100.0) ** 1.3))
            att0 = max(0.25, 1.0 - 0.65 * ((cloud_pct / 100.0) ** 1.3))
            g_i = ghi_wm2 * (att / att0)
            p50_i = pv_kw * (att / att0)
            p10_i = p50_i * 0.85

        nowcast_series.append({
            "lead": f"+{i * 5}m",
            "ghi_wm2": round(g_i, 1),
            "pv_p50_kw": round(p50_i, 1),
            "pv_p10_kw": round(p10_i, 1),
            "kt": round(kt * (g_i / max(ghi_wm2, 1.0)), 2),
            "cloud_pct": round(c_i, 1),
        })

    return {
        "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
        "live_api": wx["live_api"],
        "weather": {
            "temp_c": round(temp_c, 1),
            "humidity_pct": round(wx["humidity_pct"], 1),
            "ghi_wm2": round(ghi_wm2, 1),
            "kt": kt,
            "cloud_pct": round(cloud_pct, 1),
            "upwind_cloud_pct": round(nowcast_series[-1]["cloud_pct"], 1),
            "rain_prob_pct": round(wx["rain_prob_pct"], 0),
            "wind_speed_kmh": round(wx["wind_speed_kmh"], 1),
            "wind_dir_deg": round(wx["wind_dir_deg"], 0),
            "rain_mm": round(wx["rain_mm"], 2),
        },
        "power": {
            "total_produced_kw": round(pv_kw, 1),
            "total_demand_kw": round(load_kw, 1),
            "pred_p10_15m_kw": round(pred_p10_15m, 1),
            "worst_drop_15m_pct": round(((pv_kw - pred_p10_15m) / max(pv_kw, 300.0)) * 100.0, 1),
        },
        "nowcast": nowcast_series,
    }
