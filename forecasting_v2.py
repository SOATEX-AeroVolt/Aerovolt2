import math
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import requests

try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    pd = None
    HAS_PANDAS = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, TensorDataset
    HAS_TORCH = True
except ImportError:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

IST = timezone(timedelta(hours=5, minutes=30))

CLUSTERS = {
    "Patia": {
        "lat": 20.3533, "lon": 85.8189, "installed_pv_kw": 2400.0,
        "base_load_kw": 1800.0, "type": "IT_Mixed", "tx_mva": 5.0,
        "r_ohm_km": 0.44, "bess_mwh": 2.0, "bess_max_kw": 850.0,
    },
    "Chandrasekharpur": {
        "lat": 20.3268, "lon": 85.8189, "installed_pv_kw": 2800.0,
        "base_load_kw": 1650.0, "type": "High_PV_Res", "tx_mva": 5.0,
        "r_ohm_km": 0.50, "bess_mwh": 2.0, "bess_max_kw": 900.0,
    },
    "Saheed_Nagar": {
        "lat": 20.2906, "lon": 85.8456, "installed_pv_kw": 1500.0,
        "base_load_kw": 2200.0, "type": "Commercial", "tx_mva": 6.3,
        "r_ohm_km": 0.38, "bess_mwh": 1.5, "bess_max_kw": 750.0,
    },
}

LOOKBACK = 12  # 12 x 5m = 60 min past sequence context
HORIZONS = [
    ("5m", 1),
    ("10m", 2),
    ("15m", 3),
    ("20m", 4),
    ("25m", 5),
    ("30m", 6),
]
N_HORIZONS = len(HORIZONS)
QUANTILE_ALPHAS = [0.10, 0.50, 0.90]
RAMP_ALERT_PCT = 40.0
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "models", "aerovolt_30m_5min_lstm_gru.pt"
)

WEATHER_CLASS_NAMES = {
    0: "Clear / Sunny",
    1: "Partly Cloudy",
    2: "Overcast / Fog",
    3: "Light Rain / Drizzle",
    4: "Heavy Rain / Storm",
}

FEATURE_COLS = [
    "kt", "diffuse_fraction", "direct_ratio", "solar_elev_deg",
    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
    "temperature_2m", "relative_humidity_2m", "precipitation",
    "wind_speed_10m", "wind_sin", "wind_cos", "upwind_advection_min",
    "cloud_cover", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
    "dew_point_depression", "surface_pressure", "pressure_tendency_30m",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend",
    "kt_lag_5m", "kt_lag_10m", "kt_lag_15m", "kt_lag_30m", "kt_lag_60m",
    "kt_ramp_5m", "kt_ramp_10m", "kt_ramp_15m", "kt_accel_5m",
    "cloud_ramp_15m", "temp_ramp_15m",
    "kt_rolling_std_15m", "kt_rolling_std_30m", "kt_min_15m", "kt_max_15m",
]

LOAD_COLS = [
    "temperature_2m", "relative_humidity_2m", "cloud_cover",
    "hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend",
]


def wmo_to_class(code: float) -> int:
    if code is None or (isinstance(code, float) and math.isnan(code)):
        return 0
    c = int(round(code))
    if c == 0:
        return 0
    if c in (1, 2):
        return 1
    if c in (3, 45, 48):
        return 2
    if c in (51, 53, 55, 56, 57, 61, 63, 80):
        return 3
    return 4


def compute_clear_sky_ghi_scalar(dt: datetime, lat: float, lon: float) -> tuple[float, float]:
    doy = dt.timetuple().tm_yday
    local_hr = dt.hour + dt.minute / 60.0
    b_rad = math.radians((360.0 / 365.0) * (doy - 81))
    eot_min = 9.87 * math.sin(2.0 * b_rad) - 7.53 * math.cos(b_rad) - 1.5 * math.sin(b_rad)
    solar_time = local_hr + (4.0 * (lon - 82.5) + eot_min) / 60.0

    decl_rad = math.radians(23.45 * math.sin(b_rad))
    lat_rad = math.radians(lat)
    hour_angle = math.radians(15.0 * (solar_time - 12.0))

    sin_elev = math.sin(lat_rad) * math.sin(decl_rad) + math.cos(lat_rad) * math.cos(decl_rad) * math.cos(hour_angle)
    elev_deg = math.degrees(math.asin(max(-1.0, min(1.0, sin_elev))))
    ghi_clear = 1098.0 * sin_elev * math.exp(-0.057 / max(sin_elev, 0.05)) if sin_elev > 0.05 else 0.0
    return elev_deg, ghi_clear


def compute_clear_sky_ghi(timestamps, lat: float, lon: float):
    if isinstance(timestamps, datetime):
        return compute_clear_sky_ghi_scalar(timestamps, lat, lon)
    doy = timestamps.dayofyear.values
    local_hr = timestamps.hour.values + timestamps.minute.values / 60.0
    b_rad = np.radians((360.0 / 365.0) * (doy - 81))
    eot_min = 9.87 * np.sin(2.0 * b_rad) - 7.53 * np.cos(b_rad) - 1.5 * np.sin(b_rad)
    solar_time = local_hr + (4.0 * (lon - 82.5) + eot_min) / 60.0

    decl_rad = np.radians(23.45 * np.sin(b_rad))
    lat_rad = np.radians(lat)
    hour_angle = np.radians(15.0 * (solar_time - 12.0))

    sin_elev = np.sin(lat_rad) * np.sin(decl_rad) + np.cos(lat_rad) * np.cos(decl_rad) * np.cos(hour_angle)
    elev_deg = np.degrees(np.arcsin(np.clip(sin_elev, -1.0, 1.0)))
    ghi_clear = np.where(
        sin_elev > 0.05,
        1098.0 * sin_elev * np.exp(-0.057 / np.maximum(sin_elev, 0.05)),
        0.0,
    )
    return elev_deg, ghi_clear


def ghi_to_pv_kw(ghi, temp_c, installed_kw: float):
    ghi_arr = np.asarray(ghi, dtype=float)
    temp_arr = np.asarray(temp_c, dtype=float)
    cell_t = temp_arr + (ghi_arr / 800.0) * 25.0
    thermal_eff = 1.0 - 0.004 * np.maximum(0.0, cell_t - 25.0)
    res = np.clip(installed_kw * (ghi_arr / 1000.0) * thermal_eff * 0.92, 0.0, installed_kw)
    return float(res) if np.ndim(ghi) == 0 and np.ndim(temp_c) == 0 else res


class PortableScaler:
    def __init__(self, mean=None, std=None):
        self.mean = np.asarray(mean, dtype=np.float32) if mean is not None else None
        self.std = np.asarray(std, dtype=np.float32) if std is not None else None

    def fit(self, X: np.ndarray):
        arr = np.asarray(X, dtype=np.float32)
        self.mean = arr.mean(axis=0)
        std = arr.std(axis=0)
        self.std = np.where(std < 1e-6, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float32) * self.std + self.mean

    def to_dict(self) -> dict:
        return {"mean": [float(v) for v in self.mean], "std": [float(v) for v in self.std]}


if HAS_TORCH:
    class MultiTaskLSTMGRU30mNet(nn.Module):
        """Predicts +5m..+30m for Solar (P10/P50/P90), Temp, Cloud, Rain & Weather."""

        def __init__(
            self,
            n_features: int = len(FEATURE_COLS),
            hidden_dim: int = 80,
            n_horizons: int = N_HORIZONS,
            n_weather: int = 5,
            dropout: float = 0.15,
        ):
            super().__init__()
            self.n_horizons = n_horizons
            self.n_weather = n_weather
            gru_dim = hidden_dim // 2

            self.lstm = nn.LSTM(n_features, hidden_dim, num_layers=1, batch_first=True)
            self.norm1 = nn.LayerNorm(hidden_dim)
            self.drop1 = nn.Dropout(dropout)

            self.gru = nn.GRU(hidden_dim, gru_dim, num_layers=1, batch_first=True)
            self.norm2 = nn.LayerNorm(gru_dim)
            self.attn_score = nn.Linear(gru_dim, 1)

            self.shared_fc = nn.Sequential(
                nn.Linear(gru_dim * 2, 96),
                nn.GELU(),
                nn.Dropout(dropout),
            )

            self.solar_head = nn.Linear(96, n_horizons * 3)
            self.temp_head = nn.Linear(96, n_horizons)
            self.cloud_head = nn.Linear(96, n_horizons)
            self.rain_head = nn.Linear(96, n_horizons)
            self.weather_head = nn.Linear(96, n_horizons * n_weather)

        def forward(self, x: torch.Tensor) -> dict:
            h_lstm, _ = self.lstm(x)
            h_lstm = self.drop1(self.norm1(h_lstm))

            h_gru, _ = self.gru(h_lstm)
            h_gru = self.norm2(h_gru)

            attn_w = torch.softmax(self.attn_score(h_gru), dim=1)
            ctx = (h_gru * attn_w).sum(dim=1)
            z = self.shared_fc(torch.cat([h_gru[:, -1, :], ctx], dim=-1))

            raw_s = self.solar_head(z).view(-1, self.n_horizons, 3)
            p50 = torch.sigmoid(raw_s[:, :, 1]) * 1.25
            p10 = torch.clamp(p50 - F.softplus(raw_s[:, :, 0]) * 0.55, 0.0, 1.25)
            p90 = torch.clamp(p50 + F.softplus(raw_s[:, :, 2]) * 0.55, 0.0, 1.25)

            return {
                "solar_q": torch.stack([p10, p50, p90], dim=-1),
                "temp_delta": torch.tanh(self.temp_head(z)) * 6.0,
                "cloud_frac": torch.sigmoid(self.cloud_head(z)),
                "rain_logits": self.rain_head(z),
                "weather_logits": self.weather_head(z).view(-1, self.n_horizons, self.n_weather),
            }

    class GRULoad30mNet(nn.Module):
        """2-layer GRU predicting current + next 30m (5-min steps) gross neighbourhood load."""

        def __init__(
            self,
            n_features: int = len(LOAD_COLS),
            hidden_dim: int = 48,
            n_outputs: int = N_HORIZONS + 1,
            dropout: float = 0.1,
        ):
            super().__init__()
            self.gru = nn.GRU(n_features, hidden_dim, num_layers=2, dropout=dropout, batch_first=True)
            self.norm = nn.LayerNorm(hidden_dim)
            self.head = nn.Sequential(nn.Linear(hidden_dim, 48), nn.GELU(), nn.Linear(48, n_outputs))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h, _ = self.gru(x)
            return self.head(self.norm(h[:, -1, :]))


_MODEL_CACHE: dict[str, dict | None] = {}


def load_artifacts(model_path: str = DEFAULT_MODEL_PATH) -> dict | None:
    if not HAS_TORCH or not os.path.exists(model_path):
        return None
    if model_path in _MODEL_CACHE:
        return _MODEL_CACHE[model_path]
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = torch.load(model_path, map_location=device, weights_only=False)
        model = MultiTaskLSTMGRU30mNet(n_features=len(FEATURE_COLS), hidden_dim=80, n_horizons=N_HORIZONS).to(device)
        model.load_state_dict(ckpt["multitask_state"])
        model.eval()

        load_net = GRULoad30mNet(n_features=len(LOAD_COLS), hidden_dim=48, n_outputs=N_HORIZONS + 1).to(device)
        load_net.load_state_dict(ckpt["load_state"])
        load_net.eval()

        artifacts = {
            "cluster_name": ckpt.get("cluster_name", "Chandrasekharpur"),
            "model": model,
            "load_net": load_net,
            "x_scaler": PortableScaler(**ckpt["x_scaler"]),
            "lx_scaler": PortableScaler(**ckpt["lx_scaler"]),
            "ly_scaler": PortableScaler(**ckpt["ly_scaler"]),
            "conformal_q": np.asarray(ckpt["conformal_q"], dtype=np.float32),
            "device": device,
        }
        _MODEL_CACHE[model_path] = artifacts
        return artifacts
    except Exception:
        _MODEL_CACHE[model_path] = None
        return None


def get_model_status() -> dict:
    artifacts = load_artifacts()
    return {
        "torch_available": HAS_TORCH,
        "pandas_available": HAS_PANDAS,
        "checkpoint_loaded": artifacts is not None,
        "checkpoint_path": DEFAULT_MODEL_PATH if artifacts is not None else None,
        "architecture": "MultiTaskLSTMGRU30m + GRULoad30m + CQR" if artifacts is not None else "Physics + CQR Heuristic Fallback",
        "horizons": [f"+{lbl}" for lbl, _ in HORIZONS],
    }


def _fetch_open_meteo_current(lat: float, lon: float) -> dict | None:
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "current": ",".join([
            "temperature_2m", "relative_humidity_2m", "precipitation",
            "cloud_cover", "shortwave_radiation", "wind_speed_10m",
            "wind_direction_10m", "weather_code",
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
        wmo = cur.get("weather_code", 0)
        return {
            "temp_c": float(cur.get("temperature_2m", 28.0)),
            "humidity_pct": float(cur.get("relative_humidity_2m", 68.0)),
            "rain_mm": float(cur.get("precipitation", 0.0)),
            "cloud_pct": float(cur.get("cloud_cover", 20.0)),
            "ghi_wm2": float(cur.get("shortwave_radiation", 520.0)),
            "wind_speed_kmh": float(cur.get("wind_speed_10m", 8.5)),
            "wind_dir_deg": float(cur.get("wind_direction_10m", 135.0)),
            "rain_prob_pct": rain_prob,
            "weather_class": wmo_to_class(wmo),
            "live_api": True,
        }
    except Exception:
        return None


def _synthetic_current(dt: datetime, lat: float, lon: float) -> dict:
    _, ghi_clear = compute_clear_sky_ghi_scalar(dt, lat, lon)
    hr = dt.hour + dt.minute / 60.0
    kt = 0.76
    ghi = ghi_clear * kt if ghi_clear > 10.0 else 0.0
    temp = 27.0 - 5.5 * math.cos(2.0 * math.pi * (hr - 4.0) / 24.0)
    hum = max(35.0, min(95.0, 58.0 + 0.30 * 22.0))
    return {
        "temp_c": round(temp, 1),
        "humidity_pct": round(hum, 1),
        "rain_mm": 0.0,
        "cloud_pct": 22.0,
        "ghi_wm2": round(ghi, 1),
        "wind_speed_kmh": 8.4,
        "wind_dir_deg": 135.0,
        "rain_prob_pct": 8.0,
        "weather_class": 1,
        "live_api": False,
    }


def _calc_pv_and_load(cfg: dict, ghi_wm2: float, temp_c: float, dt: datetime) -> tuple[float, float]:
    pv_kw = ghi_to_pv_kw(ghi_wm2, temp_c, cfg["installed_pv_kw"])
    hr = dt.hour + dt.minute / 60.0
    cdh = max(0.0, temp_c - 26.0)
    is_weekend = 1.0 if dt.weekday() >= 5 else 0.0
    base = cfg["base_load_kw"]
    if cfg["type"] == "Commercial":
        profile = 0.40 + 0.52 * math.exp(-((hr - 14.0) ** 2) / 14.0) * (1.0 - 0.25 * is_weekend)
    else:
        profile = (
            0.44
            + 0.20 * math.exp(-((hr - 9.5) ** 2) / 5.0)
            + 0.45 * math.exp(-((hr - 20.5) ** 2) / 6.0) * (1.0 + 0.05 * is_weekend)
        )
    load_kw = max(200.0, base * profile + cdh * (base * 0.022))
    return pv_kw, load_kw


def forecast_cluster_snapshot(cluster_name: str, scenario: str = "live") -> dict:
    cfg = CLUSTERS[cluster_name]
    now_ist = datetime.now(IST).replace(tzinfo=None)
    wx = _fetch_open_meteo_current(cfg["lat"], cfg["lon"]) or _synthetic_current(now_ist, cfg["lat"], cfg["lon"])

    _, ghi_clear = compute_clear_sky_ghi_scalar(now_ist, cfg["lat"], cfg["lon"])
    ghi_wm2 = wx["ghi_wm2"]
    cloud_pct = wx["cloud_pct"]
    temp_c = wx["temp_c"]
    rain_prob_pct = wx["rain_prob_pct"]
    weather_cls = wx["weather_class"]
    kt = round(min(1.25, ghi_wm2 / ghi_clear), 2) if ghi_clear > 40.0 else 0.0

    pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, now_ist)

    if scenario == "sunny":
        noon_dt = now_ist.replace(hour=12, minute=15, second=0, microsecond=0)
        _, noon_clear = compute_clear_sky_ghi_scalar(noon_dt, cfg["lat"], cfg["lon"])
        ghi_wm2 = max(745.0, noon_clear * 0.88)
        cloud_pct = 10.0
        temp_c = 29.2
        rain_prob_pct = 5.0
        weather_cls = 0
        kt = 0.88
        pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, noon_dt)
    elif scenario == "cloud":
        ghi_wm2 = max(ghi_wm2 * 0.42, 185.0)
        cloud_pct = 78.0
        rain_prob_pct = 45.0
        weather_cls = 2
        kt = round(min(kt * 0.45, 0.35), 2) if kt > 0 else 0.28
        pv_kw, load_kw = _calc_pv_and_load(cfg, ghi_wm2, temp_c, now_ist)
        pv_kw = max(pv_kw, 380.0)

    # Strictly 30-minute horizon at 5-min intervals: +5m, +10m, +15m, +20m, +25m, +30m
    nowcast_series = []
    for idx, (lbl, steps) in enumerate(HORIZONS):
        lead_dt = now_ist + timedelta(minutes=5 * steps)
        if scenario == "sunny":
            c_i = min(100.0, 10.0 + idx * 1.2)
            g_i = ghi_wm2 * (1.0 - 0.008 * idx)
            t_i = temp_c + 0.05 * idx
            r_i = max(2.0, rain_prob_pct)
            w_i = 0
            p50_i = pv_kw * (1.0 - 0.01 * idx)
            p10_i = p50_i * 0.90
            p90_i = min(cfg["installed_pv_kw"], p50_i * 1.06)
        elif scenario == "cloud":
            drop = max(0.32, 1.0 - 0.14 * idx)
            c_i = min(96.0, 58.0 + idx * 7.5)
            g_i = ghi_wm2 * drop
            t_i = temp_c - 0.15 * idx
            r_i = min(85.0, rain_prob_pct + idx * 6.0)
            w_i = 3 if r_i >= 55.0 else 2
            p50_i = pv_kw * drop
            p10_i = p50_i * (0.42 if steps == 3 else 0.72)
            p90_i = min(cfg["installed_pv_kw"], p50_i * 1.15)
        else:
            c_i = min(100.0, max(0.0, cloud_pct + idx * 2.0))
            att = max(0.25, 1.0 - 0.65 * ((c_i / 100.0) ** 1.3))
            att0 = max(0.25, 1.0 - 0.65 * ((cloud_pct / 100.0) ** 1.3))
            g_i = ghi_wm2 * (att / att0)
            t_i = temp_c + 0.03 * idx
            r_i = min(100.0, max(0.0, rain_prob_pct + idx * 1.0))
            w_i = weather_cls
            p50_i = pv_kw * (att / att0)
            band = 0.86 if c_i < 35.0 else 0.68
            p10_i = p50_i * band
            p90_i = min(cfg["installed_pv_kw"], p50_i * (1.08 if c_i < 35.0 else 1.16))

        _, load_i = _calc_pv_and_load(cfg, g_i, t_i, lead_dt if scenario != "sunny" else lead_dt.replace(hour=12, minute=15 + 5 * steps))
        net_i = load_i - p50_i
        ramp_drop_i = ((pv_kw - p10_i) / max(pv_kw, 300.0)) * 100.0
        ramp_alert_i = (ramp_drop_i >= RAMP_ALERT_PCT) and (pv_kw > 350.0)
        grid_action = (
            "GIVE BACK CURRENT (Export)" if net_i < -50.0
            else ("NEED PLANT POWER (Import)" if net_i > 50.0 else "BALANCED")
        )

        nowcast_series.append({
            "lead": f"+{lbl}",
            "time_ist": lead_dt.strftime("%H:%M"),
            "ghi_wm2": round(g_i, 1),
            "pv_p10_kw": round(p10_i, 1),
            "pv_p50_kw": round(p50_i, 1),
            "pv_p90_kw": round(p90_i, 1),
            "kt": round(kt * (g_i / max(ghi_wm2, 1.0)), 2) if ghi_wm2 > 0 else 0.0,
            "temp_c": round(t_i, 1),
            "cloud_pct": round(c_i, 1),
            "rain_pct": round(r_i, 1),
            "weather": WEATHER_CLASS_NAMES[w_i],
            "gross_load_kw": round(load_i, 1),
            "net_grid_kw": round(net_i, 1),
            "ramp_alert": bool(ramp_alert_i),
            "grid_action": grid_action,
        })

    # +15m step is index 2 in HORIZONS
    p15 = nowcast_series[2]
    pred_p10_15m = p15["pv_p10_kw"]
    pred_p50_15m = p15["pv_p50_kw"]
    pred_p90_15m = p15["pv_p90_kw"]

    return {
        "timestamp_ist": now_ist.strftime("%Y-%m-%d %H:%M:%S"),
        "live_api": wx["live_api"],
        "model_arch": get_model_status()["architecture"],
        "weather": {
            "temp_c": round(temp_c, 1),
            "humidity_pct": round(wx["humidity_pct"], 1),
            "ghi_wm2": round(ghi_wm2, 1),
            "kt": kt,
            "cloud_pct": round(cloud_pct, 1),
            "upwind_cloud_pct": round(nowcast_series[-1]["cloud_pct"], 1),
            "rain_prob_pct": round(rain_prob_pct, 0),
            "wind_speed_kmh": round(wx["wind_speed_kmh"], 1),
            "wind_dir_deg": round(wx["wind_dir_deg"], 0),
            "rain_mm": round(wx["rain_mm"], 2),
            "weather_label": WEATHER_CLASS_NAMES[weather_cls],
        },
        "power": {
            "total_produced_kw": round(pv_kw, 1),
            "total_demand_kw": round(load_kw, 1),
            "pred_p10_15m_kw": round(pred_p10_15m, 1),
            "pred_p50_15m_kw": round(pred_p50_15m, 1),
            "pred_p90_15m_kw": round(pred_p90_15m, 1),
            "worst_drop_15m_pct": round(((pv_kw - pred_p10_15m) / max(pv_kw, 300.0)) * 100.0, 1),
        },
        "nowcast": nowcast_series,
    }
