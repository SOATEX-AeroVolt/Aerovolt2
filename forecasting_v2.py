import copy
import math
import os
from datetime import datetime, timedelta, timezone
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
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


def inject_stochastic_cloud_transients(df, seed: int = 42):
    out = df.copy()
    rng = np.random.default_rng(seed)
    n = len(out)
    shadow = np.ones(n, dtype=float)
    cloud = out["cloud_cover"].values.copy()

    turb = np.zeros(n, dtype=float)
    for t in range(1, n):
        sigma = 0.04 if (20.0 <= cloud[t] <= 90.0) else 0.012
        turb[t] = 0.65 * turb[t - 1] + rng.normal(0.0, sigma)

    i = 2
    while i < n - 8:
        if 20.0 <= cloud[i] <= 88.0:
            roll = rng.random()
            if roll < 0.030:
                dur = int(rng.integers(2, 6))
                drop = float(rng.uniform(0.42, 0.62))
                onset = int(rng.integers(0, 3))
                if onset == 1:
                    shadow[i - 1] = min(shadow[i - 1], 1.0 - drop * float(rng.uniform(0.15, 0.45)))
                elif onset == 2:
                    shadow[i - 2] = min(shadow[i - 2], 1.0 - drop * float(rng.uniform(0.10, 0.25)))
                    shadow[i - 1] = min(shadow[i - 1], 1.0 - drop * float(rng.uniform(0.30, 0.55)))
                shadow[i : i + dur] = np.minimum(shadow[i : i + dur], 1.0 - drop)
                cloud[i : i + dur] = np.clip(cloud[i : i + dur] + drop * 55.0, 0.0, 100.0)
                i += dur + 4
                continue
            elif roll < 0.058:
                dur = int(rng.integers(1, 3))
                dip = float(rng.uniform(0.15, 0.30))
                shadow[i : i + dur] = np.minimum(shadow[i : i + dur], 1.0 - dip)
                i += dur + 3
                continue
        i += 1

    mult = np.clip(shadow + turb, 0.15, 1.08)
    out["shortwave_radiation"] = np.clip(out["shortwave_radiation"].values * mult, 0.0, 1250.0)
    out["direct_radiation"] = np.clip(out["direct_radiation"].values * (mult ** 1.35), 0.0, 1150.0)
    out["diffuse_radiation"] = np.clip(
        out["shortwave_radiation"].values - out["direct_radiation"].values, 0.0, 650.0
    )
    out["cloud_cover"] = cloud
    return out


def fetch_bhubaneswar_5min(
    cluster_name: str = "Chandrasekharpur",
    past_days: int = 45,
    forecast_days: int = 1,
    augment_for_training: bool = False,
):
    if not HAS_PANDAS:
        raise RuntimeError("pandas is required for fetch_bhubaneswar_5min")
    cfg = CLUSTERS[cluster_name]
    try:
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": cfg["lat"],
                "longitude": cfg["lon"],
                "current": (
                    "temperature_2m,relative_humidity_2m,precipitation,weather_code,"
                    "cloud_cover,surface_pressure,wind_speed_10m,wind_direction_10m,shortwave_radiation"
                ),
                "minutely_15": ",".join([
                    "temperature_2m", "relative_humidity_2m", "precipitation",
                    "shortwave_radiation", "direct_radiation", "diffuse_radiation",
                    "wind_speed_10m", "wind_direction_10m", "weather_code",
                ]),
                "hourly": (
                    "cloud_cover,cloud_cover_low,cloud_cover_mid,cloud_cover_high,"
                    "surface_pressure,precipitation_probability"
                ),
                "past_days": past_days,
                "forecast_days": forecast_days,
                "timezone": "Asia/Kolkata",
            },
            timeout=15,
        )
        resp.raise_for_status()
        payload = resp.json()
        curr = payload.get("current", {})

        df_15 = pd.DataFrame(payload["minutely_15"])
        df_15["time"] = pd.to_datetime(df_15["time"])
        df_15.set_index("time", inplace=True)
        wmo_5 = df_15[["weather_code"]].resample("5min").ffill().bfill()
        df_5 = df_15.drop(columns=["weather_code"]).ffill().bfill().resample("5min").interpolate(method="time")
        df_5["weather_code"] = wmo_5["weather_code"]

        df_hr = pd.DataFrame(payload["hourly"])
        df_hr["time"] = pd.to_datetime(df_hr["time"])
        df_hr.set_index("time", inplace=True)
        df_hr_5 = df_hr.ffill().bfill().resample("5min").interpolate(method="time")

        df = df_5.join(df_hr_5, how="left").ffill().bfill()
        if augment_for_training:
            df = inject_stochastic_cloud_transients(df)
        return df, curr, "LIVE_OPEN_METEO"
    except Exception as exc:
        rng = np.random.default_rng(42)
        now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("5min")
        idx = pd.date_range(
            start=now_ist - pd.Timedelta(days=past_days),
            end=now_ist + pd.Timedelta(hours=2),
            freq="5min",
        )
        _, ghi_clear = compute_clear_sky_ghi(idx, cfg["lat"], cfg["lon"])
        hr = idx.hour + idx.minute / 60.0
        temp = 27.0 - 5.5 * np.cos(2.0 * np.pi * (hr - 4.0) / 24.0) + rng.normal(0, 0.4, len(idx))
        cloud = np.clip(40.0 + 35.0 * np.sin(np.linspace(0, 16 * np.pi, len(idx))) + rng.normal(0, 10, len(idx)), 0, 100)
        kt_base = np.clip(1.0 - 0.65 * ((cloud / 100.0) ** 2) + rng.normal(0, 0.04, len(idx)), 0.15, 1.02)
        ghi = ghi_clear * kt_base
        direct = ghi * np.clip(1.0 - 0.75 * (cloud / 100.0), 0.1, 0.85)
        rain_prob = np.clip((cloud - 45.0) * 1.6 + rng.normal(0, 5, len(idx)), 0, 100)
        precip = np.where(rain_prob > 65.0, rng.exponential(0.5, len(idx)), 0.0)
        wmo = np.where(precip > 1.0, 63, np.where(precip > 0.0, 51, np.where(cloud > 75, 3, np.where(cloud > 25, 2, 0))))
        df = pd.DataFrame({
            "temperature_2m": temp,
            "relative_humidity_2m": np.clip(58.0 + 0.30 * cloud + rng.normal(0, 3, len(idx)), 25, 98),
            "precipitation": precip,
            "shortwave_radiation": ghi,
            "direct_radiation": direct,
            "diffuse_radiation": np.maximum(0.0, ghi - direct),
            "wind_speed_10m": np.clip(9.0 + rng.normal(0, 2.5, len(idx)), 2.0, 26.0),
            "wind_direction_10m": (180.0 + np.cumsum(rng.normal(0, 2.0, len(idx)))) % 360.0,
            "weather_code": wmo,
            "cloud_cover": cloud,
            "cloud_cover_low": np.clip(cloud * 0.6, 0, 100),
            "cloud_cover_mid": np.clip(cloud * 0.3, 0, 100),
            "cloud_cover_high": np.clip(cloud * 0.2, 0, 100),
            "surface_pressure": 1010.0 + rng.normal(0, 2.0, len(idx)),
            "precipitation_probability": rain_prob,
        }, index=idx)
        df = inject_stochastic_cloud_transients(df)
        last = df[df.index <= now_ist].iloc[-1]
        curr = {
            "time": now_ist.strftime("%Y-%m-%dT%H:%M"),
            "temperature_2m": round(float(last["temperature_2m"]), 1),
            "relative_humidity_2m": round(float(last["relative_humidity_2m"]), 0),
            "cloud_cover": round(float(last["cloud_cover"]), 0),
            "shortwave_radiation": round(float(last["shortwave_radiation"]), 1),
            "wind_speed_10m": round(float(last["wind_speed_10m"]), 1),
            "wind_direction_10m": round(float(last["wind_direction_10m"]), 0),
        }
        return df, curr, f"SYNTHETIC_FALLBACK ({type(exc).__name__})"


def engineer_features(
    df,
    cluster_name: str = "Chandrasekharpur",
    is_training: bool = True,
    add_load_noise: bool = True,
):
    cfg = CLUSTERS[cluster_name]
    f = df.copy()

    elev_deg, ghi_clear = compute_clear_sky_ghi(f.index, cfg["lat"], cfg["lon"])
    f["solar_elev_deg"] = elev_deg
    f["ghi_clear"] = ghi_clear

    f["kt"] = np.where(f["ghi_clear"] > 25.0, np.clip(f["shortwave_radiation"] / f["ghi_clear"], 0.0, 1.25), 0.0)
    f["diffuse_fraction"] = np.where(
        f["shortwave_radiation"] > 20.0,
        np.clip(f["diffuse_radiation"] / f["shortwave_radiation"], 0.0, 1.0),
        0.0,
    )
    f["direct_ratio"] = np.where(
        f["shortwave_radiation"] > 20.0,
        np.clip(f["direct_radiation"] / f["shortwave_radiation"], 0.0, 1.0),
        0.0,
    )

    rh_safe = np.clip(f["relative_humidity_2m"].values, 5.0, 100.0)
    gamma = (17.27 * f["temperature_2m"].values) / (237.7 + f["temperature_2m"].values) + np.log(rh_safe / 100.0)
    dew_point = (237.7 * gamma) / (17.27 - gamma)
    f["dew_point_depression"] = f["temperature_2m"].values - dew_point
    f["pressure_tendency_30m"] = f["surface_pressure"] - f["surface_pressure"].shift(6)

    f["pv_gen_kw"] = ghi_to_pv_kw(f["shortwave_radiation"].values, f["temperature_2m"].values, cfg["installed_pv_kw"])
    f["weather_class"] = [wmo_to_class(v) for v in f["weather_code"].values]
    f["rain_target"] = np.clip(
        np.maximum(f["precipitation_probability"].values / 100.0, (f["precipitation"].values > 0.05).astype(float)),
        0.0,
        1.0,
    )

    hr = f.index.hour + f.index.minute / 60.0
    doy = f.index.dayofyear
    is_weekend = (f.index.dayofweek >= 5).astype(float)
    f["is_weekend"] = is_weekend

    cdh = np.maximum(0.0, f["temperature_2m"].values - 26.0)
    base = cfg["base_load_kw"]
    if cfg["type"] == "Commercial":
        profile = 0.40 + 0.52 * np.exp(-((hr - 14.0) ** 2) / 14.0) * (1.0 - 0.25 * is_weekend)
    else:
        profile = (
            0.44
            + 0.20 * np.exp(-((hr - 9.5) ** 2) / 5.0)
            + 0.45 * np.exp(-((hr - 20.5) ** 2) / 6.0) * (1.0 + 0.05 * is_weekend)
        )
    gross = base * profile + cdh * (base * 0.022)
    if add_load_noise and len(f) > 1:
        rng_l = np.random.default_rng(101)
        ar = np.zeros(len(f), dtype=float)
        for t in range(1, len(f)):
            ar[t] = 0.88 * ar[t - 1] + rng_l.normal(0.0, base * 0.016)
        gross = np.maximum(200.0, gross + ar)
    f["gross_load_kw"] = gross
    f["net_load_kw"] = f["gross_load_kw"] - f["pv_gen_kw"]

    f["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    f["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    f["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    f["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    f["wind_sin"] = np.sin(np.radians(f["wind_direction_10m"]))
    f["wind_cos"] = np.cos(np.radians(f["wind_direction_10m"]))
    f["upwind_advection_min"] = np.clip((6.0 / np.maximum(f["wind_speed_10m"], 2.0)) * 60.0, 5.0, 90.0)

    for steps, lbl in [(1, "5m"), (2, "10m"), (3, "15m"), (6, "30m"), (12, "60m")]:
        f[f"kt_lag_{lbl}"] = f["kt"].shift(steps)

    f["kt_ramp_5m"] = f["kt"] - f["kt_lag_5m"]
    f["kt_ramp_10m"] = f["kt"] - f["kt_lag_10m"]
    f["kt_ramp_15m"] = f["kt"] - f["kt_lag_15m"]
    f["kt_accel_5m"] = f["kt_ramp_5m"] - f["kt_ramp_5m"].shift(1)
    f["cloud_ramp_15m"] = f["cloud_cover"] - f["cloud_cover"].shift(3)
    f["temp_ramp_15m"] = f["temperature_2m"] - f["temperature_2m"].shift(3)
    f["kt_rolling_std_15m"] = f["kt"].rolling(3).std()
    f["kt_rolling_std_30m"] = f["kt"].rolling(6).std()
    f["kt_min_15m"] = f["kt"].rolling(3).min()
    f["kt_max_15m"] = f["kt"].rolling(3).max()

    if is_training:
        for lbl, steps in HORIZONS:
            f[f"target_kt_{lbl}"] = f["kt"].shift(-steps)
            f[f"target_pv_{lbl}"] = f["pv_gen_kw"].shift(-steps)
            f[f"target_gross_{lbl}"] = f["gross_load_kw"].shift(-steps)
            f[f"target_temp_delta_{lbl}"] = f["temperature_2m"].shift(-steps) - f["temperature_2m"]
            f[f"target_temp_{lbl}"] = f["temperature_2m"].shift(-steps)
            f[f"target_cloud_{lbl}"] = f["cloud_cover"].shift(-steps) / 100.0
            f[f"target_rain_{lbl}"] = f["rain_target"].shift(-steps)
            f[f"target_weather_{lbl}"] = f["weather_class"].shift(-steps)
            f[f"future_ghi_clear_{lbl}"] = f["ghi_clear"].shift(-steps)
            f[f"future_temp_{lbl}"] = f["temperature_2m"].shift(-steps)
        return f.dropna()

    return f.bfill().ffill()


def make_windows(X_scaled: np.ndarray, lookback: int = LOOKBACK) -> np.ndarray:
    win = sliding_window_view(X_scaled, window_shape=lookback, axis=0)
    return np.transpose(win, (0, 2, 1)).copy().astype(np.float32)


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


def train_30m_model(
    cluster_name: str = "Chandrasekharpur",
    epochs: int = 38,
    batch_size: int = 128,
    model_path: str = DEFAULT_MODEL_PATH,
) -> dict:
    if not (HAS_TORCH and HAS_PANDAS):
        raise RuntimeError("torch and pandas are required to train the 30m LSTM-GRU model")

    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.dirname(model_path), exist_ok=True)

    raw_df, _, data_source = fetch_bhubaneswar_5min(
        cluster_name, past_days=45, forecast_days=1, augment_for_training=True
    )
    now_ist = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("5min")
    hist_raw = raw_df[raw_df.index <= now_ist]
    if len(hist_raw) < 1500:
        hist_raw = raw_df

    df_hist = engineer_features(hist_raw, cluster_name, is_training=True, add_load_noise=True)
    n = len(df_hist)
    i_tr, i_va, i_cal = int(n * 0.60), int(n * 0.75), int(n * 0.875)
    tr_df = df_hist.iloc[:i_tr].copy()
    va_df = df_hist.iloc[i_tr:i_va].copy()
    cal_df = df_hist.iloc[i_va:i_cal].copy()

    x_scaler = PortableScaler().fit(tr_df[FEATURE_COLS].values)

    def build_split(part_df):
        X_seq = make_windows(x_scaler.transform(part_df[FEATURE_COLS].values), LOOKBACK)
        meta = part_df.iloc[LOOKBACK - 1 :].copy()
        y_kt = meta[[f"target_kt_{lbl}" for lbl, _ in HORIZONS]].values.astype(np.float32)
        y_td = meta[[f"target_temp_delta_{lbl}" for lbl, _ in HORIZONS]].values.astype(np.float32)
        y_cl = meta[[f"target_cloud_{lbl}" for lbl, _ in HORIZONS]].values.astype(np.float32)
        y_rn = meta[[f"target_rain_{lbl}" for lbl, _ in HORIZONS]].values.astype(np.float32)
        y_wc = meta[[f"target_weather_{lbl}" for lbl, _ in HORIZONS]].values.astype(np.int64)

        day_mask = (meta["ghi_clear"].values > 25.0).astype(np.float32)
        cur_kt = meta["kt"].values[:, None]
        max_drop = np.max(cur_kt - y_kt, axis=1)
        ramp_w = np.where((max_drop >= 0.25) & (day_mask > 0), 3.5, 1.0).astype(np.float32) * day_mask
        return X_seq, y_kt, y_td, y_cl, y_rn, y_wc, ramp_w, meta

    X_tr, ykt_tr, ytd_tr, ycl_tr, yrn_tr, ywc_tr, rw_tr, _ = build_split(tr_df)
    X_va, ykt_va, ytd_va, ycl_va, yrn_va, ywc_va, rw_va, _ = build_split(va_df)
    X_ca, ykt_ca, _, _, _, _, _, ca_meta = build_split(cal_df)

    train_loader = DataLoader(
        TensorDataset(
            torch.from_numpy(X_tr), torch.from_numpy(ykt_tr), torch.from_numpy(ytd_tr),
            torch.from_numpy(ycl_tr), torch.from_numpy(yrn_tr), torch.from_numpy(ywc_tr),
            torch.from_numpy(rw_tr),
        ),
        batch_size=batch_size,
        shuffle=True,
    )
    q_tensor = torch.tensor(QUANTILE_ALPHAS, dtype=torch.float32, device=device).view(1, 1, 3)

    def multitask_loss(out, b_kt, b_td, b_cl, b_rn, b_wc, b_rw):
        err = b_kt.unsqueeze(-1) - out["solar_q"]
        pinball = torch.maximum(q_tensor * err, (q_tensor - 1.0) * err).mean(dim=(1, 2))
        loss_solar = (pinball * b_rw).sum() / torch.clamp(b_rw.sum(), min=1.0)
        loss_temp = F.smooth_l1_loss(out["temp_delta"], b_td)
        loss_cloud = F.smooth_l1_loss(out["cloud_frac"], b_cl)
        loss_rain = F.binary_cross_entropy_with_logits(out["rain_logits"], b_rn)
        loss_weather = F.cross_entropy(out["weather_logits"].reshape(-1, 5), b_wc.reshape(-1))
        return 2.5 * loss_solar + 0.4 * loss_temp + 0.6 * loss_cloud + 0.35 * loss_rain + 0.25 * loss_weather

    model = MultiTaskLSTMGRU30mNet(n_features=len(FEATURE_COLS), hidden_dim=80, n_horizons=N_HORIZONS).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4)

    va_t = [
        torch.from_numpy(X_va).to(device), torch.from_numpy(ykt_va).to(device),
        torch.from_numpy(ytd_va).to(device), torch.from_numpy(ycl_va).to(device),
        torch.from_numpy(yrn_va).to(device), torch.from_numpy(ywc_va).to(device),
        torch.from_numpy(rw_va).to(device),
    ]

    best_val, best_state, patience = float("inf"), copy.deepcopy(model.state_dict()), 0
    for ep in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            xb, b_kt, b_td, b_cl, b_rn, b_wc, b_rw = [t.to(device) for t in batch]
            opt.zero_grad()
            loss = multitask_loss(model(xb), b_kt, b_td, b_cl, b_rn, b_wc, b_rw)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        model.eval()
        with torch.no_grad():
            val_loss = multitask_loss(model(va_t[0]), *va_t[1:]).item()
        sched.step(val_loss)
        if val_loss < best_val - 1e-4:
            best_val, best_state, patience = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            patience += 1
            if patience >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()

    ca_day = ca_meta["ghi_clear"].values > 25.0
    conformal_q = [0.0] * N_HORIZONS
    if ca_day.sum() >= 10:
        with torch.no_grad():
            ca_sq = model(torch.from_numpy(X_ca[ca_day]).to(device))["solar_q"].cpu().numpy()
        y_ca_d = ykt_ca[ca_day]
        cqr_lvl = min(1.0, float(np.ceil((len(y_ca_d) + 1) * 0.80) / len(y_ca_d)))
        conformal_q = [
            float(np.clip(np.quantile(np.maximum(ca_sq[:, h, 0] - y_ca_d[:, h], y_ca_d[:, h] - ca_sq[:, h, 2]), cqr_lvl), -0.10, 0.30))
            for h in range(N_HORIZONS)
        ]

    lx_scaler = PortableScaler().fit(tr_df[LOAD_COLS].values)
    ly_scaler = PortableScaler().fit(tr_df[["gross_load_kw"]].values)
    load_target_cols = ["gross_load_kw"] + [f"target_gross_{lbl}" for lbl, _ in HORIZONS]
    X_ltr = make_windows(lx_scaler.transform(tr_df[LOAD_COLS].values), LOOKBACK)
    y_ltr = ly_scaler.transform(tr_df.iloc[LOOKBACK - 1 :][load_target_cols].values).astype(np.float32)

    load_loader = DataLoader(TensorDataset(torch.from_numpy(X_ltr), torch.from_numpy(y_ltr)), batch_size=128, shuffle=True)
    load_net = GRULoad30mNet(n_features=len(LOAD_COLS), hidden_dim=48, n_outputs=N_HORIZONS + 1).to(device)
    l_opt = torch.optim.AdamW(load_net.parameters(), lr=3e-3, weight_decay=1e-4)
    for _ in range(25):
        load_net.train()
        for xb, yb in load_loader:
            xb, yb = xb.to(device), yb.to(device)
            l_opt.zero_grad()
            F.smooth_l1_loss(load_net(xb), yb).backward()
            l_opt.step()
    load_net.eval()

    torch.save({
        "cluster_name": cluster_name,
        "data_source": data_source,
        "horizons": HORIZONS,
        "multitask_state": model.state_dict(),
        "load_state": load_net.state_dict(),
        "x_scaler": x_scaler.to_dict(),
        "lx_scaler": lx_scaler.to_dict(),
        "ly_scaler": ly_scaler.to_dict(),
        "conformal_q": conformal_q,
    }, model_path)
    _MODEL_CACHE.pop(model_path, None)
    return load_artifacts(model_path)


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
        resp = requests.get(url, params=params, timeout=2.5)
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


def _predict_with_lstm_gru(cluster_name: str, artifacts: dict) -> dict | None:
    if not (HAS_TORCH and HAS_PANDAS):
        return None
    try:
        cfg = CLUSTERS[cluster_name]
        live_raw, _, src = fetch_bhubaneswar_5min(
            cluster_name, past_days=2, forecast_days=1, augment_for_training=False
        )
        now_ref = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).floor("5min")
        past_df = live_raw[live_raw.index <= now_ref].tail(36).copy()
        if len(past_df) < LOOKBACK:
            return None
        feat = engineer_features(past_df, cluster_name, is_training=False, add_load_noise=False)

        last_ts = feat.index[-1]
        cur_temp = float(feat["temperature_2m"].iloc[-1])
        cur_pv = float(feat["pv_gen_kw"].iloc[-1])
        cur_ghi = float(feat["shortwave_radiation"].iloc[-1])
        cur_kt = float(feat["kt"].iloc[-1])
        cur_cloud = float(feat["cloud_cover"].iloc[-1])
        cur_hum = float(feat["relative_humidity_2m"].iloc[-1])
        cur_wind_spd = float(feat["wind_speed_10m"].iloc[-1])
        cur_wind_dir = float(feat["wind_direction_10m"].iloc[-1])
        cur_rain_mm = float(feat["precipitation"].iloc[-1])
        cur_rain_prob = float(feat["precipitation_probability"].iloc[-1])
        cur_wc = int(feat["weather_class"].iloc[-1])

        device = artifacts["device"]
        x_win = artifacts["x_scaler"].transform(feat[FEATURE_COLS].iloc[-LOOKBACK:].values)[None, :, :]
        lx_win = artifacts["lx_scaler"].transform(feat[LOAD_COLS].iloc[-LOOKBACK:].values)[None, :, :]

        with torch.no_grad():
            out = artifacts["model"](torch.from_numpy(x_win).to(device))
            load_preds = artifacts["ly_scaler"].inverse_transform(
                artifacts["load_net"](torch.from_numpy(lx_win).to(device)).cpu().numpy()
            ).ravel()

        sq = out["solar_q"].cpu().numpy()[0]
        td = out["temp_delta"].cpu().numpy()[0]
        cl = np.clip(out["cloud_frac"].cpu().numpy()[0] * 100.0, 0.0, 100.0)
        rn = np.clip(torch.sigmoid(out["rain_logits"]).cpu().numpy()[0] * 100.0, 0.0, 100.0)
        wc = out["weather_logits"].argmax(dim=-1).cpu().numpy()[0]
        cqr_q = artifacts["conformal_q"]

        est_gross_now = float(max(200.0, load_preds[0]))
        nowcast_series = []
        for h_idx, (lbl, steps) in enumerate(HORIZONS):
            fut_ts = last_ts + pd.Timedelta(minutes=5 * steps)
            _, fut_clr = compute_clear_sky_ghi(pd.DatetimeIndex([fut_ts]), cfg["lat"], cfg["lon"])
            clr_val = float(fut_clr[0])
            qc = float(cqr_q[h_idx])

            kt50 = float(np.clip(sq[h_idx, 1], 0.0, 1.25))
            kt10 = float(np.clip(min(sq[h_idx, 0] - qc, kt50), 0.0, 1.25))
            kt90 = float(np.clip(max(sq[h_idx, 2] + qc, kt50), 0.0, 1.25))

            pred_temp = round(cur_temp + float(td[h_idx]), 1)
            p10_kw = float(ghi_to_pv_kw(kt10 * clr_val, pred_temp, cfg["installed_pv_kw"])) if clr_val > 25.0 else 0.0
            p50_kw = float(ghi_to_pv_kw(kt50 * clr_val, pred_temp, cfg["installed_pv_kw"])) if clr_val > 25.0 else 0.0
            p90_kw = float(ghi_to_pv_kw(kt90 * clr_val, pred_temp, cfg["installed_pv_kw"])) if clr_val > 25.0 else 0.0
            ghi_pred = kt50 * clr_val if clr_val > 25.0 else 0.0

            est_load = float(max(200.0, load_preds[h_idx + 1]))
            net_kw = est_load - p50_kw
            ramp_drop_pct = ((cur_pv - p10_kw) / max(cur_pv, 300.0)) * 100.0
            ramp_alert = (ramp_drop_pct >= RAMP_ALERT_PCT) and (cur_pv > 350.0)
            grid_action = (
                "GIVE BACK CURRENT (Export)" if net_kw < -50.0
                else ("NEED PLANT POWER (Import)" if net_kw > 50.0 else "BALANCED")
            )

            nowcast_series.append({
                "lead": f"+{lbl}",
                "time_ist": fut_ts.strftime("%H:%M"),
                "ghi_wm2": round(ghi_pred, 1),
                "pv_p10_kw": round(p10_kw, 1),
                "pv_p50_kw": round(p50_kw, 1),
                "pv_p90_kw": round(p90_kw, 1),
                "kt": round(kt50, 2),
                "temp_c": pred_temp,
                "cloud_pct": round(float(cl[h_idx]), 1),
                "rain_pct": round(float(rn[h_idx]), 1),
                "weather": WEATHER_CLASS_NAMES[int(wc[h_idx])],
                "gross_load_kw": round(est_load, 1),
                "net_grid_kw": round(net_kw, 1),
                "ramp_alert": bool(ramp_alert),
                "grid_action": grid_action,
            })

        p15 = nowcast_series[2]
        return {
            "timestamp_ist": last_ts.strftime("%Y-%m-%d %H:%M:%S"),
            "live_api": src == "LIVE_OPEN_METEO",
            "model_arch": "MultiTaskLSTMGRU30m + GRULoad30m + CQR",
            "weather": {
                "temp_c": round(cur_temp, 1),
                "humidity_pct": round(cur_hum, 1),
                "ghi_wm2": round(cur_ghi, 1),
                "kt": round(cur_kt, 2),
                "cloud_pct": round(cur_cloud, 1),
                "upwind_cloud_pct": round(nowcast_series[-1]["cloud_pct"], 1),
                "rain_prob_pct": round(cur_rain_prob, 0),
                "wind_speed_kmh": round(cur_wind_spd, 1),
                "wind_dir_deg": round(cur_wind_dir, 0),
                "rain_mm": round(cur_rain_mm, 2),
                "weather_label": WEATHER_CLASS_NAMES[cur_wc],
            },
            "power": {
                "total_produced_kw": round(cur_pv, 1),
                "total_demand_kw": round(est_gross_now, 1),
                "pred_p10_15m_kw": round(p15["pv_p10_kw"], 1),
                "pred_p50_15m_kw": round(p15["pv_p50_kw"], 1),
                "pred_p90_15m_kw": round(p15["pv_p90_kw"], 1),
                "worst_drop_15m_pct": round(((cur_pv - p15["pv_p10_kw"]) / max(cur_pv, 300.0)) * 100.0, 1),
            },
            "nowcast": nowcast_series,
        }
    except Exception:
        return None


def forecast_cluster_snapshot(cluster_name: str, scenario: str = "live") -> dict:
    if scenario == "live":
        artifacts = load_artifacts()
        if artifacts is not None:
            ml_snap = _predict_with_lstm_gru(cluster_name, artifacts)
            if ml_snap is not None:
                return ml_snap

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

        _, load_i = _calc_pv_and_load(
            cfg, g_i, t_i,
            lead_dt if scenario != "sunny" else lead_dt.replace(hour=12, minute=15 + 5 * steps),
        )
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
