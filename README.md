# AeroVolt — Bhubaneswar 33/11 kV Grid Operator Dashboard

Unified local web application combining the **AeroVolt XGBoost Quantile Solar Nowcaster + pandapower AC Power Flow Engine** (`app.py`, `forecasting_v2.py`, `grid_control_v2.py`) with the **Substation Grid Operator Dashboard** (`aerovolt_substation_grid_operator_dashboard.html`).

## Quick Start

```bash
./run.sh
```

Then open **http://127.0.0.1:8000** in your browser.

### Manual Start (with `.venv`)

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000
```

## API Endpoints

- `GET /` — Serves the interactive Grid Operator Dashboard
- `GET /api/health` — Backend health and loaded XGBoost models
- `GET /api/substation/{cluster_id}?scenario=live|sunny|cloud` — Live/simulated XGBoost nowcast + pandapower AC power flow & mitigation directives (`Chandrasekharpur`, `Patia`, `Saheed_Nagar`)
