# AeroVolt — Bhubaneswar 33/11 kV Grid Operator Dashboard

Unified local web application combining the **AeroVolt XGBoost Quantile Solar Nowcaster + pandapower AC Power Flow Engine** (`app.py`, `forecasting_v2.py`, `grid_control_v2.py`) with the **Substation Grid Operator Dashboard** (`aerovolt_substation_grid_operator_dashboard.html`).

## Quick Start

### Windows

Double-click `run.bat`, or run in **Command Prompt**:

```cmd
run.bat
```

Or in **PowerShell**:

```powershell
.\run.ps1
```

Then open **http://127.0.0.1:8000** in your browser.

#### Manual Start (Windows)

```powershell
py -3 -m venv .venv-win
.venv-win\Scripts\Activate.ps1
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

### Linux / macOS

```bash
./run.sh
```

Then open **http://127.0.0.1:8000** in your browser.

#### Manual Start (Linux / macOS with `.venv`)

```bash
source .venv/bin/activate
uvicorn app:app --host 127.0.0.1 --port 8000
```

## API Endpoints

- `GET /` — Serves the interactive Grid Operator Dashboard
- `GET /api/health` — Backend health and loaded XGBoost models
- `GET /api/substation/{cluster_id}?scenario=live|sunny|cloud` — Live/simulated XGBoost nowcast + pandapower AC power flow & mitigation directives (`Chandrasekharpur`, `Patia`, `Saheed_Nagar`)
