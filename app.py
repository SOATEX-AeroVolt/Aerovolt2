import os
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from forecasting_v2 import CLUSTERS, forecast_cluster_snapshot, get_model_status
from grid_control_v2 import HAS_PANDAPOWER, simulate_and_mitigate

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DASHBOARD_HTML = os.path.join(BASE_DIR, "aerovolt_substation_grid_operator_dashboard.html")

app = FastAPI(title="AeroVolt Bhubaneswar Grid API (30-Min LSTM-GRU + 10-Bus AC)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def serve_dashboard():
    if not os.path.exists(DASHBOARD_HTML):
        raise HTTPException(status_code=404, detail="Dashboard HTML not found")
    return FileResponse(DASHBOARD_HTML, media_type="text/html")


@app.get("/api/health")
def health_check():
    return {
        "status": "ok",
        "clusters": list(CLUSTERS.keys()),
        "model": get_model_status(),
        "grid_solver": "pandapower" if HAS_PANDAPOWER else "distflow",
    }


@app.get("/api/substation/{cluster_id}")
def get_substation_state(cluster_id: str, scenario: str = "live"):
    if cluster_id not in CLUSTERS:
        raise HTTPException(status_code=404, detail=f"Unknown cluster: {cluster_id}")

    snap = forecast_cluster_snapshot(cluster_id, scenario=scenario)
    power = snap["power"]

    grid_res = simulate_and_mitigate(
        cluster_name=cluster_id,
        gross_load_kw=power["total_demand_kw"],
        pv_gen_kw=power["total_produced_kw"],
        pred_p10_15m_kw=power["pred_p10_15m_kw"],
    )

    mode_tag = "Live" if snap["live_api"] else "Sim"
    if scenario == "sunny":
        mode_tag = "Noon Surplus"
    elif scenario == "cloud":
        mode_tag = "Cloud Shock"

    return {
        "source": f"AeroVolt Backend ({mode_tag} • LSTM-GRU 30m)",
        "cluster_id": cluster_id,
        "timestamp_ist": snap["timestamp_ist"],
        "model_arch": snap["model_arch"],
        "weather": snap["weather"],
        "power": power,
        "grid": {
            "health_status": grid_res["health_status"],
            "substation_p_kw": grid_res["substation_p_kw"],
            "substation_q_kvar": grid_res["substation_q_kvar"],
            "power_factor": grid_res["power_factor"],
            "feeder_i_a": grid_res["feeder_i_a"],
            "trafo_load_pct": grid_res["trafo_load_pct"],
            "line_loss_kw": grid_res["line_loss_kw"],
            "flow_direction": grid_res["flow_direction"],
            "oltc_tap": grid_res["oltc_tap"],
            "bess_dispatch_kw": grid_res["bess_dispatch_kw"],
            "inverter_q_kvar": grid_res["inverter_q_kvar"],
            "ev_hvac_shift_kw": grid_res["ev_hvac_shift_kw"],
            "bus_names": grid_res["bus_names"],
            "solver": grid_res["solver"],
            "vm_base_pu": [round(float(v), 4) for v in grid_res["vm_base_pu"]],
            "vm_ctrl_pu": [round(float(v), 4) for v in grid_res["vm_ctrl_pu"]],
            "operator_prompts": grid_res["operator_prompts"],
        },
        "nowcast": snap["nowcast"],
    }


if __name__ == "__main__":
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)
