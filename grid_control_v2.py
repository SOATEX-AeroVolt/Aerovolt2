import inspect
import numpy as np

try:
    import pandapower as pp
    HAS_PANDAPOWER = True
except ImportError:
    pp = None
    HAS_PANDAPOWER = False

RAMP_ALERT_PCT = 40.0

CLUSTER_FEEDERS = {
    "Patia": {"installed_pv_kw": 2400.0, "tx_mva": 5.0, "r_ohm_km": 0.44, "bess_mwh": 2.0, "bess_max_kw": 850.0},
    "Chandrasekharpur": {"installed_pv_kw": 2800.0, "tx_mva": 5.0, "r_ohm_km": 0.50, "bess_mwh": 2.0, "bess_max_kw": 900.0},
    "Saheed_Nagar": {"installed_pv_kw": 1500.0, "tx_mva": 6.3, "r_ohm_km": 0.38, "bess_mwh": 1.5, "bess_max_kw": 750.0},
}

BUS_NAMES = [
    "33/11kV GSS", "Damana", "Patia", "KIIT", "Sailashree",
    "Niladri", "Jaydev", "Nayapalli", "Saheed Ngr", "Vani Vihar",
]

# 9 downstream 11 kV load/PV buses (indices 1..9 of the 10 LV buses)
LOAD_W = np.array([0.09, 0.12, 0.13, 0.11, 0.11, 0.12, 0.12, 0.10, 0.10])
PV_W = np.array([0.05, 0.15, 0.16, 0.13, 0.14, 0.12, 0.13, 0.06, 0.06])


def _solve_pandapower(
    cluster_name: str,
    gross_kw: float,
    pv_kw: float,
    oltc_tap: int = 0,
    bess_kw: float = 0.0,
    inv_q_bus_kvar=None,
    dr_kw: float = 0.0,
) -> dict:
    cfg = CLUSTER_FEEDERS[cluster_name]
    net = pp.create_empty_network(sn_mva=10.0)
    b_hv = pp.create_bus(net, vn_kv=33.0, name="33kV_Grid_Substation")
    lv = [pp.create_bus(net, vn_kv=11.0, name=name) for name in BUS_NAMES]
    pp.create_ext_grid(net, bus=b_hv, vm_pu=1.02)

    trafo_kwargs = dict(
        hv_bus=b_hv, lv_bus=lv[0], sn_mva=cfg["tx_mva"],
        vn_hv_kv=33.0, vn_lv_kv=11.0, vkr_percent=0.8, vk_percent=6.0,
        pfe_kw=5.0, i0_percent=0.1, tap_side="hv", tap_neutral=0,
        tap_min=-4, tap_max=4, tap_step_percent=1.25, tap_pos=oltc_tap,
    )
    if "tap_changer_type" in inspect.signature(pp.create_transformer_from_parameters).parameters:
        trafo_kwargs["tap_changer_type"] = "Ratio"
    pp.create_transformer_from_parameters(net, **trafo_kwargs)

    for i in range(9):
        pp.create_line_from_parameters(
            net, from_bus=lv[i], to_bus=lv[i + 1],
            length_km=1.1, r_ohm_per_km=cfg["r_ohm_km"], x_ohm_per_km=0.35,
            c_nf_per_km=10.0, max_i_ka=0.30,
        )

    q_bus = np.zeros(9) if inv_q_bus_kvar is None else np.asarray(inv_q_bus_kvar, dtype=float)
    adj_load = max(50.0, gross_kw + dr_kw)
    for i, b in enumerate(lv[1:]):
        p_l = (adj_load * LOAD_W[i]) / 1000.0
        pp.create_load(net, bus=b, p_mw=p_l, q_mvar=p_l * 0.38)
        pp.create_sgen(net, bus=b, p_mw=(pv_kw * PV_W[i]) / 1000.0, q_mvar=q_bus[i] / 1000.0)

    pp.create_storage(net, bus=lv[6], p_mw=-bess_kw / 1000.0, max_e_mwh=cfg["bess_mwh"], soc_percent=55.0)
    pp.runpp(net, numba=False)

    vm = net.res_bus["vm_pu"].values[1:].copy()
    sub_p = float(net.res_ext_grid["p_mw"].iloc[0] * 1000.0)
    sub_q = float(net.res_ext_grid["q_mvar"].iloc[0] * 1000.0)
    pf = abs(sub_p) / max(float(np.hypot(sub_p, sub_q)), 1e-6)
    return {
        "vm_pu": vm,
        "sub_p_kw": round(sub_p, 1),
        "sub_q_kvar": round(sub_q, 1),
        "pf": round(pf, 3),
        "feeder_i_a": round(float(net.res_line["i_from_ka"].iloc[0] * 1000.0), 1),
        "trafo_load_pct": round(float(net.res_trafo["loading_percent"].iloc[0]), 1),
        "line_loss_kw": round(float(net.res_line["pl_mw"].sum() * 1000.0), 2),
    }


def _solve_radial_ac_flow(
    cluster_name: str,
    gross_kw: float,
    pv_kw: float,
    oltc_tap: int = 0,
    bess_kw: float = 0.0,
    inv_q_bus_kvar=None,
    dr_kw: float = 0.0,
) -> dict:
    """Fast DistFlow AC radial power flow for 33/11 kV 10-bus LV feeder."""
    cfg = CLUSTER_FEEDERS[cluster_name]
    v_base_kv = 11.0
    z_base_ohm = (v_base_kv ** 2) / 10.0  # 10 MVA base
    r_line_pu = (cfg["r_ohm_km"] * 1.1) / z_base_ohm
    x_line_pu = (0.35 * 1.1) / z_base_ohm
    x_tx_pu = 0.06 * (10.0 / cfg["tx_mva"])

    v_hv = 1.02
    v_lv0 = v_hv * (1.0 - 0.0125 * oltc_tap)

    q_bus = np.zeros(9) if inv_q_bus_kvar is None else np.asarray(inv_q_bus_kvar, dtype=float)
    adj_load = max(50.0, gross_kw + dr_kw)

    p_bus_mw = np.zeros(10)
    q_bus_mvar = np.zeros(10)
    for i in range(9):
        p_l = (adj_load * LOAD_W[i]) / 1000.0
        q_l = p_l * 0.38
        p_pv = (pv_kw * PV_W[i]) / 1000.0
        q_pv = q_bus[i] / 1000.0
        p_bus_mw[i + 1] = p_l - p_pv
        q_bus_mvar[i + 1] = q_l - q_pv

    # BESS at lv[6] (index 6): positive bess_kw = discharging
    p_bus_mw[6] -= bess_kw / 1000.0

    vm = np.full(10, v_lv0)
    sub_p_mw = float(np.sum(p_bus_mw))
    sub_q_mvar = float(np.sum(q_bus_mvar))
    p_flow = np.zeros(10)
    q_flow = np.zeros(10)

    for _ in range(3):
        p_flow = np.cumsum(p_bus_mw[::-1])[::-1]
        q_flow = np.cumsum(q_bus_mvar[::-1])[::-1]
        sub_p_mw = float(p_flow[0])
        sub_q_mvar = float(q_flow[0])

        s_tx_pu = complex(sub_p_mw / 10.0, sub_q_mvar / 10.0)
        vm[0] = max(0.88, min(1.12, v_lv0 - (s_tx_pu.imag * x_tx_pu) / max(vm[0], 0.9)))

        for i in range(9):
            p_pu = p_flow[i + 1] / 10.0
            q_pu = q_flow[i + 1] / 10.0
            dv = (p_pu * r_line_pu + q_pu * x_line_pu) / max(vm[i], 0.9)
            vm[i + 1] = max(0.88, min(1.12, vm[i] - dv))

    sub_p_kw = sub_p_mw * 1000.0
    sub_q_kvar = sub_q_mvar * 1000.0
    sub_s_kva = float(np.hypot(sub_p_kw, sub_q_kvar))
    pf = abs(sub_p_kw) / max(sub_s_kva, 1e-6)

    # Line 0 current (Amps at 11 kV) & transformer loading %
    s_line0_kva = float(np.hypot(p_flow[1] * 1000.0, q_flow[1] * 1000.0))
    feeder_i_a = s_line0_kva / (np.sqrt(3.0) * v_base_kv * max(vm[0], 0.9))
    trafo_load_pct = (sub_s_kva / (cfg["tx_mva"] * 1000.0)) * 100.0
    line_loss_kw = float(np.sum(((p_flow[1:] ** 2 + q_flow[1:] ** 2) / (100.0 * (vm[:-1] ** 2))) * r_line_pu * 10000.0))

    return {
        "vm_pu": vm,
        "sub_p_kw": round(sub_p_kw, 1),
        "sub_q_kvar": round(sub_q_kvar, 1),
        "pf": round(pf, 3),
        "feeder_i_a": round(float(feeder_i_a), 1),
        "trafo_load_pct": round(float(trafo_load_pct), 1),
        "line_loss_kw": round(max(0.0, line_loss_kw), 2),
    }


def solve_feeder(
    cluster_name: str,
    gross_kw: float,
    pv_kw: float,
    oltc_tap: int = 0,
    bess_kw: float = 0.0,
    inv_q_bus_kvar=None,
    dr_kw: float = 0.0,
) -> dict:
    if HAS_PANDAPOWER:
        return _solve_pandapower(cluster_name, gross_kw, pv_kw, oltc_tap, bess_kw, inv_q_bus_kvar, dr_kw)
    return _solve_radial_ac_flow(cluster_name, gross_kw, pv_kw, oltc_tap, bess_kw, inv_q_bus_kvar, dr_kw)


def simulate_and_mitigate(
    cluster_name: str,
    gross_load_kw: float,
    pv_gen_kw: float,
    pred_p10_15m_kw: float,
    bess_soc_pct: float = 55.0,
    enable_volt_var: bool = True,
    enable_bess: bool = True,
    enable_oltc: bool = True,
    enable_ev_hvac_shift: bool = True,
) -> dict:
    cfg = CLUSTER_FEEDERS[cluster_name]
    worst_drop_pct = ((pv_gen_kw - pred_p10_15m_kw) / max(pv_gen_kw, 300.0)) * 100.0
    ramp_alert = (worst_drop_pct >= RAMP_ALERT_PCT) and (pv_gen_kw > 350.0)
    target_pv_kw = pred_p10_15m_kw if ramp_alert else pv_gen_kw

    # Stage 0: Unmitigated baseline
    base = solve_feeder(cluster_name, gross_load_kw, target_pv_kw, oltc_tap=0)
    v_max_b, v_min_b = float(base["vm_pu"].max()), float(base["vm_pu"].min())
    net_kw = gross_load_kw - target_pv_kw

    # Stage 1: Fast Solid-State Layer (BESS + EV/HVAC DR + kVA-Clamped IEEE 1547 Volt-VAR)
    bess_kw, dr_kw, prompts = 0.0, 0.0, []
    if ramp_alert:
        if enable_bess and bess_soc_pct > 20.0:
            bess_kw = min((pv_gen_kw - pred_p10_15m_kw) * 0.70, cfg["bess_max_kw"])
        if enable_ev_hvac_shift:
            dr_kw = -min(gross_load_kw * 0.12, 250.0)
        if bess_kw > 0 or dr_kw < 0:
            prompts.append(
                f"HIGH RAMP ALERT (-{worst_drop_pct:.0f}% in 15m): Dispatch BESS +{bess_kw:.0f} kW & shed HVAC {abs(dr_kw):.0f} kW"
            )
    elif net_kw < -150.0:
        if enable_bess and bess_soc_pct < 88.0:
            bess_kw = -min(abs(net_kw) * 0.55, cfg["bess_max_kw"])
        if enable_ev_hvac_shift and net_kw < -200.0:
            dr_kw = min(abs(net_kw) * 0.25, 320.0)
        if bess_kw < 0 or dr_kw > 0:
            prompts.append(
                f"Noon Reverse Surplus: Pre-charge BESS {abs(bess_kw):.0f} kW & shift EV/HVAC +{dr_kw:.0f} kW"
            )

    inv_q_bus = np.zeros(9)
    if enable_volt_var:
        droop = 0.0
        if v_max_b > 1.02:
            droop = -float(np.clip((v_max_b - 1.02) / 0.04, 0.0, 1.0))
        elif v_min_b < 0.98 or ramp_alert:
            droop = float(np.clip((0.98 - v_min_b) / 0.04, 0.35 if ramp_alert else 0.0, 1.0))

        # Per-bus IEEE 1547-2018 kVA apparent power circle clamping
        s_bus = (cfg["installed_pv_kw"] * 1.12) * PV_W
        p_bus = target_pv_kw * PV_W
        q_max_bus = np.minimum(0.44 * s_bus, np.sqrt(np.maximum(0.0, s_bus ** 2 - p_bus ** 2)))
        inv_q_bus = droop * q_max_bus
        if abs(inv_q_bus.sum()) >= 25.0:
            verb = "Absorb" if inv_q_bus.sum() < 0 else "Inject +"
            prompts.append(f"IEEE 1547 Volt-VAR: {verb}{abs(inv_q_bus.sum()):.0f} kVAR (kVA-clamped)")

    ctrl = solve_feeder(
        cluster_name, gross_load_kw, target_pv_kw, oltc_tap=0,
        bess_kw=bess_kw, inv_q_bus_kvar=inv_q_bus, dr_kw=dr_kw,
    )

    # Stage 2: Slow Mechanical OLTC ONLY if Stage 1 still leaves voltage outside [0.955, 1.045]
    oltc_tap = 0
    if enable_oltc:
        if ctrl["vm_pu"].max() > 1.045:
            oltc_tap = 2 if ctrl["vm_pu"].max() > 1.065 else 1
            prompts.append(f"Step {cluster_name} OLTC -> Tap +{oltc_tap} (buck voltage rise)")
            ctrl = solve_feeder(
                cluster_name, gross_load_kw, target_pv_kw, oltc_tap=oltc_tap,
                bess_kw=bess_kw, inv_q_bus_kvar=inv_q_bus, dr_kw=dr_kw,
            )
        elif ctrl["vm_pu"].min() < 0.955:
            oltc_tap = -2 if ctrl["vm_pu"].min() < 0.940 else -1
            prompts.append(f"Step {cluster_name} OLTC -> Tap {oltc_tap} (boost voltage sag)")
            ctrl = solve_feeder(
                cluster_name, gross_load_kw, target_pv_kw, oltc_tap=oltc_tap,
                bess_kw=bess_kw, inv_q_bus_kvar=inv_q_bus, dr_kw=dr_kw,
            )

    v_peak, v_trough = float(ctrl["vm_pu"].max()), float(ctrl["vm_pu"].min())
    health = (
        "RED" if (v_peak > 1.06 or v_trough < 0.94)
        else ("YELLOW" if (v_peak > 1.045 or v_trough < 0.96 or ctrl["sub_p_kw"] < -300.0) else "GREEN")
    )

    return {
        "cluster": cluster_name,
        "health_status": health,
        "vm_base_pu": base["vm_pu"],
        "vm_ctrl_pu": ctrl["vm_pu"],
        "substation_p_kw": ctrl["sub_p_kw"],
        "substation_q_kvar": ctrl["sub_q_kvar"],
        "power_factor": ctrl["pf"],
        "feeder_i_a": ctrl["feeder_i_a"],
        "trafo_load_pct": ctrl["trafo_load_pct"],
        "line_loss_kw": ctrl["line_loss_kw"],
        "flow_direction": "REVERSE (Export to 33kV)" if ctrl["sub_p_kw"] < 0 else "FORWARD (Import from 33kV)",
        "oltc_tap": oltc_tap,
        "bess_dispatch_kw": round(bess_kw, 1),
        "inverter_q_kvar": round(float(inv_q_bus.sum()), 1),
        "ev_hvac_shift_kw": round(dr_kw, 1),
        "bus_names": BUS_NAMES,
        "solver": "pandapower" if HAS_PANDAPOWER else "distflow",
        "operator_prompts": prompts or ["Nominal grid operation: No corrective dispatch required."],
    }
