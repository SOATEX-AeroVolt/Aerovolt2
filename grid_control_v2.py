import numpy as np

CLUSTER_FEEDERS = {
    "Patia": {"installed_pv_kw": 2400.0, "tx_mva": 5.0, "r_ohm_km": 0.40},
    "Chandrasekharpur": {"installed_pv_kw": 2800.0, "tx_mva": 5.0, "r_ohm_km": 0.45},
    "Saheed_Nagar": {"installed_pv_kw": 1500.0, "tx_mva": 6.3, "r_ohm_km": 0.36},
}

LOAD_W = np.array([0.11, 0.14, 0.13, 0.12, 0.12, 0.13, 0.13, 0.12])
PV_W = np.array([0.05, 0.15, 0.16, 0.14, 0.15, 0.12, 0.13, 0.10])


def _solve_radial_ac_flow(
    cluster_name: str,
    gross_load_kw: float,
    pv_gen_kw: float,
    inverter_q_kvar: float,
    bess_kw: float,
    oltc_tap: int,
) -> tuple[np.ndarray, float, float]:
    """Fast DistFlow AC radial power flow for 33/11 kV 9-bus feeder."""
    cfg = CLUSTER_FEEDERS[cluster_name]
    v_base_kv = 11.0
    z_base_ohm = (v_base_kv ** 2) / 10.0  # 10 MVA base
    r_line_pu = (cfg["r_ohm_km"] * 0.95) / z_base_ohm
    x_line_pu = (0.31 * 0.95) / z_base_ohm
    x_tx_pu = 0.06 * (10.0 / cfg["tx_mva"])

    # Bus 0 is 33kV HV (1.01 pu); OLTC tap shifts 11kV Bus 1 by -1.25% per +tap
    v_hv = 1.01
    v_lv1 = v_hv * (1.0 - 0.0125 * oltc_tap)

    # Net injection per LV bus (buses 2..9 -> indices 0..7 in LOAD_W/PV_W)
    p_bus_mw = np.zeros(9)
    q_bus_mvar = np.zeros(9)
    for i in range(8):
        p_l = (gross_load_kw * LOAD_W[i]) / 1000.0
        q_l = p_l * 0.32
        p_pv = (pv_gen_kw * PV_W[i]) / 1000.0
        q_pv = (inverter_q_kvar * PV_W[i]) / 1000.0
        p_bus_mw[i + 1] = p_l - p_pv
        q_bus_mvar[i + 1] = q_l - q_pv

    # BESS at Bus 7 (index 6): positive bess_kw = discharging (reduces net load)
    p_bus_mw[6] -= bess_kw / 1000.0

    # Backward-forward sweep (3 iterations)
    vm = np.full(10, v_lv1)
    vm[0] = v_hv
    sub_p_mw = float(np.sum(p_bus_mw))
    sub_q_mvar = float(np.sum(q_bus_mvar))

    for _ in range(3):
        p_flow = np.cumsum(p_bus_mw[::-1])[::-1]  # p_flow[k] = power flowing out of bus k+1
        q_flow = np.cumsum(q_bus_mvar[::-1])[::-1]
        sub_p_mw = float(p_flow[0])
        sub_q_mvar = float(q_flow[0])

        # Transformer drop (from HV bus 0 to LV bus 1)
        s_tx_pu = complex(sub_p_mw / 10.0, sub_q_mvar / 10.0)
        vm[1] = max(0.88, min(1.12, v_lv1 - (s_tx_pu.imag * x_tx_pu) / max(vm[1], 0.9)))

        for i in range(8):
            p_pu = p_flow[i + 1] / 10.0
            q_pu = q_flow[i + 1] / 10.0
            dv = (p_pu * r_line_pu + q_pu * x_line_pu) / max(vm[i + 1], 0.9)
            vm[i + 2] = max(0.88, min(1.12, vm[i + 1] - dv))

    return vm, sub_p_mw * 1000.0, sub_q_mvar * 1000.0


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
    vm_base, _, _ = _solve_radial_ac_flow(cluster_name, gross_load_kw, pv_gen_kw, 0.0, 0.0, 0)

    net_load_kw = gross_load_kw - pv_gen_kw
    worst_drop_pct = ((pv_gen_kw - pred_p10_15m_kw) / max(pv_gen_kw, 300.0)) * 100.0
    v_max_base = float(np.max(vm_base[1:]))
    v_min_base = float(np.min(vm_base[1:]))

    oltc_tap = 0
    bess_kw = 0.0
    inverter_q_kvar = 0.0
    dr_shift_kw = 0.0
    prompts = []

    if enable_oltc:
        if v_max_base > 1.045:
            oltc_tap = 2 if v_max_base > 1.06 else 1
            prompts.append(f"Step {cluster_name} OLTC to Tap +{oltc_tap} (voltage bucking)")
        elif v_min_base < 0.96:
            oltc_tap = -2 if v_min_base < 0.945 else -1
            prompts.append(f"Step {cluster_name} OLTC to Tap {oltc_tap} (voltage boost)")

    if enable_ev_hvac_shift:
        if net_load_kw < -200.0:
            dr_shift_kw = min(abs(net_load_kw) * 0.25, 350.0)
            prompts.append(f"Activate EV/HVAC load shifting (+{dr_shift_kw:.0f} kW) to soak noon surplus")
        elif worst_drop_pct >= 40.0 and pv_gen_kw > 350.0:
            dr_shift_kw = -min(gross_load_kw * 0.12, 250.0)
            prompts.append(f"Curtail non-critical HVAC load ({dr_shift_kw:.0f} kW) ahead of cloud ramp")

    if enable_bess:
        if worst_drop_pct >= 40.0 and pv_gen_kw > 350.0 and bess_soc_pct > 20.0:
            bess_kw = min((pv_gen_kw - pred_p10_15m_kw) * 0.65, 800.0)
            prompts.append(f"HIGH RAMP ALERT (-{worst_drop_pct:.0f}% P10): Dispatch BESS +{bess_kw:.0f} kW")
        elif net_load_kw < -150.0 and bess_soc_pct < 85.0:
            bess_kw = -min(abs(net_load_kw) * 0.55, 800.0)
            prompts.append(f"Pre-charge BESS ({abs(bess_kw):.0f} kW) using reverse solar export")

    if enable_volt_var:
        if v_max_base > 1.035:
            droop = float(np.clip((v_max_base - 1.035) / 0.03, 0.0, 1.0))
            inverter_q_kvar = -droop * 950.0
            prompts.append(f"Smart Inverters Volt-VAR absorbing {abs(inverter_q_kvar):.0f} kVAR")
        elif v_min_base < 0.97:
            droop = float(np.clip((0.97 - v_min_base) / 0.03, 0.0, 1.0))
            inverter_q_kvar = droop * 950.0
            prompts.append(f"Smart Inverters Volt-VAR injecting +{inverter_q_kvar:.0f} kVAR")

    vm_ctrl, sub_p_kw, sub_q_kvar = _solve_radial_ac_flow(
        cluster_name, gross_load_kw + dr_shift_kw, pv_gen_kw, inverter_q_kvar, bess_kw, oltc_tap
    )
    sub_s_kva = float(np.hypot(sub_p_kw, sub_q_kvar))
    power_factor = abs(sub_p_kw) / max(sub_s_kva, 1e-3)

    v_peak = float(np.max(vm_ctrl[1:]))
    v_trough = float(np.min(vm_ctrl[1:]))
    if v_peak > 1.06 or v_trough < 0.94:
        health_status = "RED"
    elif v_peak > 1.045 or v_trough < 0.96 or sub_p_kw < -300.0:
        health_status = "YELLOW"
    else:
        health_status = "GREEN"

    return {
        "cluster": cluster_name,
        "health_status": health_status,
        "vm_base_pu": vm_base,
        "vm_ctrl_pu": vm_ctrl,
        "substation_p_kw": round(sub_p_kw, 1),
        "substation_q_kvar": round(sub_q_kvar, 1),
        "power_factor": round(power_factor, 3),
        "flow_direction": "REVERSE (Export to 33kV)" if sub_p_kw < 0 else "FORWARD (Import from 33kV)",
        "oltc_tap": oltc_tap,
        "bess_dispatch_kw": round(bess_kw, 1),
        "inverter_q_kvar": round(inverter_q_kvar, 1),
        "ev_hvac_shift_kw": round(dr_shift_kw, 1),
        "operator_prompts": prompts or ["Nominal grid operation: No corrective dispatch required."],
    }
