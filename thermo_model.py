"""
thermo_model.py  --  THE ENGINE (no GUI code lives here)
=========================================================
Transient two-node (core + skin) human thermal model with a negative-feedback
thermoregulation controller (sweating, vasodilation, vasoconstriction, shivering).

Design principle from the AME 310 handout:
    "The thermodynamic simulation is the engine, the interface is the laboratory,
     and the missions are the game."

Sources for equations/parameters
--------------------------------
[1] Yuan et al., "Unraveling thermal response of human body to steady and transient
    thermal environments: A non-Fourier bioheat transfer model and its validation",
    Building and Environment 288 (2026) 113926.   -> Eqs. (5)-(25), Table 1 / Sec. 2.3-2.4
[2] Gagge, A.P., "An effective temperature scale based on a simple model of human
    physiological regulatory response", ASHRAE Trans. 77 (1971) 247-262. (two-node model)
[3] DuBois & DuBois (1916), body surface area:  A_D = 0.202 m^0.425 L^0.725
[4] Cb = 3470 J/(kg K) whole-body specific heat (same value used in the original prototype).
[5] ASHRAE Handbook - Fundamentals (2013): clo = 0.155 m^2 K/W, Lewis ratio 16.5 K/kPa,
    radiative coefficient ~4.7 W/(m^2 K).

Energy balances (per m^2 of body surface, W/m^2)  [1, Eqs. 18-19]
    (1-a) m Cb / A_D  dTcr/dt = M - W - Q_res - Q_cr,sk
         a  m Cb / A_D  dTsk/dt = Q_cr,sk - Q_dry - Q_evap

First-law bookkeeping (whole body, W):
    dU/dt = A_D (M - W - Q_res - Q_dry - Q_evap)     with U = m Cb [(1-a) Tcr + a Tsk]
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional

import numpy as np

# --------------------------------------------------------------------------- constants
MASS = 70.0            # kg
HEIGHT = 1.75          # m
CB = 3470.0            # J/(kg K)   [4]
C_BL = 4187.0          # J/(kg K)   blood specific heat
HFG = 2.43e6           # J/kg       latent heat of sweat
T_CR_N = 36.8          # degC neutral core temperature   [1, Sec 2.4]
T_SK_N = 33.7          # degC neutral skin temperature   [1, Sec 2.4]
K_EFF = 5.28           # W/(m^2 K) core-skin tissue conductance (Gagge)  [2]
H_RAD = 4.7            # W/(m^2 K) linearised radiation coefficient       [5]
MBL_N = 6.3 / 3600.0   # kg/(m^2 s) neutral skin blood flow               [1, Eq. 9]
CLO = 0.155            # m^2 K/W per clo                                  [5]
LEWIS = 16.5           # K/kPa                                            [5]


def dubois_area(m: float = MASS, L: float = HEIGHT) -> float:
    """Body surface area, m^2   [1, Eq. 20]."""
    return 0.202 * m ** 0.425 * L ** 0.725


AD = dubois_area()
# Skin mass fraction at neutral blood flow [1, Eq. 10]. Held CONSTANT in the integration so that
# the stored-energy expression is an exact state function (see Assumptions).
ALPHA = 0.0418 + 0.745 / (3600 * MBL_N + 0.585)
T_BD_N = ALPHA * T_SK_N + (1 - ALPHA) * T_CR_N
C_CORE = (1 - ALPHA) * MASS * CB / AD   # J/(m^2 K) thermal capacitance per area
C_SKIN = ALPHA * MASS * CB / AD


def psat(T_c: float) -> float:
    """Saturation vapour pressure of water, kPa (Gagge/ASHRAE Antoine form)."""
    return 0.1333 * math.exp(18.6686 - 4030.183 / (T_c + 235.0))


# --------------------------------------------------------------------------- scenario
@dataclass
class Scenario:
    t_air: float = 25.0          # degC   (air = mean radiant temperature)
    rh: float = 40.0             # %
    h_conv: float = 5.0          # W/(m^2 K) convection coefficient (wind / fan)
    clo: float = 0.6             # clothing insulation
    activity_w: float = 108.0    # W whole-body metabolic heat (sitting quietly ~ 108 W)
    duration_min: float = 60.0
    t_core0: float = 36.8
    t_skin0: Optional[float] = None   # None -> neutral skin temp offset with core
    regulation: bool = True      # feedback controller ON/OFF (OFF = passive, open-loop)
    step_time_min: float = 0.0   # 0 = no step change
    t_air_2: float = 25.0        # air temperature after the step
    alternate_min: float = 0.0   # >0: air alternates t_air <-> t_air_2 every N min (paper Case C1)
    dt: float = 5.0              # s  RK4 time step
    label: str = ""

    def air_temp(self, t_s: float) -> float:
        if self.alternate_min > 0:
            return self.t_air if int(t_s // (self.alternate_min * 60)) % 2 == 0 else self.t_air_2
        if self.step_time_min > 0 and t_s >= self.step_time_min * 60:
            return self.t_air_2
        return self.t_air


# --------------------------------------------------------------------------- physics
def heat_flows(Tcr: float, Tsk: float, Ta: float, sc: Scenario) -> Dict[str, float]:
    """All heat flows (W/m^2) and controller signals for one state."""
    Tbd = ALPHA * Tsk + (1 - ALPHA) * Tcr
    if sc.regulation:                                              # [1, Eqs. 21-25]
        w_cr, c_cr = max(0.0, Tcr - T_CR_N), max(0.0, T_CR_N - Tcr)
        w_sk, c_sk = max(0.0, Tsk - T_SK_N), max(0.0, T_SK_N - Tsk)
        w_bd = max(0.0, Tbd - T_BD_N)
        mbl = (6.3 + 200.0 * w_cr) / (3600.0 * (1.0 + 0.5 * c_sk))  # [1, Eq. 9]
        m_shiv = 19.4 * c_sk * c_cr                                 # [1, Eq. 7]
        m_rsw = 4.7e-5 * w_bd * math.exp(w_sk / 10.7)               # [1, Eq. 13]
    else:
        w_cr = c_cr = w_sk = c_sk = w_bd = m_shiv = m_rsw = 0.0
        mbl = MBL_N

    M = sc.activity_w / AD + m_shiv                    # total metabolic heat, W/m^2  [1, Eq. 6]
    Pa = sc.rh / 100.0 * psat(Ta)
    q_cr_sk = (K_EFF + C_BL * mbl) * (Tcr - Tsk)       # [1, Eq. 8]
    q_res = 0.0014 * M * (34.0 - Ta) + 0.0173 * M * (5.87 - Pa)   # [1, Eq. 5]
    R_cl = CLO * sc.clo
    q_dry = (Tsk - Ta) / (R_cl + 1.0 / (sc.h_conv + H_RAD))       # conv + rad through clothing
    R_e = 1.0 / (16.7 * sc.h_conv) + R_cl / LEWIS                 # [1, Eq. 17], clothing added
    e_max = max(0.0, (psat(Tsk) - Pa) / R_e)
    w_rsw = min(1.0, m_rsw * HFG / e_max) if e_max > 0 else 0.0   # [1, Eq. 16] (capped at 1)
    w_skin = 0.06 + 0.94 * w_rsw                                  # [1, Eqs. 14-15]
    q_evap = w_skin * e_max
    return dict(Tbd=Tbd, WSIG_cr=w_cr, CSIG_cr=c_cr, WSIG_sk=w_sk, CSIG_sk=c_sk, WSIG_bd=w_bd,
                mbl=mbl, M=M, M_shiv=m_shiv, m_rsw=m_rsw, q_cr_sk=q_cr_sk, q_res=q_res,
                q_dry=q_dry, q_evap=q_evap, e_max=e_max, w_rsw=w_rsw,
                q_net=M - q_res - q_dry - q_evap)


STATE_NAMES = ["Tcr", "Tsk", "Qnet_J", "Egen_J", "Eshiv_J", "Sweat_kg", "Qevap_J"]


def rhs(t: float, y: np.ndarray, sc: Scenario) -> np.ndarray:
    Tcr, Tsk = y[0], y[1]
    f = heat_flows(Tcr, Tsk, sc.air_temp(t), sc)
    return np.array([
        (f["M"] - f["q_cr_sk"] - f["q_res"]) / C_CORE,
        (f["q_cr_sk"] - f["q_dry"] - f["q_evap"]) / C_SKIN,
        AD * f["q_net"],            # net heat added to body, W
        AD * f["M"],                # internally generated heat, W
        AD * f["M_shiv"],           # shivering heat, W
        AD * f["m_rsw"],            # sweat produced, kg/s
        AD * f["q_evap"],           # evaporative loss, W
    ])


def rk4_step(t: float, y: np.ndarray, dt: float, sc: Scenario) -> np.ndarray:
    k1 = rhs(t, y, sc)
    k2 = rhs(t + dt / 2, y + dt / 2 * k1, sc)
    k3 = rhs(t + dt / 2, y + dt / 2 * k2, sc)
    k4 = rhs(t + dt, y + dt * k3, sc)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


@dataclass
class SimResult:
    scenario: Scenario
    t: np.ndarray                      # s
    y: np.ndarray                      # (n, 7) integrated states
    diag: Dict[str, np.ndarray] = field(default_factory=dict)

    # convenience accessors
    @property
    def minutes(self): return self.t / 60.0
    @property
    def Tcr(self): return self.y[:, 0]
    @property
    def Tsk(self): return self.y[:, 1]
    @property
    def Tbd(self): return ALPHA * self.Tsk + (1 - ALPHA) * self.Tcr
    @property
    def stored_J(self):
        return MASS * CB * ((1 - ALPHA) * (self.Tcr - self.Tcr[0]) + ALPHA * (self.Tsk - self.Tsk[0]))


def simulate(sc: Scenario) -> SimResult:
    """March the ODE system with classical RK4 at fixed time step sc.dt."""
    n = int(round(sc.duration_min * 60.0 / sc.dt))
    t = np.arange(n + 1) * sc.dt
    Tsk0 = sc.t_skin0 if sc.t_skin0 is not None else T_SK_N + 0.5 * (sc.t_core0 - T_CR_N)
    y = np.zeros((n + 1, len(STATE_NAMES)))
    y[0, :2] = [sc.t_core0, Tsk0]
    for i in range(n):
        y[i + 1] = rk4_step(t[i], y[i], sc.dt, sc)
    keys = ["M", "M_shiv", "m_rsw", "q_cr_sk", "q_res", "q_dry", "q_evap", "q_net", "mbl",
            "WSIG_bd", "WSIG_sk", "CSIG_sk", "CSIG_cr", "WSIG_cr", "w_rsw", "e_max"]
    diag = {k: np.zeros(n + 1) for k in keys}
    diag["Ta"] = np.zeros(n + 1)
    for i in range(n + 1):
        Ta = sc.air_temp(t[min(i, n)])
        f = heat_flows(y[i, 0], y[i, 1], Ta, sc)
        for k in keys:
            diag[k][i] = f[k]
        diag["Ta"][i] = Ta
    return SimResult(sc, t, y, diag)


# --------------------------------------------------------------------------- validation
def energy_check(res: SimResult) -> Dict[str, float]:
    """
    Two independent energy-balance checks on the first law.
      (a) integrated-in-the-ODE:  stored U(t) - Qnet(t)       (exact bookkeeping, ~1e-9 J)
      (b) a posteriori trapezoid: stored U(t) - integral of sampled A_D*q_net dt
    Relative error uses the integral of |power| (minimum 1 J) like the original prototype.
    """
    stored = res.stored_J[-1]
    ode_net = res.y[-1, 2]
    p = AD * res.diag["q_net"]
    trap = float(np.trapezoid(p, res.t)) if hasattr(np, "trapezoid") else float(np.trapz(p, res.t))
    scale = max(1.0, float(np.trapezoid(np.abs(p), res.t)) if hasattr(np, "trapezoid")
                else float(np.trapz(np.abs(p), res.t)))
    return dict(stored_J=stored, ode_net_J=ode_net, trap_net_J=trap,
                resid_ode_J=stored - ode_net, resid_trap_J=stored - trap,
                err_ode_pct=100 * abs(stored - ode_net) / scale,
                err_trap_pct=100 * abs(stored - trap) / scale)


def summary(res: SimResult) -> Dict[str, float]:
    sc, d = res.scenario, res.diag
    ec = energy_check(res)
    return dict(
        final_core=res.Tcr[-1], final_skin=res.Tsk[-1], final_body=res.Tbd[-1],
        min_core=res.Tcr.min(), max_core=res.Tcr.max(),
        min_skin=res.Tsk.min(), max_skin=res.Tsk.max(),
        gen_kJ=res.y[-1, 3] / 1e3, shiv_kJ=res.y[-1, 4] / 1e3,
        sweat_L=res.y[-1, 5], evap_kJ=res.y[-1, 6] / 1e3,
        stored_kJ=ec["stored_J"] / 1e3, net_kJ=ec["ode_net_J"] / 1e3,
        err_ode_pct=ec["err_ode_pct"], err_trap_pct=ec["err_trap_pct"],
        resid_trap_J=ec["resid_trap_J"],
        peak_M_W=float(np.max(d["M"]) * AD),
    )


def lumped_exact(t: np.ndarray, T0: float, T_air: float, h: float, Q_gen: float) -> np.ndarray:
    """
    Closed-form solution of the ORIGINAL one-node prototype (used to verify the integrator):
        m c dT/dt = Q_gen + h A (T_air - T)
        T(t) = T_eq + (T0 - T_eq) exp(-h A t / m c),    T_eq = T_air + Q_gen/(h A)
    """
    hA = h * 1.8
    Teq = T_air + Q_gen / hA
    return Teq + (T0 - Teq) * np.exp(-hA * t / (MASS * CB))


def lumped_rk4(T0: float, T_air: float, h: float, Q_gen: float, duration_s: float, dt: float):
    """RK4 integration of the same one-node ODE (to compare with lumped_exact)."""
    f = lambda T: (Q_gen + h * 1.8 * (T_air - T)) / (MASS * CB)
    n = int(round(duration_s / dt))
    T = np.empty(n + 1); T[0] = T0
    for i in range(n):
        k1 = f(T[i]); k2 = f(T[i] + dt / 2 * k1); k3 = f(T[i] + dt / 2 * k2); k4 = f(T[i] + dt * k3)
        T[i + 1] = T[i] + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return np.arange(n + 1) * dt, T


def dt_convergence(sc: Scenario, dts=(20.0, 10.0, 5.0, 2.5, 1.0)) -> List[Dict[str, float]]:
    """Re-run the same case at several time steps (assignment: 'stable under solver changes')."""
    rows = []
    ref = simulate(replace(sc, dt=min(dts) / 2))
    for dt in dts:
        r = simulate(replace(sc, dt=dt))
        e = energy_check(r)
        rows.append(dict(dt=dt, core=r.Tcr[-1], skin=r.Tsk[-1],
                         dcore_vs_ref=abs(r.Tcr[-1] - ref.Tcr[-1]),
                         trap_err_pct=e["err_trap_pct"], ode_err_pct=e["err_ode_pct"]))
    return rows


def steady_state(sc: Scenario, minutes: float = 600.0) -> SimResult:
    """Run long enough to reach quasi-steady state (for the Fig. 5-style benchmark)."""
    return simulate(replace(sc, duration_min=minutes, dt=10.0, step_time_min=0))
