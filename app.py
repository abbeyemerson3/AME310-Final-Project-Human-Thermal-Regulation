"""
app.py  --  THE LABORATORY (Streamlit interface)
================================================
Run with:   streamlit run app.py

Layers (per AME 310 handout):
    thermo_model.py  -> engine (physics, RK4, energy checks)      [no GUI code]
    missions.py      -> game (mission rules, engineering grading) [no GUI code]
    app.py           -> laboratory (menu, animation, plots, pop-ups)
"""
from __future__ import annotations

import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as DrawingPath

import thermo_model as tm
from missions import MISSIONS, evaluate
from thermo_model import Scenario, simulate, summary

st.set_page_config(page_title="Human Thermal Lab · AME 310", page_icon="🌡️", layout="wide")

# ============================================================================ drawing helpers
# Outline carried over from the original prototype (same path commands).
BODY_SHAPE = [
    ("M", (0.50, 1.12)), ("C", (0.66, 1.12), (0.68, 0.91), (0.57, 0.88)), ("L", (0.57, 0.85)),
    ("Q", (0.69, 0.84), (0.72, 0.74)), ("L", (0.85, 0.48)), ("Q", (0.88, 0.41), (0.82, 0.39)),
    ("Q", (0.77, 0.38), (0.74, 0.44)), ("L", (0.65, 0.62)), ("L", (0.64, 0.43)), ("L", (0.70, 0.13)),
    ("Q", (0.72, 0.04), (0.65, 0.03)), ("Q", (0.58, 0.01), (0.56, 0.10)), ("L", (0.50, 0.35)),
    ("L", (0.44, 0.10)), ("Q", (0.42, 0.01), (0.35, 0.03)), ("Q", (0.28, 0.04), (0.30, 0.13)),
    ("L", (0.36, 0.43)), ("L", (0.35, 0.62)), ("L", (0.26, 0.44)), ("Q", (0.23, 0.38), (0.18, 0.39)),
    ("Q", (0.12, 0.41), (0.15, 0.48)), ("L", (0.28, 0.74)), ("Q", (0.31, 0.84), (0.43, 0.85)),
    ("L", (0.43, 0.88)), ("C", (0.32, 0.91), (0.34, 1.12), (0.50, 1.12)), ("Z", (0, 0)),
]
_TYPES = {"M": DrawingPath.MOVETO, "L": DrawingPath.LINETO, "Q": DrawingPath.CURVE3,
          "C": DrawingPath.CURVE4, "Z": DrawingPath.CLOSEPOLY}
_V, _C = [], []
for _cmd, *_pts in BODY_SHAPE:
    _V.extend(_pts); _C.extend([_TYPES[_cmd]] * len(_pts))
BODY_PATH = DrawingPath(_V, _C)


def temp_color(delta: float, span: float) -> tuple:
    """Neutral grey-blue -> blue (cold) or red (hot)."""
    neutral = np.array([0.83, 0.86, 0.90])
    tint = np.array([0.20, 0.55, 0.90]) if delta < 0 else np.array([0.92, 0.30, 0.25])
    k = min(abs(delta) / span, 1.0)
    return tuple(neutral + (tint - neutral) * k) + (0.15 + 0.6 * k,)


def draw_body(ax, res, i):
    d = res.diag
    ax.clear(); ax.set_xlim(0, 1); ax.set_ylim(-0.12, 1.3); ax.set_aspect("equal"); ax.axis("off")
    core, skin = res.Tcr[i], res.Tsk[i]
    edge = temp_color(skin - tm.T_SK_N, 8.0)[:3]
    ax.add_patch(PathPatch(BODY_PATH, facecolor=temp_color(core - tm.T_CR_N, 2.0),
                           edgecolor=edge, linewidth=4))
    # sweat droplets
    n_drops = int(round(18 * d["w_rsw"][i]))
    rng = np.random.default_rng(3)
    xs, ys = rng.uniform(0.38, 0.62, 18), rng.uniform(0.45, 0.82, 18)
    if n_drops:
        ax.scatter(xs[:n_drops], ys[:n_drops], s=26, marker="o", color="#2b8cbe", alpha=0.8)
    # shivering marks
    if d["M_shiv"][i] > 1.0:
        for x0 in (0.08, 0.92):
            ax.plot([x0, x0 + 0.03, x0, x0 + 0.03, x0], [0.50, 0.55, 0.60, 0.65, 0.70],
                    color="#5b6bd6", lw=2)
    ax.text(0.5, 0.64, f"core\n{core:.2f} °C", ha="center", fontsize=10, fontweight="bold")
    ax.text(0.5, 1.22, f"skin {skin:.1f} °C   |   air {d['Ta'][i]:.0f} °C", ha="center", fontsize=9)
    ax.text(0.5, -0.06, f"t = {res.minutes[i]:.1f} min", ha="center", fontsize=10)


def draw_loop(ax, res, i):
    """Negative-feedback loop (stimulus -> receptors -> control center -> effectors -> response)."""
    d = res.diag
    ax.clear(); ax.set_xlim(0, 10); ax.set_ylim(0, 6); ax.axis("off")
    if not res.scenario.regulation:
        ax.text(5, 3, "Thermoregulation controller is OFF\n(open-loop / passive body)",
                ha="center", va="center", fontsize=12, color="#8a1c1c")
        return

    def box(x, y, w, h, text, color, alpha=1.0, fs=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=color, ec="#444", alpha=alpha))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs)

    warm, cold = d["WSIG_bd"][i], max(d["CSIG_sk"][i], d["CSIG_cr"][i])
    box(0.2, 2.3, 2.6, 1.4, f"RECEPTORS\nskin & core\nwarm {warm:.2f} | cold {cold:.2f}", "#bcd9f2")
    box(3.7, 4.4, 2.6, 1.2, "CONTROL CENTER\n(hypothalamus)\nsets effector demand", "#d9d9d9")
    ax.annotate("", xy=(4.4, 4.4), xytext=(1.6, 3.8), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.text(1.4, 4.35, "afferent", fontsize=7)
    sweat = d["w_rsw"][i]
    vaso_dil = min(1.0, max(0.0, d["mbl"][i] / tm.MBL_N - 1) / 5)
    vaso_con = max(0.0, 1 - d["mbl"][i] / tm.MBL_N)
    shiver = min(1.0, d["M_shiv"][i] / 60.0)
    eff = [("Sweating", sweat, "#f4a6a6"), ("Vasodilation", vaso_dil, "#f4a6a6"),
           ("Vasoconstriction", vaso_con, "#a6c8f4"), ("Shivering", shiver, "#a6c8f4")]
    for k, (name, lvl, col) in enumerate(eff):
        y = 4.6 - 1.25 * k
        box(7.0, y - 0.45, 2.8, 0.9, f"{name}\n{lvl * 100:.0f}% active", col, alpha=0.25 + 0.75 * lvl)
        ax.annotate("", xy=(7.0, y), xytext=(6.3, 4.9), arrowprops=dict(arrowstyle="->", lw=1, alpha=0.6))
    ax.text(4.9, 1.7, f"Body temp (core {res.Tcr[i]:.2f} °C)\nmoves back toward\nneutral {tm.T_CR_N} °C",
            ha="center", va="center", fontsize=9, style="italic")
    ax.annotate("", xy=(1.5, 2.2), xytext=(4.0, 1.3), arrowprops=dict(arrowstyle="->", lw=1.5, color="#888"))
    ax.text(0.2, 1.2, "stimulus ends\n(negative feedback)", fontsize=7, color="#555")


def plot_results(res, idx=None, hlines=None):
    d, sc = res.diag, res.scenario
    m = res.minutes
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    a = ax[0, 0]
    a.plot(m, res.Tcr, label="Core", color="tomato", lw=2); a.plot(m, res.Tsk, label="Skin", color="steelblue", lw=2)
    a.plot(m, res.Tbd, label="Mean body", color="gray", ls=":")
    a2 = a.twinx(); a2.plot(m, d["Ta"], color="k", ls="--", lw=0.8, alpha=0.5); a2.set_ylabel("Air °C", fontsize=8)
    for y, lab in (hlines or []):
        a.axhline(y, color="green", ls="-.", lw=1); a.text(m[-1], y, f" {lab}", fontsize=7, va="bottom", ha="right", color="green")
    a.set(title="Temperatures", xlabel="min", ylabel="°C"); a.legend(fontsize=7, loc="best"); a.grid(alpha=0.3)
    a = ax[0, 1]
    for key, lab in (("M", "Metabolic + shiver"), ("q_dry", "Convection+radiation"),
                     ("q_evap", "Evaporation"), ("q_res", "Respiration"), ("q_net", "Net storage")):
        a.plot(m, tm.AD * d[key], label=lab, lw=2 if key == "q_net" else 1.2, ls="--" if key == "q_net" else "-")
    a.axhline(0, color="k", lw=0.5); a.set(title="Heat flows (whole body)", xlabel="min", ylabel="W")
    a.legend(fontsize=7); a.grid(alpha=0.3)
    a = ax[1, 0]
    a.plot(m, res.stored_J / 1e3, label="Stored energy ΔU = mc·Δ(T)", lw=2)
    a.plot(m, res.y[:, 2] / 1e3, ls="--", label="∫ net heat dt", lw=1.5)
    a.plot(m, res.y[:, 3] / 1e3, label="Internal heat generated (cum.)", alpha=0.7)
    a.plot(m, res.y[:, 4] / 1e3, label="Shivering heat (cum.)", alpha=0.7)
    a.set(title="Energy balance", xlabel="min", ylabel="kJ"); a.legend(fontsize=7); a.grid(alpha=0.3)
    a = ax[1, 1]
    a.plot(m, d["m_rsw"] * tm.AD * 60 * 1000, color="#2b8cbe", label="Sweat (g/min)")
    a.plot(m, d["M_shiv"] * tm.AD, color="#5b6bd6", label="Shivering (W)")
    a3 = a.twinx(); a3.plot(m, d["mbl"] * 3600, color="crimson", ls=":", label="Skin blood flow")
    a3.set_ylabel("Blood flow kg/(m²·h)", fontsize=8)
    a.set(title="Controller outputs (effectors)", xlabel="min"); a.legend(fontsize=7, loc="upper left"); a.grid(alpha=0.3)
    if idx is not None:
        for x in ax.flat:
            x.axvline(m[idx], color="k", lw=1, alpha=0.5)
    return fig


def render_frame(res, i):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    draw_body(a1, res, i); draw_loop(a2, res, i)
    fig.tight_layout()
    return fig


# ============================================================================ UI helpers
LABEL = {"t_air": ("Air temperature (°C)", 1.0), "h_conv": ("Convection coefficient h (W/m²K)", 0.5),
         "clo": ("Clothing insulation (clo)", 0.1), "activity_w": ("Activity heat generation (W)", 5.0)}


def popup(title, passed, checks, warnings):
    """Game-style pop-up: dialog if available, otherwise toast + balloons."""
    icon = "🎯" if passed else "⚠️"
    if passed:
        st.balloons()
    if hasattr(st, "dialog"):
        @st.dialog(f"{icon} {title}")
        def _dlg():
            (st.success if passed else st.error)("TARGET ACHIEVED" if passed else "TARGET MISSED")
            for desc, ok, val in checks:
                st.write(("✅ " if ok else "❌ ") + f"{desc} — **{val}**")
            for w in warnings:
                st.warning(w)
        _dlg()
    else:
        st.toast(("🎯 Target achieved!" if passed else "⚠️ Target missed"), icon=icon)


def metrics_row(res):
    s = summary(res)
    c = st.columns(6)
    c[0].metric("Final core", f"{s['final_core']:.2f} °C", f"{s['final_core'] - res.Tcr[0]:+.2f}")
    c[1].metric("Final skin", f"{s['final_skin']:.1f} °C", f"{s['final_skin'] - res.Tsk[0]:+.1f}")
    c[2].metric("Stored ΔU", f"{s['stored_kJ']:+.1f} kJ")
    c[3].metric("Internal heat", f"{s['gen_kJ']:.0f} kJ", f"shiver {s['shiv_kJ']:.0f}", delta_color="off")
    c[4].metric("Sweat", f"{s['sweat_L']:.2f} L")
    c[5].metric("Energy error", f"{s['err_trap_pct']:.4f} %",
                "OK" if s["err_trap_pct"] <= 0.1 else "WARNING", delta_color="normal" if s["err_trap_pct"] <= 0.1 else "inverse")
    for t, thr, msg in ((s["max_core"], 39.0, "Core > 39 °C: thermoregulation ineffective [1]."),):
        if t > thr: st.error("🔥 " + msg)
    if s["min_core"] < 35.0: st.error("🥶 Core < 35 °C: hypothermia range.")
    elif s["max_core"] > 38.0: st.warning("🌡️ Core > 38 °C: heat-strain range.")


def show_run(res, key, hlines=None):
    """Metrics, scrubber, playback, loop/body view, plots."""
    metrics_row(res)
    n = len(res.t) - 1
    c1, c2 = st.columns([5, 1])
    idx = c1.slider("Scrub time (min)", 0, n, n, key=f"scrub_{key}",
                    format="%d", help="Index into the time series; moves the body + feedback-loop view.")
    play = c2.button("▶ Play", key=f"play_{key}")
    holder = st.empty()
    if play:
        for i in np.linspace(0, n, 40).astype(int):
            fig = render_frame(res, i); holder.pyplot(fig); plt.close(fig); time.sleep(0.04)
        idx = n
    fig = render_frame(res, idx); holder.pyplot(fig); plt.close(fig)
    fig = plot_results(res, idx, hlines); st.pyplot(fig); plt.close(fig)
    with st.expander("Energy-conservation report (first law)"):
        ec = tm.energy_check(res)
        st.table(pd.DataFrame({
            "Quantity": ["Stored ΔU = m·Cb·Δ[(1-α)Tcr+αTsk]", "∫ net heat (inside RK4)", "∫ net heat (trapezoid on samples)",
                         "Residual (ODE)", "Residual (trapezoid)", "Relative error (trapezoid)"],
            "Value": [f"{ec['stored_J']:.2f} J", f"{ec['ode_net_J']:.2f} J", f"{ec['trap_net_J']:.2f} J",
                      f"{ec['resid_ode_J']:.2e} J", f"{ec['resid_trap_J']:.3f} J", f"{ec['err_trap_pct']:.5f} %"]}))
        st.caption("Warning threshold: 0.1 % (chosen numerical tolerance). This verifies conservation, not agreement with data.")


def save_case(res, name):
    st.session_state.setdefault("saved", []).append((name, res))
    st.toast(f"Saved: {name}", icon="💾")


def free_controls(prefix="fp"):
    c1, c2 = st.columns(2)
    with c1:
        t_air = st.slider("Air temperature (°C)", -30.0, 50.0, 25.0, 1.0, key=f"{prefix}_ta")
        rh = st.slider("Relative humidity (%)", 10, 100, 40, 5, key=f"{prefix}_rh")
        h = st.slider("Convection coefficient h (W/m²K)", 2.0, 20.0, 5.0, 0.5, key=f"{prefix}_h")
        clo = st.slider("Clothing (clo)", 0.0, 3.0, 0.6, 0.1, key=f"{prefix}_clo")
    with c2:
        preset = st.selectbox("Activity preset", ["Custom", "Sleeping ≈72 W", "Default 80 W", "Sitting quietly ≈108 W",
                                                  "Walking 3.2 km/h ≈207 W", "Jogging ≈400 W"], index=3, key=f"{prefix}_pre")
        val = {"Sleeping ≈72 W": 72, "Default 80 W": 80, "Sitting quietly ≈108 W": 108,
               "Walking 3.2 km/h ≈207 W": 207, "Jogging ≈400 W": 400}.get(preset)
        act = st.slider("Activity heat generation (W)", 60, 450, int(val or 108), 1, key=f"{prefix}_act_{preset}")
        dur = st.slider("Exposure (min)", 10, 240, 60, 5, key=f"{prefix}_dur")
        core0 = st.slider("Initial core temperature (°C)", 35.0, 39.0, 36.8, 0.1, key=f"{prefix}_c0")
        reg = st.toggle("Thermoregulation feedback ON", True, key=f"{prefix}_reg",
                        help="OFF = passive body, like the original lumped prototype.")
    with st.expander("Transient environment (step / alternating) and solver"):
        mode = st.radio("Environment pattern", ["Constant", "Step change", "Alternating"], horizontal=True, key=f"{prefix}_pat")
        t2 = st.slider("Second air temperature (°C)", -30.0, 50.0, 40.0, 1.0, key=f"{prefix}_t2")
        when = st.slider("Step time / half-period (min)", 5, 120, 30, 5, key=f"{prefix}_when")
        dt = st.select_slider("RK4 time step (s)", [0.5, 1.0, 2.5, 5.0, 10.0, 20.0], value=5.0, key=f"{prefix}_dt")
    return Scenario(t_air=t_air, rh=rh, h_conv=h, clo=clo, activity_w=float(act), duration_min=float(dur),
                    t_core0=core0, regulation=reg, dt=dt, t_air_2=t2,
                    step_time_min=float(when) if mode == "Step change" else 0.0,
                    alternate_min=float(when) if mode == "Alternating" else 0.0)


# ============================================================================ pages
def page_home():
    st.title("🌡️ Human Thermal Regulation — Transient Thermodynamics Lab")
    st.caption("AME 310 · Engineering Thermodynamics · Virtual Laboratory (Transient Systems)")
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown("""
**Engine → Laboratory → Game.** The body is a *closed system with time-varying stored energy*:

(first law, no mass crossing the boundary):

$$\\frac{dU}{dt} = \\dot{Q}_{gen} - \\dot{Q}_{res} - \\dot{Q}_{conv/rad} - \\dot{Q}_{evap}$$

It is modelled with **two nodes (core + skin)** and a **negative-feedback controller**
(sweating, vasodilation, vasoconstriction, shivering) following Gagge’s two-node model as used in
Yuan et al. (2026) [1]. Pick a mode in the sidebar:

* **Free Play** – change environment, clothing, activity, regulation ON/OFF, step/alternating exposure.
* **Missions** – five engineering challenges with pop-up grading.
* **Compare** – overlay saved cases + the five assigned investigations.
* **Model & Validation** – assumptions, conservation, time-step study, closed-form check, literature benchmark.
""")
    with c2:
        res = simulate(Scenario(t_air=5, clo=0.3, duration_min=45, h_conv=5, dt=5))
        fig = render_frame(res, len(res.t) - 1); st.pyplot(fig); plt.close(fig)
        st.caption("Demo: 45 min at 5 °C, light clothing — shivering and vasoconstriction engage.")
    st.info("Completed missions: " + (", ".join(sorted(st.session_state.get("done", []))) or "none yet"))


def page_free():
    st.header("🧪 Free Play")
    sc = free_controls("fp")
    b1, b2, b3 = st.columns([1, 1, 3])
    run = b1.button("▶ Run simulation", type="primary")
    name = b3.text_input("Case name", f"Case {len(st.session_state.get('saved', [])) + 1}", label_visibility="collapsed")
    if run or "free" not in st.session_state:
        st.session_state["free"] = (sc, simulate(sc))
    stored_sc, res = st.session_state["free"]
    if stored_sc != sc:
        st.info("Inputs changed — press **Run simulation** to update. Showing the previous run.")
    if b2.button("💾 Save case"):
        save_case(res, name)
    show_run(res, "free")


def page_missions():
    st.header("🎯 Mission Mode")
    m = st.selectbox("Choose a mission", MISSIONS, format_func=lambda x: x.title)
    st.markdown(f"**Scenario.** {m.story}")
    st.caption(f"Concept: {m.concept}")
    with st.expander("Hint"):
        st.write(m.hint)
    vals = {}
    cols = st.columns(len(m.unlocked))
    for col, name in zip(cols, m.unlocked):
        lo, hi = m.ranges[name]
        label, step = LABEL[name]
        with col:
            vals[name] = st.slider(label, float(lo), float(hi), float(getattr(m.base, name)), float(step),
                                   key=f"{m.key}_{name}")
    locked = [f"{k} = {getattr(m.base, k)}" for k in ("t_air", "rh", "h_conv", "clo", "activity_w", "duration_min", "regulation")
              if k not in m.unlocked]
    st.caption("🔒 Locked: " + " · ".join(locked))
    sc = replace(m.base, dt=2.5, **vals)
    key = f"mres_{m.key}"
    if st.button("▶ Run mission", type="primary"):
        res = simulate(sc); rep = evaluate(m, res)
        st.session_state[key] = (sc, res, rep)
        if rep["passed"]:
            st.session_state.setdefault("done", set()).add(m.key)
        popup(m.title, rep["passed"], rep["checks"], rep["warnings"])
    if key in st.session_state:
        sc0, res, rep = st.session_state[key]
        if sc0 != sc:
            st.info("Inputs changed — press **Run mission** to grade the new settings.")
        (st.success if rep["passed"] else st.error)("TARGET ACHIEVED ✅" if rep["passed"] else "TARGET MISSED ❌")
        for desc, ok, val in rep["checks"]:
            st.write(("✅ " if ok else "❌ ") + f"{desc} — **{val}**")
        for w in rep["warnings"]:
            st.warning(w)
        s = rep["summary"]
        st.caption(f"Performance feedback · operating time {res.minutes[-1]:.0f} min · energy-balance error "
                   f"{s['err_trap_pct']:.5f} % · internal heat used {s['gen_kJ']:.0f} kJ (shivering {s['shiv_kJ']:.0f} kJ) · sweat {s['sweat_L']:.2f} L")
        if st.button("💾 Save this run for comparison"):
            save_case(res, f"{m.title} ({'pass' if rep['passed'] else 'miss'})")
        show_run(res, m.key)


INVESTIGATIONS = {
    "1 · Environmental temperature": ("t_air", [5.0, 25.0, 40.0], dict(h_conv=5.0, duration_min=30.0)),
    "2 · Convection coefficient": ("h_conv", [2.0, 5.0, 10.0], dict(t_air=5.0, duration_min=30.0)),
    "3 · Exposure duration": ("duration_min", [10.0, 30.0, 60.0], dict(t_air=5.0, h_conv=5.0)),
    "4 · Initial body temperature": ("t_core0", [35.0, 37.0, 39.0], dict(t_air=25.0, h_conv=5.0, duration_min=30.0)),
    "5 · Internal heat generation": ("activity_w", [72.0, 108.0, 207.0], dict(t_air=25.0, h_conv=5.0, duration_min=30.0)),
}


def page_compare():
    st.header("📊 Comparison Mode")
    st.markdown("Run the five assigned investigations (3 cases each) or compare your saved cases.")
    c1, c2 = st.columns([2, 1])
    inv = c1.selectbox("Investigation", list(INVESTIGATIONS))
    reg = c2.toggle("Thermoregulation ON", False, help="OFF reproduces the open-loop lumped behaviour of the original prototype.")
    if st.button("Run investigation", type="primary"):
        var, vals, fixed = INVESTIGATIONS[inv]
        base = Scenario(t_core0=37.0, t_skin0=37.0 if not reg else None, clo=0.0, activity_w=80.0,
                        regulation=reg, dt=2.5)
        cases = []
        for v in vals:
            sc = replace(base, **fixed, **{var: v}, label=f"{var}={v:g}")
            cases.append((f"{var} = {v:g}", simulate(sc)))
        st.session_state["inv_cases"] = (inv, cases)
    pool = []
    if "inv_cases" in st.session_state:
        pool += [(f"[Inv] {n}", r) for n, r in st.session_state["inv_cases"][1]]
    pool += st.session_state.get("saved", [])
    if len(pool) < 2:
        st.info("Run an investigation or save at least two cases.")
        return
    names = [n for n, _ in pool]
    chosen = st.multiselect("Cases to overlay", names, default=names[: min(3, len(names))])
    sel = [(n, r) for n, r in pool if n in chosen]
    if len(sel) < 2:
        st.warning("Select at least two cases."); return
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.5), layout="constrained")
    for n, r in sel:
        ax[0, 0].plot(r.minutes, r.Tcr, label=n); ax[0, 1].plot(r.minutes, r.Tsk, label=n)
        ax[1, 0].plot(r.minutes, r.stored_J / 1e3, label=n); ax[1, 1].plot(r.minutes, tm.AD * r.diag["q_net"], label=n)
    for a, t, u in zip(ax.flat, ["Core temperature", "Skin temperature", "Stored energy change", "Net heat storage rate"],
                       ["°C", "°C", "kJ", "W"]):
        a.set(title=t, xlabel="min", ylabel=u); a.grid(alpha=0.3); a.legend(fontsize=7)
    st.pyplot(fig); plt.close(fig)
    rows = []
    for n, r in sel:
        s = summary(r)
        rows.append({"Case": n, "Final core °C": round(s["final_core"], 3), "Final skin °C": round(s["final_skin"], 2),
                     "ΔU kJ": round(s["stored_kJ"], 2), "Internal heat kJ": round(s["gen_kJ"], 1),
                     "Evap loss kJ": round(s["evap_kJ"], 1), "Sweat L": round(s["sweat_L"], 3),
                     "Energy err %": round(s["err_trap_pct"], 5)})
    st.dataframe(pd.DataFrame(rows), use_container_width=True)
    if st.button("Clear saved cases"):
        st.session_state["saved"] = []; st.rerun()


def page_validation():
    st.header("✅ Model, Assumptions & Validation")
    t1, t2, t3, t4, t5 = st.tabs(["Governing equations", "Assumptions", "Conservation & time step",
                                  "Closed-form check", "Literature benchmark"])
    with t1:
        st.markdown("**Two-node energy balances** (per m² of body surface; Gagge [2], Eqs. 18–19 of Yuan et al. [1])")
        st.latex(r"(1-\alpha)\,\frac{m\,C_b}{A_D}\,\frac{dT_{cr}}{dt} = M - W - Q_{res} - Q_{cr,sk}")
        st.latex(r"\alpha\,\frac{m\,C_b}{A_D}\,\frac{dT_{sk}}{dt} = Q_{cr,sk} - Q_{dry} - Q_{evap}")
        st.markdown("**Heat-flow submodels**")
        st.latex(r"Q_{cr,sk} = \left(k_{eff} + C_{bl}\,\dot{m}_{bl}\right)\left(T_{cr} - T_{sk}\right),\qquad k_{eff} = 5.28\ \mathrm{W/(m^2 K)} \quad [1,\ \mathrm{Eq.\ 8}]")
        st.latex(r"Q_{dry} = \frac{T_{sk} - T_a}{0.155\,\mathrm{clo} + \dfrac{1}{h + h_r}},\qquad h_r = 4.7\ \mathrm{W/(m^2 K)}")
        st.latex(r"Q_{evap} = W_{sk}\,\frac{P_{sk,sat} - P_a}{R_{e,t}},\qquad W_{sk} = 0.06 + 0.94\,W_{rsw} \quad [1,\ \mathrm{Eqs.\ 14\text{–}17}]")
        st.latex(r"Q_{res} = 0.0014\,M\,(34 - T_a) + 0.0173\,M\,(5.87 - P_a) \quad [1,\ \mathrm{Eq.\ 5}]")
        st.markdown("**Controller (negative feedback)** [1, Eqs. 7, 9, 13, 21–25]")
        st.latex(r"WSIG = \max(0,\ T - T_n), \qquad CSIG = \max(0,\ T_n - T)")
        st.markdown(f"with neutral temperatures $T_{{cr,n}}$ = {tm.T_CR_N} °C and $T_{{sk,n}}$ = {tm.T_SK_N} °C.")
        st.latex(r"M_{shiv} = 19.4\,CSIG_{sk}\,CSIG_{cr}")
        st.latex(r"\dot{m}_{bl} = \frac{6.3 + 200\,WSIG_{cr}}{3600\,\left(1 + 0.5\,CSIG_{sk}\right)}")
        st.latex(r"\dot{m}_{rsw} = 4.7\times 10^{-5}\,WSIG_{bd}\,\exp\!\left(\frac{WSIG_{sk}}{10.7}\right)")
        st.markdown("**First-law check**")
        st.latex(r"U = m\,C_b\left[(1-\alpha)\,T_{cr} + \alpha\,T_{sk}\right], \qquad \frac{dU}{dt} = A_D\left(M - Q_{res} - Q_{dry} - Q_{evap}\right)")
        st.markdown(f"**Constants:** $m$ = {tm.MASS:g} kg, $L$ = {tm.HEIGHT} m, $A_D$ = {tm.AD:.3f} m² (DuBois [3]), "
                    f"$C_b$ = {tm.CB:g} J/(kg·K), $\\alpha$ = {tm.ALPHA:.3f}.")
    with t2:
        st.markdown("""
1. **Closed system**: no mass crosses the boundary (sweat/respired vapour treated as latent heat flows). Mass constant.
2. Two uniform nodes (core, skin); constant specific heat (3470 J/kg·K, whole body) and constant skin-mass fraction α.
3. Air temperature = mean radiant temperature; radiation linearised (h_r = 4.7 W/m²K).
4. Clothing = a single thermal resistance (0.155 m²K/W per clo); evaporative resistance scales by the Lewis relation.
5. Negligible external work (W = 0), negligible kinetic/potential energy changes.
6. **Fourier conduction** is used inside each node. The dual-phase-lag (non-Fourier) terms of [1] are *not* implemented —
   they matter mainly for second-scale transients; the 5-s step here is much larger than τ_q = 0.5 s.
7. No dehydration, acclimatisation, age/sex effects, or sweat dripping heat loss. Condensation is ignored (E_max ≥ 0).
8. Mission limits are learning objectives, **not** medical safety thresholds.
""")
    with t3:
        st.subheader("First-law conservation")
        ec_sc = Scenario(t_air=5, h_conv=5, clo=0.6, duration_min=30, activity_w=108)
        res = simulate(ec_sc); ec = tm.energy_check(res)
        st.write(f"Test case: Ta = 5 °C, h = 5, 0.6 clo, 30 min → stored = {ec['stored_J']:.1f} J, "
                 f"∫Q (RK4) = {ec['ode_net_J']:.1f} J, ∫Q (trapezoid) = {ec['trap_net_J']:.1f} J, error = {ec['err_trap_pct']:.5f} %.")
        st.subheader("Time-step sensitivity (solver-setting stability)")
        rows = tm.dt_convergence(ec_sc)
        df = pd.DataFrame(rows).rename(columns={"dt": "Δt (s)", "core": "Final core °C", "skin": "Final skin °C",
                                                "dcore_vs_ref": "|ΔT_core| vs Δt/2 ref", "trap_err_pct": "Trapezoid energy err %",
                                                "ode_err_pct": "RK4 energy err %"})
        st.dataframe(df, use_container_width=True)
        fig, ax = plt.subplots(figsize=(5.5, 3.5))
        dts = [r["dt"] for r in rows]
        ax.loglog(dts, [max(r["dcore_vs_ref"], 1e-16) for r in rows], "o-", label="|ΔT_core| vs reference")
        ax.loglog(dts, [max(r["trap_err_pct"], 1e-16) for r in rows], "s--", label="trapezoid energy error %")
        ax.set(xlabel="Δt (s)", ylabel="error"); ax.grid(alpha=0.3, which="both"); ax.legend(fontsize=8)
        st.pyplot(fig); plt.close(fig)
        st.caption("Results are essentially unchanged as Δt shrinks, as the handout requires. Smaller Δt reduces the sampled-integration error.")
    with t4:
        st.subheader("Hand-calculation check of the original lumped model")
        st.markdown("Original prototype:")
        st.latex(r"m\,c\,\frac{dT}{dt} = Q_{gen} + hA\,(T_\infty - T)")
        st.latex(r"T(t) = T_{eq} + (T_0 - T_{eq})\,e^{-hA\,t/(mc)}, \qquad T_{eq} = T_\infty + \frac{Q_{gen}}{hA}")
        T0, Ta, h, Q = 37.0, 5.0, 5.0, 80.0
        hA = h * 1.8
        step = T0 + 5.0 * (Q + hA * (Ta - T0)) / (tm.MASS * tm.CB)
        st.markdown(f"**Hand step (Euler, Δt = 5 s):** T₁ = 37 + 5·[80 + 9·(5 − 37)]/(70·3470) = **{step:.5f} °C**; "
                    f"T_eq = 5 + 80/9 = **{Ta + Q / hA:.3f} °C**; τ = mc/hA = {tm.MASS * tm.CB / hA / 3600:.2f} h.")
        rows = []
        for dt in (5.0, 2.5):
            t, T = tm.lumped_rk4(T0, Ta, h, Q, 1800.0, dt)
            ex = tm.lumped_exact(t, T0, Ta, h, Q)
            rows.append({"Δt (s)": dt, "RK4 T(30 min) °C": round(T[-1], 6), "Exact T(30 min) °C": round(ex[-1], 6),
                         "Max |error| °C": f"{np.max(np.abs(T - ex)):.2e}"})
        st.dataframe(pd.DataFrame(rows), use_container_width=True)
    with t5:
        st.subheader("Benchmark against Yuan et al. (2026) [1]")
        a2 = tm.steady_state(Scenario(t_air=28.5, rh=31, h_conv=3.1, clo=0.0, activity_w=107, dt=10), 240)
        b1 = simulate(Scenario(t_air=28, t_air_2=40, step_time_min=30, rh=50, h_conv=3.1, clo=0.5,
                               activity_w=107, duration_min=90, dt=5))
        st.dataframe(pd.DataFrame([
            {"Case": "A2 steady (28.5 °C/31 %RH, nude, 1 met, 4 h)", "This model skin": f"{a2.Tsk[-1]:.2f}",
             "This model core": f"{a2.Tcr[-1]:.2f}", "Paper skin / core (read from Fig. 5)": "≈ 33.5 / ≈ 36.85"},
            {"Case": "B1 step 28→40 °C, 50 %RH, light clothing (after step)", "This model skin": f"{b1.Tsk[-1]:.2f}",
             "This model core": f"{b1.Tcr[-1]:.2f}", "Paper skin / core (read from Fig. 5)": "skin ≈ 36.4 (Fig. 6)"}]),
            use_container_width=True)
        st.caption("Paper values were read by eye from the published figures — re-check them against the PDF before citing in your report. "
                   "Agreement within ≈0.4 °C is consistent with the 0.4–0.6 °C RMSE range the paper reports for comparable models.")
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(b1.minutes, b1.Tsk, label="Skin (this model)"); ax.plot(b1.minutes, b1.Tcr, label="Core (this model)")
        ax.axvline(30, color="gray", ls=":"); ax.set(xlabel="min", ylabel="°C", title="Case B1 step-warming"); ax.legend(); ax.grid(alpha=0.3)
        st.pyplot(fig); plt.close(fig)
    st.markdown("""
**References**  
[1] Y. Yuan et al., *Building and Environment* 288 (2026) 113926.  [2] A.P. Gagge, *ASHRAE Trans.* 77 (1971) 247–262.  
[3] D. DuBois, E. DuBois, *Arch. Intern. Med.* 17 (1916) 863–871.  [4] ASHRAE Handbook—Fundamentals (2013).  
[5] Stolwijk & Hardy, *Pflügers Arch.* 291 (1966) 129–162.
""")


# ============================================================================ navigation
PAGES = {"🏠 Main Menu": page_home, "🧪 Free Play": page_free, "🎯 Missions": page_missions,
         "📊 Compare Cases": page_compare, "✅ Model & Validation": page_validation}
choice = st.sidebar.radio("Main Menu", list(PAGES))
st.sidebar.markdown("---")
st.sidebar.caption(f"Missions completed: {len(st.session_state.get('done', []))}/{len(MISSIONS)}")
st.sidebar.caption(f"Saved cases: {len(st.session_state.get('saved', []))}")
PAGES[choice]()
