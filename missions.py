"""
missions.py  --  THE GAME (grading rules only; no plotting, no Streamlit)
=========================================================================
Each mission fixes the environment, lets the player choose only some inputs, and grades the
finished run with ENGINEERING criteria (temperature limits, energy budgets, sweat loss,
conservation error) -- not arbitrary points, as required by the handout (Sec. 3.6).

NOTE: temperature limits are learning objectives, not medical safety thresholds.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from thermo_model import Scenario, SimResult, summary

Check = Tuple[str, bool, str]          # (description, passed, measured-value text)


@dataclass
class Mission:
    key: str
    title: str
    story: str
    base: Scenario                      # fixed environment / duration
    unlocked: List[str]                 # which controls the player may change
    ranges: Dict[str, Tuple[float, float]]
    grade: Callable[[SimResult, Dict[str, float]], List[Check]]
    hint: str
    concept: str                        # thermodynamics idea the mission teaches


def _tol(x, tgt, tol): return abs(x - tgt) <= tol


# ------------------------------------------------------------------ grading functions
def _g1(res, s):
    err = abs(s["final_core"] - 36.0)
    return [("Core temperature at 20 min = 36.0 ± 0.1 °C", err <= 0.1,
             f"{s['final_core']:.3f} °C (error {err:.3f})")]


def _g2(res, s):
    return [
        ("Core stays ≥ 36.5 °C the whole time", s["min_core"] >= 36.5, f"min {s['min_core']:.2f} °C"),
        ("Mean skin stays ≥ 25 °C (frostbite-risk proxy)", s["min_skin"] >= 25.0, f"min {s['min_skin']:.1f} °C"),
        ("Internally generated heat ≤ 1000 kJ", s["gen_kJ"] <= 1000, f"{s['gen_kJ']:.0f} kJ"),
    ]


def _g3(res, s):
    return [
        ("Core stays ≤ 37.9 °C", s["max_core"] <= 37.9, f"max {s['max_core']:.2f} °C"),
        ("Sweat produced ≤ 0.45 L (dehydration limit)", s["sweat_L"] <= 0.45, f"{s['sweat_L']:.2f} L"),
    ]


def _g4(res, s):
    return [
        ("Core stays within 36.5–37.5 °C", s["min_core"] >= 36.5 and s["max_core"] <= 37.5,
         f"range {s['min_core']:.2f}–{s['max_core']:.2f} °C"),
        ("Internally generated heat ≤ 700 kJ", s["gen_kJ"] <= 700, f"{s['gen_kJ']:.0f} kJ"),
    ]


def _g5(res, s):
    return [
        ("Core stays within 36.7–37.2 °C through every swing",
         s["min_core"] >= 36.7 and s["max_core"] <= 37.2, f"range {s['min_core']:.2f}–{s['max_core']:.2f} °C"),
        ("Sweat produced ≤ 0.22 L", s["sweat_L"] <= 0.22, f"{s['sweat_L']:.2f} L"),
    ]


MISSIONS: List[Mission] = [
    Mission(
        "m1", "1 · Open-Loop Cool-Down",
        "Thermoregulation is switched OFF (like your original prototype: one lump, no feedback). "
        "Pick the air temperature and convection coefficient so the body cools from 37 °C to exactly "
        "36.0 ± 0.1 °C after 20 min.",
        Scenario(regulation=False, clo=0.0, activity_w=80, duration_min=20, t_core0=37.0, t_skin0=37.0,
                 t_air=5, h_conv=5, dt=2.5, label="Mission 1"),
        ["t_air", "h_conv"], {"t_air": (-10, 45), "h_conv": (2, 20)}, _g1,
        "Colder air AND stronger convection both raise the heat loss h·A·(T − T∞).",
        "Transient energy balance: m·c·dT/dt = Q_gen + hA(T∞ − T)",
    ),
    Mission(
        "m2", "2 · Arctic Walk",
        "−10 °C air with a 10 W/m²K wind for 90 min. Keep core ≥ 36.5 °C, skin ≥ 25 °C, and burn no more "
        "than 1000 kJ of internally generated heat. You choose clothing insulation and activity level.",
        Scenario(t_air=-10, rh=50, h_conv=10, duration_min=90, clo=1.0, activity_w=108, label="Mission 2"),
        ["clo", "activity_w"], {"clo": (0, 3), "activity_w": (70, 300)}, _g2,
        "Insulation lowers heat LOSS; exercise raises heat GENERATION. Which one is cheaper?",
        "Negative feedback: cold signal → vasoconstriction + shivering (extra internal heat)",
    ),
    Mission(
        "m3", "3 · Heat Wave",
        "45 °C, 60 % RH for 60 min. Keep core ≤ 37.9 °C and sweat ≤ 0.45 L. Choose clothing, activity, and "
        "airflow (a fan raises h).",
        Scenario(t_air=45, rh=60, h_conv=5, duration_min=60, clo=0.6, activity_w=108, label="Mission 3"),
        ["clo", "activity_w", "h_conv"], {"clo": (0, 3), "activity_w": (70, 300), "h_conv": (2, 20)}, _g3,
        "When air is hotter than skin, convection ADDS heat; only evaporation can remove it.",
        "Evaporative cooling: Q_evap = w·(P_sk,sat − P_a)/R_e,t  (latent heat of sweat)",
    ),
    Mission(
        "m4", "4 · Energy Miser",
        "10 °C air for 2 h. Keep core within 36.5–37.5 °C while generating ≤ 700 kJ of internal heat in total "
        "(basal-rate resting alone would cost ~780 kJ at 108 W). Shivering counts against your budget!",
        Scenario(t_air=10, rh=50, h_conv=5, duration_min=120, clo=0.6, activity_w=108, label="Mission 4"),
        ["clo", "activity_w"], {"clo": (0, 3), "activity_w": (70, 300)}, _g4,
        "Q_gen,total = ∫(activity + shivering) dt.  Reduce losses so the controller never needs to shiver.",
        "Steady-state thinking: T_eq = T∞ + Q_gen/(hA)  — insulation raises the effective 1/(hA) resistance",
    ),
    Mission(
        "m5", "5 · Thermal Rollercoaster",
        "Air alternates 29 °C ↔ 45 °C every 30 min for 2 h (the paper's Case C1 pattern). Keep core in "
        "36.7–37.2 °C and sweat ≤ 0.22 L.",
        Scenario(t_air=29, t_air_2=45, alternate_min=30, rh=40, h_conv=5, duration_min=120, clo=0.6,
                 activity_w=108, label="Mission 5"),
        ["clo", "activity_w", "h_conv"], {"clo": (0, 3), "activity_w": (70, 300), "h_conv": (2, 20)}, _g5,
        "Repeated step changes test the controller's response time (transient lag).",
        "Transient response: a thermal time constant τ = (mc)/(hA) delays the body's reaction",
    ),
]


def evaluate(mission: Mission, res: SimResult) -> Dict:
    """Return the grading report, including numerical-integrity warnings."""
    s = summary(res)
    checks = mission.grade(res, s)
    passed = all(c[1] for c in checks)
    warnings = []
    if s["err_trap_pct"] > 0.1:
        warnings.append(f"Energy-balance error {s['err_trap_pct']:.3f}% exceeds the 0.1 % tolerance.")
    if s["max_core"] > 39.0:
        warnings.append("Core > 39 °C: thermoregulation ineffective (heat-stroke range, ref. [1]).")
    if s["min_core"] < 35.0:
        warnings.append("Core < 35 °C: hypothermia range.")
    return dict(passed=passed, checks=checks, summary=s, warnings=warnings)
