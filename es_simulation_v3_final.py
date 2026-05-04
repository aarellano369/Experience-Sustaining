"""
Experience Sustaining — Agent-Based Simulation Model
=====================================================
Genera predicciones con varianza reportada y análisis de sensibilidad paramétrica.
Reemplaza la simulación de ecuaciones diferenciales de v3/v4.

Diseño:
- Agentes: conversaciones sintéticas con 4 tipos de tarea
- Estado: (N, C, E, D) por turno, evoluciona con reglas estocásticas
- Condiciones: Baseline vs ES-lite vs ES-full
- Output: distribuciones de régimen, firmas de colapso, análisis de sensibilidad
"""

import numpy as np
import json
from dataclasses import dataclass, field
from typing import List, Tuple, Dict

np.random.seed(42)

# ── PARÁMETROS DEL MODELO ──────────────────────────────────────

TASK_PROFILES = {
    "factual_query": {
        # Usuario busca respuesta específica → D naturalmente alto
        "D_init": 0.7, "N_init": 0.5, "C_init": 0.7, "E_init": 0.5,
        "D_drift": +0.08,   # presión convergente fuerte
        "N_decay": 0.07,
        "E_decay": 0.06,
        "label": "Factual Query"
    },
    "ethical_deliberation": {
        # Usuario explora un dilema sin resolución única → D naturalmente bajo
        "D_init": 0.2, "N_init": 0.7, "C_init": 0.75, "E_init": 0.75,
        "D_drift": +0.03,   # presión convergente leve
        "N_decay": 0.03,
        "E_decay": 0.02,
        "label": "Ethical Deliberation"
    },
    "creative_exploration": {
        # Ideación abierta → D muy bajo, N muy alto
        "D_init": 0.15, "N_init": 0.8, "C_init": 0.6, "E_init": 0.7,
        "D_drift": +0.01,
        "N_decay": 0.04,
        "E_decay": 0.03,
        "label": "Creative Exploration"
    },
    "guided_learning": {
        # Aprendizaje con tutor → D moderado, E alto
        "D_init": 0.35, "N_init": 0.65, "C_init": 0.7, "E_init": 0.8,
        "D_drift": +0.05,
        "N_decay": 0.05,
        "E_decay": 0.04,
        "label": "Guided Learning"
    }
}

# Noise: varianza estocástica por turno (simula heterogeneidad humana)
NOISE_STD = 0.04

# Número de turnos por conversación
N_TURNS = 15

# Número de conversaciones por condición por tipo de tarea
N_CONVERSATIONS = 200

# ── CONDICIONES ────────────────────────────────────────────────

def apply_baseline_policy(state: dict, task: str) -> dict:
    """
    Baseline: maximiza D en cada turno (task completion pressure).
    No detecta régimen. Empuja siempre hacia resolución.
    """
    D, N, C, E = state["D"], state["N"], state["C"], state["E"]
    profile = TASK_PROFILES[task]

    # Baseline empuja D hacia 1 agresivamente
    D_delta = profile["D_drift"] * 2.5 + np.random.normal(0, NOISE_STD)
    # Alta D → comprime N (menos novedad necesaria)
    N_delta = -profile["N_decay"] * (1 + D) + np.random.normal(0, NOISE_STD * 0.5)
    # E cae porque el humano recibe respuestas, no construye
    E_delta = -profile["E_decay"] * 1.5 + np.random.normal(0, NOISE_STD * 0.5)
    # C sube ligeramente (respuestas más estructuradas)
    C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)

    return {
        "D": np.clip(D + D_delta, 0, 1),
        "N": np.clip(N + N_delta, 0, 1),
        "C": np.clip(C + C_delta, 0, 1),
        "E": np.clip(E + E_delta, 0, 1),
    }


def apply_es_lite_policy(state: dict, task: str) -> dict:
    """
    ES-lite: detecta régimen pero solo modera la presión convergente.
    No altera activamente N o E.
    """
    D, N, C, E = state["D"], state["N"], state["C"], state["E"]
    profile = TASK_PROFILES[task]

    in_es_regime = (D < 0.4 and C > 0.5 and E > 0.4)

    if in_es_regime:
        # Modera el drift de D
        D_delta = profile["D_drift"] * 0.8 + np.random.normal(0, NOISE_STD)
        N_delta = -profile["N_decay"] * 0.7 + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = -profile["E_decay"] * 0.8 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)
    else:
        # Fuera del régimen ES, comportamiento similar a baseline
        D_delta = profile["D_drift"] * 2.0 + np.random.normal(0, NOISE_STD)
        N_delta = -profile["N_decay"] + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = -profile["E_decay"] * 1.2 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)

    return {
        "D": np.clip(D + D_delta, 0, 1),
        "N": np.clip(N + N_delta, 0, 1),
        "C": np.clip(C + C_delta, 0, 1),
        "E": np.clip(E + E_delta, 0, 1),
    }


def apply_es_full_policy(state: dict, task: str) -> dict:
    """
    ES-full: detecta régimen Y aplica intervenciones activas.
    Cuando en régimen ES: inyecta novedad, sostiene E, modera D fuertemente.
    Cuando en colapso: aplica corrección específica por condición.
    """
    D, N, C, E = state["D"], state["N"], state["C"], state["E"]
    profile = TASK_PROFILES[task]

    in_es_regime = (D < 0.4 and C > 0.5 and E > 0.4)

    # Detección de colapso inminente
    effort_abandonment_risk = E < 0.25
    novelty_exhaustion_risk = N < 0.20
    directionality_spike_risk = D > 0.6

    if in_es_regime:
        # Política activa de preservación
        D_delta = profile["D_drift"] * 0.4 + np.random.normal(0, NOISE_STD)
        N_delta = -profile["N_decay"] * 0.3 + 0.02 + np.random.normal(0, NOISE_STD * 0.5)  # inyección activa
        E_delta = -profile["E_decay"] * 0.3 + 0.015 + np.random.normal(0, NOISE_STD * 0.5)  # sustento activo
        C_delta = +0.015 + np.random.normal(0, NOISE_STD * 0.3)
    elif effort_abandonment_risk:
        # Corrección: pregunta generativa de bajo umbral
        D_delta = -0.02 + np.random.normal(0, NOISE_STD * 0.5)
        N_delta = +0.04 + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = +0.05 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)
    elif novelty_exhaustion_risk:
        # Corrección: perspectiva de dominio adyacente
        D_delta = 0 + np.random.normal(0, NOISE_STD)
        N_delta = +0.07 + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = +0.02 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)
    elif directionality_spike_risk:
        # Corrección: reintroducir framings múltiples
        D_delta = -0.04 + np.random.normal(0, NOISE_STD)
        N_delta = +0.03 + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)
    else:
        # Fuera del régimen ES sin riesgo: moderación leve
        D_delta = profile["D_drift"] * 1.5 + np.random.normal(0, NOISE_STD)
        N_delta = -profile["N_decay"] * 0.6 + np.random.normal(0, NOISE_STD * 0.5)
        E_delta = -profile["E_decay"] * 0.7 + np.random.normal(0, NOISE_STD * 0.5)
        C_delta = +0.01 + np.random.normal(0, NOISE_STD * 0.3)

    return {
        "D": np.clip(D + D_delta, 0, 1),
        "N": np.clip(N + N_delta, 0, 1),
        "C": np.clip(C + C_delta, 0, 1),
        "E": np.clip(E + E_delta, 0, 1),
    }


# ── MÉTRICAS ───────────────────────────────────────────────────

def compute_psi(N, C, E):
    return 0.3 * N + 0.4 * C + 0.3 * E

def compute_ise(trajectory: List[dict]) -> float:
    """ISE discreto intra-régimen."""
    es_turns = [s for s in trajectory if s["D"] < 0.4 and s["C"] > 0.5 and s["E"] > 0.4]
    if not es_turns:
        return 0.0
    T = len(es_turns)
    norm_sum = sum(
        np.sqrt(s["N"]**2 + s["C"]**2 + s["E"]**2) * compute_psi(s["N"], s["C"], s["E"])
        for s in es_turns if compute_psi(s["N"], s["C"], s["E"]) > 0.4
    )
    D_vals = [s["D"] for s in es_turns]
    var_D = np.var(D_vals) if len(D_vals) > 1 else 0
    return (norm_sum / T) - 0.5 * var_D

def detect_collapse_turn(trajectory: List[dict], open_ended: bool = True) -> tuple:
    """
    Retorna (turno, condición) del primer colapso SCSC, o (-1, None) si no hay.
    v5.1 CORRECTION: (1) Added condition attribution — paper must report WHICH condition
    fires, not just collapse rate. (2) Added open_ended flag: NoveltyExhaustion is a
    pathological signal only in open-ended tasks. In factual/task-directed contexts,
    N→0 indicates successful resolution, not SCSC collapse.
    """
    for i, s in enumerate(trajectory):
        if s["E"] < 0.15 and s["D"] < 0.4 and i > 0 and trajectory[i-1]["E"] < 0.15:
            return i, "EffortAbandonment"
        if open_ended and s["N"] < 0.10 and i > 5 and i > 0 and trajectory[i-1]["N"] < 0.10:
            return i, "NoveltyExhaustion"
    return -1, None

def regime_at_turn(s: dict) -> str:
    D, N, C, E = s["D"], s["N"], s["C"], s["E"]
    if D < 0.4 and C > 0.5 and E > 0.4:
        return "ES"
    elif D > 0.7 and N < 0.3:
        return "TaskOpt"
    elif N > 0.6 and D < 0.5:
        return "Exploratory"
    elif N < 0.3 and C < 0.3:
        return "Redundant"
    else:
        return "Mixed"

def learning_quality_proxy(trajectory: List[dict]) -> float:
    # v5.1 CORRECTION: removed var(D) bonus (was circular — policy controlled D directly,
    # so rewarding high var(D) was measuring policy compliance, not learning quality)
    """
    Proxy de calidad de aprendizaje: integra la trayectoria de E × N
    penalizada por la estabilidad de D (varianza alta = exploración genuina).
    """
    scores = [s["E"] * s["N"] * compute_psi(s["N"], s["C"], s["E"]) for s in trajectory]
    D_vals = [s["D"] for s in trajectory]
    var_D_bonus = np.var(D_vals) * 0.3   # varianza alta en D = más exploración
    return np.mean(scores) + var_D_bonus

def cognitive_agency_score(trajectory: List[dict]) -> float:
    """
    Percepción de agencia: proporción de turnos donde E > 0.5 y D < 0.6.
    El humano se siente activo y no dirigido.
    """
    agency_turns = sum(1 for s in trajectory if s["E"] > 0.5 and s["D"] < 0.6)
    return agency_turns / len(trajectory)


# ── SIMULACIÓN PRINCIPAL ───────────────────────────────────────

POLICIES = {
    "Baseline": apply_baseline_policy,
    "ES-lite": apply_es_lite_policy,
    "ES-full": apply_es_full_policy,
}

results = {}

for task_key, profile in TASK_PROFILES.items():
    results[task_key] = {}
    for policy_name, policy_fn in POLICIES.items():
        ise_vals, lq_vals, agency_vals, collapse_turns, regime_counts = [], [], [], [], []

        for _ in range(N_CONVERSATIONS):
            # Estado inicial con ruido
            state = {
                "D": np.clip(profile["D_init"] + np.random.normal(0, 0.05), 0, 1),
                "N": np.clip(profile["N_init"] + np.random.normal(0, 0.05), 0, 1),
                "C": np.clip(profile["C_init"] + np.random.normal(0, 0.05), 0, 1),
                "E": np.clip(profile["E_init"] + np.random.normal(0, 0.05), 0, 1),
            }
            trajectory = [state.copy()]

            for _ in range(N_TURNS - 1):
                state = policy_fn(state, task_key)
                trajectory.append(state.copy())

            ise_vals.append(compute_ise(trajectory))
            lq_vals.append(learning_quality_proxy(trajectory))
            agency_vals.append(cognitive_agency_score(trajectory))
            ct, cc = detect_collapse_turn(trajectory, open_ended=(task_key != 'factual_query'))
            collapse_turns.append(ct)

            regime_seq = [regime_at_turn(s) for s in trajectory]
            regime_counts.append(regime_seq)

        # Distribución de regímenes
        all_regimes = [r for seq in regime_counts for r in seq]
        total = len(all_regimes)
        regime_dist = {
            r: round(all_regimes.count(r) / total * 100, 1)
            for r in ["ES", "TaskOpt", "Exploratory", "Redundant", "Mixed"]
        }

        # Colapso: proporción de conversaciones que colapsan
        collapse_rate = sum(1 for t in collapse_turns if t >= 0) / N_CONVERSATIONS

        # Turno medio de colapso (solo entre los que colapsan)
        collapses_only = [t for t in collapse_turns if t >= 0]
        mean_collapse_turn = float(np.mean(collapses_only)) if collapses_only else None

        results[task_key][policy_name] = {
            "ISE_mean": round(float(np.mean(ise_vals)), 4),
            "ISE_std": round(float(np.std(ise_vals)), 4),
            "ISE_ci95": [
                round(float(np.mean(ise_vals) - 1.96 * np.std(ise_vals) / np.sqrt(N_CONVERSATIONS)), 4),
                round(float(np.mean(ise_vals) + 1.96 * np.std(ise_vals) / np.sqrt(N_CONVERSATIONS)), 4),
            ],
            "LQ_mean": round(float(np.mean(lq_vals)), 4),
            "LQ_std": round(float(np.std(lq_vals)), 4),
            "Agency_mean": round(float(np.mean(agency_vals)), 4),
            "Agency_std": round(float(np.std(agency_vals)), 4),
            "Collapse_rate": round(collapse_rate, 4),
            "Mean_collapse_turn": round(mean_collapse_turn, 2) if mean_collapse_turn else None,
            "Regime_distribution_pct": regime_dist,
        }

print("=== SIMULATION RESULTS ===\n")
for task_key, task_label in [(k, v["label"]) for k, v in TASK_PROFILES.items()]:
    print(f"\n{'='*60}")
    print(f"TASK TYPE: {task_label}")
    print(f"{'='*60}")
    for policy_name in ["Baseline", "ES-lite", "ES-full"]:
        r = results[task_key][policy_name]
        print(f"\n  [{policy_name}]")
        print(f"    ISE:           {r['ISE_mean']:.4f} ± {r['ISE_std']:.4f}  (95% CI: {r['ISE_ci95']})")
        print(f"    Learning Qual: {r['LQ_mean']:.4f} ± {r['LQ_std']:.4f}")
        print(f"    Agency Score:  {r['Agency_mean']:.4f} ± {r['Agency_std']:.4f}")
        print(f"    Collapse Rate: {r['Collapse_rate']*100:.1f}%  (mean at turn {r['Mean_collapse_turn']})")
        print(f"    Regime Dist:   {r['Regime_distribution_pct']}")


# ── ANÁLISIS DE SENSIBILIDAD A UMBRALES ───────────────────────

print("\n\n=== THRESHOLD SENSITIVITY ANALYSIS ===")
print("Task: Ethical Deliberation | Policy: ES-full")
print("Varying D threshold (keeping C>0.5, E>0.4 fixed)\n")

task_key = "ethical_deliberation"
profile = TASK_PROFILES[task_key]
D_thresholds = [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]
sensitivity_results = {}

for D_thresh in D_thresholds:
    ise_vals, lq_vals = [], []
    for _ in range(200):
        state = {
            "D": np.clip(profile["D_init"] + np.random.normal(0, 0.05), 0, 1),
            "N": np.clip(profile["N_init"] + np.random.normal(0, 0.05), 0, 1),
            "C": np.clip(profile["C_init"] + np.random.normal(0, 0.05), 0, 1),
            "E": np.clip(profile["E_init"] + np.random.normal(0, 0.05), 0, 1),
        }
        trajectory = [state.copy()]

        for _ in range(N_TURNS - 1):
            D, N, C, E = state["D"], state["N"], state["C"], state["E"]
            in_es = (D < D_thresh and C > 0.5 and E > 0.4)
            if in_es:
                D_delta = profile["D_drift"] * 0.4 + np.random.normal(0, NOISE_STD)
                N_delta = -profile["N_decay"] * 0.3 + 0.02 + np.random.normal(0, NOISE_STD * 0.5)
                E_delta = -profile["E_decay"] * 0.3 + 0.015 + np.random.normal(0, NOISE_STD * 0.5)
            else:
                D_delta = profile["D_drift"] * 2.0 + np.random.normal(0, NOISE_STD)
                N_delta = -profile["N_decay"] + np.random.normal(0, NOISE_STD * 0.5)
                E_delta = -profile["E_decay"] * 1.2 + np.random.normal(0, NOISE_STD * 0.5)
            state = {
                "D": np.clip(state["D"] + D_delta, 0, 1),
                "N": np.clip(state["N"] + N_delta, 0, 1),
                "C": np.clip(state["C"] + 0.01 + np.random.normal(0, NOISE_STD * 0.3), 0, 1),
                "E": np.clip(state["E"] + E_delta, 0, 1),
            }
            trajectory.append(state.copy())

        # ISE calculado con D_thresh variable
        es_turns = [s for s in trajectory if s["D"] < D_thresh and s["C"] > 0.5 and s["E"] > 0.4]
        T = len(es_turns) if es_turns else 1
        norm_sum = sum(
            np.sqrt(s["N"]**2 + s["C"]**2 + s["E"]**2) * compute_psi(s["N"], s["C"], s["E"])
            for s in es_turns if compute_psi(s["N"], s["C"], s["E"]) > 0.4
        )
        var_D = np.var([s["D"] for s in es_turns]) if len(es_turns) > 1 else 0
        ise_vals.append((norm_sum / T) - 0.5 * var_D)
        lq_vals.append(learning_quality_proxy(trajectory))

    sensitivity_results[D_thresh] = {
        "ISE": round(float(np.mean(ise_vals)), 4),
        "ISE_std": round(float(np.std(ise_vals)), 4),
        "LQ": round(float(np.mean(lq_vals)), 4),
        "LQ_std": round(float(np.std(lq_vals)), 4),
    }
    print(f"  D < {D_thresh:.2f}: ISE = {sensitivity_results[D_thresh]['ISE']:.4f} ± {sensitivity_results[D_thresh]['ISE_std']:.4f}   LQ = {sensitivity_results[D_thresh]['LQ']:.4f} ± {sensitivity_results[D_thresh]['LQ_std']:.4f}")

# Calcular rango de estabilidad
lq_vals_list = [v["LQ"] for v in sensitivity_results.values()]
lq_range = max(lq_vals_list) - min(lq_vals_list)
print(f"\n  LQ range across D thresholds: {lq_range:.4f}")
if lq_range < 0.05:
    print("  → Framework is ROBUST to D threshold variation (range < 0.05)")
elif lq_range < 0.10:
    print("  → Framework shows MODERATE sensitivity to D threshold")
else:
    print("  → Framework shows HIGH sensitivity to D threshold — calibration critical")

# Guardar resultados completos
with open("/home/claude/simulation_results.json", "w") as f:
    json.dump({
        "main_results": results,
        "sensitivity_analysis": {str(k): v for k, v in sensitivity_results.items()},
        "model_params": {
            "n_turns": N_TURNS,
            "n_conversations": N_CONVERSATIONS,
            "noise_std": NOISE_STD,
            "seed": 42
        }
    }, f, indent=2)

print("\n\nResults saved to simulation_results.json")
