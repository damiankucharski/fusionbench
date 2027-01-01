"""Generate FusionBench scenario cards, bespoke diagnostic figures, and overview landscape."""

from __future__ import annotations

import inspect
import itertools
import textwrap
from pathlib import Path

import matplotlib
import numpy as np
import yaml
from scipy.special import expit, logit
from sklearn.metrics import precision_recall_curve

from fusionbench import (
    evaluate_dataset,
    generate_dataset,
    get_scenario,
    load_reference_dataset,
)
from fusionbench.interventions import paired_pool_sizes
from fusionbench.methods.averaging import CaruanaSelection, SimpleAverage, TopN
from fusionbench.methods.stacking import StackingGBDT, StackingLR
from fusionbench.scenarios.gates import _combine
from fusionbench.scenarios.native_switch import conditional_probability
from fusionbench.scenarios.registry import SCENARIOS, STANDARD_SCENARIOS
from fusionbench.taxonomy import MECHANISM_GROUPS, PURPOSE_TAGS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "docs/site"
CARDS = SITE / "scenarios"
ASSETS = SITE / "assets"
SEED = 1729
EVAL_ROWS = 1024

# Semantic publication palette
C_ORACLE = "#1e293b"
C_STACK = "#0f766e"
C_GBDT = "#7c3aed"
C_CARUANA = "#0284c7"
C_TOPN = "#d97706"
C_MEAN = "#2563eb"
C_SINGLE = "#64748b"
C_ALERT = "#c2410c"
C_GOOD = "#047857"
C_MUTED = "#94a3b8"
C_GRID = "#e2e8f0"

GROUP_LABELS = {
    "evidence_calibration": "Evidence & Calibration",
    "pool_selection": "Pool Selection",
    "error_dependence": "Error Dependence",
    "structured_rules": "Structured Rules",
    "context_routing": "Context Routing",
    "transfer_shift": "Transfer & Shift",
    "grouped_sampling": "Grouped Sampling",
}

PURPOSE_LABELS = {
    "capability_probe": "Capability probe",
    "operational_stress": "Operational stress",
    "reference": "Reference control",
}

SHIFT_SCENARIOS = {
    "environment_shortcut",
    "cloned_shortcut",
    "rare_shortcut_noise",
    "prior_shift",
    "noisy_fit_labels",
}


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.titlepad": 7,
            "axes.labelsize": 8.5,
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.8,
            "axes.grid": False,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "axes.labelcolor": "#1e293b",
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#e2e8f0",
            "legend.fontsize": 7.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def style_axes(ax, *, grid_axis: str | None = "both") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis is not None:
        ax.grid(True, axis=grid_axis, linestyle="--", linewidth=0.6, color=C_GRID, alpha=0.9)
        ax.set_axisbelow(True)


def parameter_defaults(cls) -> dict:
    defaults = {}
    for parent in reversed(cls.__mro__):
        for name, parameter in inspect.signature(parent.__init__).parameters.items():
            if parameter.default is not inspect.Parameter.empty:
                defaults[name] = parameter.default
    return defaults


def format_py_value(val) -> str:
    if isinstance(val, tuple):
        return "(" + ", ".join(format_py_value(v) for v in val) + ")"
    if isinstance(val, list):
        return "[" + ", ".join(format_py_value(v) for v in val) + "]"
    return repr(val)


def brier_per_row(probs: np.ndarray, labels: np.ndarray) -> np.ndarray:
    targets = np.eye(probs.shape[-1])[labels]
    return ((probs - targets) ** 2).sum(axis=-1)


def brier_by_model(preds: np.ndarray, labels: np.ndarray) -> np.ndarray:
    targets = np.eye(preds.shape[-1])[labels]
    return ((preds - targets[:, None, :]) ** 2).sum(axis=-1).mean(axis=0)


def log_loss_val(probs: np.ndarray, labels: np.ndarray) -> float:
    p = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
    return float(-np.mean(np.log(p)))


def run_baselines(bank) -> dict[str, dict[str, float]]:
    """Evaluate Best single, SimpleAverage, TopN, Caruana, StackingLR, StackingGBDT, and Oracle."""
    fit_briers = brier_by_model(bank.fit_preds, bank.fit_y)
    test_briers = brier_by_model(bank.test_preds, bank.test_y)
    best_idx = int(np.argmin(fit_briers))

    methods = [
        SimpleAverage(),
        TopN(metric="brier"),
        CaruanaSelection(metric="brier"),
        StackingLR(c_value=1.0),
        StackingGBDT(),
    ]
    df = evaluate_dataset(bank, methods).set_index("method")
    total_models = int(bank.n_models)

    out: dict[str, dict[str, float]] = {
        "Best single": {
            "fit": float(fit_briers[best_idx]),
            "test": float(test_briers[best_idx]),
            "used": 1,
            "total": total_models,
            "label": f"Best single ({bank.model_ids[best_idx]})",
        },
        "Simple average": {
            "fit": float(df.at["simple_average", "fit_brier"]),
            "test": float(df.at["simple_average", "test_brier"]),
            "used": int(df.at["simple_average", "n_models_used"]),
            "total": total_models,
            "label": "Simple average",
        },
        "Top-N (Brier)": {
            "fit": float(df.at["top_n", "fit_brier"]),
            "test": float(df.at["top_n", "test_brier"]),
            "used": int(df.at["top_n", "n_models_used"]),
            "total": total_models,
            "label": "Top-N (Brier)",
        },
        "Caruana": {
            "fit": float(df.at["caruana", "fit_brier"]),
            "test": float(df.at["caruana", "test_brier"]),
            "used": int(df.at["caruana", "n_models_used"]),
            "total": total_models,
            "label": "Caruana (Brier)",
        },
        "Stacking LR": {
            "fit": float(df.at["stacking_lr", "fit_brier"]),
            "test": float(df.at["stacking_lr", "test_brier"]),
            "used": int(df.at["stacking_lr", "n_models_used"]),
            "total": total_models,
            "label": "Stacking LR",
        },
        "Stacking GBDT": {
            "fit": float(df.at["stacking_gbdt", "fit_brier"]),
            "test": float(df.at["stacking_gbdt", "test_brier"]),
            "used": int(df.at["stacking_gbdt", "n_models_used"]),
            "total": total_models,
            "label": "Stacking GBDT",
        },
    }
    if "oracle" in df.index and np.isfinite(df.at["oracle", "test_brier"]):
        raw_used = df.at["oracle", "n_models_used"] if "n_models_used" in df.columns else None
        oracle_used = int(raw_used) if raw_used is not None and np.isfinite(raw_used) else total_models
        out["Bayes oracle"] = {
            "fit": float(df.at["oracle", "fit_brier"]),
            "test": float(df.at["oracle", "test_brier"]),
            "used": oracle_used,
            "total": total_models,
            "label": "Bayes oracle",
        }
    return out


# =========================================================================
# PANEL A — BESPOKE MECHANISM VISUALIZATIONS
# =========================================================================

def _plot_residual_corr_matrix(ax, fig, bank, title: str, caption: str) -> str:
    if bank.task == "binary":
        vals = bank.test_preds[:, :, 1].copy()
        # Center within each true class so shared class signal does not inflate off-block correlation
        for c in (0, 1):
            m = bank.test_y == c
            if m.any():
                vals[m] -= vals[m].mean(axis=0, keepdims=True)
        residuals = vals
    else:
        vals = bank.test_preds.copy()
        for c in range(bank.n_classes):
            m = bank.test_y == c
            if m.any():
                vals[m] -= vals[m].mean(axis=0, keepdims=True)
        residuals = vals.transpose(0, 2, 1).reshape(-1, bank.n_models)
    corr = np.corrcoef(residuals, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    im = ax.imshow(corr, vmin=0.0, vmax=1.0, cmap="YlGnBu")
    ticks = np.arange(bank.n_models)
    labels = bank.model_ids if bank.n_models <= 10 else [f"m{i}" for i in ticks]
    ax.set_xticks(ticks, labels, rotation=45, ha="right", fontsize=7.5)
    ax.set_yticks(ticks, labels, fontsize=7.5)
    ax.set_title(title)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Within-class corr.", fontsize=7.5)
    return caption


def _plot_fit_vs_test_models(ax, bank, highlight_mask: np.ndarray, good_label: str, other_label: str, title: str, caption: str) -> str:
    fit_b = brier_by_model(bank.fit_preds, bank.fit_y)
    test_b = brier_by_model(bank.test_preds, bank.test_y)
    other = ~highlight_mask
    if other.any():
        ax.scatter(fit_b[other], test_b[other], s=26, color=C_MUTED, alpha=0.75, edgecolors="white", linewidth=0.4, label=other_label, zorder=2)
    if highlight_mask.any():
        ax.scatter(fit_b[highlight_mask], test_b[highlight_mask], s=55, color=C_GOOD, edgecolors="white", linewidth=0.6, label=good_label, zorder=4)
    lo = min(fit_b.min(), test_b.min()) - 0.02
    hi = max(fit_b.max(), test_b.max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "--", color="#94a3b8", linewidth=0.9, zorder=1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set(xlabel="Fit Brier loss", ylabel="Test Brier loss", title=title)
    style_axes(ax)
    ax.legend(loc="lower right")
    return caption


def _plot_slopegraph_shift(ax, bank, title: str) -> str:
    fit_b = brier_by_model(bank.fit_preds, bank.fit_y)
    test_b = brier_by_model(bank.test_preds, bank.test_y)
    # Group cloned models for clarity if many share identical roles
    if len(bank.model_ids) > 5 and any("shortcut_" in m for m in bank.model_ids):
        groups = [
            ("Stable (×2)", [i for i, m in enumerate(bank.model_ids) if m.startswith("stable")], C_GOOD),
            ("Shortcuts (×6)", [i for i, m in enumerate(bank.model_ids) if m.startswith("shortcut")], C_ALERT),
        ]
        items = [(name, float(fit_b[idxs].mean()), float(test_b[idxs].mean()), color) for name, idxs, color in groups]
    else:
        items = []
        for i, name in enumerate(bank.model_ids):
            if "shortcut" in name:
                col = C_ALERT
            elif "specialist" in name or "stable" in name:
                col = C_GOOD
            elif "cue" in name:
                col = C_MUTED
            else:
                col = C_MEAN
            items.append((name, float(fit_b[i]), float(test_b[i]), col))

    ymin = min(min(f, t) for _, f, t, _ in items)
    ymax = max(max(f, t) for _, f, t, _ in items)
    yrange = max(0.25, ymax - ymin)
    min_gap = 0.085 * yrange

    def spread(vals: list[float]) -> list[float]:
        order = np.argsort(vals)
        pos = np.array(vals, dtype=float)
        for k in range(1, len(order)):
            prev, curr = order[k - 1], order[k]
            if pos[curr] - pos[prev] < min_gap:
                pos[curr] = pos[prev] + min_gap
        return pos.tolist()

    left_y = spread([f for _, f, _, _ in items])
    right_y = spread([t for _, _, t, _ in items])

    for (name, f_val, t_val, col), ly, ry in zip(items, left_y, right_y):
        ax.plot([0, 1], [f_val, t_val], "-o", color=col, linewidth=2.0, markersize=5.5)
        ax.text(-0.06, ly, f"{name} ({f_val:.2f})", ha="right", va="center", fontsize=7.5, color=col)
        ax.text(1.06, ry, f"{t_val:.2f}", ha="left", va="center", fontsize=7.5, color=col)

    ax.set_xticks([0, 1], ["Fit split", "Test split"])
    ax.set_xlim(-0.74, 1.34)
    pad = max(0.08, 0.16 * yrange)
    ax.set_ylim(max(0.0, min(ymin, min(left_y), min(right_y)) - pad), max(ymax, max(left_y), max(right_y)) + pad)
    ax.set_ylabel("Individual Brier loss (↓ better)")
    ax.set_title(title)
    style_axes(ax, grid_axis="y")
    return "Slopegraph of individual Brier loss from fit to test exposes which base models invert under deployment shift."


def _plot_runnerup_matrix(ax, fig, bank, title: str, caption: str) -> str:
    # For each true class y, record which WRONG class receives the highest probability across all models
    n_c = bank.n_classes
    counts = np.zeros((n_c, n_c), dtype=float)
    for m in range(bank.n_models):
        p = bank.test_preds[:, m, :].copy()
        p[np.arange(len(bank.test_y)), bank.test_y] = -1.0
        has_wrong = p.max(axis=1) > 1e-9
        runner_up = p[has_wrong].argmax(axis=1)
        np.add.at(counts, (bank.test_y[has_wrong], runner_up), 1.0)
    row_sums = counts.sum(axis=1, keepdims=True)
    frac = np.divide(counts, row_sums, out=np.zeros_like(counts), where=row_sums > 0)
    im = ax.imshow(frac, vmin=0, vmax=max(0.5, float(frac.max())), cmap="YlOrRd")
    ax.set_xticks(range(n_c))
    ax.set_yticks(range(n_c))
    ax.set(xlabel="Strongest wrong class", ylabel="True class", title=title)
    for (r, c), val in np.ndenumerate(frac):
        if val >= 0.25:
            ax.text(c, r, f"{val:.0%}", ha="center", va="center", fontsize=6.5, color="white" if val > 0.5 else "#1e293b", fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Share of predictions", fontsize=7.5)
    return caption


def plot_panel_a(fig, ax, scenario_id: str, bank) -> str:
    # 1. EVIDENCE & CALIBRATION
    if scenario_id == "committee":
        pos = bank.test_y == 1
        bins = np.linspace(0.0, 1.0, 26)
        ax.hist(bank.test_preds[pos, 0, 1], bins=bins, density=True, histtype="step", linewidth=1.6, color=C_SINGLE, label="Single model")
        ax.hist(bank.test_preds[pos, :, 1].mean(axis=1), bins=bins, density=True, alpha=0.35, color=C_MEAN, edgecolor=C_MEAN, linewidth=1.2, label="Simple average")
        ax.hist(bank.test_oracle[pos, 1], bins=bins, density=True, alpha=0.35, color=C_ORACLE, edgecolor=C_ORACLE, linewidth=1.2, label="Bayes oracle")
        ax.set(xlabel="Predicted P(Y = 1) on positive cases", ylabel="Density", title="Certainty compression vs. Bayes odds")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="upper left")
        return "Among rows with label 1, the oracle assigns probabilities close to 1 more often than simple averaging does."

    if scenario_id == "miscalibration":
        ks = np.linspace(0.5, 2.5, bank.n_models)
        picks = [(0, C_MEAN, f"m0 (κ={ks[0]:.1f}, under)"), (bank.n_models // 2, C_GOOD, f"m{bank.n_models // 2} (κ={ks[bank.n_models // 2]:.1f})"), (bank.n_models - 1, C_ALERT, f"m{bank.n_models - 1} (κ={ks[-1]:.1f}, over)")]
        edges = np.linspace(0, 1, 11)
        for idx, col, lbl in picks:
            s = bank.test_preds[:, idx, 1]
            b = np.clip(np.digitize(s, edges) - 1, 0, 9)
            cnt = np.bincount(b, minlength=10)
            ok = cnt >= 8
            mx = np.bincount(b, weights=s, minlength=10)[ok] / cnt[ok]
            my = np.bincount(b, weights=bank.test_y, minlength=10)[ok] / cnt[ok]
            ax.plot(mx, my, "o-", color=col, linewidth=1.6, markersize=4, label=lbl)
        ax.plot([0, 1], [0, 1], "--", color="#94a3b8", linewidth=1.0, label="Calibrated")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Predicted probability", ylabel="Observed positive rate", title="Reliability distortion across temperatures")
        style_axes(ax)
        ax.legend(loc="upper left", fontsize=7)
        return "Changing κ alters the probability assigned to a class while preserving each model’s own decision at 0.5."

    if scenario_id == "multiclass_committee":
        # Show mean probability assigned to true class vs top wrong class
        st = StackingLR(c_value=1.0).fit(bank.fit_preds, bank.fit_y, task="multiclass", n_classes=bank.n_classes)
        preds_map = {
            "Single\nmodel": bank.test_preds[:, 0, :],
            "Simple\naverage": bank.test_preds.mean(axis=1),
            "Stacking\nLR": st.predict(bank.test_preds),
            "Bayes\noracle": bank.test_oracle,
        }
        names = list(preds_map)
        true_p, wrong_p = [], []
        idx = np.arange(len(bank.test_y))
        for arr in preds_map.values():
            tp = arr[idx, bank.test_y].mean()
            masked = arr.copy()
            masked[idx, bank.test_y] = -1.0
            wp = masked.max(axis=1).mean()
            true_p.append(tp)
            wrong_p.append(wp)
        x = np.arange(len(names))
        w = 0.36
        ax.bar(x - w / 2, true_p, width=w, color=C_GOOD, label="True class prob.")
        ax.bar(x + w / 2, wrong_p, width=w, color=C_ALERT, alpha=0.8, label="Top wrong class prob.")
        ax.set_xticks(x, names)
        ax.set_ylim(0, 1.05)
        ax.set(ylabel="Mean probability", title="Probability concentration on true class")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="upper left")
        return "Multiplicative log-probability fusion concentrates far more probability mass on the true class than linear averaging."

    # 2. POOL SELECTION
    if scenario_id in {"deadweight", "needle"}:
        mask = np.array([m.startswith("good") for m in bank.model_ids])
        return _plot_fit_vs_test_models(
            ax, bank, mask,
            good_label=f"Informative ({mask.sum()})",
            other_label=f"Noise ({(~mask).sum()})",
            title="Signal vs. noise models (fit & test)",
            caption="Each point is one base model (fit vs. test Brier loss); informative models separate cleanly from the noise cloud.",
        )

    if scenario_id == "redundant_pool":
        scen = get_scenario(scenario_id)
        mask = np.zeros(bank.n_models, dtype=bool)
        mask[scen.anchor_index] = True
        return _plot_fit_vs_test_models(
            ax, bank, mask,
            good_label="Bayes anchor (1)",
            other_label=f"Redundant candidates ({bank.n_models - 1})",
            title="Bayes anchor vs. redundant candidates",
            caption="The single hidden Bayes anchor (green) sits well below the 15 conditionally redundant candidates (grey), none of which can improve upon it on held-out test data.",
        )

    if scenario_id == "stratified_pool":
        p = bank.test_preds[:, :, 1]
        mean_p = p.mean(axis=1)
        q = bank.test_oracle[:, 1]
        high_amp = np.asarray(bank.meta["evaluation_groups"]["test"]["high_amplitude"], dtype=bool)
        high0 = p[:, 0] > 0.5
        for amp_mask, ls, tag in [(high_amp, "-", "a=0.35"), (~high_amp, "--", "a=0.15")]:
            for cond, col, lbl in [(~high0, C_MEAN, f"p₀ low ({tag})"), (high0, C_GOOD, f"p₀ high ({tag})")]:
                m = amp_mask & cond
                xs = np.unique(np.round(mean_p[m], 4))
                ys = [q[m & (np.abs(mean_p - x) < 1e-3)].mean() for x in xs]
                ax.plot(xs, ys, marker="o", linestyle=ls, color=col, linewidth=1.5 if ls == "-" else 1.2, markersize=3.2, alpha=0.95 if ls == "-" else 0.75, label=lbl)
        ax.plot([0.1, 0.9], [0.1, 0.9], ":", color="#94a3b8", linewidth=1.0, label="Pure mean (α=0)")
        ax.set(xlabel="Pool arithmetic mean", ylabel="True P(Y = 1)", title="Specialisation tilt from pool mean (α=0.25)")
        style_axes(ax)
        ax.legend(loc="upper left", fontsize=6.6, ncol=1)
        return "Within each score amplitude stratum (a = 0.35 solid, a = 0.15 dashed), splitting by model 0 produces two clean parallel lines shifted from the pool mean."

    # 3. ERROR DEPENDENCE
    if scenario_id == "saturated":
        return _plot_residual_corr_matrix(
            ax, fig, bank, "Residual correlation across models",
            caption="The six models have highly correlated probability residuals after centring scores within each true class. The parameter 0.95 describes correlation in logit space.",
        )
    if scenario_id == "correlated":
        return _plot_residual_corr_matrix(
            ax, fig, bank, "Residual correlation across models",
            caption="After centring scores within each true class, the eight models in the block have strongly correlated residuals. The two independent models have correlations near zero.",
        )
    if scenario_id == "shared_error_bloc":
        return _plot_residual_corr_matrix(
            ax, fig, bank, "Residual correlation across models",
            caption="Pairwise correlation within each class separates the six-model shared error bloc from the two independent models.",
        )

    if scenario_id == "calibrated_suppressor":
        scen = get_scenario(scenario_id)
        grid = np.linspace(0.02, 0.98, 120)
        p0, p1 = np.meshgrid(grid, grid)
        w = np.linalg.solve(scen.covariance, scen.covariance.diagonal())
        q = expit(w[0] * logit(p0) + w[1] * logit(p1))
        cf = ax.contourf(p0, p1, q, levels=np.linspace(0, 1, 11), cmap="RdBu_r", alpha=0.82)
        cs = ax.contour(p0, p1, q, levels=[0.2, 0.5, 0.8], colors=["#334155", "#0f172a", "#334155"], linewidths=[0.8, 1.5, 0.8])
        ax.clabel(cs, fmt="%.1f", fontsize=7)
        sub = slice(0, 260)
        pos = bank.test_y[sub] == 1
        ax.scatter(bank.test_preds[sub, 0, 1][~pos], bank.test_preds[sub, 1, 1][~pos], s=8, color="#1d4ed8", alpha=0.45, label="Y = 0")
        ax.scatter(bank.test_preds[sub, 0, 1][pos], bank.test_preds[sub, 1, 1][pos], s=8, color="#b91c1c", alpha=0.45, label="Y = 1")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Strong model (source_0)", ylabel="Weak model (source_1)", title=f"Bayes contours (w₀={w[0]:+.2f}, w₁={w[1]:+.2f})")
        cb = fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Oracle P(Y=1)", fontsize=7.5)
        return "Backward-sloping Bayes contours show why increasing the weaker model's score reduces P(Y=1) once ρ > 0.5."

    if scenario_id == "polarity_fault":
        scen = get_scenario(scenario_id)
        p = np.linspace(0.002, 0.998, 300)
        d = scen.fault_rate
        linear_l = logit(p)
        bounded_l = np.log((1 - d) * p + d * (1 - p)) - np.log((1 - d) * (1 - p) + d * p)
        bound = np.log((1 - d) / d)
        ax.plot(p, linear_l, "--", color=C_ALERT, linewidth=1.6, label="Linear logit (unbounded)")
        ax.plot(p, bounded_l, "-", color=C_ORACLE, linewidth=2.2, label=f"Bayes log-odds (δ={d:.2f})")
        ax.axhline(bound, ls=":", color=C_MUTED, linewidth=1.0)
        ax.axhline(-bound, ls=":", color=C_MUTED, linewidth=1.0)
        ax.text(0.04, bound + 0.25, f"±log((1−δ)/δ) = ±{bound:.2f}", fontsize=7.5, color="#475569")
        ax.set(xlim=(0, 1), ylim=(-6.5, 6.5), xlabel="Unstable sensor score p₀", ylabel="Log-odds contribution", title="Bounded evidence under polarity flips")
        style_axes(ax)
        ax.legend(loc="lower right")
        return "Because extreme scores can be sign-reversed faults, the Bayes log-odds saturate at ±2.20 instead of diverging linearly."

    if scenario_id == "similar_classes_38":
        return _plot_runnerup_matrix(
            ax, fig, bank, "Strongest wrong class matrix",
            caption="For true class 3 the largest wrong score always goes to class 8, and conversely. For the other eight classes no swap is applied.",
        )
    if scenario_id == "shared_confusion_panel":
        # Match the three-class intervention in the example below.
        fractions = []
        for strength in (0.0, 0.5, 1.0):
            control = generate_dataset(
                scenario_id, n_per_split=EVAL_ROWS, seed=SEED, n_classes=3,
                shared_matrix=[[0, 1, 0], [1, 0, 0], [0, 0, 0]], strength=strength,
            )
            p = control.test_preds[control.test_y == 0]
            fractions.append(100 * np.mean(p[:, :, 1] > p[:, :, 2]))
        bars = ax.bar(["0%", "50%", "100%"], fractions, width=0.55, color=C_MEAN)
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set(ylim=(0, 113), xlabel="Chance of a swap (strength)",
               ylabel="Reports favouring class 1 over class 2 (%)",
               title="Three-class example, true label 0")
        style_axes(ax, grid_axis="y")
        return ("In the three-class example below, count how often class 1 scores higher "
                "than class 2 on class 0 rows. The right panel uses the ten-class default without swaps.")

    # 4. STRUCTURED RULES
    if scenario_id == "hardveto":
        g = np.linspace(0.02, 0.98, 100)
        pa, pb = np.meshgrid(g, g)
        im = ax.contourf(pa, pb, pa * pb, levels=np.linspace(0, 1, 11), cmap="viridis")
        ax.contour(pa, pb, pa * pb, levels=[0.5], colors=["white"], linewidths=1.5)
        ax.text(0.76, 0.16, "Veto zone\n(avg ≈ 0.5,\noracle ≈ 0)", color="white", fontsize=7.5, ha="center", fontweight="bold")
        ax.set(xlabel="Presence posterior P(A)", ylabel="Safety posterior P(B)", title="Conjunctive veto surface P(A)·P(B)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Oracle P(Y=1)", fontsize=7.5)
        return "The lower-right veto zone shows high presence overridden by failed safety, where averaging predicts ~0.5."

    if scenario_id == "hardrescue":
        g = np.linspace(0.02, 0.98, 100)
        p0, p_other = np.meshgrid(g, g)
        # Noisy-OR of condition 0 with an active peer
        q = 1 - (1 - p0) * (1 - p_other)
        im = ax.contourf(p0, p_other, q, levels=np.linspace(0, 1, 11), cmap="viridis")
        ax.contour(p0, p_other, q, levels=[0.5], colors=["white"], linewidths=1.5)
        ax.text(0.80, 0.14, "Single-trigger\nrescue", color="#0f172a", fontsize=7.5, ha="center", fontweight="bold")
        ax.set(xlabel="Condition 0 posterior", ylabel="Best other condition posterior", title="Disjunctive noisy-OR rescue surface")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Oracle P(Y=1)", fontsize=7.5)
        return "This two-condition illustration holds any remaining condition probabilities at zero. With three uncertain conditions, all three enter the product above."

    if scenario_id == "weakest_link":
        scen = get_scenario(scenario_id)
        p1 = bank.test_preds[:, :, 1]
        r = scen.rep
        link_p = np.column_stack([_combine(p1[:, j * r : (j + 1) * r], scen.accuracy) for j in range(scen.m)])
        n_pass = (link_p > 0.5).sum(axis=1)
        ks = np.arange(scen.m + 1)
        mean_by_k = [p1[n_pass == k].mean() if (n_pass == k).any() else np.nan for k in ks]
        orac_by_k = [bank.test_oracle[n_pass == k, 1].mean() if (n_pass == k).any() else np.nan for k in ks]
        ax.plot(ks, mean_by_k, "o--", color=C_MEAN, linewidth=1.8, label="Simple average")
        ax.plot(ks, orac_by_k, "s-", color=C_ORACLE, linewidth=2.0, label="Bayes oracle")
        ax.annotate(f"One failed link:\navg ≈ {mean_by_k[-2]:.2f}, oracle ≈ {orac_by_k[-2]:.2f}", xy=(scen.m - 1, orac_by_k[-2]), xytext=(0.45, 0.14),
                    arrowprops={"arrowstyle": "->", "color": C_ALERT, "lw": 1.1}, fontsize=7.5, color=C_ALERT)
        ax.set(xticks=ks, ylim=(-0.03, 1.05), xlabel="Number of passing links (of 4)", ylabel="Mean predicted P(Y = 1)", title="Conjunction cliff vs. linear averaging")
        style_axes(ax)
        ax.legend(loc="upper left")
        return "A link counts as passing when its posterior exceeds 0.5. Compare the mean scores for three passing links with those for all four."

    if scenario_id == "two_pathways":
        scen = get_scenario(scenario_id)
        p1 = bank.test_preds[:, :, 1]
        r = scen.rep
        pa, pb, pc, pd = (_combine(p1[:, i * r : (i + 1) * r], scen.accuracy) > 0.5 for i in range(4))
        patterns = [
            ("A∧B & C∧D", (pa & pb) & (pc & pd)),
            ("A∧B only", (pa & pb) & ~(pc & pd)),
            ("C∧D only", ~(pa & pb) & (pc & pd)),
            ("Cross (A∧C/B∧D)", ~(pa & pb) & ~(pc & pd) & ((pa & pc) | (pb & pd) | (pa & pd) | (pb & pc))),
            ("≤1 active", (pa.astype(int) + pb.astype(int) + pc.astype(int) + pd.astype(int)) <= 1),
        ]
        labels_p = [name for name, _ in patterns]
        avg_v = [p1[m].mean() if m.any() else 0.0 for _, m in patterns]
        ora_v = [bank.test_oracle[m, 1].mean() if m.any() else 0.0 for _, m in patterns]
        y_pos = np.arange(len(labels_p))
        h = 0.35
        ax.barh(y_pos - h / 2, avg_v, height=h, color=C_MEAN, label="Simple average")
        ax.barh(y_pos + h / 2, ora_v, height=h, color=C_ORACLE, label="Bayes oracle")
        ax.set_yticks(y_pos, labels_p)
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.05), xlabel="Mean predicted P(Y = 1)", title="True pathways vs. cross-pair traps")
        style_axes(ax, grid_axis="x")
        ax.legend(loc="lower right")
        return "Rows are grouped by which bit posteriors exceed 0.5. Compare complete pathways with pairs of bits drawn from different pathways."

    if scenario_id == "parity":
        g = np.linspace(0.02, 0.98, 100)
        p1, p2 = np.meshgrid(g, g)
        q = p1 * (1 - p2) + (1 - p1) * p2
        im = ax.contourf(p1, p2, q, levels=np.linspace(0, 1, 11), cmap="RdBu_r")
        ax.contour(p1, p2, q, levels=[0.5], colors=["#0f172a"], linewidths=1.2, linestyles="--")
        ax.set(xlabel="Bit 1 posterior P(C₁)", ylabel="Bit 2 posterior P(C₂)", title="Non-monotone XOR posterior surface")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Oracle P(Y=1)", fontsize=7.5)
        return "Increasing the first bit’s probability raises the XOR posterior when the second probability is below 0.5 and lowers it above 0.5."

    if scenario_id == "compound":
        scen = get_scenario(scenario_id)
        p1 = bank.test_preds[:, :, 1]
        r = scen.rep
        core = _combine(p1[:, :r], scen.acc_core) > 0.5
        rescue = _combine(p1[:, r : 2 * r], scen.acc_rescue) > 0.5
        safe = _combine(p1[:, 2 * r :], scen.acc_safe) > 0.5
        states = [
            ("Core+Safe", core & safe),
            ("Rescue+Safe\n(decisive)", (~core) & rescue & safe),
            ("Core, Unsafe\n(vetoed)", core & (~safe)),
            ("Rescue, Unsafe\n(vetoed)", (~core) & rescue & (~safe)),
            ("None", (~core) & (~rescue)),
        ]
        y_pos = np.arange(len(states))
        h = 0.35
        avg_v = [p1[m].mean() if m.any() else 0.0 for _, m in states]
        ora_v = [bank.test_oracle[m, 1].mean() if m.any() else 0.0 for _, m in states]
        ax.barh(y_pos - h / 2, avg_v, height=h, color=C_MEAN, label="Simple average")
        ax.barh(y_pos + h / 2, ora_v, height=h, color=C_ORACLE, label="Bayes oracle")
        ax.set_yticks(y_pos, [s[0] for s in states])
        ax.invert_yaxis()
        ax.set(xlim=(0, 1.05), xlabel="Mean predicted P(Y = 1)", title="Rescue acts only when safety passes")
        style_axes(ax, grid_axis="x")
        ax.legend(loc="lower right")
        return "Groups use estimated bits, each thresholded at 0.5. Compare the rescue cases with high and low estimated safety."

    if scenario_id in {"native_switch", "native_close_switch"}:
        scen = get_scenario(scenario_id)
        tau = scen.threshold
        grid = np.linspace(0.005, 0.995, 160)
        a, b = np.meshgrid(grid, grid)
        q = conditional_probability(a, b, scen.mixing, close=scen.close, threshold=tau)
        im = ax.imshow(q, extent=(0, 1, 0, 1), origin="lower", vmin=0, vmax=1, cmap="viridis")
        ax.axvline(tau, color="white", ls=":", lw=1.0, alpha=0.85)
        ax.axhline(tau, color="white", ls=":", lw=1.0, alpha=0.85)
        ax.plot([0, 1], [0, 1], "--", color="white", lw=0.9, alpha=0.75)
        # Second switching diagonal a + b = 2*tau
        xs = np.linspace(max(0, 2 * tau - 1), min(1, 2 * tau), 100)
        ax.plot(xs, 2 * tau - xs, "--", color="white", lw=0.9, alpha=0.75)
        tag = f"τ = {round(tau * 64)}/64"
        ax.set(xlabel="Active operand A", ylabel="Active operand B", title=f"{'Close' if scen.close else 'Far'} switch surface ({tag})")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04).set_label("Oracle P(Y=1)", fontsize=7.5)
        return f"Exact conditional surface with cutoff {tag} and switching boundaries |A − τ| = |B − τ| (white dashed)."

    if scenario_id == "compositional_switch":
        scen = get_scenario(scenario_id)
        a, b, c, d = bank.test_preds[:, scen.roles, 1].T
        b1, b2 = np.minimum(a, b), np.minimum(c, d)
        sc = ax.scatter(b1, b2, c=bank.test_oracle[:, 1], s=10, cmap="viridis", vmin=0, vmax=1, alpha=0.75)
        ax.plot([0, 1], [0, 1], "--", color="#475569", lw=0.9)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Branch 1: min(A, B)", ylabel="Branch 2: min(C, D)", title="Lattice output max(min(A,B), min(C,D))")
        style_axes(ax)
        fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04).set_label("Oracle P(Y=1)", fontsize=7.5)
        return "Each point maps a test case to its two pairwise minima; color tracks whichever branch achieves the higher floor."

    # 5. CONTEXT ROUTING
    if scenario_id == "gated_experts":
        z_est = bank.test_preds[:, 0, 1] > 0.5  # noisy region indicator
        slices = [("Global", np.ones(len(bank.test_y), dtype=bool)), ("Selector ≈ 0", ~z_est), ("Selector ≈ 1", z_est)]
        x = np.arange(len(slices))
        w = 0.2
        series = [
            ("selector", bank.test_preds[:, 0, :], C_MUTED),
            ("expert_a", bank.test_preds[:, 1, :], C_MEAN),
            ("expert_b", bank.test_preds[:, 2, :], C_TOPN),
            ("Bayes oracle", bank.test_oracle, C_ORACLE),
        ]
        for idx, (lbl, arr, col) in enumerate(series):
            vals = [brier_per_row(arr[m], bank.test_y[m]).mean() for _, m in slices]
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
        ax.set_xticks(x, [s[0] for s in slices])
        ax.set_ylim(0, 1.12)
        ax.set(ylabel="Brier loss (↓ better)", title="Regional expertise revealed by selector")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="upper right", ncol=2, fontsize=6.8)
        return "Splitting at selector score 0.5 reverses which expert has lower Brier loss. The selector alone carries no information about the target label."

    if scenario_id == "rare_specialist":
        region = np.asarray(bank.meta["evaluation_groups"]["test"]["region"], dtype=bool)
        slices = [("Global", np.ones(len(bank.test_y), dtype=bool)), ("Outside (90%)", ~region), ("Specialist (10%)", region)]
        x = np.arange(len(slices))
        w = 0.22
        series = [
            ("Generalist", bank.test_preds[:, 0, :], C_MEAN),
            ("Specialist", bank.test_preds[:, 1, :], C_GOOD),
            ("Simple avg", bank.test_preds.mean(axis=1), C_MUTED),
            ("Bayes oracle", bank.test_oracle, C_ORACLE),
        ]
        for idx, (lbl, arr, col) in enumerate(series):
            vals = [brier_per_row(arr[m], bank.test_y[m]).mean() for _, m in slices]
            ax.bar(x + (idx - 1.5) * w, vals, width=w, color=col, label=lbl)
        ax.set_xticks(x, [s[0] for s in slices])
        ax.set(ylabel="Brier loss (↓ better)", title="Global vs. rare-region performance")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="upper right", fontsize=7)
        return "The specialist looks poor globally (and outside its region) yet sharply beats the generalist on the rare 10% slice."

    if scenario_id == "selective_fallback":
        # Compare reference accuracy when fallible is active vs outputs 0.5 under difficulty vs random
        bank_rand = generate_dataset("selective_fallback", n_per_split=EVAL_ROWS, seed=SEED, mechanism="random")
        labels_x = ["Fallible active\n(score ≠ 0.5)", "Fallible neutral\n(score = 0.5)"]
        x = np.arange(2)
        w = 0.34
        for offset, b_cur, col, lbl in [(-w / 2, bank, C_ALERT, "By difficulty (default)"), (w / 2, bank_rand, C_MEAN, "Random fallback")]:
            neut = b_cur.test_preds[:, 1, 1] == 0.5
            ref_ok = (b_cur.test_preds[:, 0, 1] > 0.5) == b_cur.test_y
            vals = [100 * ref_ok[~neut].mean(), 100 * ref_ok[neut].mean()]
            bars = ax.bar(x + offset, vals, width=w, color=col, label=lbl)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x, labels_x)
        ax.set_ylim(50, 95)
        ax.set(ylabel="Reference model accuracy (%)", title="Information hidden inside a 0.5 score")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="lower left", fontsize=7)
        return "When fallback depends on difficulty, observing 0.5 from the fallible model predicts a sharp drop in reference accuracy."

    if scenario_id == "threshold_asymmetry":
        # Shared precision-recall curve of one base model vs Bayes oracle, plus operating points at 0.5
        prec_o, rec_o, _ = precision_recall_curve(bank.test_y, bank.test_oracle[:, 1])
        ax.plot(rec_o, prec_o, color=C_ORACLE, linewidth=1.8, label="Bayes oracle PR curve")
        prec_m, rec_m, _ = precision_recall_curve(bank.test_y, bank.test_preds[:, 0, 1])
        ax.plot(rec_m, prec_m, "--", color=C_MUTED, linewidth=1.3, label="Single model PR curve")
        cmap = plt.cm.coolwarm(np.linspace(0.08, 0.92, bank.n_models))
        for m in range(bank.n_models):
            yhat = bank.test_preds[:, m, 1] >= 0.5
            tp = np.sum(yhat & (bank.test_y == 1))
            prec = tp / max(1, int(yhat.sum()))
            rec = tp / max(1, int((bank.test_y == 1).sum()))
            ax.scatter([rec], [prec], s=55, color=cmap[m], edgecolor=C_ORACLE, linewidth=0.7, zorder=5)
            dx, dy = (0.025, 0.035) if m % 2 == 0 else (-0.02, -0.075)
            ax.text(
                np.clip(rec + dx, 0.04, 0.95),
                np.clip(prec + dy, 0.05, 0.96),
                f"m{m}",
                fontsize=7.2,
                color="#1e293b",
                ha="center",
            )
        ax.set_xlim(0.0, 1.03)
        ax.set_ylim(0.0, 1.05)
        ax.set(xlabel="Recall (threshold 0.5)", ylabel="Precision", title="Precision–recall operating points")
        style_axes(ax)
        ax.legend(loc="lower left", fontsize=7)
        return "All six base models share identical discrimination yet operate at sharply different precision–recall trade-offs at threshold 0.5 because of their logit intercept offsets."

    if scenario_id == "difficulty_correlation":
        safe = np.maximum(bank.test_preds, np.finfo(float).tiny)
        logits = np.log(safe[:, :, 1]) - np.log(safe[:, :, 0])
        spread = logits.std(axis=1)
        hard = np.asarray(bank.meta["evaluation_groups"]["test"]["hard"], dtype=bool)
        bins = np.linspace(0.0, float(np.percentile(spread, 99.5)), 28)
        ax.hist(spread[~hard], bins=bins, density=True, alpha=0.45, color=C_MEAN, edgecolor=C_MEAN, linewidth=1.1, label="Easy rows (independent)")
        ax.hist(spread[hard], bins=bins, density=True, alpha=0.50, color=C_ALERT, edgecolor=C_ALERT, linewidth=1.1, label="Hard rows (correlated ρ=0.92)")
        ax.set(xlabel="Within-row logit standard deviation", ylabel="Density", title="Dispersion exposes latent correlation")
        style_axes(ax, grid_axis="y")
        ax.legend(loc="upper right", fontsize=7)
        return "The spread of model logits tends to be smaller on hard rows. The overlap shows why a single threshold cannot identify the regime perfectly."

    if scenario_id == "class_specialist":
        n_c = bank.n_classes
        recall = np.zeros((bank.n_models, n_c), dtype=float)
        for m in range(bank.n_models):
            pred = bank.test_preds[:, m, :].argmax(axis=1)
            for c in range(n_c):
                mask = bank.test_y == c
                recall[m, c] = (pred[mask] == c).mean() if mask.any() else 0.0
        im = ax.imshow(recall, vmin=0.0, vmax=1.0, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(n_c), [f"C{c}" for c in range(n_c)])
        ax.set_yticks(range(bank.n_models), [m.replace("generalist_", "gen ").replace("specialist_", "spec ") for m in bank.model_ids], fontsize=7.5)
        for (r, c), val in np.ndenumerate(recall):
            ax.text(c, r, f"{val:.0%}", ha="center", va="center", fontsize=6.5, color="white" if val > 0.55 else "#1e293b")
        ax.set(xlabel="True class", ylabel="Base model", title="Recall by class across the pool")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cb.set_label("Class recall", fontsize=7.5)
        return "Two generalists achieve moderate accuracy across all six classes while each specialist excels on one dedicated class and guesses elsewhere."

    if scenario_id == "prior_shift":
        # Calibration curves on Fit (pi=0.50) vs Test (pi=0.10) for Stacking LR vs Test Bayes oracle
        st = StackingLR(c_value=1.0).fit(bank.fit_preds, bank.fit_y, task=bank.task, n_classes=bank.n_classes)
        p_fit = st.predict(bank.fit_preds)[:, 1]
        p_test = st.predict(bank.test_preds)[:, 1]
        p_oracle = bank.test_oracle[:, 1]
        edges = np.linspace(0.0, 1.0, 9)

        def cal_curve(probs, labels):
            xs, ys = [], []
            for lo, hi in itertools.pairwise(edges):
                m = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
                if m.sum() >= 10:
                    xs.append(probs[m].mean())
                    ys.append(labels[m].mean())
            return xs, ys

        ax.plot([0, 1], [0, 1], "--", color=C_MUTED, linewidth=1.0, label="Perfect calibration")
        xf, yf = cal_curve(p_fit, bank.fit_y)
        xt, yt = cal_curve(p_test, bank.test_y)
        xo, yo = cal_curve(p_oracle, bank.test_y)
        ax.plot(xf, yf, "o--", color=C_MEAN, linewidth=1.4, markersize=4.5, label="Stacking LR on fit (π = 0.50)")
        ax.plot(xt, yt, "s-", color=C_ALERT, linewidth=1.6, markersize=5.0, label="Stacking LR on test (π = 0.10)")
        ax.plot(xo, yo, "D-", color=C_ORACLE, linewidth=1.5, markersize=4.2, label="Test Bayes oracle (π = 0.10)")
        ax.set_xlim(0.0, 1.0)
        ax.set_ylim(0.0, 1.0)
        ax.set(xlabel="Mean predicted positive probability", ylabel="Observed positive frequency", title="Calibration distortion under prior shift")
        style_axes(ax)
        ax.legend(loc="upper left", fontsize=6.8)
        return "A logistic stacker fitted on balanced source data stays calibrated on fit yet overestimates positive probabilities on the rare test split, whereas the split Bayes oracle stays on the diagonal."

    if scenario_id == "high_dim_multiclass":
        fit_ns = [128, 256, 512, 1024]
        big = generate_dataset("high_dim_multiclass", n_per_split=2048, seed=SEED)
        from fusionbench.eval.sampling import sample_efficiency_bank

        curves = {"Top-N (Brier)": [], "Stacking LR": [], "Stacking LR (fit)": [], "Stacking GBDT": [], "Bayes oracle": []}
        for n_f in fit_ns:
            dd = sample_efficiency_bank(big, fit_n=n_f, test_n=len(big.test_y), seed=SEED)
            sc_n = run_baselines(dd)
            curves["Top-N (Brier)"].append(sc_n["Top-N (Brier)"]["test"])
            curves["Stacking LR"].append(sc_n["Stacking LR"]["test"])
            curves["Stacking LR (fit)"].append(sc_n["Stacking LR"]["fit"])
            curves["Stacking GBDT"].append(sc_n["Stacking GBDT"]["test"])
            curves["Bayes oracle"].append(sc_n["Bayes oracle"]["test"])
        ax.plot(fit_ns, curves["Top-N (Brier)"], "^-", color=C_TOPN, linewidth=1.6, markersize=4.5, label="Top-N (test)")
        ax.plot(fit_ns, curves["Stacking LR"], "s-", color=C_STACK, linewidth=1.6, markersize=4.5, label="Stacking LR (test)")
        ax.plot(fit_ns, curves["Stacking GBDT"], "v-.", color=C_GBDT, linewidth=1.5, markersize=4.5, label="Stacking GBDT (test)")
        ax.plot(fit_ns, curves["Stacking LR (fit)"], "s:", color=C_STACK, alpha=0.55, linewidth=1.2, markersize=3.5, label="Stacking LR (fit)")
        ax.plot(fit_ns, curves["Bayes oracle"], "d:", color=C_ORACLE, linewidth=1.5, markersize=4.0, label="Bayes oracle")
        ax.set_xscale("log", base=2)
        ax.set_xticks(fit_ns, [str(x) for x in fit_ns])
        ax.set(xlabel="Fitting sample size (log scale)", ylabel="Brier loss (↓ better)", title="Overfitting curve in 9-class pooling")
        style_axes(ax)
        ax.legend(loc="center right", fontsize=6.7)
        return "Each fit size adds examples to the previous fit sample. “Stacking LR (fit)” shows loss on those examples. Every other curve uses the same 2,048 held-out rows."

    if scenario_id == "noisy_fit_labels":
        # Show noisy fit vs clean test Brier alongside the empirical fit Bayes reference
        sc_cur = run_baselines(bank)
        fit_oracle = sc_cur["Bayes oracle"]["fit"]
        ax.axvline(fit_oracle, ls="--", color=C_ORACLE, linewidth=1.2, label=f"Empirical fit oracle ({fit_oracle:.2f})")
        cmap_m = {
            "Simple average": (C_MEAN, "o"),
            "Top-N (Brier)": (C_TOPN, "^"),
            "Caruana": (C_CARUANA, "P"),
            "Stacking LR": (C_STACK, "s"),
            "Stacking GBDT": (C_GBDT, "v"),
            "Bayes oracle": (C_ORACLE, "D"),
        }
        for name, (col, mk) in cmap_m.items():
            fv, tv = sc_cur[name]["fit"], sc_cur[name]["test"]
            ax.scatter([fv], [tv], s=55, color=col, marker=mk, zorder=5, label=name)
        ax.set_xlim(left=0.10)
        ax.set_ylim(0.0, 0.44)
        ax.set(xlabel="Noisy fit Brier loss", ylabel="Clean test Brier loss (↓ better)", title="Noisy fit loss vs. clean test risk")
        style_axes(ax)
        ax.legend(loc="lower right", fontsize=6.4, ncol=2)
        return "Empirical fit oracle loss is a finite sample reference, not a hard memorization boundary: a fixed rule can sit slightly left by chance. Large gaps between low noisy fit loss and elevated clean test loss (such as GBDT) indicate fitting corrupted labels; use clean test risk and expected excess Brier for proper comparison."

    # 6. TRANSFER & SHIFT
    if scenario_id in SHIFT_SCENARIOS:
        return _plot_slopegraph_shift(ax, bank, "Base model shift: fit vs. test Brier")

    # 7. GROUPED SAMPLING (grouped_rare_event, rare_scene_specialist)
    if scenario_id in {"grouped_rare_event", "rare_scene_specialist"}:
        groups = bank.meta["evaluation_groups"]["test"]
        scene_id = np.asarray(groups["scene_id"], dtype=int)
        spec_reg = np.asarray(groups["specialist_region"], dtype=bool)
        n_show = min(24, int(scene_id.max()) + 1)
        mean_b, spec_b, is_spec = [], [], []
        for s in range(n_show):
            m = scene_id == s
            mean_b.append(brier_per_row(bank.test_preds[m].mean(axis=1), bank.test_y[m]).mean())
            spec_b.append(brier_per_row(bank.test_preds[m, 3, :], bank.test_y[m]).mean())
            is_spec.append(bool(spec_reg[m].any()))
        xs = np.arange(n_show)
        for s, active in enumerate(is_spec):
            if active:
                ax.axvspan(s - 0.45, s + 0.45, color=C_GOOD, alpha=0.14, zorder=0)
        ax.plot(xs, mean_b, "o-", color=C_MEAN, linewidth=1.3, markersize=3.8, label="Pool mean")
        ax.plot(xs, spec_b, "s-", color=C_GOOD, linewidth=1.3, markersize=3.8, label="Specialist (col 3)")
        ax.set_ylim(bottom=-0.02, top=max(max(mean_b), max(spec_b)) * 1.28)
        ax.set(xlabel="Independent test scene index (first 24)", ylabel="Scene Brier loss", title="Brier loss by scene & specialist activity")
        style_axes(ax, grid_axis="y")
        handles, lbls = ax.get_legend_handles_labels()
        handles.append(plt.Rectangle((0, 0), 1, 1, fc=C_GOOD, alpha=0.18))
        lbls.append("Specialist active")
        ax.legend(handles, lbls, loc="upper right", fontsize=7)
        return "Shaded bands mark whole scenes where the hidden specialist activates; errors fluctuate sharply across scenes rather than rows."

    # 8. ADDITIONAL GENERATOR: multiclass_provider_panel
    if scenario_id == "multiclass_provider_panel":
        zeros = (bank.test_preds == 0).mean(axis=(0, 2)) * 100
        bars = ax.bar(["Continuous", "31 votes", "7 votes"], zeros,
                      width=0.56, color=[C_GOOD, C_MEAN, C_TOPN])
        ax.bar_label(bars, fmt="%.1f%%", padding=3)
        ax.set(ylim=(0, 100), ylabel="Class scores equal to zero (%)",
               title="Zeros in each model's reports")
        style_axes(ax, grid_axis="y")
        return ("Each bar counts zeros among all ten class scores on every test row. "
                "A class can receive no votes even if it is the correct answer.")

    raise ValueError(f"Missing Panel A implementation for scenario: {scenario_id}")


# =========================================================================
# PANEL B — BASELINE COMPARISON
# =========================================================================

def plot_panel_b(ax, scenario_id: str, scores: dict[str, dict[str, float]]) -> str:
    keys = list(scores.keys())
    y = np.arange(len(keys))
    labels = [scores[k]["label"] for k in keys]
    color_map = {
        "Best single": C_SINGLE,
        "Simple average": C_MEAN,
        "Top-N (Brier)": C_TOPN,
        "Caruana": C_CARUANA,
        "Stacking LR": C_STACK,
        "Stacking GBDT": C_GBDT,
        "Bayes oracle": C_ORACLE,
    }
    colors = [color_map[k] for k in keys]

    if scenario_id in SHIFT_SCENARIOS:
        # Dumbbell: Fit vs Test Brier
        xmax = max(max(scores[k]["fit"], scores[k]["test"]) for k in keys)
        for i, k in enumerate(keys):
            f_v, t_v = scores[k]["fit"], scores[k]["test"]
            ax.plot([f_v, t_v], [i, i], "-", color=C_MUTED, linewidth=1.6, zorder=1)
            ax.scatter([f_v], [i], s=42, facecolors="white", edgecolors=colors[i], linewidths=1.6, zorder=3)
            ax.scatter([t_v], [i], s=50, color=colors[i], zorder=4)
            hi = max(f_v, t_v)
            ax.text(hi + xmax * 0.035, i, f"{f_v:.3f} → {t_v:.3f}", va="center", ha="left", fontsize=7.2, color="#334155")
        ax.set_xlim(0, xmax * 1.40)
        ax.set_yticks(y, labels)
        ax.invert_yaxis()
        ax.set(xlabel="Brier loss (↓ better)", title="Fit → Test shift across baselines")
        style_axes(ax, grid_axis="x")
        handles = [
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=C_ORACLE, markeredgewidth=1.4, markersize=5.5, label="Fit split"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor=C_ORACLE, markersize=6, label="Test split"),
        ]
        ax.legend(handles=handles, loc="lower right", fontsize=7)
        return "Hollow circles show fit Brier and filled circles show test Brier for each baseline and the split Bayes oracle, exposing reversal between training and test."

    vals = [scores[k]["test"] for k in keys]
    bars = ax.barh(y, vals, height=0.56, color=colors, alpha=0.90)
    xmax = max(vals) if max(vals) > 0 else 1.0
    for bar, v in zip(bars, vals):
        ax.text(v + xmax * 0.025, bar.get_y() + bar.get_height() / 2, f"{v:.3f}", va="center", ha="left", fontsize=7.8, fontweight="normal", color="#1e293b")
    has_oracle = "Bayes oracle" in scores
    if has_oracle:
        ax.axvline(scores["Bayes oracle"]["test"], ls="--", color=C_ORACLE, linewidth=0.9, alpha=0.6)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, xmax * 1.24)
    ax.set(xlabel="Test Brier loss (↓ better)", title="Reference fusion methods")
    style_axes(ax, grid_axis="x")
    if has_oracle:
        return "Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, gradient-boosted stacking, and the Bayes oracle."
    return "Held-out Brier loss for the best single model selected on the fitting split, simple averaging, Top-N, Caruana selection, logistic stacking, and gradient-boosted stacking."


# =========================================================================
# PANEL C — INTERVENTION SWEEP
# =========================================================================

def plot_panel_c(ax, scenario_id: str, sweep_cfg: dict) -> str:
    param = sweep_cfg["param"]
    values = sweep_cfg["values"]
    series = {
        "Simple average": [],
        "Top-N (Brier)": [],
        "Stacking LR": [],
        "Stacking GBDT": [],
        "Bayes oracle": [],
    }
    has_oracle = False

    paired_axes = {
        ("committee", "k"),
        ("multiclass_committee", "k"),
        ("deadweight", "n_bad"),
        ("needle", "n_bad"),
    }
    is_paired = (scenario_id, param) in paired_axes
    xs: list[int | float] = []
    if is_paired:
        banks = paired_pool_sizes(scenario_id, values, n_per_split=EVAL_ROWS, seed=SEED)
        for v in values:
            b = banks[v]
            xs.append(b.meta["interventions"][0]["size"])
            sc = run_baselines(b)
            for name in ("Simple average", "Top-N (Brier)", "Stacking LR", "Stacking GBDT"):
                series[name].append(sc[name]["test"])
            if "Bayes oracle" in sc:
                has_oracle = True
                series["Bayes oracle"].append(sc["Bayes oracle"]["test"])
    else:
        for v in values:
            b = generate_dataset(scenario_id, n_per_split=EVAL_ROWS, seed=SEED, **{param: v})
            xs.append(v)
            sc = run_baselines(b)
            for name in ("Simple average", "Top-N (Brier)", "Stacking LR", "Stacking GBDT"):
                series[name].append(sc[name]["test"])
            if "Bayes oracle" in sc:
                has_oracle = True
                series["Bayes oracle"].append(sc["Bayes oracle"]["test"])

    styles = [
        ("Simple average", C_MEAN, "o-"),
        ("Top-N (Brier)", C_TOPN, "^--"),
        ("Stacking LR", C_STACK, "s-"),
        ("Stacking GBDT", C_GBDT, "v-."),
    ]
    if has_oracle:
        styles.append(("Bayes oracle", C_ORACLE, "d:"))

    for name, col, fmt in styles:
        ax.plot(xs, series[name], fmt, color=col, linewidth=1.6, markersize=4.2, label=name)

    ax.set(xlabel=sweep_cfg["xlabel"], ylabel="Test Brier loss (↓ better)", title=f"Intervention sweep ({param})")
    style_axes(ax)
    ax.legend(loc="best", fontsize=7)
    if is_paired:
        return f"Nested paired pools over `{param}` keep labels and shared provider columns fixed across every prefix size, isolating pool scaling relative to the Bayes oracle."
    if has_oracle:
        return f"Sweeping `{param}` shows how each reference baseline tracks or diverges from the Bayes oracle."
    return f"Sweeping `{param}` shows how the reference baselines respond across controlled parameter values."


# =========================================================================
# CARD FIGURE DRIVER
# =========================================================================

def render_scenario_figure(scenario_id: str, bank, scores: dict, card: dict) -> str:
    sweep_cfg = card.get("sweep")
    if sweep_cfg is not None:
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.65), layout="constrained")
        cap_a = plot_panel_a(fig, axes[0], scenario_id, bank)
        cap_b = plot_panel_b(axes[1], scenario_id, scores)
        cap_c = plot_panel_c(axes[2], scenario_id, sweep_cfg)
        caption = f"**Left:** {cap_a} **Middle:** {cap_b} **Right:** {cap_c}"
    else:
        fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.65), layout="constrained")
        cap_a = plot_panel_a(fig, axes[0], scenario_id, bank)
        cap_b = plot_panel_b(axes[1], scenario_id, scores)
        caption = f"**Left:** {cap_a} **Right:** {cap_b}"

    out_path = CARDS / "figures" / f"{scenario_id}.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return caption


# =========================================================================
# BENCHMARK LANDSCAPE FIGURE (ALL 36 STANDARD SCENARIOS)
# =========================================================================

def render_landscape_figure(all_scores: dict[str, dict[str, dict[str, float]]], cards_cfg: dict) -> None:
    ASSETS.mkdir(parents=True, exist_ok=True)
    ordered_ids: list[str] = []
    group_spans: list[tuple[str, int, int]] = []

    for g_key, member_ids in MECHANISM_GROUPS.items():
        start = len(ordered_ids)
        ordered_ids.extend(member_ids)
        group_spans.append((GROUP_LABELS[g_key], start, len(ordered_ids) - 1))

    n = len(ordered_ids)
    fig, ax = plt.subplots(figsize=(10.8, 12.6), layout="constrained")
    y = np.arange(n)

    # Alternating subtle group shading
    for idx, (g_name, start, end) in enumerate(group_spans):
        if idx % 2 == 0:
            ax.axhspan(start - 0.5, end + 0.5, color="#f8fafc", zorder=0)
        if start > 0:
            ax.axhline(start - 0.5, color="#cbd5e1", linewidth=0.8, zorder=1)
        ax.text(1.015, (start + end) / 2, g_name, transform=ax.get_yaxis_transform(),
                va="center", ha="left", fontsize=8.5, fontweight="bold", color="#145369")

    for i, sid in enumerate(ordered_ids):
        sc = all_scores[sid]
        vals = [
            sc["Simple average"]["test"],
            sc["Top-N (Brier)"]["test"],
            sc["Caruana"]["test"],
            sc["Stacking LR"]["test"],
            sc["Stacking GBDT"]["test"],
        ]
        lo, hi = min(vals), max(vals)
        if "Bayes oracle" in sc:
            lo = min(lo, sc["Bayes oracle"]["test"])
            hi = max(hi, sc["Bayes oracle"]["test"])
        ax.plot([lo, hi], [i, i], color="#cbd5e1", linewidth=1.4, zorder=2)

        ax.scatter(sc["Simple average"]["test"], i, color=C_MEAN, marker="o", s=40, zorder=4, label="Simple average" if i == 0 else None)
        ax.scatter(sc["Top-N (Brier)"]["test"], i, color=C_TOPN, marker="^", s=40, zorder=4, label="Top-N (Brier)" if i == 0 else None)
        ax.scatter(sc["Caruana"]["test"], i, color=C_CARUANA, marker="P", s=40, zorder=4, label="Caruana (Brier)" if i == 0 else None)
        ax.scatter(sc["Stacking LR"]["test"], i, color=C_STACK, marker="s", s=40, zorder=5, label="Stacking LR" if i == 0 else None)
        ax.scatter(sc["Stacking GBDT"]["test"], i, color=C_GBDT, marker="v", s=42, zorder=5, label="Stacking GBDT" if i == 0 else None)
        if "Bayes oracle" in sc:
            ax.scatter(sc["Bayes oracle"]["test"], i, color=C_ORACLE, marker="D", s=40, zorder=6, label="Bayes oracle" if i == 0 else None)

    y_labels = [f"{cards_cfg[sid]['title']}  ({sid})" for sid in ordered_ids]
    ax.set_yticks(y, y_labels, fontsize=8.2)
    ax.invert_yaxis()
    ax.set_xlim(left=0.0)
    ax.set_xlabel("Held-out Brier loss (↓ better; 1,024 fit / 1,024 test rows, seed 1729)")
    ax.set_title(f"FusionBench Standard Suite Landscape ({n} Scenarios × 7 Mechanism Families)", pad=14, fontsize=11)
    style_axes(ax, grid_axis="x")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.005), ncol=6, frameon=True, fontsize=7.3)

    fig.savefig(ASSETS / "benchmark_landscape.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


# =========================================================================
# MARKDOWN CARD RENDERER
# =========================================================================

def render_card_markdown(
    scenario_id: str,
    cls,
    card: dict,
    definitions: dict,
    bank,
    scores: dict,
    fig_caption: str,
) -> str:
    standard = scenario_id in STANDARD_SCENARIOS
    group_id = next((k for k, ids in MECHANISM_GROUPS.items() if scenario_id in ids), None)
    group_name = GROUP_LABELS[group_id] if group_id else "Additional Generator"
    tags = [PURPOSE_LABELS[k] for k, ids in PURPOSE_TAGS.items() if scenario_id in ids]

    oracle_kind = card["oracle_kind"]
    if oracle_kind == "exact":
        oracle_badge = '<span class="fb-badge fb-badge--oracle">Exact Bayes oracle</span>'
    elif oracle_kind == "numerical":
        oracle_badge = '<span class="fb-badge fb-badge--oracle">Bayes oracle by quadrature</span>'
    else:
        oracle_badge = '<span class="fb-badge fb-badge--muted">Evaluated on labels</span>'

    task_str = "Binary (2 classes)" if bank.n_classes == 2 else f"Multiclass ({bank.n_classes} classes)"
    badges = [
        f'<span class="fb-badge fb-badge--id">{scenario_id}</span>',
        f'<span class="fb-badge">{group_name}</span>',
        f'<span class="fb-badge">{bank.n_models} base models · {task_str}</span>',
        oracle_badge,
    ]
    badge_strip = '<div class="fb-meta-strip">\n  ' + "\n  ".join(badges) + "\n</div>"

    # Roles table
    role_rows = "\n".join(f"| {col} | {desc} |" for col, desc in card["roles"])

    # Decisive note if present
    decisive_block = ""
    if "decisive" in card:
        decisive_block = f'\n!!! info "Decisive instance definition"\n    {card["decisive"]}\n'

    # Baseline summary table (clean numbers matching Panel B)
    if scenario_id in SHIFT_SCENARIOS:
        score_header = "| Method | Models used | Fit Brier ↓ | Test Brier ↓ | Shift Δ (Test − Fit) |\n| --- | ---: | ---: | ---: | ---: |"
        score_lines = []
        for k, v in scores.items():
            delta = v["test"] - v["fit"]
            score_lines.append(
                f"| {v['label']} | `{v['used']} / {v['total']}` | `{v['fit']:.4f}` | `{v['test']:.4f}` | `{delta:+.4f}` |"
            )
    else:
        oracle_test = scores["Bayes oracle"]["test"] if "Bayes oracle" in scores else None
        if oracle_test is not None:
            score_header = "| Method | Models used | Test Brier ↓ | Excess over Oracle |\n| --- | ---: | ---: | ---: |"
            score_lines = []
            for k, v in scores.items():
                gap = v["test"] - oracle_test
                gap_str = "—" if k == "Bayes oracle" else f"`{gap:+.4f}`"
                score_lines.append(
                    f"| {v['label']} | `{v['used']} / {v['total']}` | `{v['test']:.4f}` | {gap_str} |"
                )
        else:
            score_header = "| Method | Models used | Fit Brier ↓ | Test Brier ↓ |\n| --- | ---: | ---: | ---: |"
            score_lines = [
                f"| {v['label']} | `{v['used']} / {v['total']}` | `{v['fit']:.4f}` | `{v['test']:.4f}` |"
                for v in scores.values()
            ]
    score_table = score_header + "\n" + "\n".join(score_lines)

    # Code snippet comparing default vs contrasting intervention
    try_opts = ", ".join(f"{k}={format_py_value(v)}" for k, v in card["try_parameters"].items())
    control_opts = "".join(
        f", {k}={format_py_value(v)}" for k, v in card.get("control_parameters", {}).items()
    )
    control_label = "Control" if control_opts else "Default"
    try_label = card["try_label"]
    cols_to_print = '["method", "fit_brier", "test_brier", "test_log_loss"]' if scenario_id == "miscalibration" else '["method", "fit_brier", "test_brier"]'
    code_block = textwrap.dedent(
        f"""\
        ```python
        from fusionbench import evaluate_dataset, generate_dataset
        from fusionbench.methods.averaging import SimpleAverage, TopN
        from fusionbench.methods.stacking import StackingLR

        baselines = [SimpleAverage(), TopN(metric="brier"), StackingLR(c_value=1.0)]

        default_bank = generate_dataset("{scenario_id}", n_per_split={EVAL_ROWS:_}, seed={SEED}{control_opts})
        variant_bank = generate_dataset("{scenario_id}", n_per_split={EVAL_ROWS:_}, seed={SEED}, {try_opts})

        for label, ds in [("{control_label}", default_bank), ("{try_label}", variant_bank)]:
            res = evaluate_dataset(ds, baselines)
            print(f"=== {{label}} ===")
            print(res[{cols_to_print}].to_string(index=False))
        ```"""
    )

    # Parameters table (primary knobs first, highlighted)
    params = parameter_defaults(cls)
    primary = set(card.get("primary_knobs", []))
    descriptions = dict(definitions)
    if scenario_id in ("saturated", "multiclass_committee"):
        descriptions["n_classes"] = "Number of target classes (integer ≥ 2)."
    if bank.task == "multiclass" and "accuracy" in params:
        descriptions["accuracy"] = "Signal parameter in [0.5, 1). The resulting top-1 accuracy also depends on the number of classes."
    if scenario_id == "class_specialist" and "specialist_strength" in params:
        descriptions["specialist_strength"] = "Nonnegative Gaussian logit signal added by each specialist on its dedicated class when that class occurs (0.0 yields uninformative specialists)."
    if scenario_id == "high_dim_multiclass" and "separation" in params:
        descriptions["separation"] = "Positive Gaussian logit separation added to the true class by each correlated informative model."

    descriptions.update(card.get("parameter_descriptions", {}))
    ordered_keys = [k for k in card.get("primary_knobs", []) if k in params] + [
        k for k in params if k not in primary and k != "name"
    ]
    param_rows = []
    for key in ordered_keys:
        badge = "**Primary**" if key in primary else "Secondary"
        desc = descriptions[key]
        param_rows.append(f"| `{key}` | `{format_py_value(params[key])}` | {badge} | {desc} |")
    param_table = "\n".join(param_rows)

    # Reference & reproducibility collapsible block (keeps internal IDs / versions out of prose!)
    source = cls.__module__.replace(".", "/") + ".py"
    if standard:
        ref = load_reference_dataset(scenario_id)
        ref_line = (
            f"- **Packaged offline reference:** `load_reference_dataset(\"{scenario_id}\")` "
            f"({len(ref.fit_y)} fit / {len(ref.test_y)} test rows, seed `{ref.meta['seed']}`, "
            f"archive `{ref.meta['reference_bank']}` — see [Reference Provenance](../reference-provenance.md))."
        )
        tax_line = f"- **Taxonomy tags:** group `{group_id}` · " + ", ".join(tags) + "."
    else:
        ref_line = "- **Availability:** Registered generator loaded by explicit ID via `generate_dataset` (not part of the fixed 36-scenario aggregate suite)."
        tax_line = "- **Taxonomy tags:** Additional configurable generator."

    col_preview = ", ".join(f"`{m}`" for m in bank.model_ids[:8])
    if bank.n_models > 8:
        col_preview += f", …, `{bank.model_ids[-1]}`"

    technical_block = textwrap.dedent(
        f"""\
        ??? note "API reference & reproducibility details"
            - **Scenario ID:** `{scenario_id}`
            - **Default tensor shape:** `(n_per_split, {bank.n_models}, {bank.n_classes})` · primary metric `{bank.meta["primary_metric"]}`
            - **Column identifiers (`model_ids`):** {col_preview}
            {tax_line}
            {ref_line}
            - **Implementation:** [{source}](https://github.com/damiankucharski/fusionbench/blob/main/{source})
        """
    )

    size_caption = f"Evaluated on {EVAL_ROWS:,} fit / {EVAL_ROWS:,} test instances (seed {SEED})."
    if scenario_id == "high_dim_multiclass":
        size_caption = f"The middle and right panels use {EVAL_ROWS:,} rows per split. All panels use seed {SEED}."

    return f"""# {card["title"]}

{badge_strip}

<p class="fb-lead" markdown="1">{card["subtitle"]}</p>

{card["challenge"].strip()}

## Generative Model & Bayes Oracle

{card["model"].strip()}

| Model columns | Role in the ensemble pool |
| --- | --- |
{role_rows}
{decisive_block}
**Bayes-optimal fusion rule**

{card["oracle"].strip()}

## Diagnostic Profile

<figure class="fb-figure" markdown="1">
  <img src="../figures/{scenario_id}.png" alt="{card["title"]} diagnostic figure">
  <figcaption markdown="1">{fig_caption} {size_caption}</figcaption>
</figure>

{score_table}

## Controlled Interventions

{card["intervention_note"].strip()}

{code_block}

| Parameter | Default | Role | Effect |
| --- | --- | --- | --- |
{param_table}

{technical_block}
"""


def main() -> None:
    configure_style()
    config = yaml.safe_load((ROOT / "tools/scenario_cards.yml").read_text(encoding="utf-8"))
    if config["scenarios"].keys() != SCENARIOS.keys():
        missing = set(SCENARIOS) - set(config["scenarios"])
        extra = set(config["scenarios"]) - set(SCENARIOS)
        raise ValueError(f"Scenario specs mismatch. Missing={missing}, Extra={extra}")

    (CARDS / "figures").mkdir(parents=True, exist_ok=True)
    all_scores: dict[str, dict[str, dict[str, float]]] = {}

    for scenario_id, cls in SCENARIOS.items():
        print(f"Building {scenario_id}...", flush=True)
        card = config["scenarios"][scenario_id]
        bank = generate_dataset(scenario_id, n_per_split=EVAL_ROWS, seed=SEED)
        scores = run_baselines(bank)
        all_scores[scenario_id] = scores
        fig_caption = render_scenario_figure(scenario_id, bank, scores, card)
        md = render_card_markdown(
            scenario_id, cls, card, config["parameters"], bank, scores, fig_caption
        )
        (CARDS / f"{scenario_id}.md").write_text(md, encoding="utf-8")

    print("Building benchmark landscape figure...", flush=True)
    render_landscape_figure(all_scores, config["scenarios"])
    print("Done!", flush=True)


if __name__ == "__main__":
    main()
