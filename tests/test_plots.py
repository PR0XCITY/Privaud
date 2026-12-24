from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from privaud import plots, upgrade_plots

ATTACKS = ("loss_threshold", "shadow", "lira", "rmia")
TARGETS = (
    ("mlp_plain", np.nan),
    ("mlp_regularised", np.nan),
    ("xgb_target", np.nan),
    ("xgb_deep", np.nan),
    ("dp_eps_inf", np.inf),
    ("dp_eps_10", 10.0),
    ("dp_eps_1", 1.0),
)


def build_synthetic_grid() -> pd.DataFrame:
    r = []
    for i, (t, e) in enumerate(TARGETS):
        for a in ATTACKS:
            for s in range(2):
                v = {"seed": s, "target": t, "attack": a, "epsilon": e}
                v |= {"utility_auprc": 0.8 - 0.1 * i + 0.02 * s, "overall_auc": 0.5 + 0.01 * i}
                v |= {"overall_tpr_at_0.1pct_fpr": 0.001 * (1 + s)}
                for j, c in enumerate(("fraud", "normal")):
                    v[f"{c}_auc"] = 0.7 - 0.1 * j + 0.01 * i
                    v[f"{c}_tpr_at_1pct_fpr"] = 0.05 - 0.04 * j + 0.01 * s
                r.append(v)
    return pd.DataFrame(r)


@pytest.fixture
def captured_figures(monkeypatch: pytest.MonkeyPatch) -> dict[str, plt.Figure]:
    o: dict[str, plt.Figure] = {}
    w = plots.save_figure_png_and_pdf

    def capture_and_save_figure(f: plt.Figure, od: Path, n: str) -> None:
        w(f, od, n)
        o[n] = f

    monkeypatch.setattr(plots, "save_figure_png_and_pdf", capture_and_save_figure)
    monkeypatch.setattr(upgrade_plots, "save_figure_png_and_pdf", capture_and_save_figure)
    return o


def read_bar_heights(ax: plt.Axes) -> list[float]:
    return [p.get_height() for p in ax.patches]


def test_grid_figures_draw_the_mean_over_seeds(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    g = build_synthetic_grid()
    plots.plot_privacy_utility(g, tmp_path)
    plots.plot_per_class_leakage(g, tmp_path)
    plots.plot_per_class_auc(g, tmp_path)
    plots.plot_attack_comparison(g, [t for t, _ in TARGETS], tmp_path)
    upgrade_plots.plot_leakage_by_model_family(g, tmp_path)
    o = captured_figures
    assert len(o) == 5
    assert all((tmp_path / f"{n}.{e}").stat().st_size > 0 for n in o for e in ("png", "pdf"))
    u = o["fig_privacy_utility"].axes[0].lines[0]
    assert np.allclose(u.get_xdata(), [25.0, 10.0, 1.0])
    assert np.allclose(u.get_ydata(), [0.41, 0.31, 0.21])
    b = read_bar_heights(o["fig_per_class_leakage"].axes[0])
    assert np.allclose(b, [5.5] * 3 + [1.5] * 3)
    c = o["fig_per_class_auc"].axes[0]
    assert np.allclose(c.lines[0].get_ydata(), [0.74, 0.75, 0.76])
    assert [t.get_text() for t in c.get_xticklabels()] == ["\u221e", "10", "1"]
    m = read_bar_heights(o["fig_model_family"].axes[0])
    assert np.allclose(m, [0.7, 0.71, 0.72, 0.73, 0.6, 0.61, 0.62, 0.63])
    y = [t.get_text() for t in o["fig_attack_comparison"].axes[0].get_yticklabels()]
    assert y[2] == "XGBoost tuned"
    assert y[-1] == "DP \u03b5=1"


def test_low_fpr_roc_reads_saved_scores(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    m = np.arange(40) < 20
    for a in ATTACKS:
        for s in range(2):
            np.savez(tmp_path / f"t_{a}_seed{s}.npz", scores=m.astype(float), is_member=m)
    plots.plot_low_fpr_roc(tmp_path, "t", [0, 1], tmp_path)
    ls = captured_figures["fig_roc_lowfpr"].axes[0].lines
    assert len(ls) == len(ATTACKS) + 1
    assert np.allclose(ls[0].get_ydata(), 1.0)


def test_step_interpolation_takes_the_last_reachable_point() -> None:
    s = np.array([4.0, 3.0, 2.0, 1.0])
    m = np.array([True, False, True, False])
    v = plots.interpolate_roc_as_step(s, m, np.array([0.0, 0.4, 0.5, 1.0]))
    assert v.tolist() == [0.5, 0.5, 1.0, 1.0]


def test_vulnerability_figure_drops_unscored_records(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    np.savez(
        tmp_path / "records.npz",
        outlierness=np.array([1.0, 2.0, 3.0, 4.0]),
        vulnerability=np.array([0.1, np.nan, 0.5, -0.2]),
        fraud=np.array([False, False, True, False]),
    )
    upgrade_plots.plot_vulnerability_against_outlierness(tmp_path / "records.npz", tmp_path)
    c = captured_figures["fig_vulnerability_outlierness"].axes[0].collections
    assert [len(p.get_offsets()) for p in c] == [2, 1]


def test_worst_case_figure_orders_epsilons(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    r = [
        {
            "target": t,
            "attack": a,
            "group": n,
            "tpr_at_0.1pct_fpr_mean": v * k,
            "tpr_at_0.1pct_fpr_std": np.nan,
        }
        for t, k in (("dp_eps_10", 1), ("dp_eps_inf", 2))
        for a in ("rmia", "lira")
        for n, v in (("most_vulnerable", 0.003), ("all_records", 0.001))
    ]
    upgrade_plots.plot_worst_case_leakage(pd.DataFrame(r), tmp_path)
    ax = captured_figures["fig_worst_case_leakage"].axes
    assert np.allclose(ax[1].lines[0].get_ydata(), [0.6, 0.3])
    assert [t.get_text() for t in ax[0].get_xticklabels()] == ["\u221e", "10"]


def test_audit_figure_puts_zero_bounds_on_the_floor(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    d = pd.DataFrame(
        {
            "epsilon": [np.inf, 1.0, np.inf, 1.0],
            "group": ["all", "all", "fraud", "fraud"],
            "epsilon_lower_bound": [2.0, 0.0, 1.5, 0.2],
        }
    )
    upgrade_plots.plot_privacy_audit(d, tmp_path)
    c = captured_figures["fig_privacy_audit"].axes[0].collections
    assert np.allclose(c[0].get_offsets()[:, 1], [2.0, upgrade_plots.AUDIT_AXIS_FLOOR])
    assert np.allclose(c[1].get_offsets()[:, 1], [1.5, 0.2])


def test_output_mode_figure_draws_one_bar_per_attack(
    tmp_path: Path, captured_figures: dict[str, plt.Figure]
) -> None:
    r = [
        {
            "target": t,
            "output": b[0],
            "attack": b[1],
            "fraud_tpr_at_1pct_fpr_mean": 0.01 * (i + 1),
            "fraud_tpr_at_1pct_fpr_std": np.nan,
        }
        for t in upgrade_plots.OUTPUT_TARGETS
        for i, b in enumerate(upgrade_plots.OUTPUT_BARS)
    ]
    upgrade_plots.plot_output_modes(pd.DataFrame(r), tmp_path)
    h = read_bar_heights(captured_figures["fig_output_modes"].axes[0])
    assert np.allclose(h, np.repeat([1, 2, 3, 4, 5], 3))
