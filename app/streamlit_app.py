import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for d in (ROOT / "src", ROOT / "app"):
    if str(d) not in sys.path:
        sys.path.insert(0, str(d))

import math
from functools import partial

import altair as alt
import streamlit as st
from demo_logic import (
    ALLOWED_EPSILONS,
    ASSETS,
    RECORD_IDS,
    DemoAssets,
    InvalidInputError,
    compute_record_fraud_score,
    format_epsilon_option,
    format_record_label,
    get_attack_confidence,
    get_target_metric,
    load_demo_assets,
    validate_epsilon,
    validate_record_id,
)

from privaud.logs import get_structured_logger, log_structured_event

GAUGE_COLOR = "#338ced"
TRACK_COLOR = "#2b323b"
TEXT_COLOR = "#efefef"
GAUGE_TITLE = "Attacker confidence this record was in training"
TARGET_NAMES = {"mlp_plain": "MLP plain", "mlp_regularised": "MLP regularised"}

lg = get_structured_logger("privaud.app")


@st.cache_resource(show_spinner="Loading models")
def load_cached_demo_assets() -> DemoAssets:
    return load_demo_assets()


def build_gauge_chart(v: float) -> alt.LayerChart:
    q = math.pi / 2
    b = alt.Chart(
        alt.Data(
            values=[{"start": -q, "value": -q + math.pi * v, "end": q, "label": f"{100 * v:.0f}%"}]
        )
    )
    s = {"innerRadius": 78, "outerRadius": 104, "y": 112, "tooltip": None}
    t = alt.Theta("start:Q", scale=None)
    return (
        alt.layer(
            b.mark_arc(color=TRACK_COLOR, **s).encode(theta=t, theta2="end:Q"),
            b.mark_arc(color=GAUGE_COLOR, **s).encode(theta=t, theta2="value:Q"),
            b.mark_text(fontSize=34, fontWeight="bold", color=TEXT_COLOR, y=96).encode(
                text="label:N"
            ),
        )
        .properties(height=120)
        .configure_view(strokeWidth=0)
    )


def show_attack_gauge(v: float, k: str) -> None:
    st.markdown(f"**{GAUGE_TITLE}**")
    st.altair_chart(build_gauge_chart(v), key=k, width="stretch", theme=None)


def remember_revealed_record(r: int) -> None:
    st.session_state["revealed_record"] = r


def render_attack_tab(a: DemoAssets) -> int:
    r = validate_record_id(
        st.selectbox(
            "Pick a transaction",
            RECORD_IDS,
            format_func=partial(format_record_label, a),
            key="record_id",
        )
    )
    c1, c2 = st.columns(2)
    with c1:
        show_attack_gauge(get_attack_confidence(a, r, "inf"), "attack_gauge")
        st.caption(
            "RMIA score against the model trained without DP: the share of reference "
            "transactions this record beats. It is a ranking, not a calibrated probability; "
            "for a record that was not in training, about 50% is typical."
        )
    with c2:
        st.metric("Fraud score from the model", f"{compute_record_fraud_score(a, r, 'inf'):.1%}")
        st.button("Reveal the real answer", on_click=remember_revealed_record, args=(r,))
        if st.session_state.get("revealed_record") == r:
            if a.is_member[r - 1]:
                st.info("This record **was** in the training data.")
            else:
                st.info("This record was **not** in the training data.")
    return r


def render_privacy_tab(a: DemoAssets, r: int) -> None:
    e = validate_epsilon(
        st.select_slider(
            "Privacy budget \u03b5 (further right is more private)",
            ALLOWED_EPSILONS,
            format_func=format_epsilon_option,
            key="epsilon",
        )
    )
    st.markdown(f"Selected in the Attack tab: **{format_record_label(a, r)}**")
    n = a.summary["seeds"]
    t, ts = get_target_metric(a, e, "overall_tpr_at_0.1pct_fpr")
    u, us = get_target_metric(a, e, "utility_fraud_recall_at_1pct_fpr")
    c1, c2, c3 = st.columns(3)
    with c1:
        show_attack_gauge(get_attack_confidence(a, r, e), "dial_gauge")
        st.caption("This record, one trained model.")
    with c2:
        st.metric("RMIA TPR at 0.1% FPR, all records", f"{t:.3%}")
        st.caption(f"\u00b1 {ts:.3%} over {n} seeds. Random guessing gives 0.1%.")
    with c3:
        st.metric("Fraud recall at 1% FPR", f"{u:.1%}")
        st.caption(f"\u00b1 {us:.1%} over {n} seeds. Higher is better.")
    st.image(ASSETS / "fig_privacy_utility.png", width=640)


def format_target_name(t: str) -> str:
    if t.startswith("dp_eps_"):
        e = t.removeprefix("dp_eps_")
        return "\u03b5 = \u221e (no DP)" if e == "inf" else f"\u03b5 = {e}"
    return TARGET_NAMES[t]


def format_p_value(p: float | None) -> str:
    if p is None:
        return "n/a"
    return "<0.0001" if p < 1e-4 else f"{p:.4f}"


def render_findings_tab(a: DemoAssets) -> None:
    j = a.summary
    v = j["class_tests"]["auc"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Fraud records, attack AUC without DP", f"{v['dp_eps_inf']['fraud']:.3f}")
    c2.metric("Normal records, attack AUC without DP", f"{v['dp_eps_inf']['normal']:.3f}")
    c3.metric("Fraud records, attack AUC at \u03b5 = 5", f"{v['dp_eps_5']['fraud']:.3f}")
    st.caption(f"RMIA, mean over {j['seeds']} seeds. An AUC of 0.5 is random guessing.")
    o = [
        "| Model | Fraud AUC | Normal AUC | p (Holm) | AUPRC |",
        "|---|---|---|---|---|",
    ]
    for t, w in v.items():
        u = j["targets"][t]["utility_auprc"]
        o.append(
            f"| {format_target_name(t)} | {w['fraud']:.3f} | {w['normal']:.3f} "
            f"| {format_p_value(w['p_holm'])} | {u['mean']:.3f} \u00b1 {u['std']:.3f} |"
        )
    st.markdown("\n".join(o))
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Per-class leakage: TPR at 1% FPR**")
        st.image(ASSETS / "fig_per_class_leakage.png", width="stretch")
        p = [w["p_holm"] for w in j["class_tests"]["tpr_at_1pct_fpr"].values()]
        k = sum(q is not None and q < 0.05 for q in p)
        st.caption(f"Fraud and normal differ significantly for {k} of {len(p)} models.")
    with c2:
        st.markdown("**Per-class leakage: AUC**")
        st.image(ASSETS / "fig_per_class_auc.png", width="stretch")
        k = sum(w["p_holm"] is not None and w["p_holm"] < 0.05 for w in v.values())
        st.caption(
            f"Fraud and normal differ significantly for {k} of {len(v)} models. "
            "This figure was added after seeing the results."
        )
    st.caption(
        "Undetected leakage under these attacks does not prove that a stronger attack would fail."
    )


def render_demo_app() -> None:
    st.set_page_config(page_title="Privaud", layout="wide")
    st.title("Privaud")
    st.markdown("Can an attacker tell which transactions trained a fraud detection model?")
    try:
        a = load_cached_demo_assets()
        t1, t2, t3 = st.tabs(["Attack", "Privacy dial", "Findings"])
        with t1:
            r = render_attack_tab(a)
        with t2:
            render_privacy_tab(a, r)
        with t3:
            render_findings_tab(a)
    except InvalidInputError:
        log_structured_event(lg, "invalid_input_rejected")
        st.error("That selection is not valid. Please reload the page.")
    except Exception:
        lg.exception("app_render_failed")
        st.error("Something went wrong. Please reload the page.")


render_demo_app()
