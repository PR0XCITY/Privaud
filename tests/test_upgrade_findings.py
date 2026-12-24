import math

import pandas as pd

from privaud.upgrade_findings import write_audit_section, write_output_modes_section


def build_audit_summary(b: float) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "epsilon": [math.inf, 1.0],
            "group": ["all", "all"],
            "canaries_mean": [1000.0, 1000.0],
            "lower_bound_mean": [2.0, b],
            "lower_bound_std": [0.1, 0.0],
            "lower_bound_max": [2.1, b],
            "lower_bound_corrected_max": [1.5, 0.0],
            "attack_auc_mean": [0.6, 0.5],
            "attack_auc_std": [0.01, 0.01],
            "settings_tried": [48, 48],
        }
    )


def test_audit_text_says_lower_bound_and_flags_violations() -> None:
    t = "\n".join(write_audit_section(build_audit_summary(0.0)))
    assert "lower bound" in t
    assert "any DP run: no" in t
    assert "any DP run: YES" in "\n".join(write_audit_section(build_audit_summary(1.5)))


def test_output_mode_table_uses_computed_values() -> None:
    d = pd.DataFrame(
        [
            {
                "target": "mlp_plain",
                "output": "rounded",
                "attack": "rmia",
                "fraud_auc_mean": 0.61,
                "fraud_auc_std": 0.02,
                "fraud_tpr_at_1pct_fpr_mean": 0.05,
                "fraud_tpr_at_1pct_fpr_std": 0.01,
                "overall_tpr_at_0.1pct_fpr_mean": 0.001,
                "overall_tpr_at_0.1pct_fpr_std": 0.0001,
                "decisions_changed_if_client_thresholds_rounded_mean": 0.00002,
            }
        ]
    )
    t = "\n".join(write_output_modes_section(d))
    assert "0.610 \u00b1 0.020" in t
    assert "5.00 \u00b1 1.00" in t
    assert "0.0020%" in t
