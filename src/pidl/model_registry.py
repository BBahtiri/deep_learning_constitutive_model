"""Canonical registry of the released constitutive models.

Three selectable models ship with this repository:

    paper_faithful    repaired LSTM PIDL (paper-oriented baseline)
    optimized_expint  exponential-integrator PIDL (recommended default)
    strict_gsm        conditional GSM, D >= 0 by construction (optional)

The broken legacy scripts (Main_ML.py / DL_model.py / misc.py) are archived
material only and are intentionally NOT registered here.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field

_REPO = os.path.abspath(os.path.join(os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

DEFAULT_MODEL = "optimized_expint"

_COMMON_UNITS = {
    "strain_input": "logarithmic (Hencky) strain [-]",
    "dt_input": "seconds",
    "temperature_input": "degC",
    "moisture_input": "0 (dry) | 1 (saturated)",
    "vnp_input": "volume percent [0..10]",
    "stress_output": "Cauchy stress [MPa]",
    "free_energy_output": "MPa = MJ/m^3 (reference volume)",
    "dissipation_output": "MPa/s",
}
_COMMON_DOMAIN = {
    "temperature_C": [-20.0, 60.0],
    "moisture": [0.0, 1.0],
    "vnp_percent": [0.0, 10.0],
    "log_strain": [0.0, 0.072],
    "C_lambda_squared": [1.0, 1.145],
    "dt_seconds_tested": [0.01, 3.0],
    "note": "interpolation-oriented: unseen filler fractions outside "
            "[0, 10] % fail (LOCO 12.4 MPa); 50 C final cycles partly "
            "extrapolative in strain",
}


@dataclass(frozen=True)
class ModelInfo:
    name: str
    display_name: str
    architecture_family: str
    artifact: str                      # relative to repo root
    config: str
    intended_use: str
    limitations: str
    stress_measure: str
    strain_measure: str
    units: dict
    validated_domain: dict
    timestep_guidance: str
    thermodynamic_guarantees: str
    reference_metrics: dict
    is_default: bool = False
    is_optional: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


_REGISTRY: dict[str, ModelInfo] = {
    "paper_faithful": ModelInfo(
        name="paper_faithful",
        display_name="Repaired paper-faithful PIDL (LSTM)",
        architecture_family="repaired LSTM PIDL (Config A)",
        artifact="artifacts/release/paper_faithful",
        config="configs/baseline.yaml",
        intended_use="paper-oriented baseline and scientific traceability; "
                     "reproducing the repaired version of the initial "
                     "architecture (Bahtiri et al., CMAME 2024)",
        limitations="less accurate than optimized_expint; timestep-"
                    "sensitive (re-discretized inputs degrade to ~14 MPa); "
                    "soft (penalty-based) dissipation constraint",
        stress_measure="Cauchy (sigma = lambda^2 * S, J=1)",
        strain_measure="logarithmic strain -> stretch -> C = lambda^2",
        units=_COMMON_UNITS,
        validated_domain=_COMMON_DOMAIN,
        timestep_guidance="use the training discretization (~1000 uniform "
                          "steps per test, dt ~ 0.7-1.4 s); accuracy is NOT "
                          "preserved under re-discretization",
        thermodynamic_guarantees="psi(C=I)=0 exact; psi convex in C (PICNN); "
                                 "D>=0 via soft penalty (violations ~1e-4 "
                                 "MPa/s at ~35 % of steps)",
        reference_metrics={"val_MAE_MPa": 5.73, "val_R2_mean": -0.12,
                           "worst_condition_MAE_MPa": 20.8,
                           "seed_spread_full_budget": "3.56-4.61 (tuned "
                           "variant B1: 4.11 +- 0.43)"},
    ),
    "optimized_expint": ModelInfo(
        name="optimized_expint",
        display_name="Optimized exponential-integrator PIDL (C3)",
        architecture_family="ExpInt recurrent PIDL (Config A, "
                            "discretization-stable)",
        artifact="artifacts/release/optimized_expint",
        config="configs/expint_best.yaml (+ model.drop_dt_feature=true)",
        intended_use="recommended default for predictive deployment: best "
                     "accuracy, seed stability and timestep-discretization "
                     "robustness",
        limitations="thermodynamic consistency enforced softly (small D<0 "
                    "noise ~1e-4 MPa/s); inference ~6x slower than LSTM in "
                    "eager mode; interpolation-oriented like all models here",
        stress_measure="Cauchy (sigma = lambda^2 * S, J=1)",
        strain_measure="logarithmic strain -> stretch -> C = lambda^2",
        units=_COMMON_UNITS,
        validated_domain=_COMMON_DOMAIN,
        timestep_guidance="discretization-invariant: 3.04/3.09/3.03 MPa at "
                          "1000/500/2000 steps; dt enters the latent ODE "
                          "structurally",
        thermodynamic_guarantees="psi(C=I)=0 exact; psi convex in C (PICNN); "
                                 "D>=0 via soft penalty (violations ~1e-4 "
                                 "MPa/s at 24-41 % of steps)",
        reference_metrics={"val_MAE_MPa": 3.14, "val_MAE_std": 0.07,
                           "ensemble_MAE_MPa": 2.81, "val_R2_mean": 0.85,
                           "worst_condition_MAE_MPa": 6.46,
                           "rediscretization_MAE_500_2000": [3.09, 3.03]},
        is_default=True,
    ),
    "strict_gsm": ModelInfo(
        name="strict_gsm",
        display_name="Strict-thermodynamic conditional GSM",
        architecture_family="conditional multi-branch GSM "
                            "(PSD gradient-flow evolution)",
        artifact="artifacts/release/strict_gsm",
        config="configs/improved_gsm.yaml",
        intended_use="workflows that REQUIRE non-negative dissipation by "
                     "construction (e.g. FE energy bookkeeping)",
        limitations="substantially lower predictive accuracy (8.96 MPa); "
                    "sequence (rollout) inference only - no stateful step() "
                    "API; trained at 250-step discretization",
        stress_measure="Cauchy (sigma = lambda^2 * S, J=1)",
        strain_measure="logarithmic strain -> stretch -> C = lambda^2",
        units=_COMMON_UNITS,
        validated_domain=_COMMON_DOMAIN,
        timestep_guidance="discretization-robust (8.96-9.04 MPa at "
                          "250/500/2000 steps); evolution law carries dt "
                          "structurally",
        thermodynamic_guarantees="psi(C=I)=0 exact; D>=0 BY CONSTRUCTION "
                                 "(zero violations, min D = 0.0 exactly)",
        reference_metrics={"val_MAE_MPa": 8.96, "val_R2_mean": -0.34,
                           "neg_D_fraction": 0.0},
        is_optional=True,
    ),
}


def list_models() -> list[str]:
    """Canonical identifiers of all registered release models."""
    return list(_REGISTRY)


def get_model_info(model_name: str) -> ModelInfo:
    try:
        return _REGISTRY[model_name]
    except KeyError:
        raise KeyError(
            f"Unknown model name '{model_name}'. Registered models: "
            f"{', '.join(_REGISTRY)}. (The legacy scripts are archived "
            f"material and are not loadable through this API.)") from None


def resolve_model_artifact(model_name: str) -> str:
    """Absolute path to the model's release artifact directory."""
    info = get_model_info(model_name)
    path = os.path.join(_REPO, info.artifact)
    if not os.path.isdir(path):
        # fall back to the verified experiment artifact (pre-release layout)
        legacy_map = {
            "paper_faithful": "artifacts/M1_baseline_full",
            "optimized_expint": "artifacts/C3_expint_dtfree",
            "strict_gsm": "artifacts/M2_gsm_full",
        }
        alt = os.path.join(_REPO, legacy_map[model_name])
        if os.path.isdir(alt):
            return alt
        raise FileNotFoundError(
            f"Artifact directory missing for '{model_name}': {path}")
    return path
