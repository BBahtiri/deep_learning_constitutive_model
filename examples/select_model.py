"""Minimal example: how to SELECT one of the released constitutive models.

The repository intentionally ships two primary selectable models (plus one
optional strict-thermodynamic model). The choice is always explicit:

    "paper_faithful"    repaired LSTM PIDL - the corrected version of the
                        initial architecture from the paper. Use it for
                        paper-oriented baselines and traceability.
    "optimized_expint"  exponential-integrator PIDL - the recommended
                        default: lowest MAE (3.14 +- 0.07 MPa) and stable
                        under timestep re-discretization.
    "strict_gsm"        conditional GSM - optional; use ONLY if you need
                        non-negative dissipation by construction (rollout
                        inference only, higher MAE).

To change the model, change ONE string below (or pass nothing to
from_pretrained() to get the documented default, optimized_expint).
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np

from pidl.inference import ConstitutiveSurrogate

# ---------------------------------------------------------------------------
# 1) pick a model -----------------------------------------------------------
selected_model = "optimized_expint"          # <- change to "paper_faithful"
                                             #    or "strict_gsm" if needed

print("available models:", ConstitutiveSurrogate.available_models())
surrogate = ConstitutiveSurrogate.from_pretrained(model_name=selected_model)
print(f"loaded: {surrogate.model_name} ({surrogate.architecture_family})")
print("reference metrics:", surrogate.reference_metrics)
print("validated domain:", surrogate.validated_domain["temperature_C"],
      "degC,", surrogate.validated_domain["log_strain"], "log strain")

# ---------------------------------------------------------------------------
# 2) run it: a small strain ramp at 23 degC, 5 % filler, saturated ----------
T = 200
strain = np.concatenate([np.linspace(0, 0.02, T // 2),
                         np.linspace(0.02, 0.0, T // 2)])  # load + unload
out = surrogate.rollout(strain[None, :], dt_seq=0.5,
                        conditions=[{"vnp": 5.0, "w": 1.0, "theta": 23.0}])
print(f"peak stress: {out['sigma'].max():.2f} MPa "
      f"(finite: {bool(np.all(np.isfinite(out['sigma'])))})")

# ---------------------------------------------------------------------------
# 3) stateful (FE-style) usage works for the repaired_pidl family ------------
if selected_model != "strict_gsm":
    surrogate.initialize([{"vnp": 5.0, "w": 1.0, "theta": 23.0}])
    s1 = surrogate.step(strain=0.001, dt=0.5)
    print(f"one-step stress: {s1['sigma'][0]:.3f} MPa")
    surrogate.reset()
