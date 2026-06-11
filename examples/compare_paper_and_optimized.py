"""Side-by-side comparison of the two primary release models on the SAME
loading history.

Loads examples/example_history.csv (a real cyclic loading-unloading strain
history: 5 % BNP, saturated, 23 degC), runs `paper_faithful` and
`optimized_expint` on identical inputs, and writes:

    examples/output/comparison_predictions.csv
        time, strain, stress_paper_faithful, stress_optimized_expint,
        stress_difference
    examples/output/comparison_plot.png

Run:  python examples/compare_paper_and_optimized.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pidl.inference import ConstitutiveSurrogate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "output")
os.makedirs(OUT, exist_ok=True)

# 1) representative loading history (real validation curve) -----------------
hist = pd.read_csv(os.path.join(HERE, "example_history.csv"))
t = hist["time"].to_numpy()
strain = hist["strain"].to_numpy()
cond = {"vnp": float(hist.vnp[0]), "w": float(hist.w[0]),
        "theta": float(hist.theta[0])}
dt = np.diff(t, prepend=t[0] - (t[1] - t[0]))

# 2+3) load BOTH primary models ---------------------------------------------
models = {}
for name in ("paper_faithful", "optimized_expint"):
    models[name] = ConstitutiveSurrogate.from_pretrained(model_name=name)
    info = models[name].model_info(name)
    print(f"{name}: {info.architecture_family} | reference MAE "
          f"{info.reference_metrics['val_MAE_MPa']} MPa | "
          f"{info.thermodynamic_guarantees.split(';')[-1].strip()}")

# 4) identical inputs through both models ------------------------------------
sig = {name: m.rollout(strain[None, :], dt[None, :], [cond])["sigma"][0, :, 0]
       for name, m in models.items()}

# 5+6) save predictions and difference ---------------------------------------
res = pd.DataFrame({
    "time": t, "strain": strain,
    "stress_paper_faithful": sig["paper_faithful"],
    "stress_optimized_expint": sig["optimized_expint"],
    "stress_difference": sig["optimized_expint"] - sig["paper_faithful"],
})
csv_path = os.path.join(OUT, "comparison_predictions.csv")
res.to_csv(csv_path, index=False)

# 7) comparison plot ----------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(strain, sig["paper_faithful"], "b-", lw=1,
             label="paper_faithful (LSTM PIDL)")
axes[0].plot(strain, sig["optimized_expint"], "r--", lw=1,
             label="optimized_expint (ExpInt PIDL)")
axes[0].set_xlabel("log strain (-)")
axes[0].set_ylabel("Cauchy stress (MPa)")
axes[0].set_title(f"{cond['vnp']:.0f}% BNP, "
                  f"{'saturated' if cond['w'] else 'dry'}, "
                  f"{cond['theta']:.0f} degC")
axes[0].legend(fontsize=8)
axes[1].plot(t, res["stress_difference"], "k-", lw=0.8)
axes[1].axhline(0, color="gray", lw=0.5)
axes[1].set_xlabel("time (s)")
axes[1].set_ylabel("stress difference (MPa)")
axes[1].set_title("optimized_expint - paper_faithful")
fig.tight_layout()
png_path = os.path.join(OUT, "comparison_plot.png")
fig.savefig(png_path, dpi=150)

# 8) concise summary -----------------------------------------------------------
print(f"\nwrote {csv_path}")
print(f"wrote {png_path}")
print(f"mean |difference|: {res.stress_difference.abs().mean():.3f} MPa, "
      f"max |difference|: {res.stress_difference.abs().max():.3f} MPa")
print("\nSummary: 'optimized_expint' is the recommended default "
      "(MAE 3.14 vs 5.73 MPa, discretization-invariant); "
      "'paper_faithful' is the repaired version of the paper's original "
      "LSTM architecture, kept for scientific traceability.")
