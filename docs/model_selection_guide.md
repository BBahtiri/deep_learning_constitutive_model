# Model selection guide

The release ships three selectable constitutive models for nanoparticle-
filled epoxy under cyclic loading–unloading. Selection is always explicit:

```python
from pidl.inference import ConstitutiveSurrogate
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="<choice>")
```

## Direct answers

**Which model is the default?**
`optimized_expint`. `from_pretrained()` without a name loads it, and the CLI
states it under `--list-models`.

**Which model best matches the original paper architecture?**
`paper_faithful` — the repaired LSTM-based PIDL: same building blocks as
Bahtiri et al. (CMAME 2024) Fig. 2 (LSTM history encoder → internal
variables → convex free-energy network → stress/dissipation by automatic
differentiation), with the documented mathematical corrections
(`docs/paper_to_code_mapping.md`). The *published* scripts themselves are
archived, non-running legacy material.

**Which model has the lowest MAE?**
`optimized_expint`: 3.14 ± 0.07 MPa condition-balanced validation MAE
(3-seed ensemble: 2.81 MPa) vs 5.73 (`paper_faithful`) and 8.96
(`strict_gsm`).

**Which model is most stable under timestep re-discretization?**
`optimized_expint`: 3.04 / 3.09 / 3.03 MPa at 1000 / 500 / 2000 steps —
its exponential-integrator latent dynamics carry Δt structurally.
(`strict_gsm` is also discretization-robust at its own accuracy level;
`paper_faithful` degrades to 12–14 MPa.)

**Which model guarantees non-negative dissipation?**
Only `strict_gsm` (D ≥ 0 by construction; verified min D = 0.0 exactly).
The other two enforce D ≥ 0 through a soft penalty; residual violations are
numerically tiny (~1e-4 MPa/s against typical D ~ 1e-2 MPa/s) but nonzero.

**For a paper reproduction?** → `paper_faithful`.
**For an accuracy-focused application?** → `optimized_expint`.
**When strict thermodynamic guarantees are mandatory?** → `strict_gsm`
(accept the accuracy gap; rollout-only inference).

## Limitations of each model

| | `paper_faithful` | `optimized_expint` | `strict_gsm` |
|---|---|---|---|
| accuracy | 5.73 MPa; worst condition 20.8 MPa (50 °C dry) | 3.14 MPa; worst 6.46 MPa (−20 °C sat) | 8.96 MPa; worst 13.5 MPa |
| re-discretization | degrades to 12–14 MPa | invariant | robust (~9 MPa) |
| dissipation D ≥ 0 | soft penalty | soft penalty | **by construction** |
| stateful step() API | yes | yes | no (rollout only) |
| inference speed (eager) | 93 µs/step | 556 µs/step | slow (unrolled loop) |
| common to all | single specimen per condition; interpolation-oriented (unseen filler fractions fail: LOCO 12.4 MPa); validated domain: −20…60 °C, w ∈ {0,1}, v_np ∈ [0,10] %, log strain ≤ 0.072 | | |

## Side-by-side comparison on your own data

```bash
python examples/compare_paper_and_optimized.py     # writes examples/output/
python scripts/predict.py --model paper_faithful   --input <your.csv> --output a.csv
python scripts/predict.py --model optimized_expint --input <your.csv> --output b.csv
```
