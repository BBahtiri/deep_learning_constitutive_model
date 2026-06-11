# User choice matrix

| Question | `paper_faithful` | `optimized_expint` (default) | `strict_gsm` (optional) |
|---|---|---|---|
| What is it? | repaired version of the paper's initial LSTM PIDL | accuracy/robustness-optimized exponential-integrator PIDL | conditional GSM with hard thermodynamics |
| Reference MAE (condition-balanced) | 5.73 MPa | **3.14 ± 0.07 MPa** (ensemble 2.81) | 8.96 MPa |
| Worst condition | 20.8 MPa | **6.46 MPa** | 13.5 MPa |
| Mean R² | −0.12 | **0.85** | −0.34 |
| Re-discretization (500/2000 steps) | 13.8 / 12.1 MPa | **3.09 / 3.03 MPa** | 9.0 / 9.0 MPa |
| D ≥ 0 | soft penalty (~1e-4 MPa/s violations) | soft penalty (~1e-4 MPa/s violations) | **exact, by construction** |
| ψ(C=I) = 0 | exact | exact | exact |
| Stateful step() API | yes | yes | no (rollout only) |
| Inference (eager CPU) | **93 µs/step** | 556 µs/step | slowest |
| Parameters / checkpoint | 17.0 k / 232 kB | 22.2 k / 273 kB | 19 k / 232 kB |
| Pick it for… | paper reproduction, baselines, traceability | predictive deployment (DEFAULT) | mandatory hard thermodynamic guarantees |
| Avoid it for… | deployment accuracy, variable Δt | strict-guarantee audits | accuracy-critical use |

Selection:

```python
from pidl.inference import ConstitutiveSurrogate
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="optimized_expint")
# or "paper_faithful" / "strict_gsm"
```

```bash
python scripts/predict.py --list-models
python scripts/predict.py --model paper_faithful --input examples/example_history.csv --output out.csv
```

All models share the validated domain: −20…60 °C, dry/saturated,
v_np ∈ [0, 10] % (interpolation only), log strain ≤ 0.072, uniaxial cyclic
loading–unloading; inputs in (log strain, s, °C, %, 0/1), output Cauchy
stress in MPa.
