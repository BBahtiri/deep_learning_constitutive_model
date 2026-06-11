# Implementation decisions

Reasoned record of every non-obvious choice in the repaired codebase.
Cross-references: `docs/paper_to_code_mapping.md` (defect numbers),
`reports/data_audit.md` (data facts).

## D1 - Strain semantics: `lambda = exp(trueStrain)` (default)

The raw key `trueStrain` starts at exactly 0 and stays <= 0.072. Name and test
protocol (DIN EN ISO 527-2 + extensometer) indicate logarithmic strain.
Default transform is `exp(eps)`; the legacy `1 + eps` is retained as config
`data.strain_transform: engineering` and quantified in ablation
A5 (difference < 0.25 % in lambda at these strains - small, but the correct
default costs nothing).

## D2 - Kinematic input: scalar C = lambda^2 (default), invariants optional

The data is uniaxial: one independent kinematic DOF. The paper (Sec. 4.3)
uses I1, I2, I3 of C; under the isochoric uniaxial reduction
(lambda_t = lambda^(-1/2)) these are smooth functions of lambda alone and
I3 = 1 identically, so they carry no extra information and I3 would be a
constant (degenerate) feature. Default input is C~; `energy_inputs:
invariants_iso` constructs I1(C), I2(C) inside the AD graph (ablation A12).
Convexity note: the PICNN is convex in whatever is fed as the convex path;
with invariants the model is convex in (I1, I2) - the paper's constraint -
but not automatically in C (I2 is concave in C under the uniaxial reduction).

## D3 - Stress measure: experimental stress treated as Cauchy

Per paper Sec. 3.5 the supervised loss compares Cauchy stress
(sigma = J^-1 F S F^T). The model's natural output is S = 2 dpsi/dC (PK2,
work-conjugate to C/2). Uniaxial + isochoric (J = 1) gives
sigma = lambda^2 S, P_PK1 = lambda S. Default `stress_measure: cauchy`;
pk1/pk2 are config options (A3 ablates pk2 = "no conversion", the legacy
behaviour). At strains <= 7 % the conversion changes stresses by <= 15 % at
peak strain; it matters for consistency, not for qualitative fit.

## D4 - Free-energy scale: s_psi = s_sigma * s_C / 2

psi_phys = s_psi * psi_hat with psi_hat the dimensionless anchored network
output. Justification: S = 2 (s_psi/s_C) dpsi_hat/dC~ = s_sigma *
dpsi_hat/dC~, i.e. an O(1) network gradient produces an O(s_sigma) stress -
unit-consistent (s_psi has units MPa = MJ/m^3, since C is dimensionless) and
optimally conditioned. s_sigma = max|sigma_train| = 78.5 MPa, s_C =
half-range of C on the training set.

## D5 - Stress normalization is multiplicative only

The supervised loss uses sigma/s_sigma. An affine offset (legacy: min/range
mapping) would force a non-zero energy gradient at zero stress and silently
break sigma = 2 dpsi_phys/dC (mapping defect 3.3). Tested:
`tests/test_scaling.py::test_target_scale_multiplicative`,
`tests/test_chain_rule.py::test_zero_energy_zero_stress`.

## D6 - Reference anchoring: psi_hat = psi_raw(C~, z, e) - psi_raw(C~_ref, z, e)

Exact psi(C=I) = 0 for every z and environment (the paper's normalization
condition), preserves convexity in C (subtraction of a C-constant), keeps
gradients w.r.t. z correct (the conjugate force includes the anchor's
z-dependence), and removes the legacy per-sequence t=0 subtraction that broke
down for sequences not starting at the unloaded state. The paper's separate
reference-state loss is identically zero by construction and therefore not a
loss term (logged as psi_ref_max_abs in evaluation, machine-zero).

## D7 - Resampling: uniform-time linear interpolation, length 1000

Audited (reports/data_audit.md): cycle counts preserved 22/22 files, peak
stress error <= 0.08 %, hysteresis-area error <= 0.28 %. Linear interpolation
cannot overshoot at load reversals (legacy cubic zoom could) and never
produces negative dt (legacy did, then silently truncated 10 points).
Per-step physical dt is kept as a model input; per-experiment it is nearly
constant (raw data is ~10 Hz), but it differs across experiments by 2x and
encodes the true experiment duration. `dt_mode: mean` reproduces the legacy
collapse (ablation A4). Variable-length padded sequences were considered and
rejected: 22 sequences of 7-12 k samples resample with < 0.1 % distortion, so
masking complexity is not justified here.

## D8 - Sequence alignment: no target shifting

The constitutive map is sigma(t) = f(C(t), history(t)); the RNN is causal, so
input x(t) and target sigma(t) align index-by-index. The legacy "predict
t+1 from t" shift was an artifact (and made the stress at t depend on C(t)
anyway through the full-sequence energy input). Removing it eliminates the
off-by-one slicing minefield in the legacy `call()`.

## D9 - Adaptive beta exactly as Eqs. (31)-(32)

beta_hat = max_theta|grad L_sigma| / mean_theta|grad(beta L_d)|, EMA with
alpha decaying 0.2 -> 0.05 over the run, updated every 20 epochs (configurable),
guarded against zero denominators (no violations -> no update). Logged
per epoch. Fixed beta (legacy hard-coded 10.0) is ablation A6.

## D10 - Curve-aware weighting (inv_peak) - REJECTED after ablation

Hypothesis: training curves span peak stresses 12.9-78.5 MPa, so with
unweighted MAE the soft 60 C curves contribute ~6x less gradient signal.
`inv_peak` weights each curve by s_sigma/max|sigma_i| (normalized to mean 1).
**Outcome (ablation A11): the hypothesis is wrong on this dataset.** The
unweighted model is better on every condition *including* the soft
high-temperature loops (60 C sat: 1.76 vs 2.63 MPa MAE; 50 C dry: 10.8 vs
20.8 MPa). Re-weighting distorted the optimization without buying accuracy
where it was supposed to. Default reverted to `none` (which is also the
paper-faithful choice); the option remains implemented and configurable.

## D11 - GSM evolution: explicit Euler with direction-preserving norm clip

z+ = z + alpha dt M tau with alpha = min(1, dz_clip/||dz||). The clip
guarantees integrator stability for arbitrary learned mobilities during early
training; because dz stays parallel to M tau, D = tau . dz/dt = alpha tau^T M
tau >= 0 is untouched. Higher-order/implicit integration is documented future
work; with dt/T_relax << 1 at the training discretization the Euler error is
dominated by model error.

## D12 - GSM trains at seq_len 250

The unrolled integrator graph grows linearly with T. 250 points preserve the
cycle geometry (audit) and cut wall-clock 4x; the trained model is evaluated
at other discretizations in the robustness suite (timestep transfer), which
the physical-dt formulation is supposed to deliver - and which the
discrete-RNN baseline cannot guarantee.

## D13 - Environment: pinned CPU TensorFlow 2.15.1 / Python 3.10

No GPU available on this machine (`describe_environment` logged per run).
Keras 2 API (TF 2.15) chosen over Keras 3 because the legacy code and its
`get_initial_state` semantics predate Keras 3; the repaired code avoids the
incompatible calls entirely but is tested only against the pinned versions in
requirements.txt.

## D14 - What was NOT changed

- The paper's interpolation-oriented split (train on 0/10 %, validate on 5 %)
  is kept as protocol A; LOCO splits are additional, not replacements.
- MAE remains the default supervised loss (paper Sec. 3.5); Huber is opt-in.
- Two recurrent layers of width 30, 8 internal variables, 5e-4 LR (paper
  Table 5) remain the defaults for the baseline.
- No data cleaning beyond resampling: the small negative stresses at unload
  tails (>= -0.6 MPa) are genuine force-controlled unloading data, kept.
