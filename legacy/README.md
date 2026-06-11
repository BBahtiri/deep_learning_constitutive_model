# Archived legacy scripts (historical traceability only)

These are the originally published scripts of the repository, preserved
**byte-identical** to commit `ffc9cd5` (the published state):

- `Main_ML.py`
- `DL_model.py`
- `misc.py`
- `pinn.PNG`, `PINN_Overview.png` (original figures)

**They do not run.** The first failure is
`TypeError: DL.__init__() got an unexpected keyword argument 's_all'`
(`Main_ML.py:477`); the complete defect audit — mathematical, preprocessing
and software — is in `docs/paper_to_code_mapping.md`, with the captured
crash in `reports/legacy_crash_evidence.txt`.

Do **not** use these files. The repaired, executable equivalent of this
initial architecture is the released model **`paper_faithful`**:

```python
from pidl.inference import ConstitutiveSurrogate
surrogate = ConstitutiveSurrogate.from_pretrained(model_name="paper_faithful")
```

The production inference API never imports anything from this folder
(enforced by `tests/test_model_metadata.py`).
