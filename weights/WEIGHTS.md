# Model files

Extract the trusted v2 assets at the repository root. The source distribution
contains the two SHA-256 manifests. Check the published archive hash separately
before extraction. Joblib and pickle files can execute code when loaded.

| File | Role |
|---|---|
| encoder.pth.tar | Indoor model state only, with optimizer and scheduler removed |
| global_teacher.joblib, regional_teacher.joblib | Indoor evidence scorers |
| arbiter.joblib | Indoor protected selection |
| outdoor/encoder.pt | Outdoor encoder and primary metric head |
| outdoor/alternate_head.pt | Secondary metric fine head |
| outdoor/selectors.joblib | Pre-fitted validation selectors, directional coefficients and rules |

The selection models are frozen at inference. The package does not read reference poses,
historical prediction banks, validation logs or external replacement poses.
Use the configured scikit-learn version when loading the selectors.

To test a new training run, create a disposable copy of this directory tree and the source.
In that copy only, replace the three indoor joblib files with the corresponding scorer
outputs, or replace outdoor/alternate_head.pt with the trained head. Run
`python scripts/manifest.py` on these locally trained files and use a new evaluation
output directory. Never regenerate checksums to bypass validation of downloaded files.
