# Model files

The [weight release](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/tag/weight) contains all seven inference
files shared by CERA-Reg 2.5.0 and 2.6.0rc1. Keep the code from `main`
to use the updated registration pipeline.

## Manual installation

Download [CERA-Reg-v2.5.0-assets.tar.gz](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/download/weight/CERA-Reg-v2.5.0-assets.tar.gz) and [SHA256SUMS](https://github.com/X-Monado/CERA-Reg-Context-Enhanced-Retrieval-and-Reference-Based-Arbitration-for-Cross-Soure-PCR/releases/download/weight/SHA256SUMS) to the repository
root after [building the project](../README.md#installation). On Linux, run

```bash
sha256sum -c SHA256SUMS &&
tar -xzf CERA-Reg-v2.5.0-assets.tar.gz &&
python scripts/check_core.py --load-encoder
```

The expected archive digest is `eaa956e79f8dc79e5e8a1701d7e138b879b82133cb554400dbcfcb4163bf2e04`.
The archive includes [indoor](manifest.json) and [outdoor](outdoor/manifest.json)
manifests identical to the ones in this checkout. The CPU check verifies every
file and loads the indoor encoder. Datasets and scorer training examples are
separate from these weights.

Do not extract or load untrusted archives, checkpoints, fragments, joblib
objects or pickle metadata. They may execute code. Repository checksums
verify file integrity relative to the trusted code revision.

| File under weights/ | Role |
|---|---|
| encoder.pth.tar | Indoor encoder state without the optimizer |
| global_teacher.joblib | Global evidence scoring |
| regional_teacher.joblib | Regional evidence scoring |
| arbiter.joblib | Protected selection against a reference |
| outdoor/encoder.pt | Outdoor encoder and primary metric head |
| outdoor/alternate_head.pt | Secondary metric fine head |
| outdoor/selectors.joblib | Frozen selectors, directional coefficients and rules |

The model does not load saved benchmark poses. To test a newly trained head
or new scorers, make an independent working copy. Replace only the relevant
files and run `python scripts/manifest.py` in that copy. Use a fresh evaluation
directory. Never use the manifest writer to accept a failed download.
