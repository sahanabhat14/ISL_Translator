# Public-data accuracy experiment

Purpose: investigate the failure on unfamiliar people. A random split of our
local clips does not demonstrate recognition of new signers.

## Sources and conditions

Selected videos are downloaded from the public, re-encoded subset at
https://huggingface.co/datasets/vidit031/isl-isolated-40words . Its per-video
metadata, SHA256 and upstream source are retained under data/external/.
This mirror has mixed upstream conditions; it is not one uniformly licensed
dataset. Only rows marked accepted from these sources are used:

- ISL500/ISL-DATA: https://huggingface.co/datasets/ISL500/ISL-DATA . The author's
  README describes 15 users and limits use to research and academic purposes.
- INCLUDE: Sridhar et al., *INCLUDE: A Large Scale Dataset for Indian Sign
  Language Recognition*, ACM Multimedia 2020, DOI 10.1145/3394171.3413528.
  Author repository: https://github.com/AI4Bharat/INCLUDE . Official archive:
  https://zenodo.org/records/4010759 (CC BY 4.0 in its metadata).
- CISLR: Joshi et al., *CISLR: Corpus for Indian Sign Language Recognition*,
  EMNLP 2022, https://aclanthology.org/2022.emnlp-main.707/ . Author repository:
  https://github.com/Exploration-Lab/CISLR . Its README says CC-BY-NC; do not
  rely on the mirror's conflicting AFL label as commercial permission.

This is an academic experiment. No public videos or extracted samples are
published to our Git repository. data/ remains ignored. Commercial reuse or
redistribution requires reviewing the original source terms.

## Data preparation

prepare_public_data.py hash-checks the downloaded re-encoded videos and runs
our own MediaPipe detector on mirrored RGB frames. Up to 60 chronological
frames are sampled. Visible-hand samples are retained in order and resampled
to 30 frames; clips with fewer than 15 usable samples are rejected. This is
not identical in duration to the original recorder and remains a limitation.
Raw source videos and preparation logs stay local for inspection.

Exact label mappings are in the preparation script. `thank you` maps to
THANK_YOU and `goodbye` to BYE. Semantic matches still need gesture review;
variants bearing the same English word are not automatically interchangeable.
SLEEP and NO_SIGN have no public examples in this subset. Some of the other
classes have very few examples, so uniform coverage is not claimed.

## Evaluation rules

- Freeze the previous local train/validation/test clip assignments.
- Train on ISL500 User001-User012, validate on User013, test on User014/User015.
- Do not augment validation or test data or place their users in training.
- Other sources with unreliable/unknown signer identity are training-only.
  Their category labels must not be misreported as signer IDs.
- Report local clip evaluation separately from public held-out-user evaluation.
  The final usable held-out subset contains 10 clips across seven classes from two users, not all 15 signs. The source vocabulary had up to nine matching classes; tracking failures reduced coverage.
- Keep old models untouched. The new pipeline changes preprocessing and model
  architecture together; this is not a controlled single-factor comparison.
- Improvement on the original users' live camera trials is still required
  before describing the unfamiliar-person recognition problem as fixed.

## Recorded result (30 October 2026)

Candidate: models/robust_20261030_002635 . The final split is 518 training,
73 validation and 74 test clips. Training-only augmentation creates two extra
variants of each training clip; no validation/test augmentation is used.

- Frozen local clip test: baseline 61/64; candidate 60/64.
- Identified public new users: baseline 3/10; candidate 5/10.
- New-user test covers HELLO, THANK_YOU, YES, NO, DRINK, GO and PLEASE only.
- 13 regression checks and the candidate load/held-out inference check pass.

The candidate is experimental: the small new-user result remains too low for
an accuracy/reliability claim. No default model is changed or old model replaced.
A preceding experiment had an augmentation-depth defect; the corrected run is
used here. Do not choose a run by the held-out score or claim the new pipeline
has fixed recognition for the three testers without independent live trials.

Run the candidate with the old camera layout and confirmed text only:

```powershell
.\.venv-train\Scripts\python.exe recognize.py --model-dir .\models\robust_20261030_002635 --confirmed-only --debug
```

To create an independent small trial set, close recognition, then record under
a different person's directory (change person1 for each tester):

```powershell
.\.venv-train\Scripts\python.exe collect_data.py --data-dir .\data\user_trials\person1 --target 3 --wait-ready
.\.venv-train\Scripts\python.exe evaluate_recordings.py --model-dir .\models\robust_20261030_002635 --data .\data\user_trials\person1
```

This does not overwrite the training recordings. Keep trial data out of training
until the evaluation is complete; then collect separate adaptation data if needed.
The evaluation script measures isolated clip top-1 classification, not continuous
false-positive rate or the full speech confirmation rule.
