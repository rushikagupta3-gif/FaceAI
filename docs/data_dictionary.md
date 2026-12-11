# Data dictionary

Owner: Person 2 (Team 2). Covers the dataset records produced by `data/loaders.py`,
the per-video results in `results/results.csv`, and the summary in `results/summary.csv`.

## Source datasets

| Dataset | Contents | Reference device | How to get it |
|---|---|---|---|
| **UBFC-rPPG** (DATASET_2) | 42 videos, one per subject, ~1 min each, 640×480, ~30 fps, uncompressed AVI. Subjects sit still in front of a webcam under indoor lighting. | CMS50E fingertip pulse oximeter (PPG waveform + heart rate) | Request from the authors (Bobbia et al., 2019) for academic use |
| **PURE** | 10 subjects × 6 sessions = 60 recordings, ~1 min each, 640×480 PNG frames at 30 fps. | CMS50E fingertip pulse oximeter (pulse rate, SpO2, waveform) | Request from TU Ilmenau (Stricker et al., 2014) for academic use |

Raw files live in `data/raw/` and are **never committed** (listed in `.gitignore`).

### PURE session codes

The folder name `XX-YY` means subject `XX`, session `YY`:

| YY | `condition` | Description | Still / moving |
|---|---|---|---|
| 01 | `steady` | Looking at the camera, not moving | still |
| 02 | `talking` | Talking, head mostly still | moving (facial) |
| 03 | `slow_translation` | Head moves parallel to the camera, slowly | moving |
| 04 | `fast_translation` | Same, about twice as fast | moving |
| 05 | `small_rotation` | Small head rotations (~20°) | moving |
| 06 | `medium_rotation` | Larger head rotations (~35°) | moving |

All UBFC-rPPG videos get `condition = ubfc_default` (still, seated).

## Dataset record (output of `load_ubfc()` / `load_pure()`)

| Field | Type | Example | Meaning |
|---|---|---|---|
| `video_id` | str | `ubfc_subject1`, `pure_03-04` | Unique id: dataset prefix + subject/session folder name |
| `dataset` | str | `UBFC-rPPG` / `PURE` | Which dataset the recording came from |
| `condition` | str | `steady` | Recording condition (table above) |
| `video_path` | str | `data/raw/UBFC-rPPG/subject1/vid.avi` | Video file (UBFC) or **folder of PNG frames** (PURE). `estimate_bpm()` must accept both. |
| `fps` | float | `30.0` | Frame rate (read from the video for UBFC; 30 for PURE) |
| `ref_bpm` | float | `97.41` | Average reference pulse rate over the whole recording |

**How `ref_bpm` is computed.** The loader reads the oximeter's heart-rate series
(UBFC: row 2 of `ground_truth.txt`, or column 2 of `gtdump.xmp`; PURE: every
`/FullPackage → Value → pulseRate`), drops readings outside 30–240 BPM (sensor
glitches), and takes the mean. Recordings with no usable reading are skipped and
reported on the console.

## `results/results.csv` (one row per video × method × run)

| Field | Type | Meaning |
|---|---|---|
| `run_id` | str | Which evaluation run produced the row (`run1`, `run2`, …). Placeholder runs start with `PLACEHOLDER-` and must never be reported. |
| `video_id` | str | From the dataset record |
| `dataset` | str | From the dataset record |
| `condition` | str | From the dataset record |
| `method` | str | `green`, `chrom` or `pos` |
| `est_bpm` | float | BPM returned by `estimate_bpm()`; empty if the pipeline crashed |
| `ref_bpm` | float | Reference BPM from the loader |
| `quality_score` | float | 0 to 1, from the quality check |
| `accepted` | bool | Whether the quality check accepted the recording |
| `reason` | str | Rejection reason (empty if accepted); `error: …` if the pipeline raised |

Derived quantities (computed in `evaluation/metrics.py`, not stored):
`error = est_bpm − ref_bpm`, `abs_error = |error|`.

## `results/summary.csv` (one row per method × subset)

| Field | Meaning |
|---|---|
| `method` | `green`, `chrom`, `pos` |
| `subset` | Which rows were scored, e.g. `all / no QC`, `all / QC on`, `UBFC-rPPG / QC on` |
| `n` | Number of videos scored |
| `mae` | Mean absolute error, BPM |
| `rmse` | Root mean square error, BPM |
| `r` | Pearson correlation between estimate and reference |
| `ba_bias` | Bland–Altman mean difference (estimate − reference), BPM |
| `ba_lower`, `ba_upper` | 95 % limits of agreement: bias ± 1.96 × SD of the differences |
| `rejection_rate` | Share of videos the quality check rejected (only meaningful for `QC on` rows) |

Other files in `results/`: `by_condition.csv` (MAE per PURE condition and method),
`repeatability.csv` (run-vs-run comparison), and the saved charts (`*.png`).
