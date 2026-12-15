# FaceVitals AI

Research prototype that estimates pulse rate from a 20–30 s face video (Green, CHROM and POS
rPPG methods) and measures how accurate and consistent those estimates are on public
datasets. **Not a medical or diagnostic tool; not clinically validated.**

## Setup

Python 3.10 or newer (3.11 recommended).

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/main.py
```

On first use the MediaPipe face model (3.6 MB) is downloaded into `models/`. If the download
fails, the app falls back to OpenCV's built-in face detector. To fetch the model by hand:

```bash
mkdir -p models && curl -L -o models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
```

## How the pipeline works

```
video -> face + forehead/cheek regions, split into 24 patches -> mean skin colour per patch
      -> Green / CHROM / POS pulse wave per patch -> band-pass 0.7-4 Hz
      -> patches combined, weighted by signal quality -> spectrum peak = BPM
      -> quality check (face, lighting, movement, signal strength, length,
                        face in picture, methods agree, skin not over-exposed)
```

Each heartbeat changes the skin's colour very slightly. The face is tracked with MediaPipe
Face Landmarker, and rectangles on the forehead and both cheeks, sized from each person's
face, are sampled in every frame, keeping only skin-coloured pixels. Three published methods
turn the colour change into a pulse wave. The regions are split into 24 small patches; each
gives its own wave, and patches with a clearer pulse count for more, so a shadow, hair or a
glasses frame only spoils the patches it covers:
**Green** (Verkruysse et al., 2008), **CHROM** (de Haan and Jeanne, 2013) and **POS**
(Wang et al., 2017). CHROM and POS cancel lighting changes and movement. The pulse rate is
the strongest frequency between 42 and 240 BPM. A quality check rejects recordings that are
too dark, too shaky, too short, too noisy, partly out of the picture, or where CHROM and POS
(which cancel noise in different ways) disagree, and says why.

Details and design decisions: [docs/pipeline.md](docs/pipeline.md). Research background:
[docs/literature_review.md](docs/literature_review.md).

```python
from pipeline.estimate import estimate_bpm

estimate_bpm("data/raw/UBFC-rPPG/subject1/vid.avi", "pos")
# {"bpm": ..., "method": "pos", "quality_score": ..., "accepted": ..., "reason": ..., "wave": ...}
```

From the command line, all three methods at once: `python -m pipeline path/to/video.mp4`

## Scanner

`streamlit run app/main.py`, then **Scanner** in the sidebar.

- **Record with webcam** (when running on your own computer): **Check camera** tells you if
  your face is well placed and close enough; while recording, a live preview shows an oval to
  keep your face inside.
- **Upload a video**: any 20 to 30 s face video (for example recorded on a phone). On the
  hosted app this is the only option, because a server cannot use the visitor's camera.

The page shows the measured skin regions, the pulse rate from each method, the pulse wave,
the frequency spectrum and the result of each quality check. For a good reading: sit close
(face about a third of the picture), face a window or lamp, keep still, and keep your
forehead uncovered.

## Tests

```bash
pip install -r requirements-dev.txt
pytest          # 105 tests, about 10 s, no datasets needed
ruff check .
```

Tests use synthetic signals and synthetic frames with a known pulse rate. No real faces are
stored in the repository. They also run on every push (GitHub Actions).

## Getting the datasets

Both datasets are for academic research use only. Download them from their authors, then
unpack them into `data/raw/` (never committed):

- **UBFC-rPPG:** download `DATASET_2` (42 subjects) from the
  [UBFC-rPPG page](https://sites.google.com/view/ybenezeth/ubfcrppg) (Google Drive or OneDrive
  links there). The videos are uncompressed, so the download is tens of GB.
- **PURE:** request access from the authors at TU Ilmenau via the
  [PURE page](https://www.tu-ilmenau.de/neurob/data-sets-code/pulse/).

Put each subject folder directly inside the dataset folder:

```
data/raw/UBFC-rPPG/subject1/vid.avi + ground_truth.txt
data/raw/PURE/01-01/01-01.json + 01-01/Image*.png
```

Check they load: `python -m data.loaders`. Field definitions: [docs/data_dictionary.md](docs/data_dictionary.md).

## Running the evaluation

```bash
python -m evaluation.run_eval --run-id run1      # every video x every method -> results/results.csv
python -m evaluation.run_eval --run-id run2      # second identical run, for repeatability
python -m evaluation.metrics                     # summary.csv, by_condition.csv, repeatability.csv, charts
```

Before the pipeline is merged, add `--placeholder` to `run_eval` (fake BPMs, run id prefixed
`PLACEHOLDER-`) and `--allow-placeholder` to `metrics`. Placeholder numbers are never reported.

## Results

> **To fill in after the real evaluation.** Only numbers produced by `evaluation/metrics.py`
> on a real (non-placeholder) run go here.

Evaluated on **[N]** videos (UBFC-rPPG: [n1], PURE: [n2]).

| Method | MAE (BPM) | RMSE (BPM) | r | Bland–Altman bias [95 % LoA] | MAE with QC | Rejected by QC |
|---|---|---|---|---|---|---|
| Green | | | | | | |
| CHROM | | | | | | |
| POS | | | | | | |

![Error by method](results/error_by_method.png)
![Error by condition](results/error_by_condition.png)

**Still vs moving heads (PURE):** [summary sentence from `by_condition.csv`]

**Repeatability:** [X of Y rows identical between run1 and run2]

### Limits
Small datasets (42 + 60 videos, 10 PURE subjects); little skin-tone variety; controlled indoor
lighting; reference is a fingertip oximeter averaged per recording. See
[docs/study_protocol.md](docs/study_protocol.md) for how a proper study would address this.

## Future work

- **Phone app:** run the same pipeline on the device (MediaPipe runs on Android and iOS), so
  videos never leave the phone and results appear in real time.
- **A proper study:** validation on more people, especially darker skin tones, real-world
  lighting and phone cameras, following [docs/study_protocol.md](docs/study_protocol.md).
- **Live pulse rate:** update the estimate every few seconds instead of once per recording.
