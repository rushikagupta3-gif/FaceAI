# FaceVitals AI

Research prototype that estimates pulse rate from a 20–30 s face video (Green, CHROM and POS
rPPG methods) and measures how accurate and consistent those estimates are on public
datasets. **Not a medical or diagnostic tool; not clinically validated.**

## Try it

**Live app:** https://facevitals-ai.streamlit.app/ (upload a 20–30 s face video)

The live app has no webcam option, because it runs on a server. **To record with your
webcam, run it on your own computer** (steps below).

## Run locally with your webcam

You need Python 3.11 (recommended) and Git. Open Terminal and run these one at a time.

**First time only:**

```bash
git clone https://github.com/rushikagupta3-gif/FaceAI.git
cd FaceAI
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/main.py
```

**Every time after that:**

```bash
cd FaceAI
source .venv/bin/activate          # Windows: .venv\Scripts\activate
streamlit run app/main.py
```

Then:

1. Open http://localhost:8501 if it doesn't open by itself.
2. Choose **Scanner** in the sidebar, then the **Record with webcam** tab.
3. Click **Check camera** and allow camera access if asked.
4. Click **Start recording** and sit still for 30 seconds, facing a light.
5. Your pulse rate appears below. Press `Ctrl + C` in Terminal to stop the app.

If the camera won't open on a Mac, allow Terminal under **System Settings → Privacy &
Security → Camera**, and close other apps that are using the camera.

## Team

- **Rushika Gupta** ([@rushikagupta3-gif](https://github.com/rushikagupta3-gif)): dataset loaders,
  evaluation framework, accuracy statistics, results dashboard, study protocol
- **[gangadv1](https://github.com/gangadv1)**: video pipeline, rPPG methods, quality check, scanner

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
pytest          # 108 tests, about 10 s, no datasets needed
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

Evaluated on **12 of the 42 UBFC-rPPG videos** (subjects 1, 3–5, 8–15; the rest could not be
downloaded in time). PURE was not available, so there are no results for moving heads.
Reference: the strongest rhythm of the fingertip PPG waveform over each video (see
[docs/data_dictionary.md](docs/data_dictionary.md)). Reference pulse rates ranged from 66 to
127 BPM. Numbers from `results/summary.csv`, run `run1`.

| Method | MAE (BPM) | RMSE (BPM) | r | Bland–Altman bias [95 % LoA] | MAE with QC | Rejected by QC |
|---|---|---|---|---|---|---|
| Green | 30.12 | 41.04 | 0.02 | −29.99 [−87.34, 27.35] | 0.47 (n = 4) | 67 % |
| **CHROM** | **0.59** | **1.00** | **1.00** | **−0.14 [−2.18, 1.90]** | **0.39 (n = 8)** | **33 %** |
| POS | 10.10 | 24.09 | 0.38 | −9.84 [−54.86, 35.19] | 0.26 (n = 6) | 50 % |

![Error by method](results/error_by_method.png)
![Bland–Altman, CHROM](results/bland_altman_chrom.png)

- **CHROM is the most reliable method:** within 1 BPM of the reference on 11 of 12 videos and
  within 3.2 BPM on all 12.
- **POS** is as precise when it works (9 of 12 within 1 BPM) but failed badly on 2 videos.
  **Green**, the single-channel baseline, failed on 8 of 12, mostly locking onto 54–64 BPM.
- **The quality check removed every bad reading:** no accepted reading of any method was more
  than 1 BPM off. It is also **too strict on UBFC**: 3 of the 4 CHROM readings it rejected
  were within 0.4 BPM. Its signal-strength limit was set on webcam recordings before the
  evaluation and was deliberately not re-tuned on these 12 videos, which would overstate
  how well it works. Tuning it on separate videos is future work.
- **The evaluation found a bug:** the "methods agree" check used to ignore the method being
  judged, so two wrong Green readings (55 BPM against 105 and 66) were accepted. Fixed and
  covered by a test; the numbers above are after the fix.

**Repeatability:** 36 of 36 rows identical between `run1` and `run2` (largest difference
0.0 BPM).

### Limits
Small sample (12 videos, 12 people); UBFC subjects sit still, mostly with lighter skin, in
controlled indoor light, so movement, darker skin and everyday lighting are untested. With
12 videos, one unusual recording can move the averages noticeably. See
[docs/study_protocol.md](docs/study_protocol.md) for how a proper study would address this.

## Future work

- **Phone app:** run the same pipeline on the device (MediaPipe runs on Android and iOS), so
  videos never leave the phone and results appear in real time.
- **A proper study:** validation on more people, especially darker skin tones, real-world
  lighting and phone cameras, following [docs/study_protocol.md](docs/study_protocol.md).
- **More data:** all 42 UBFC-rPPG videos, PURE for moving heads, and quality-check limits
  tuned on videos kept separate from the ones reported.
- **Live pulse rate:** update the estimate every few seconds instead of once per recording.
