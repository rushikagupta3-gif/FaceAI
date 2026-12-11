# FaceVitals AI

Research prototype that estimates pulse rate from a 20–30 s face video (Green, CHROM and POS
rPPG methods) and measures how accurate and consistent those estimates are on public
datasets. **Not a medical or diagnostic tool; not clinically validated.**

## Setup

```bash
pip install -r requirements.txt
streamlit run app/main.py
```

<!-- Person 1: technical setup, pipeline description and scanner usage go here. -->

## Getting the datasets

Both datasets must be requested from their authors for academic use, then unpacked into
`data/raw/` (never committed):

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
