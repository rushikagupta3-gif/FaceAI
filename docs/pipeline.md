# Pipeline: from face video to pulse rate

Technical description of `pipeline/` (Person 1 / Team 1). For the research background
see [literature_review.md](literature_review.md).

```
video file or frame folder
  -> video.py      frames, one at a time, with timestamps from the frame rate
  -> regions.py    face detection, forehead + cheek boxes, skin pixels -> mean RGB per frame
  -> methods.py    Green / CHROM / POS -> raw pulse wave, for each patch
  -> estimate.py   20 skin patches combined, weighted by their SNR
  -> bpm.py        detrend + band-pass 0.7-4 Hz -> Welch spectrum -> peak = BPM, SNR
  -> quality.py    8 checks -> score 0-1, accepted, reason
  -> estimate.py   estimate_bpm(video_path, method) -> agreed result dict
```

## Interface used by the evaluation

```python
from pipeline.estimate import estimate_bpm

estimate_bpm(video_path, method="pos", *, quality_check=True, fps=None,
             max_seconds=None, detector="auto", thresholds=None)
# -> {"bpm", "method", "quality_score", "accepted", "reason", "wave"}
```

- `video_path` may be a video file (UBFC-rPPG) or a folder of numbered images (PURE).
  Image folders carry no timing, so 30 fps is assumed unless `fps` is given.
- `bpm` is a float, or NaN when the face is visible for under 4 s; `reason` then says why.
- `quality_check=False` never rejects, but still reports the quality score. Comparing the
  two shows what the check is worth (feature F12).
- Deterministic: the same video always gives the same result (feature F13).
- The face-detection pass is cached per file, so running Green, CHROM and POS on one
  video reads it only once.

From the command line: `python -m pipeline path/to/video.avi`.

## Design decisions

**Webcam recordings are saved as Motion JPEG.** Early webcam tests kept giving 150 BPM
from CHROM and POS, and 149.7 BPM when the camera ran at 29.9 fps: the false rate followed
the frame rate exactly (frame rate ÷ 12 × 60). The recordings had been saved as MPEG-4,
which stores a full picture only every 12 frames, with small changes in between, so the
compression error repeated every 12 frames and looked like a pulse. Motion JPEG
compresses every frame on its own, so there is no such cycle. Uploaded videos (for example
from phones, which use H.264 or HEVC) can carry a similar cycle at frame rate ÷ the
encoder's picture interval; this is a known limitation of measuring pulse from
compressed video.

**Face detection.** MediaPipe Face Landmarker (478 landmarks, video mode, so the face is
tracked rather than re-detected). Its model (3.6 MB) is downloaded once into `models/`,
which is not committed. If it is unavailable, OpenCV's Haar cascade is used instead,
with the eyes placed at typical face proportions. The detector actually used is reported
in the scanner page.

**Skin regions.** Forehead and cheeks are the most-used rPPG regions: well supplied with
blood and free of the eyes, mouth and beard. They are rectangles, sized from each person's
face with MediaPipe landmarks (constants at the top of `pipeline/regions.py`):

| Region | Horizontal | Vertical |
|---|---|---|
| Forehead | across the outer parts of both eyebrows (landmarks 63 to 293) | from the top of the face mesh (landmark 10), and at least half an eye distance above the eyebrows, down to just above the eyebrows |
| Each cheek | from halfway between the outer eye corner and the side of the face (landmarks 234/454) to just beside the nose (landmarks 129/358) | from just below the lower eyelid to halfway between the nose tip (landmark 1) and the mouth corner (landmarks 61/291) |

Large rectangles give many skin pixels, which lowers camera noise in the average. Clear
glasses lenses let light through; the dark frame of the glasses is removed by the skin
rule below. In an early version the regions were small outlines that followed the face
exactly, and then rectangles only as wide as the eye; both covered too little skin and
gave weak signals on real webcam recordings. The current cheeks cover about twice the area.
A laptop camera usually sits below the face, so the forehead looks short and the top of the
mesh drops to just above the eyebrows; in one real recording the forehead box became a thin
strip. It is now at least half an eye distance tall; any hair it reaches is left out by the
skin rule and the patch weighting.

**Combining small patches.** The skin is not averaged into one colour. Each region is
split into a grid of patches (3 × 4 on the forehead, 3 × 2 on each cheek: 24 in all,
`PATCH_GRID` in `regions.py`). Each patch gives its own pulse wave, and the waves are added
with the patch's SNR as its weight (as a power ratio, so a patch 10 dB clearer counts 10
times as much). A patch counts in a frame only if at least half of it is skin, and only
patches usable in 80% of the frames are used. Real faces are uneven: a shadow, glare, a
strand of hair or a glasses frame covers part of a region. A plain average lets that part
bury the pulse from the rest; with patches it only loses the patches it covers. The scanner
shows each patch's weight as a map, so the user can see which parts of the face carried the
pulse.

Synthetic test videos (70 BPM pulse, `FixedFaceDetector`, broadband disturbance added to
some patches; SNR of the POS reading):

| Case | One average | 3 regions | 24 patches |
|---|---|---|---|
| no disturbance | 12.3 dB | 13.0 dB | 13.6 dB |
| glare on 3 patches | 6.7 dB | 11.5 dB | 14.2 dB |
| 6 patches disturbed | 5.8 dB | 8.6 dB | 13.2 dB |
| weak pulse, 3 patches disturbed | 1.1 dB | 2.8 dB | 8.1 dB |

All found 70 BPM (±0.1). With no pulse at all, all three stayed between -3 and -6 dB and
were rejected in every run, so the weighting does not turn noise into a reading.

With the Haar detector, which only finds a face box, the rectangles are placed relative
to the eye centres, scaled by the distance between the eyes (`d`): the forehead at
centre ± 0.45 d and 0.95 d to 0.45 d above the eye line; each cheek from 0.3 d outside to
0.2 d inside its eye, and 0.25 d to 0.7 d below the eye line.

The landmark (or eye) positions are smoothed over time (exponential average, weight 0.3
on the newest frame), because jittery regions add noise at the same frequencies as the
pulse. Within the regions, only skin-coloured pixels are averaged (YCrCb rule, 133 ≤ Cr ≤ 173 and
77 ≤ Cb ≤ 127, Chai and Ngan, 1999), so hair or eyebrows inside a box are ignored. If fewer
than 30% of pixels pass the rule, which happens in unusual light, all pixels are used.

**Pulse methods.** Implemented from the original papers (see the literature review).
CHROM and POS use a 1.6 s sliding window with half overlap. Frames where the face was
missed are filled by linear interpolation before the methods run.

**Pulse rate.** The wave is detrended and band-pass filtered (3rd-order Butterworth,
0.7 to 4 Hz, zero-phase). The Welch power spectrum (12 s Hann segments, zero-padded to
16,384 points) gives the pulse frequency to well under 0.1 BPM. The signal-to-noise
ratio follows de Haan and Jeanne (2013). Its signal bands are widened to the width of the
window's spectral peak, otherwise a clean pulse is partly counted as noise.

## Quality check

| Check | Measured as | Starting threshold |
|---|---|---|
| Face found | share of frames with a face | ≥ 90% |
| Lighting | mean luma of the skin pixels, 0 to 255 | 50 to 220 |
| Head movement | 95th percentile head speed, in eye distances per second | ≤ 1.0 |
| Signal strength | SNR of the pulse | ≥ 1 dB |
| Length | seconds of video | ≥ 10 s |
| Face in picture | share of the skin-region area inside the frame | ≥ 90% |
| Methods agree | range of the estimates from the method being judged, CHROM and POS | ≤ 10 BPM |
| Skin not over-exposed | share of skin pixels with a colour channel at 254 or 255 | ≤ 5% |

CHROM and POS remove noise in different ways, so when the pulse is clearly in the signal
they find the same rate. Agreement alone is not enough, though: on a test video with
no pulse at all, both locked onto the same noise and agreed within 1 BPM. That is why the
signal-strength check also matters. Its limit was raised from −2 dB to 1 dB after that test:
pulse-free videos scored −3.7 to −0.1 dB, and real pulses +2.4 to +7 dB. It was checked
again after the patch weighting was added: the pulse-free videos still score −1.1 to
−0.2 dB with POS, so a real reading just under 1 dB cannot be told apart from noise, and
the limit was kept. Weak readings are fixed with more skin and more light, not a lower
limit. When CHROM and POS disagree, at least one has locked onto noise; the
reading is rejected rather than reporting a number nobody can trust. In an early webcam
test with the face partly out of the picture, CHROM gave 150 BPM and POS 60 BPM, and the
reading was still accepted; both the agreement and the face-in-picture checks now reject it.

The agreement check was fixed after the first UBFC evaluation. It used to compare only
CHROM with POS, so a wrong Green reading passed whenever those two agreed: on 12 UBFC
videos it accepted Green at 55 BPM against a reference of 105 (subject 9) and 66 (subject
12). It now includes the method being judged. The test
`test_green_reading_must_agree_with_chrom_and_pos` reproduces the failure (a lamp
flickering at 55 BPM fools Green but not CHROM and POS) and fails on the old code.

The exposure check came from a real phone recording. iPhones record HDR video (10-bit,
HLG, BT.2020) by default. Read as ordinary video, its skin colours are too bright: in that
recording 95% of skin pixels had red at 255. A clipped channel cannot change with the
heartbeat, so CHROM and POS, which both use red, lost the pulse (56 and 100 BPM, rejected
as too weak). The plain "too weak" message gave no hint why; this check names the cause
and the fix (turn off HDR video). Converting the same video properly to standard range
removed the clipping (red then averaged 233); that recording still failed because the
phone was hand-held and drifted, which shows the two problems are separate.

A reading is accepted only if every check passes. The score (0 to 1) is the mean of
per-check scores, so readings that only just pass score lower.

**The thresholds are starting values.** Tune them on the dataset results: compare the
error of accepted and rejected readings in `results/results.csv`. Change them in one
place, `QualityThresholds` in `pipeline/quality.py`.

## Testing

`pytest` runs 108 tests (about 10 s), with no datasets or real faces needed:

- **Methods and pulse rate:** synthetic skin-colour signals with a known pulse
  (55, 72 and 110 BPM) must be recovered within 1.5 BPM by every method. With a lamp
  flickering at 54 BPM, CHROM and POS must still find the 75 BPM pulse, while Green is
  shown to follow the lamp. This is the reason the colour methods exist.
- **Frames to result:** folders of synthetic frames are run through the whole pipeline.
  Tests check the agreed output fields, NaN handling, the quality-check switch and
  identical results on repeat runs.
- **Regions and detectors:** rectangles fitted from landmarks and moving with the face,
  fallback placement and scaling, coverage at the frame edge, the skin rule, smoothing,
  landmark conversion and the fallback to Haar.
- **Quality:** each check rejects with the right reason, and scores order correctly.
- **Framing:** the camera check gives the right advice for no face, a face too far, too
  close, or partly out of the picture.
- **Video input:** reading files and frame folders, and webcam recording with a fake
  camera that claims 30 fps but delivers about 20. The saved clip must use the measured rate.

The face-detection path was also checked on synthetic face videos: a still image whose
skin pulses at a known rate, with small random head movement and MJPEG compression.
All three methods were within 0.5 BPM at 66, 75, 84, 96 and 102 BPM. This shows the
pipeline is correct; it says nothing about accuracy on real people, which is what the
evaluation on UBFC-rPPG and PURE measures.

## Scanner page

`app/scanner.py` calls the same functions as the evaluation. When the app runs on the
user's own computer it can record from the webcam: **Check camera** takes one picture and
runs the framing check (`pipeline.regions.check_framing`), and a live, mirrored preview
with a face oval is shown while recording. The built-in webcam is used automatically
(`pipeline/cameras.py`): on a Mac, a nearby iPhone can otherwise become the default camera
(Continuity Camera). On a hosted server only upload is offered,
because the server's camera is not the visitor's. Every video is deleted as soon as the
colour signal has been extracted; only the per-frame measurements are kept, for that
browser session.
