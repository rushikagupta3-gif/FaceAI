# Mock study protocol (plan only — no data is collected)

Owner: Person 2. This describes how FaceVitals AI *would* be tested on new people if the
project went beyond public datasets. **No one outside the team is recorded in this project.**

## 1. Aim
Measure how closely face-video pulse estimates agree with a fingertip pulse oximeter in
adults, across lighting, movement and skin tone, and how often the quality check rejects a
recording.

## 2. Participants
- **Who:** 40 adult volunteers (18+), recruited by notice at a university campus.
- **Balance:** at least 10 people in each of four Fitzpatrick skin-type groups (I–II, III, IV, V–VI),
  because existing datasets under-represent darker skin.
- **Exclude:** known heart-rhythm disorder (e.g. atrial fibrillation), pacemaker, facial
  coverings that cannot be removed, or anyone who cannot give informed consent.

## 3. Reference device
A CE-marked fingertip pulse oximeter with PPG output (e.g. Contec CMS50E, the device used for
UBFC-rPPG and PURE), worn on the left index finger and time-synchronised with the camera.

## 4. Procedure (about 15 minutes per person)
1. Consent, then 5 minutes seated rest.
2. Six 30-second recordings with a laptop webcam and a phone camera, 50–70 cm from the face:
   still / talking / slow head movement, each under bright and dim indoor light.
3. Oximeter records continuously; the team notes any visible problem (e.g. glasses glare).

## 5. Consent
- Plain-language information sheet; at least 24 hours to decide.
- Written consent covering: what is recorded, that it is a research prototype and gives no
  health advice, how data is stored and deleted, and the right to withdraw at any time
  without giving a reason (their videos are then deleted).
- Approval from the university ethics board before any recruitment.

## 6. Data storage and deletion
- Videos stay on one encrypted, access-controlled university drive; never on GitHub, personal
  laptops or cloud chat tools.
- Files are named with a random participant code; the code-to-name list is stored separately
  and seen only by the study lead.
- After extracting the colour signal and BPM, raw face videos are **deleted within 30 days**.
  Only de-identified numbers (BPM, quality score, condition, skin-type group) are kept, for up
  to 5 years.

## 7. Analysis
Same as the dataset evaluation: MAE, RMSE, Pearson r and Bland–Altman per method, broken down
by condition and skin-type group, with and without the quality check.

## 8. Safety and limits
No intervention and minimal risk. If the oximeter shows an unusual reading, the participant is
told to see a doctor; the prototype's own output is **never** shared as a health result.
