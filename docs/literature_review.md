# Literature review: pulse rate from facial video (rPPG)

## How it works

Each heartbeat pushes a small volume of blood into the skin's capillaries. Blood absorbs
light, so the amount of light reflected from the skin changes very slightly with every
beat. A contact pulse oximeter measures this with an LED and a photodiode
(photoplethysmography, PPG). **Remote PPG (rPPG)** measures the same change with an
ordinary camera, at a distance, using ambient light.

The change is tiny: well under 1% of the skin's brightness. It is strongest in the green
channel, where haemoglobin absorbs most. Verkruysse et al. (2008) first showed that a
consumer camera in daylight can pick it up from the face. Averaging many skin pixels
raises the pulse above the camera's noise.

The hard part is not detecting the pulse but separating it from everything else that
changes skin colour: head movement, changes in lighting, facial expressions and camera
auto-adjustments. Most of the literature is about that separation.

## Methods used in this project

| Method | Idea | Strength | Weakness |
|---|---|---|---|
| **Green** (Verkruysse et al., 2008) | Use the green channel alone | Simple baseline | Any change in light intensity looks like a pulse |
| **CHROM** (de Haan and Jeanne, 2013) | Combine two colour differences, X = 3R − 2G and Y = 1.5R + G − 1.5B, chosen so that the white specular reflection caused by movement cancels; pulse = X − αY with α = σ(X)/σ(Y) | Robust to movement | Assumes a standard skin tone in its fixed coefficients |
| **POS** (Wang et al., 2017) | Project the normalised colour onto the plane orthogonal to the skin tone, S1 = G − B and S2 = −2R + G + B; pulse = S1 + (σ(S1)/σ(S2))·S2 | Removes intensity changes exactly; no skin-tone assumption | Needs a short sliding window (1.6 s) |

Wang et al. (2017) compared these and other methods on one benchmark and found POS and
CHROM clearly better than single-channel methods under movement. Earlier blind source
separation methods such as ICA (Poh et al., 2010) are not used here: their output order
is arbitrary, so a component has to be picked heuristically, which makes results less
repeatable.

Deep-learning methods (for example those in rPPG-Toolbox, Liu et al., 2023) can be more
accurate, but they need training data and a GPU, and they transfer poorly between
datasets. The three methods above need no training, so their results on UBFC-rPPG and
PURE are not inflated by overlap between training and test data.

## Turning a pulse wave into a pulse rate

All three methods output a wave. The pulse rate is its dominant frequency within the
range a heart can beat at (0.7 to 4 Hz, 42 to 240 BPM). The usual quality measure is the
signal-to-noise ratio of de Haan and Jeanne (2013): power near the pulse frequency and
its first harmonic, compared with all other power in the band.

## Known limitations

- **Movement and lighting** remain the main error sources. PURE was designed to measure
  movement effects (Stricker et al., 2014).
- **Skin tone.** Darker skin reflects less light, so the pulse signal is weaker.
  Nowara et al. (2020) found errors rise for darker skin types across several methods.
  UBFC-rPPG and PURE contain mostly lighter-skinned participants, so the results here
  do not show performance on darker skin.
- **Camera processing.** Video compression and automatic exposure or white balance can
  remove or imitate the tiny colour changes.
- **Small datasets.** UBFC-rPPG has 42 videos (Bobbia et al., 2019) and PURE 10 people
  with 6 movement conditions each, recorded indoors under controlled light.

## What this means for community screening

Pulse rate is the most established rPPG measurement. Readings from a still face in good
light can be close to a contact sensor, but accuracy falls quickly with movement, poor
light and darker skin. A screening product therefore needs two things beyond the
algorithm: a quality check that refuses unreliable recordings, and validation on the
population it will actually serve. This project builds the first and documents the gap
for the second.

## References

- Bobbia, S., Macwan, R., Benezeth, Y., Mansouri, A., and Dubois, J. (2019). Unsupervised
  skin tissue segmentation for remote photoplethysmography. *Pattern Recognition Letters*,
  124, 82–90. (UBFC-rPPG dataset)
- de Haan, G., and Jeanne, V. (2013). Robust pulse rate from chrominance-based rPPG.
  *IEEE Transactions on Biomedical Engineering*, 60(10), 2878–2886.
- Liu, X., et al. (2023). rPPG-Toolbox: Deep remote PPG toolbox. *Advances in Neural
  Information Processing Systems 36 (Datasets and Benchmarks Track)*.
- Nowara, E. M., McDuff, D., and Veeraraghavan, A. (2020). A meta-analysis of the impact
  of skin type and gender on non-contact photoplethysmography measurements. *IEEE/CVF
  CVPR Workshops*.
- Poh, M.-Z., McDuff, D. J., and Picard, R. W. (2010). Non-contact, automated cardiac
  pulse measurements using video imaging and blind source separation. *Optics Express*,
  18(10), 10762–10774.
- Stricker, R., Müller, S., and Gross, H.-M. (2014). Non-contact video-based pulse rate
  measurement on a mobile service robot. *IEEE RO-MAN 2014*. (PURE dataset)
- Verkruysse, W., Svaasand, L. O., and Nelson, J. S. (2008). Remote plethysmographic
  imaging using ambient light. *Optics Express*, 16(26), 21434–21445.
- Wang, W., den Brinker, A. C., Stuijk, S., and de Haan, G. (2017). Algorithmic principles
  of remote PPG. *IEEE Transactions on Biomedical Engineering*, 64(7), 1479–1491.
