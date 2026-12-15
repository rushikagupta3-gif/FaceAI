import cv2
import numpy as np
import pytest

from pipeline.regions import (
    REGION_NAMES,
    Box,
    FaceGeometry,
    HaarDetector,
    RegionSampler,
    check_framing,
    create_detector,
    draw_patch_map,
    draw_regions,
    geometry_from_landmarks,
    patch_boxes,
    region_coverage,
    skin_mask,
    skin_regions,
)

WIDTH, HEIGHT = 640, 480
FACE = FaceGeometry(right_eye=(280.0, 200.0), left_eye=(360.0, 200.0), face_box=Box(220, 110, 420, 380))


def bounds(polygon):
    (x0, y0), (x1, y1) = polygon.min(axis=0), polygon.max(axis=0)
    return x0, y0, x1, y1


def area(polygon):
    return cv2.contourArea(polygon.astype(np.float32))


def test_regions_are_placed_around_the_eyes():
    regions = skin_regions(FACE)
    assert set(regions) == set(REGION_NAMES)
    forehead, left, right = (bounds(regions[n]) for n in ("forehead", "left_cheek", "right_cheek"))
    assert forehead[3] < 200 < left[1]  # forehead above, cheeks below the eyes
    assert right[2] <= 320 <= left[0]  # cheeks on either side of the nose
    assert right[0] < 280 < right[2] and left[0] < 360 < left[2]
    assert all(area(p) > 0 for p in regions.values())


def test_regions_scale_with_face_size():
    small = skin_regions(FACE)["forehead"]
    big_face = FaceGeometry((240.0, 200.0), (400.0, 200.0), FACE.face_box)
    big = skin_regions(big_face)["forehead"]
    assert area(big) == pytest.approx(4 * area(small), rel=0.1)


def test_skin_mask_separates_skin_from_background():
    skin = np.full((10, 10, 3), (110, 130, 180), np.uint8)  # BGR skin tone
    blue = np.full((10, 10, 3), (200, 80, 20), np.uint8)
    assert skin_mask(skin).all()
    assert not skin_mask(blue).any()


def test_sampler_returns_mean_skin_colour():
    frame = np.full((HEIGHT, WIDTH, 3), (110, 130, 180), np.uint8)
    sample = RegionSampler().sample(frame, FACE)
    assert sample.rgb == pytest.approx([180, 130, 110])
    assert 0 < sample.brightness < 255


def test_sampler_handles_missing_face():
    sample = RegionSampler().sample(np.zeros((HEIGHT, WIDTH, 3), np.uint8), None)
    assert sample.rgb is None and np.isnan(sample.brightness)


def test_sampler_smooths_jittery_detections():
    sampler = RegionSampler(smoothing=0.3)
    frame = np.full((HEIGHT, WIDTH, 3), 128, np.uint8)
    sampler.sample(frame, FACE)
    jumped = FaceGeometry((300.0, 200.0), (380.0, 200.0), FACE.face_box)
    centre_x = sampler.sample(frame, jumped).centre[0]
    assert 320 < centre_x < 340  # moved only part of the 20 px jump


def test_haar_detector_finds_no_face_in_blank_frame():
    assert HaarDetector().detect(np.zeros((HEIGHT, WIDTH, 3), np.uint8), 0) is None


def test_unknown_detector_name():
    with pytest.raises(ValueError):
        create_detector("yolo")


def test_draw_regions_does_not_modify_input():
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    out = draw_regions(frame, skin_regions(FACE))
    assert frame.sum() == 0 and out.sum() > 0


def test_geometry_from_mediapipe_landmarks():
    points = np.zeros((478, 2))
    points[:] = (320, 240)
    points[[33, 133]] = [(260, 200), (300, 200)]  # subject's right eye corners
    points[[263, 362]] = [(380, 200), (340, 200)]  # subject's left eye corners
    points[10] = (320, 100)
    points[152] = (320, 400)
    geometry = geometry_from_landmarks(points)
    assert geometry.landmarks is not None and geometry.landmarks.shape == (478, 2)
    assert geometry.right_eye == (280.0, 200.0)
    assert geometry.left_eye == (360.0, 200.0)
    assert geometry.eye_distance == 80.0
    assert geometry.face_box == Box(260, 100, 380, 400)


def test_auto_detector_falls_back_to_haar_without_model(monkeypatch):
    import pipeline.regions as regions

    def no_model(*args, **kwargs):
        raise RuntimeError("offline")

    monkeypatch.setattr(regions, "ensure_model", no_model)
    monkeypatch.setattr(regions, "_mediapipe_unavailable", False)
    assert create_detector("auto").name == "haar"
    with pytest.raises(RuntimeError):
        create_detector("mediapipe")


def test_region_coverage_is_full_for_a_centred_face():
    assert region_coverage(FACE, WIDTH, HEIGHT) == 1.0


def test_region_coverage_drops_when_face_leaves_the_frame():
    low = FaceGeometry((280.0, 465.0), (360.0, 465.0), Box(220, 380, 420, 480))
    assert region_coverage(low, WIDTH, HEIGHT) < 0.7  # cheeks below the bottom edge


def test_fallback_cheeks_sit_just_below_the_eyes_beside_the_nose():
    regions = skin_regions(FACE)
    d = FACE.eye_distance
    for name in ("left_cheek", "right_cheek"):
        x0, y0, x1, y1 = bounds(regions[name])
        assert 200 + 0.2 * d <= y0 <= 200 + 0.3 * d  # starts just below the eye line
    assert bounds(regions["right_cheek"])[2] <= 320 - 0.3 * d  # clear of the nose
    assert bounds(regions["left_cheek"])[0] >= 320 + 0.3 * d


def landmark_face(offset=(0.0, 0.0)):
    """MediaPipe-style landmarks of a stylised face, shifted by ``offset``."""
    points = np.full((478, 2), (320.0, 240.0))
    points[[33, 133]] = [(250, 200), (300, 200)]  # right eye: outer, inner corner
    points[[263, 362]] = [(390, 200), (340, 200)]  # left eye: outer, inner corner
    points[[7, 163, 144, 145, 153, 154, 155]] = (275, 210)  # right lower eyelid
    points[[249, 390, 373, 374, 380, 381, 382]] = (365, 212)  # left lower eyelid
    points[[70, 63, 105, 66, 107, 336, 296, 334, 293, 300]] = (320, 170)  # eyebrows
    points[105] = (262, 172)
    points[334] = (378, 172)
    points[70] = (240, 175)  # outer end of the right eyebrow
    points[300] = (400, 175)
    points[63] = (255, 172)  # outer part of the right eyebrow
    points[293] = (385, 172)
    points[[234, 454]] = [(200, 230), (440, 230)]  # sides of the face
    points[[129, 358]] = [(305, 262), (335, 262)]  # sides of the nose
    points[[61, 291]] = [(290, 320), (350, 320)]  # mouth corners
    points[10] = (320, 90)  # top of the forehead
    points[1] = (320, 270)  # nose tip
    return geometry_from_landmarks(points + np.asarray(offset))


def test_landmark_rectangles_fit_the_face():
    regions = skin_regions(landmark_face())
    d = 90.0  # distance between the eye centres
    # Forehead: across the outer parts of the eyebrows, from the top of the face (y 90) to
    # just above the brows.
    assert bounds(regions["forehead"]) == (255, 90, 385, round(170 - 0.06 * d))
    # Cheeks: halfway to the side of the face, to just beside the nose; from below the
    # eye to halfway between the nose tip (y 270) and the mouth (y 320).
    assert bounds(regions["right_cheek"]) == (225, round(210 + 0.08 * d), round(305 - 0.08 * d), 295)
    assert bounds(regions["left_cheek"]) == (round(335 + 0.08 * d), round(212 + 0.08 * d), 415, 295)


def test_cheeks_do_not_touch_the_nose_or_mouth():
    regions = skin_regions(landmark_face())
    assert bounds(regions["right_cheek"])[2] < 305 and bounds(regions["left_cheek"])[0] > 335
    assert max(bounds(r)[3] for r in (regions["right_cheek"], regions["left_cheek"])) < 320


def test_landmark_rectangles_follow_the_face():
    regions = skin_regions(landmark_face())
    moved = skin_regions(landmark_face(offset=(40, -10)))
    for name in REGION_NAMES:
        assert np.array_equal(moved[name], regions[name] + [40, -10])


def test_landmark_regions_are_sampled():
    frame = np.full((HEIGHT, WIDTH, 3), (110, 130, 180), np.uint8)
    sample = RegionSampler().sample(frame, landmark_face())
    assert sample.rgb == pytest.approx([180, 130, 110])
    assert sample.coverage == 1.0
    assert len(sample.patch_rgb) == 24
    assert sample.patch_rgb["forehead:0,0"] == pytest.approx([180, 130, 110])


def test_forehead_keeps_its_height_when_seen_from_below():
    # A camera below the face makes the forehead look short: the top of the face mesh
    # drops to just above the brows. The box must stay at least half an eye distance tall.
    points = landmark_face().landmarks.copy()
    points[10] = (320, 160)
    forehead = skin_regions(geometry_from_landmarks(points))["forehead"]
    x0, y0, x1, y1 = bounds(forehead)
    assert y1 - y0 >= 0.5 * 90 - 0.06 * 90 - 1


def test_patches_tile_each_region():
    regions = skin_regions(landmark_face())
    patches = patch_boxes(regions)
    for name, polygon in regions.items():
        own = [p for key, p in patches.items() if key.startswith(name + ":")]
        assert sum(area(p) for p in own) == pytest.approx(area(polygon), rel=0.02)


def test_patch_with_too_little_skin_is_left_out():
    frame = np.full((HEIGHT, WIDTH, 3), (110, 130, 180), np.uint8)
    geometry = landmark_face()
    corner = patch_boxes(skin_regions(geometry))["forehead:0,0"]
    cv2.fillPoly(frame, [corner], (20, 20, 20))  # dark hair over one patch
    sample = RegionSampler().sample(frame, geometry)
    assert "forehead:0,0" not in sample.patch_rgb
    assert "forehead:0,1" in sample.patch_rgb


def test_patch_map_does_not_modify_input():
    frame = np.zeros((HEIGHT, WIDTH, 3), np.uint8)
    regions = skin_regions(landmark_face())
    out = draw_patch_map(frame, regions, {"forehead:0,0": 1.0})
    assert out.shape == frame.shape and not frame.any() and out.any()


@pytest.mark.parametrize(
    "geometry, ok, phrase",
    [
        (None, False, "No face found"),
        (FACE, True, "Good position"),
        (FaceGeometry((310.0, 200.0), (330.0, 200.0), Box(300, 180, 340, 240)), False, "Move closer"),
        (FaceGeometry((150.0, 240.0), (490.0, 240.0), Box(0, 0, 640, 480)), False, "outside"),
        (FaceGeometry((200.0, 260.0), (440.0, 260.0), Box(100, 0, 540, 480)), False, "too close"),
    ],
)
def test_framing_advice(geometry, ok, phrase):
    framing = check_framing(np.zeros((HEIGHT, WIDTH, 3), np.uint8), geometry)
    assert framing.ok is ok
    assert phrase in framing.message


def test_sampler_measures_saturated_skin():
    bright = np.full((HEIGHT, WIDTH, 3), (150, 190, 255), np.uint8)  # red stuck at 255
    normal = np.full((HEIGHT, WIDTH, 3), (110, 130, 180), np.uint8)
    assert RegionSampler().sample(bright, landmark_face()).clipped == 1.0
    assert RegionSampler().sample(normal, landmark_face()).clipped == 0.0
