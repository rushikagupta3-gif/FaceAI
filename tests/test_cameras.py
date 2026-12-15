import pytest

from pipeline.cameras import Camera, classify, list_cameras, preferred_camera


@pytest.mark.parametrize(
    "name, device_type, built_in, phone",
    [
        ("FaceTime HD Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera", True, False),
        ("MacBook Pro Camera", "AVCaptureDeviceTypeBuiltInWideAngleCamera", True, False),
        ("Priya's iPhone Camera", "AVCaptureDeviceTypeContinuityCamera", False, True),
        ("iPhone Desk View Camera", "AVCaptureDeviceTypeDeskViewCamera", False, True),
        ("Logitech BRIO", "AVCaptureDeviceTypeExternal", False, False),
    ],
)
def test_cameras_are_classified(name, device_type, built_in, phone):
    assert classify(name, device_type) == (built_in, phone)


def test_built_in_webcam_is_preferred_over_the_phone():
    cameras = [
        Camera(0, "Priya's iPhone Camera", False, True),
        Camera(1, "MacBook Air Camera", True, False),
    ]
    assert preferred_camera(cameras) == 1


def test_external_webcam_is_used_when_there_is_no_built_in_one():
    cameras = [Camera(0, "iPhone Camera", False, True), Camera(1, "Logitech BRIO", False, False)]
    assert preferred_camera(cameras) == 1


def test_default_is_camera_zero_without_names():
    assert preferred_camera([]) == 0


def test_no_names_off_macos(monkeypatch):
    monkeypatch.setattr("sys.platform", "linux")
    assert list_cameras() == []
