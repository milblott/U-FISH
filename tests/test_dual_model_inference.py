from types import MethodType

import numpy as np

from ufish.api import UFish


def test_infer_vertical_falls_back_to_axial_model(monkeypatch):
    ufish = UFish(device="cpu")
    axial_model = object()
    ufish.model = axial_model

    calls = []

    def fake_infer_torch(self, img, model, orientation="axial"):
        calls.append((model, orientation, img.shape))
        return img + 1

    monkeypatch.setattr(
        ufish, "_infer_torch", MethodType(fake_infer_torch, ufish))

    img = np.ones((1, 1, 4, 4), dtype=np.float32)

    default_out = ufish.infer(img)
    vertical_out = ufish.infer(img, orientation="vertical")

    assert np.array_equal(default_out, img + 1)
    assert np.array_equal(vertical_out, img + 1)
    assert calls == [
        (axial_model, "axial", (1, 1, 4, 4)),
        (axial_model, "axial", (1, 1, 4, 4)),
    ]


def test_single_model_blend_uses_axial_fallback_and_preserves_shape(monkeypatch):
    ufish = UFish(device="cpu")
    axial_model = object()
    ufish.model = axial_model

    calls = []

    def fake_infer_torch(self, img, model, orientation="axial"):
        calls.append((model, orientation, img.shape))
        return img.astype(np.float32)

    monkeypatch.setattr(
        ufish, "_infer_torch", MethodType(fake_infer_torch, ufish))

    img = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    out = ufish._enhance_2d_or_3d(
        img, axes="zyx", batch_size=2, blend_3d=True)

    assert out.shape == img.shape
    assert all(model is axial_model for model, _, _ in calls)
    assert all(orientation == "axial" for _, orientation, _ in calls)


def test_dual_model_blend_routes_xy_to_axial_and_xz_yz_to_vertical(monkeypatch):
    ufish = UFish(device="cpu")

    calls = []

    def fake_infer(self, batch, orientation="axial"):
        calls.append((orientation, batch.shape))
        return batch.astype(np.float32)

    monkeypatch.setattr(ufish, "infer", MethodType(fake_infer, ufish))

    img = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)
    out = ufish._enhance_2d_or_3d(
        img, axes="zyx", batch_size=2, blend_3d=True)

    assert out.shape == img.shape
    axial_calls = [item for item in calls if item[0] == "axial"]
    vertical_calls = [item for item in calls if item[0] == "vertical"]

    assert axial_calls == [
        ("axial", (2, 1, 4, 5)),
        ("axial", (1, 1, 4, 5)),
    ]
    assert vertical_calls == [
        ("vertical", (2, 1, 3, 5)),
        ("vertical", (2, 1, 3, 5)),
        ("vertical", (2, 1, 3, 4)),
        ("vertical", (2, 1, 3, 4)),
        ("vertical", (1, 1, 3, 4)),
    ]
