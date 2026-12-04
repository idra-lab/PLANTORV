"""Tests of the VLM1 client half of VLM1Model, with the network replaced."""

from types import SimpleNamespace
from typing import Any, Dict, List

import numpy as np
import pytest

from segmentation import vlm1_model
from segmentation.vlm1_model import VLM1Model


def _model(answer: Dict[str, Any], sent: List[Dict[str, Any]], **attrs: Any) -> VLM1Model:
    """Build a VLM1Model without SAM or credentials, answering ``answer`` to every post."""
    model = object.__new__(VLM1Model)
    model.vlm_model = "vlm-2b"
    model.endpoint = "https://example.invalid/v1/predict"
    model.timeout = 1.0
    model.max_retry = 1
    model.min_confidence = None
    model.last_response = None

    def post(url: str, **kwargs: Any) -> SimpleNamespace:
        sent.append(kwargs)
        return SimpleNamespace(ok=True, status_code=200, json=lambda: answer, headers={})

    model._session = SimpleNamespace(post=post)  # type: ignore[assignment]
    for key, value in attrs.items():
        setattr(model, key, value)
    return model


def _detection(name: str, x1: float, y1: float, x2: float, y2: float, **extra: Any) -> dict:
    return {"name": name, "class": 0, "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2}, **extra}


def test_detections_are_read_from_either_documented_shape() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    nested = {"images": [{"results": [_detection("red brick", 10, 20, 50, 60)]}]}
    flat = {"results": [_detection("red brick", 10, 20, 50, 60)]}

    for answer in (nested, flat):
        boxes, labels, scores = _model(answer, []).detect(image, ["red brick"])
        assert boxes == [[10.0, 20.0, 50.0, 60.0]]
        assert labels == ["red brick"]
        assert scores == [None]


def test_the_request_carries_the_model_and_every_concept_once() -> None:
    sent: List[Dict[str, Any]] = []
    _model({"results": []}, sent).detect(np.zeros((8, 8, 3), np.uint8), ["cup", "bowl", "cup"])

    assert sent[0]["data"] == {"model": "vlm-2b", "classes": ["cup", "bowl"]}
    assert sent[0]["files"]["file"][2] == "image/jpeg"


def test_boxes_are_clipped_and_degenerate_ones_dropped() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    answer = {
        "results": [
            _detection("cup", -5, -5, 250, 120),
            _detection("cup", 30, 30, 30.5, 80),
        ]
    }
    boxes, _, _ = _model(answer, []).detect(image, ["cup"])

    assert boxes == [[0.0, 0.0, 200.0, 100.0]]


def test_min_confidence_drops_only_scored_detections() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    answer = {
        "results": [
            _detection("cup", 0, 0, 10, 10, confidence=0.2),
            _detection("cup", 0, 0, 20, 20, confidence=0.9),
            _detection("cup", 0, 0, 30, 30),
        ]
    }
    _, _, scores = _model(answer, [], min_confidence=0.5).detect(image, ["cup"])

    assert scores == [0.9, None]


def test_a_shrunk_upload_maps_boxes_back_to_the_input(monkeypatch: pytest.MonkeyPatch) -> None:
    # Force one shrink step: the first encoding is "too large", the second fits.
    monkeypatch.setattr(vlm1_model, "MAX_UPLOAD_BYTES", 1)
    data, scale = VLM1Model._encode(np.zeros((400, 400, 3), np.uint8))
    assert data[:2] == b"\xff\xd8"
    assert scale < 1.0

    monkeypatch.setattr(VLM1Model, "_encode", staticmethod(lambda image: (b"", 0.5)))
    answer = {"results": [_detection("cup", 10, 10, 50, 50)]}
    boxes, _, _ = _model(answer, []).detect(np.zeros((200, 200, 3), np.uint8), ["cup"])

    assert boxes == [[20.0, 20.0, 100.0, 100.0]]
