"""Ultralytics VLM1 detection followed by SAM box prompts.

The SAM 3 pipeline with its detector swapped out. A VLM still names the things in
the scene (:class:`scene_understanding.inventory.ConceptInventory`), and those
phrases are still what comes back as labels, but they are grounded in two steps
instead of one:

1. Ultralytics VLM1 (``vlm-2b`` or ``vlm-4b``), a hosted open-vocabulary detector,
   is sent the image and the phrases as its class names, and answers with one
   labelled box per instance it finds. It returns no masks, and it runs only on
   Ultralytics' servers, so every frame leaves the machine.
2. Each box is handed to SAM 1 or SAM 2 as a box prompt, which turns it into a mask.

Everything around those two steps is shared with
:class:`segmentation.sam3_model.SAM3Model` through
:class:`segmentation.concept_model.ConceptSegmentationModel`: the inventory, the
merging of touching regions, the cache, the crops, the debug dumps and the HTML
viewer. This module only implements :meth:`VLM1Model._load` and
:meth:`VLM1Model._infer`.

The API key is read from the environment variable named by ``api_key_name``,
``ULTRALYTICS_API_KEY`` by default, after the same ``.env`` file the LLM layer
reads has been loaded.
"""

import io
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import requests
from PIL import Image
from ultralytics.models.sam import Predictor as SAMPredictor
from ultralytics.models.sam import SAM2Predictor

from llm_interface.llm_base import load_llm_env
from scene_understanding.inventory import ConceptInventory
from segmentation.concept_model import DEFAULT_MERGE_GAP, ConceptSegmentationModel
from segmentation.sam_model import SAM2_CHECKPOINTS, SAM_CHECKPOINTS
from utility.utility import logger

DEFAULT_ENDPOINT = "https://api.ultralytics.com/v1/predict"
DEFAULT_VLM_MODEL = "vlm-2b"
DEFAULT_API_KEY_NAME = "ULTRALYTICS_API_KEY"

# The API rejects a request over 4.5 MB, image and form fields together, with a
# 413. The margin leaves room for the fields and the multipart framing.
MAX_UPLOAD_BYTES = 4_400_000

# The API documents 1 to 200 class names per request.
MAX_CLASSES = 200

# The API gives up on a model that has not answered in about two minutes.
DEFAULT_TIMEOUT = 150.0

# Status codes worth retrying: rate limited, and model or service timed out.
RETRY_STATUS = (429, 502, 503, 504)

# SAM drops a mask whose predicted IoU score falls under `conf`. The box already
# says an object is there, so by default every box gets its mask, however unsure
# SAM is about the outline.
DEFAULT_SAM_CONF = 0.0


class VLM1Model(ConceptSegmentationModel):
    """Segment a scene by concept, using Ultralytics VLM1 boxes as SAM prompts.

    Built and used like :class:`segmentation.sam3_model.SAM3Model`, with a SAM 1 or SAM 2 checkpoint in
    place of ``sam3.pt``::

        inventory = ConceptInventory(llm, task="pick up the wrench")
        model = VLM1Model(inventory, "sam2.1_l.pt", vlm_model="vlm-2b")
        masks, bboxes, labels = model.segment(image)

    Attributes
    ----------
    vlm_model : str
        Model ID sent to the API, ``"vlm-2b"`` or ``"vlm-4b"``.
    endpoint : str
        URL of the predict endpoint.
    min_confidence : float or None
        Drop detections scored under this, when the API returns a score at all.
    last_response : dict or None
        Raw JSON of the most recent API answer, for debugging.
    """

    def __init__(
        self,
        inventory: Optional[ConceptInventory],
        sam_checkpoint: Union[str, Path] = "sam2.1_l.pt",
        device: str = "cuda",
        save_dir: Optional[Union[str, Path]] = None,
        debug_masks: bool = False,
        concepts: Optional[Sequence[str]] = None,
        merge_gap: int = DEFAULT_MERGE_GAP,
        max_refinements: int = 0,
        filters: Optional[Mapping[str, float]] = None,
        vlm_model: str = DEFAULT_VLM_MODEL,
        api_key_name: str = DEFAULT_API_KEY_NAME,
        endpoint: str = DEFAULT_ENDPOINT,
        timeout: float = DEFAULT_TIMEOUT,
        max_retry: int = 3,
        min_confidence: Optional[float] = None,
        **predict_kwargs: Any,
    ) -> None:
        """Initialize the detector client and the SAM box predictor.

        Parameters
        ----------
        inventory : ConceptInventory or None
            Asks the VLM what is in each scene. None is only allowed together with
            ``concepts``.
        sam_checkpoint : str or Path
            SAM 1 or SAM 2 checkpoint turning boxes into masks, as accepted by
            :class:`segmentation.sam_model.SAMModel`. SAM 2 checkpoints download
            on first use.
        device : str
            Device SAM runs on. The detector runs remotely whatever this says.
        save_dir, debug_masks, concepts, merge_gap, max_refinements, filters
            As in :class:`ConceptSegmentationModel`.
        vlm_model : str
            Model ID sent to the API, ``"vlm-2b"`` or ``"vlm-4b"``.
        api_key_name : str
            Environment variable holding the Ultralytics Platform API key.
        endpoint : str
            URL of the predict endpoint.
        timeout : float
            Seconds to wait for one API answer.
        max_retry : int
            Attempts per image before giving up, for network errors and for
            status codes in :data:`RETRY_STATUS`.
        min_confidence : float or None
            Drop detections scored under this. The API documentation is unsure
            whether VLM1 returns a ``confidence`` at all, so detections without one
            are always kept.
        predict_kwargs : dict
            Overrides for the Ultralytics SAM predictor, e.g. ``imgsz`` or ``conf``.

        Raises
        ------
        ValueError
            If ``sam_checkpoint`` is not a SAM 1 or SAM 2 checkpoint, or the API key
            is missing; see also :class:`ConceptSegmentationModel`.
        """
        self.vlm_model = str(vlm_model)
        self.endpoint = str(endpoint)
        self.timeout = float(timeout)
        self.max_retry = max(1, int(max_retry))
        self.min_confidence = None if min_confidence is None else float(min_confidence)
        self.last_response: Optional[Dict[str, Any]] = None

        # Same file the LLM backends read, so one .env holds every credential.
        load_llm_env()
        key = os.environ.get(api_key_name)
        if not key:
            raise ValueError(
                f"Missing environment variable {api_key_name}, required by VLM1Model. "
                "Set it in .env or in the shell environment."
            )
        self._session = requests.Session()
        self._session.headers["Authorization"] = f"Bearer {key}"

        super().__init__(
            inventory,
            sam_checkpoint,
            device=device,
            save_dir=save_dir,
            debug_masks=debug_masks,
            concepts=concepts,
            merge_gap=merge_gap,
            max_refinements=max_refinements,
            filters=filters,
            **predict_kwargs,
        )

    def _load(self, checkpoint: str, device: str, predict_kwargs: Dict[str, Any]) -> None:
        """Check the checkpoint and build the SAM predictor the boxes are sent to.

        Parameters
        ----------
        checkpoint : str
            SAM 1 or SAM 2 checkpoint.
        device : str
            Device used for inference.
        predict_kwargs : dict
            Overrides for the Ultralytics predictor, completed with the defaults here.

        Raises
        ------
        ValueError
            If ``checkpoint`` is not a SAM 1 or SAM 2 checkpoint.
        """
        if not checkpoint.endswith(SAM_CHECKPOINTS):
            raise ValueError(
                f"Unsupported SAM checkpoint {checkpoint!r} for VLM1Model. The file name must end "
                f"with one of {', '.join(SAM_CHECKPOINTS)}."
            )

        predict_kwargs.setdefault("conf", DEFAULT_SAM_CONF)
        predict_kwargs.setdefault("imgsz", 1024)
        predict_kwargs["model"] = checkpoint
        predict_kwargs["device"] = device
        predict_kwargs["task"] = "segment"
        predict_kwargs["mode"] = "predict"
        predict_kwargs["verbose"] = False
        predict_kwargs["save"] = False

        self.predict_kwargs = dict(predict_kwargs)
        self.predict_kwargs["vlm_model"] = self.vlm_model

        predictor_cls = SAM2Predictor if checkpoint.endswith(SAM2_CHECKPOINTS) else SAMPredictor
        self.predictor = predictor_cls(overrides=predict_kwargs)

    ## Detection #######################################################################################################

    @staticmethod
    def _encode(image: np.ndarray) -> Tuple[bytes, float]:
        """Encode an RGB image as a JPEG small enough for the API.

        Parameters
        ----------
        image : numpy.ndarray
            RGB image with shape ``(H, W, 3)``.

        Returns
        -------
        data : bytes
            The JPEG file.
        scale : float
            Size of the encoded image relative to the input, ``1.0`` unless it had
            to be shrunk. Boxes come back in the encoded image's pixels.
        """
        pil = Image.fromarray(image).convert("RGB")
        scale = 1.0
        while True:
            sent = (
                pil
                if scale == 1.0
                else pil.resize(
                    (max(1, round(pil.width * scale)), max(1, round(pil.height * scale))),
                    Image.Resampling.LANCZOS,
                )
            )
            buffer = io.BytesIO()
            sent.save(buffer, format="JPEG", quality=95)
            data = buffer.getvalue()
            if len(data) <= MAX_UPLOAD_BYTES or scale < 0.1:
                return data, scale
            scale *= 0.75

    def _request(self, data: bytes, concepts: List[str]) -> Dict[str, Any]:
        """Send one image to the predict endpoint, retrying transient failures.

        Parameters
        ----------
        data : bytes
            JPEG file.
        concepts : list[str]
            Class names to detect.

        Returns
        -------
        dict
            The decoded JSON answer.

        Raises
        ------
        RuntimeError
            If every attempt failed.
        """
        form = {"model": self.vlm_model, "classes": concepts}
        error: Optional[str] = None

        for attempt in range(1, self.max_retry + 1):
            start = time.time()
            try:
                response = self._session.post(
                    self.endpoint,
                    data=form,
                    files={"file": ("image.jpg", data, "image/jpeg")},
                    timeout=self.timeout,
                )
            except requests.RequestException as exc:
                error = f"{type(exc).__name__}: {exc}"
                logger.warning(f"VLM1 request failed (attempt {attempt}/{self.max_retry}): {error}")
                time.sleep(2**attempt)
                continue

            logger.debug(
                f"VLM1 answered {response.status_code} in {time.time() - start:.2f}s "
                f"(attempt {attempt}/{self.max_retry})"
            )
            if response.ok:
                return response.json()

            error = f"HTTP {response.status_code}: {response.text[:500]}"
            if response.status_code not in RETRY_STATUS:
                break
            wait = response.headers.get("Retry-After")
            logger.warning(f"VLM1 request failed (attempt {attempt}/{self.max_retry}): {error}")
            time.sleep(float(wait) if wait and wait.isdigit() else 2**attempt)

        raise RuntimeError(f"VLM1 request to {self.endpoint} failed: {error}")

    @staticmethod
    def _results(answer: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Return the detections of an API answer.

        The documentation shows the detections both at the top level and under
        ``images[0]``, so both are accepted.

        Parameters
        ----------
        answer : dict
            The decoded JSON answer.

        Returns
        -------
        list[dict]
            One entry per detection.
        """
        if isinstance(answer.get("images"), list) and answer["images"]:
            return list(answer["images"][0].get("results") or [])
        return list(answer.get("results") or [])

    def detect(
        self, image: np.ndarray, concepts: Sequence[str]
    ) -> Tuple[List[List[float]], List[str], List[Optional[float]]]:
        """Ask VLM1 for every instance of each concept.

        Parameters
        ----------
        image : numpy.ndarray
            RGB image with shape ``(H, W, 3)``.
        concepts : sequence of str
            Class names to detect.

        Returns
        -------
        boxes : list[list[float]]
            One box per detection as ``[x1, y1, x2, y2]`` in input-image pixels.
        labels : list[str]
            The concept of each detection.
        scores : list[float or None]
            The confidence of each detection, None when the API gave none.
        """
        concepts = list(dict.fromkeys(concepts))
        if len(concepts) > MAX_CLASSES:
            logger.warning(f"VLM1 takes at most {MAX_CLASSES} classes; dropping the rest.")
            concepts = concepts[:MAX_CLASSES]

        data, scale = self._encode(image)
        answer = self._request(data, concepts)
        self.last_response = answer

        height, width = image.shape[:2]
        boxes: List[List[float]] = []
        labels: List[str] = []
        scores: List[Optional[float]] = []

        for result in self._results(answer):
            box = result.get("box") or {}
            try:
                x1, y1, x2, y2 = (float(box[k]) / scale for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                logger.warning(f"Skipping a VLM1 detection without a usable box: {result}")
                continue

            x1, x2 = max(0.0, min(x1, x2)), min(float(width), max(x1, x2))
            y1, y2 = max(0.0, min(y1, y2)), min(float(height), max(y1, y2))
            if x2 - x1 < 1 or y2 - y1 < 1:
                continue

            score = result.get("confidence")
            score = None if score is None else float(score)
            if (
                self.min_confidence is not None
                and score is not None
                and score < self.min_confidence
            ):
                continue

            # `name` should be the phrase itself; `class` indexes the phrases sent.
            label = result.get("name")
            if (
                not label
                and isinstance(result.get("class"), int)
                and result["class"] < len(concepts)
            ):
                label = concepts[result["class"]]

            boxes.append([x1, y1, x2, y2])
            labels.append(str(label or "object"))
            scores.append(score)

        logger.info(f"VLM1 found {len(boxes)} instances of {len(concepts)} concepts")
        return boxes, labels, scores

    ## ConceptSegmentationModel hook ###################################################################################

    def _infer(
        self, image: np.ndarray, concepts: List[str]
    ) -> Tuple[np.ndarray, List[List[int]], List[str]]:
        """Detect the concepts with VLM1, then turn each box into a SAM mask.

        Parameters
        ----------
        image : numpy.ndarray
            RGB image with shape ``(H, W, 3)``.
        concepts : list[str]
            Noun phrases to look for.

        Returns
        -------
        masks : numpy.ndarray
            Boolean masks with shape ``(N, H, W)``; empty when nothing was found.
        bboxes : list[list[int]]
            One box per mask as ``[x_min, y_min, width, height]``, the detector's
            box rather than the mask's extent.
        labels : list[str]
            The concept each mask was found by.
        """
        empty = (np.zeros((0, *image.shape[:2]), dtype=bool), [], [])

        boxes, labels, _ = self.detect(image, concepts)
        if not boxes:
            return empty

        # Ultralytics takes numpy sources as BGR; see SAM3Model._infer.
        self.predictor.set_image(np.ascontiguousarray(image[..., ::-1]))
        result: Any = self.predictor(bboxes=boxes)[0]
        self.predictor.reset_image()

        if result.masks is None or len(result.boxes) == 0:
            return empty

        # SAM drops masks scored under `conf`; `cls` is the index of the prompt box
        # each surviving mask came from, which keeps masks and labels paired.
        masks = result.masks.data.cpu().numpy().astype(bool)
        kept = result.boxes.cls.cpu().numpy().astype(int)

        out_masks, out_boxes, out_labels = [], [], []
        for mask, i in zip(masks, kept):
            if not mask.any():
                continue
            x1, y1, x2, y2 = boxes[i]
            out_masks.append(mask)
            out_boxes.append([int(x1), int(y1), int(round(x2 - x1)), int(round(y2 - y1))])
            out_labels.append(labels[i])

        if len(out_masks) < len(boxes):
            logger.debug(f"SAM kept {len(out_masks)} of {len(boxes)} VLM1 boxes")
        if not out_masks:
            return empty
        return np.array(out_masks), out_boxes, out_labels

    def close(self) -> None:
        """Release the HTTP session and the VLM connection."""
        self._session.close()
        super().close()
