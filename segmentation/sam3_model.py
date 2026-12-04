"""SAM 3 concept segmentation for the pipeline.

SAM 3 is not driven the way SAM 1, SAM 2 and FastSAM are. Those three are asked
to segment *everything* and hand back an unlabelled pile of masks, which
``SAMModel`` and ``FastSAMModel`` then filter down to plausible objects with
area, border and containment heuristics. SAM 3 is asked for *concepts*: it takes
short noun phrases and returns every instance matching each one, already
attributed to the phrase that found it.

That inverts the pipeline. The heuristics exist to compensate for masks having no
semantics, so most of them have nothing left to do here; what matters instead is
the quality of the phrases. The work comes in two halves:

1. A VLM is shown the scene and asked for the things in it, as phrases SAM 3 can
   ground. That is :class:`scene_understanding.inventory.ConceptInventory`, which
   owns the prompt and the phrasing examples.
2. Those phrases are passed to Ultralytics' ``SAM3SemanticPredictor``, and the
   masks come back labelled with the concept that produced them. That is this
   class, which takes the inventory as its first argument.

Both halves, and everything around them (cache, merging, crops, viewer), are
shared with :class:`segmentation.vlm1_model.VLM1Model` through
:class:`segmentation.concept_model.ConceptSegmentationModel`. This module only
holds what is specific to SAM 3: the checkpoint check, the predictor and its
defaults, and the call that grounds the phrases.

The labels are the point: :meth:`SAM3Model.segment` returns them alongside the
masks, so the annotator downstream no longer has to work out *what* each crop is
and can spend its call on describing it instead.

The debug dumps and the HTML viewer live in :mod:`segmentation.sam3_report`.

Requires ``ultralytics >= 8.3.237`` and the gated ``sam3.pt`` checkpoint; see
``scripts/install_models.py`` for how to obtain it.
"""

from typing import Any, Dict, List, Tuple

import numpy as np
from ultralytics.models.sam import SAM3SemanticPredictor

from segmentation.concept_model import ConceptSegmentationModel

# The only checkpoint SAM 3 ships. Kept as a tuple for symmetry with
# `SAM_CHECKPOINTS` and `FASTSAM_CHECKPOINTS`, and because the check below is a
# suffix match, so a local path such as "models/sam/sam3.pt" works too.
SAM3_CHECKPOINTS = ("sam3.pt",)

# Detection score below which an instance is dropped. SAM 3 answers every phrase
# it is given, including phrases for things that are not in the scene, so this is
# the knob that decides how readily it hallucinates one.
DEFAULT_CONF = 0.25

# SAM 3's own default is 1008; the pipeline's frames are 1920x1080.
DEFAULT_IMGSZ = 1024

# Half precision by default: the checkpoint is ~3.2 GB in fp32, which is a large
# share of a single GPU next to the VLM and the rest of the pipeline.
DEFAULT_QUANTIZE = 16

# NMS IoU threshold. Far below the Ultralytics default of 0.7, because the masks
# that need suppressing here overlap partially rather than nearly exactly: a
# concept naming a part matches the part *and* the whole it sits in. Note this
# only works alongside phrases specific enough to name one structure each; with a
# broad phrase like "lego block" it would also merge genuinely separate bricks
# whose boxes happen to touch.
DEFAULT_IOU = 0.1


class SAM3Model(ConceptSegmentationModel):
    """Segment a scene by concept with SAM 3, using a VLM to name the concepts.

    ::

        inventory = ConceptInventory(llm, task="pick up the wrench")
        model = SAM3Model(inventory, "models/sam/sam3.pt")
        masks, bboxes, labels = model.segment(image)

    The constructor is :class:`ConceptSegmentationModel`'s. ``checkpoint`` is
    either ``"sam3.pt"`` or a path to a local file whose name ends with it. Unlike
    the SAM 2 and FastSAM checkpoints this one is gated and is never downloaded
    automatically; run ``scripts/install_models.py sam3`` to fetch it. Extra
    keyword arguments override the predictor, e.g. ``conf``, ``iou`` or
    ``imgsz``; see ``ultralytics.models.sam.SAM3SemanticPredictor``.

    Requires ``ultralytics >= 8.3.237``.
    """

    def _load(self, checkpoint: str, device: str, predict_kwargs: Dict[str, Any]) -> None:
        """Check the checkpoint and build the predictor that turns concepts into masks.

        Parameters
        ----------
        checkpoint : str
            Checkpoint to load.
        device : str
            Device used for inference.
        predict_kwargs : dict
            Overrides for the Ultralytics predictor, completed with the defaults here.

        Raises
        ------
        ValueError
            If ``checkpoint`` is not a SAM 3 checkpoint.
        """
        if not checkpoint.endswith(SAM3_CHECKPOINTS):
            raise ValueError(
                f"Unsupported SAM 3 checkpoint {checkpoint!r}. The file name must end with one of "
                f"{', '.join(SAM3_CHECKPOINTS)}. For SAM 1 and SAM 2 use SAMModel, for FastSAM "
                "use FastSAMModel."
            )

        predict_kwargs.setdefault("conf", DEFAULT_CONF)
        predict_kwargs.setdefault("iou", DEFAULT_IOU)
        predict_kwargs.setdefault("imgsz", DEFAULT_IMGSZ)
        predict_kwargs.setdefault("quantize", DEFAULT_QUANTIZE)
        predict_kwargs["model"] = checkpoint
        predict_kwargs["device"] = device
        predict_kwargs["task"] = "segment"
        predict_kwargs["mode"] = "predict"
        predict_kwargs["verbose"] = False
        # Ultralytics otherwise writes annotated copies to runs/ on every call.
        predict_kwargs["save"] = False

        self.predict_kwargs = dict(predict_kwargs)
        self.predictor = SAM3SemanticPredictor(overrides=predict_kwargs)

    def _infer(
        self, image: np.ndarray, concepts: List[str]
    ) -> Tuple[np.ndarray, List[List[int]], List[str]]:
        """Run SAM 3 over an image for a list of concepts, with no post-processing.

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
            One box per mask as ``[x_min, y_min, width, height]``.
        labels : list[str]
            The concept each mask was found by.
        """
        # Ultralytics assumes a numpy source is BGR (its preprocess step flips
        # the channels back before normalisation), while the rest of this file
        # works in RGB. Handing it RGB feeds the network channel-swapped images.
        bgr = np.ascontiguousarray(image[..., ::-1])

        # Typed as Any because Ultralytics' annotations do not match runtime here:
        # `masks.data` is a torch.Tensor despite being annotated as an ndarray.
        self.predictor.set_image(bgr)
        result: Any = self.predictor(text=list(concepts))[0]

        if result.masks is None or len(result.boxes) == 0:
            return np.zeros((0, *image.shape[:2]), dtype=bool), [], []

        masks = result.masks.data.cpu().numpy().astype(bool)

        # Ultralytics reports boxes as xyxy; `boxes.xywh` is centre-based, while
        # the rest of the pipeline (GPT annotator, evaluation) expects the corner
        # based [x_min, y_min, width, height].
        xyxy = result.boxes.xyxy.cpu().numpy()
        bboxes = [
            [int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min)]
            for x_min, y_min, x_max, y_max in xyxy
        ]

        # `boxes.cls` indexes the list of phrases the predictor was given, which
        # it also exposes as `names`. Going through `names` rather than through
        # `concepts` keeps the labels right if Ultralytics ever reorders them.
        names = result.names
        classes = result.boxes.cls.cpu().numpy().astype(int)
        labels = [
            str(names[int(c)] if isinstance(names, (list, tuple)) else names.get(int(c), c))
            for c in classes
        ]

        return masks, bboxes, labels
