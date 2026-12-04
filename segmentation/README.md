# Segmentation

First stage of the pipeline: turns each RGB frame into per-object masks, crops and boxes.
`pipeline/segment.py` runs it, and the model is chosen by a YAML file in [conf/](conf/):

```bash
python3 -m pipeline.segment --input-dir dataset/rgb --output-dir output \
    --segmenter-config segmentation/conf/sam21-l.yaml
```

| backend | class | how it finds objects | configs |
|---------|-------|----------------------|---------|
| SAM 1, MobileSAM, SAM 2, SAM 2.1 | [`SAMModel`](#sammodel) | segments everything, then filters by area and overlap | `sam1-*.yaml`, `mobile-sam.yaml`, `sam21-l.yaml` |
| FastSAM | [`FastSAMModel`](#fastsammodel) | one YOLOv8-seg pass, then filters | `fastsam-s.yaml` |
| SAM 3 | [`SAM3Model`](#sam-3) | a VLM names the objects, SAM 3 segments those phrases | `sam3.yaml` |
| Ultralytics VLM1 + SAM | [`VLM1Model`](#vlm1) | a VLM names the objects, hosted VLM1 boxes them, SAM masks each box | `vlm1-2b.yaml`, `vlm1-4b.yaml` |

The checkpoints are downloaded with `scripts/install_models.py` (see
[scripts/](../scripts/README.md#model-checkpoints)). SAM 3 is gated on Hugging Face and
VLM1 needs an Ultralytics API key; see [Getting the weights](#getting-the-weights) and
[VLM1](#vlm1).

- [Interface](#interface)
- [Segmentation configuration](#segmentation-configuration)
- [SAMModel](#sammodel)
  - [SAM 1](#sam-1)
  - [SAM 2 and SAM 2.1](#sam-2-and-sam-21)
- [FastSAMModel](#fastsammodel)
- [SAM 3](#sam-3)
  - [Getting the weights](#getting-the-weights)
- [VLM1](#vlm1)

## Interface

Every segmentation model implements `SegmentationModel`
([segmentation/segmentation.py](segmentation.py)), which is two calls:
`obtain_bg` returns the background-masked frame plus its binary mask, and `individual_mask`
returns one cropped RGB image and bounding box per object. `pipeline/segment.py` calls them in
that order, so the models are interchangeable from the pipeline's point of view.

The concept backends, `SAM3Model` and `VLM1Model`, also implement them, but their real
interface is `segment`, which additionally returns the concept each mask was found by — see
[SAM 3](#sam-3) and [VLM1](#vlm1).

## Segmentation configuration

Which model runs, and everything that decides what it produces, comes from a YAML file in
[segmentation/conf/](conf/), the way `llm_interface/conf/` selects an LLM. Swapping model
means pointing `--segmenter-config` at another file:

```bash
python3 -m pipeline.segment --segmenter-config segmentation/conf/fastsam-s.yaml
```

| key | meaning |
|-----|---------|
| `MODEL` | `sam`, `fastsam`, `sam3` or `vlm1`. Inferred from `CHECKPOINT` when absent, except for `vlm1` |
| `CHECKPOINT` | Path of the weights |
| `SEGMENTATION_CONFIG` | Forwarded to the backend as-is: `points_stride` for SAM, `conf`/`iou`/`imgsz` for FastSAM and SAM 3 |
| `FILTERS` | The thresholds deciding which masks are kept |

SAM 3 and VLM1 read three more, since a VLM names the concepts they segment:
`LLM_CONFIG_FILE`, `EXAMPLES_FILE` and `MERGE_GAP` (plus optional `TASK` and `CONCEPTS`).
VLM1 also reads the API settings listed in [VLM1](#vlm1).

`FILTERS` is the block that matters most. The area windows and IoU cuts that decide which of
the masks a model produced survive used to be literals inside
[segmentation/sam_model.py](sam_model.py) and constants in
[segmentation/fastsam_model.py](fastsam_model.py); they are now per-backend
defaults (`SAMModel.DEFAULT_FILTERS`, `FastSAMModel.DEFAULT_FILTERS`) that a configuration
overrides. Every key is optional, and a key a backend does not declare is an error rather
than a value silently ignored — a misspelt threshold would otherwise be recorded as
configured while changing nothing.

```yaml
# segmentation/conf/sam21-l.yaml
MODEL: "sam"
CHECKPOINT: "models/sam/sam2.1_l.pt"

SEGMENTATION_CONFIG:
  points_stride: 12

FILTERS:
  background_min_area_pct: 15.0     # a mask this large is scenery, not an object
  object_min_area_pct: 0.35         # an object covers either this band...
  object_max_area_pct: 6.5
  object_large_area_pct: 10.0       # ...or more than this: the arm spans the frame
  object_min_bg_iou: 0.02           # how much of it lies in the kept region
  overlap_iou_threshold: 0.01       # above this, the smaller of two masks is dropped
```

Every run writes `segmentation_config.yaml` into its `output_segmentation/` directory: the
values actually used, read back from the built model, so the defaults neither the file nor
the command line set are in it too. Nothing reads that file back — it is there so two runs
can be told apart. `pipeline/annotate.py` and `pipeline/estimate_depth.py` write the same kind of record,
as `annotation_config.yaml` and `depth_config.yaml`, next to the JSON they produce.

## SAMModel

[`SAMModel`](sam_model.py) drives SAM 1 and SAM 2 through
[Ultralytics](https://docs.ultralytics.com/models/sam/), which picks the architecture from
the **checkpoint file name**. The name must therefore end with one of the names in
`SAM_CHECKPOINTS` ([segmentation/sam_model.py](sam_model.py)); `SAMModel`
rejects anything else with an explanatory error. The path in front of it is free.

The same class drives both generations — the checkpoint name also selects the matching
Ultralytics predictor, so there is no separate SAM 2 class to import:

```python
sam = SAMModel("models/sam/sam_b.pt", save_dir=..., device="cuda")     # SAM 1
sam = SAMModel("models/sam/sam2.1_l.pt", save_dir=..., device="cuda")  # SAM 2.1
```

### SAM 1

Docs: [SAM](https://docs.ultralytics.com/models/sam/),
[MobileSAM](https://docs.ultralytics.com/models/mobile-sam/).

| model             | key / file             | size     | downloaded from |
|-------------------|------------------------|----------|-----------------|
| ViT-H             | `sam_h.pt`             | ~2.4 GB  | [Meta](https://github.com/facebookresearch/segment-anything) |
| ViT-L              | `sam_l.pt`            | ~1.2 GB  | [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
| ViT-B             | `sam_b.pt`             | ~360 MB  | [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
| MobileSAM         | `mobile_sam.pt`        | ~39 MB   | [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |

ViT-H is the exception — Ultralytics publishes no `sam_h.pt` in any release, so the script
takes Meta's original checkpoint and saves it under that name. The weights are unchanged:
`.pth` and `.pt` are both `torch.save` archives, and the extension is only a naming
convention.

### SAM 2 and SAM 2.1

Docs: [SAM 2](https://docs.ultralytics.com/models/sam-2/). Same four sizes in both
generations, all from
[Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0). SAM 2.1 is the
later release of the same architecture and is preferred; SAM 2 is kept so older runs stay
reproducible.

| variant | SAM 2       | SAM 2.1       | size    |
|---------|-------------|---------------|---------|
| tiny    | `sam2_t.pt` | `sam2.1_t.pt` | ~75 MB  |
| small   | `sam2_s.pt` | `sam2.1_s.pt` | ~88 MB  |
| base+   | `sam2_b.pt` | `sam2.1_b.pt` | ~154 MB |
| large   | `sam2_l.pt` | `sam2.1_l.pt` | ~428 MB |

> **Heads-up before switching models.** The area and IoU thresholds in `individual_mask`
> were tuned against SAM 1 ViT-H. On the same tabletop frame, SAM 2.1 and MobileSAM return
> far fewer, much coarser masks (whole table regions rather than objects), so swapping the
> checkpoint alone will change the pipeline output noticeably. Run with `--debug-masks`
> (see [Useful Commands](../pipeline/README.md)) and re-check those thresholds first.

## FastSAMModel

Docs: [FastSAM](https://docs.ultralytics.com/models/fast-sam/).

| variant | file             | size    | downloaded from |
|---------|------------------|---------|-----------------|
| s       | `FastSAM-s.pt`   | ~23 MB  | [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |
| x       | `FastSAM-x.pt`   | ~138 MB | [Ultralytics](https://github.com/ultralytics/assets/releases/tag/v8.4.0) |

FastSAM is not a SAM architecture: it is a YOLOv8-seg model that produces all its masks in
one forward pass, driven by Ultralytics' `FastSAMPredictor` rather than the SAM predictor.
Since it has no "segment everything" mode, and `build_sam` does not recognise its
checkpoints, FastSAM has its own class instead, with the same interface:

```python
from segmentation.fastsam_model import FastSAMModel

sam = FastSAMModel("models/fastsam/FastSAM-s.pt", save_dir=..., device="cuda")
```

`FastSAMModel` implements `SegmentationModel` directly so its thresholds can move
independently. They are module constants at the top of
[segmentation/fastsam_model.py](fastsam_model.py). FastSAM has no
`points_stride`; use `conf`, `iou` and `imgsz` instead.

> **`obtain_bg` works differently here, by necessity.** FastSAM is a *thing* detector: it
> proposes object instances and never emits "stuff" regions like walls or tables. So
> SAM's rule — background is the *biggest* masks — finds nothing at any threshold. FastSAM
> instead takes the background to be the **complement of every mask**, which is exactly
> right for a model that only masks objects, and needs no threshold to tune.

## SAM 3

Docs: [SAM 3](https://docs.ultralytics.com/models/sam-3/). Weights:
[facebook/sam3](https://huggingface.co/facebook/sam3).

| model | key / file | size    | downloaded from        |
|-------|------------|---------|------------------------|
| SAM 3 | `sam3.pt`  | ~3.2 GB | [Meta](https://huggingface.co/facebook/sam3), **gated** (see below) |

SAM 3 is not a drop-in replacement for the others, and it does not go through `SAMModel`.
The models above are asked to segment *everything* and hand back an unlabelled pile of
masks that `individual_mask` then filters down with area, border and IoU heuristics. SAM 3
is asked for **concepts**: it takes short noun phrases and returns every region matching
each one, already labelled with the phrase that found it. It has its own class,
[segmentation/sam3_model.py](sam3_model.py), which drives Ultralytics'
`SAM3SemanticPredictor`. Like [VLM1](#vlm1) it builds on `ConceptSegmentationModel`
([segmentation/concept_model.py](concept_model.py)) and takes a `ConceptInventory`
([scene_understanding/inventory.py](../scene_understanding/inventory.py)) in its constructor —
the inventory shows the scene to a VLM, which decides what the phrases should be:

```python
from llm_interface.llm_factory import create_llm
from scene_understanding.inventory import ConceptInventory
from segmentation.sam3_model import SAM3Model

inventory = ConceptInventory(create_llm("llm_interface/conf/azure_gpt52.yaml"))
sam = SAM3Model(inventory, "models/sam/sam3.pt", save_dir=..., device="cuda")
masks, bboxes, labels = sam.segment(image)   # labels[i] is the concept that found masks[i]
```

`obtain_bg` and `individual_mask` still work, so `pipeline/segment.py` runs unchanged, but they throw
the labels away — `segment` is the real interface. SAM 3 needs **`ultralytics >= 8.4.114`**;
the feature landed in 8.3.237, but `SAM3SemanticPredictor` crashed on every call until
8.4.114. `requirements.txt` pins the working floor.

### Getting the weights

Meta distributes `sam3.pt` only through a **gated** Hugging Face repository, so Ultralytics
cannot fetch it on first use the way it fetches the SAM 2 and FastSAM checkpoints. Three
one-off steps:

1. **Request access.** Sign in to [huggingface.co](https://huggingface.co), open
   [facebook/sam3](https://huggingface.co/facebook/sam3), accept the conditions, and wait
   until the account can access the repository.
2. **Create a token.** Once approved, go to
   [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens) and create a
   token with permission to read gated repositories.
3. **Make the token available**, either by logging in once, which stores it in
   `~/.cache/huggingface/token`:

   ```bash
   hf auth login
   ```

   or by putting it in the project's `.env` as `HF_TOKEN` (see
   [Configure the `.env` file](../README.md#configure-the-env-file)).

Then download it like any other checkpoint:

```bash
python3 scripts/install_models.py sam3
```

The installer looks for `HF_TOKEN` (or `HUGGING_FACE_HUB_TOKEN`) in the environment and in
`.env` first, then falls back to a stored `hf auth login`, so a machine that is already
logged in needs no further setup. It distinguishes the two failures: no token at all, and a
token whose account was never granted access. As noted above, `--all` skips SAM 3 when no
token is present.

> **Concept phrasing decides the mask quality**, far more than any SAM 3 setting. A phrase
> has to settle *what counts as one thing*: `"lego block"` matches a single brick, a stack
> of two, and the whole tower they form, and SAM 3 returns all of those, nested. Naming the
> assembly instead — `"tall green tower"`, `"long blue object"` — lowers the number of masks
> in the same frame. The prompt that steers the VLM lives in
> [scene_understanding/inventory.py](../scene_understanding/inventory.py), and the good/bad
> phrasing examples it injects are in
> [scene_understanding/conf/concept_prompts.yaml](../scene_understanding/conf/concept_prompts.yaml).
>
> As a safety net, `ConceptSegmentationModel` (so both SAM 3 and VLM1) merges masks that
> share a concept and touch, which puts a row of bricks returned brick-by-brick back
> together. Tune it with `merge_gap` (measured in pixels, `0` disables the functionality).

## VLM1

Docs: [Ultralytics VLM1 2B](https://platform.ultralytics.com/models/vlm-2b),
[Platform API](https://docs.ultralytics.com/platform/api/).

| model | `VLM_MODEL` | runs on | config |
|-------|-------------|---------|--------|
| Ultralytics VLM1 2B | `vlm-2b` | Ultralytics' servers | [segmentation/conf/vlm1-2b.yaml](conf/vlm1-2b.yaml) |
| Ultralytics VLM1 4B | `vlm-4b` | Ultralytics' servers | [segmentation/conf/vlm1-4b.yaml](conf/vlm1-4b.yaml) |

`VLM1Model` ([segmentation/vlm1_model.py](vlm1_model.py)) is SAM 3's sibling: the
same `ConceptInventory` names the things in the scene, but the phrases are grounded in two
steps instead of one. VLM1, a hosted open-vocabulary detector, gets the frame and the phrases
as class names and returns one labelled box per instance. Each box then goes to SAM 1 or
SAM 2 as a box prompt, which turns it into a mask. VLM1 returns boxes only: no masks, no
descriptions, no confidence scores.

```python
from segmentation.vlm1_model import VLM1Model

sam = VLM1Model(inventory, "models/sam/sam2.1_l.pt", vlm_model="vlm-2b", device="cuda")
masks, bboxes, labels = sam.segment(image)   # same contract as SAM3Model.segment
```

Both classes inherit from `ConceptSegmentationModel`
([segmentation/concept_model.py](concept_model.py)), which holds everything
except the grounding step: the inventory call, the merging of touching regions, the cache,
the crops, `obtain_bg`/`individual_mask` and the `--view-masks` viewer. A subclass implements
two methods, `_load` (check the checkpoint and build the predictor) and `_infer` (phrases in,
masks, boxes and labels out).

VLM1 needs an Ultralytics Platform API key (Settings > API Keys on
[platform.ultralytics.com](https://platform.ultralytics.com)), stored in `.env` as
`ULTRALYTICS_API_KEY`; see [Configure the `.env` file](../README.md#configure-the-env-file). The
configuration reads these keys on top of the SAM 3 ones:

| key | meaning |
|-----|---------|
| `CHECKPOINT` | A SAM 1 or SAM 2 checkpoint, used to turn boxes into masks. `MODEL: "vlm1"` is required, since the checkpoint name alone selects `SAMModel` |
| `VLM_MODEL` | `vlm-2b` (faster) or `vlm-4b` (slightly more accurate) |
| `API_KEY_NAME` | Environment variable holding the key. Default `ULTRALYTICS_API_KEY` |
| `ENDPOINT`, `TIMEOUT`, `MAX_RETRY` | Where and how patiently to call the API |
| `MIN_CONFIDENCE` | Drops detections scored below it; has no effect while the API returns no scores |
| `SEGMENTATION_CONFIG` | Forwarded to the SAM box predictor. `conf: 0.0` keeps a mask for every box |

To try it on a single frame, put the frame in its own folder (the stage reads directories)
and open the viewer:

```bash
mkdir -p one_image && cp dataset/rgb/rgb_dataset_20.png one_image/
python3 -m pipeline.segment --input-dir one_image --output-dir output_vlm1_test \
    --segmenter-config segmentation/conf/vlm1-2b.yaml --view-masks   # add --device cpu without CUDA
```

> **Every frame is uploaded to `api.ultralytics.com`.** VLM1 has no downloadable weights
> and cannot run offline. The API caps a request at 4.5 MB, so `VLM1Model` sends frames as
> JPEG and shrinks them if needed, and allows 100 requests per minute per account; a `429`
> or `503` is retried. VLM1 is free on the Platform for a limited time.
>
> VLM1 can return the same region twice under two phrases, for example a card as both
> `"box"` and `"lego brick"`. SAM 3's NMS removes such pairs, while `VLM1Model` currently
> keeps both, so check the viewer when comparing the two.

