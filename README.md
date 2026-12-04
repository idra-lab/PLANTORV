<p align='center'>
<a href="https://www.python.org/" target="_blank">
    <img src="https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54" target="_blank" />
</a>
<a href="https://pytorch.org/" target="_blank">
    <img src="https://img.shields.io/badge/pytorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" target="_blank" />
</a>
<a href="https://huggingface.co/" target="_blank">
    <img src="https://img.shields.io/badge/huggingface-FB8C00?style=for-the-badge&logo=huggingface&logoColor=white" target="_blank" />
</a>
<a href="https://www.ultralytics.com/" target="_blank">
    <img src="https://img.shields.io/badge/ultralytics-FF6C37?style=for-the-badge&logo=ultralytics&logoColor=white" target="_blank" />
</a>
</p>

<p align='center'>
    <h1 align="center">PLanning with Natural language for Task-Oriented Robots with Vision (PLANTORV)</h1>
</p>

Pipeline for segmenting tabletop RGB-D scenes (Femto Mega camera), labeling detected
objects with either a remote vision LLM or local Describe Anything model, projecting depth
coordinates, and evaluating results against ArUco marker annotations.

PLANTORV is the vision component of [PLANTOR](https://github.com/icosac/plantor_tp)
([paper](https://arxiv.org/abs/2502.19135)), a framework that turns natural-language task
descriptions into executable multi-robot plans. PLANTORV supplies the objects in the scene
that PLANTOR plans against; see [PLANTOR integration](#plantor-integration).

The pipeline is four stages, each with its own section below:

| stage | what it does | section |
|-------|--------------|---------|
| Segmentation | turns a frame into per-object masks and crops | [Segmentation](#segmentation) |
| Scene Understanding | gives each segmented object a tag and a description | [Scene Understanding](#scene-understanding) |
| Depth estimation | attaches a 3D position to each object | [Depth estimation](#depth-estimation) |
| Evaluation | scores the result against ArUco ground truth | [Useful Commands](#useful-commands) |

The default segmentation models are geometric and do not use an LLM. SAM 3 and VLM1
optionally use the backend-agnostic [LLM Backbone](#llm-backbone) to name concepts before
segmentation; the remote scene annotator uses the same layer.

----

## Table of Contents

- [Table of Contents](#table-of-contents)
- [Requirements](#requirements)
- [Setup](#setup)
  - [Install dependencies](#install-dependencies)
    - [Why there are two environments](#why-there-are-two-environments)
  - [Install model checkpoints](#install-model-checkpoints)
  - [Configure the `.env` file](#configure-the-env-file)
- [Code Structure](#code-structure)
- [LLM Backbone](#llm-backbone)
    - [Which backends accept images](#which-backends-accept-images)
- [Segmentation](#segmentation)
  - [Segmentation configuration](#segmentation-configuration)
  - [Install script](#install-script)
  - [SAMModel](#sammodel)
    - [SAM 1](#sam-1)
    - [SAM 2 and SAM 2.1](#sam-2-and-sam-21)
  - [FastSAMModel](#fastsammodel)
  - [SAM 3](#sam-3)
    - [Getting the weights](#getting-the-weights)
  - [VLM1](#vlm1)
- [Scene Understanding](#scene-understanding)
  - [Remote vision LLM](#remote-vision-llm)
  - [Local Describe Anything](#local-describe-anything)
- [Depth estimation](#depth-estimation)
  - [The 3D point](#the-3d-point)
  - [World-frame coordinates](#world-frame-coordinates)
- [PLANTOR integration](#plantor-integration)
- [Useful Commands](#useful-commands)
  - [Main pipelines](#main-pipelines)
  - [Depth utilities](#depth-utilities)
    - [Monocular Depth Anything 3](#monocular-depth-anything-3)
  - [Point-cloud utilities](#point-cloud-utilities)
    - [Point-cloud semantic segmentation](#point-cloud-semantic-segmentation)
- [Citing](#citing)
  - [BibTeX](#bibtex)
  - [APA](#apa)
- [Development](#development)
  - [Tool configuration](#tool-configuration)



## Requirements

- Python 3.10, 3.11, or 3.12
- An NVIDIA GPU with CUDA is the default. The remote-LLM pipeline supports
  `--device cpu`, but DAM generation and PointTransformer inference require CUDA.
- For `pipeline/annotate.py --annotator gpt`: an Azure OpenAI resource with a vision-capable chat
  deployment, or another image-capable backend from [LLM Backbone](#llm-backbone)
- For `pipeline/annotate.py --annotator dam`: the local DAM-3B checkpoint (no remote LLM
  credentials needed)
- For SAM 3 only: a Hugging Face account with approved access to the gated weights (see
  [Getting the weights](#getting-the-weights))
- For VLM1 only: an Ultralytics Platform API key and network access to
  `api.ultralytics.com` (see [VLM1](#vlm1))

## Setup

### Install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
make install
```

For development, use `install-dev` instead. It adds the linting/type-checking tools
and enables the git hook in one step:

```bash
make install-dev
```

The targets run:

| target | runs |
| --- | --- |
| `make install` | upgrade pip, then `pip install -r requirements.txt` |
| `make install-dev` | `make install`, then `pip install -e ".[dev]"` and `pre-commit install` |
| `make install-o3dml` | create `.venv-o3dml` and install `requirements-o3dml.txt` into it |

The editable package metadata does not declare the runtime dependency stack, so
`pip install -e .` by itself is not a replacement for `make install`.

#### Why there are two environments

Everything runs in `.venv` except the learned point-cloud models. Those need a second
environment, and the reason is a pin that cannot be reconciled:

| | needs |
| --- | --- |
| SAM 3 (through Ultralytics, which imports `torch.nn.attention`) | torch >= 2.3 |
| transformers 5, for the local image-capable models | torch >= 2.5 |
| `open3d.ml.torch`, which ships precompiled PyTorch ops | torch 2.2.* exactly |

Open3D 0.19 is the newest release and is built against torch 2.2.2; it raises
`Version mismatch: Open3D needs PyTorch version 2.2.*` on anything else. No Open3D
built against a newer torch exists, so one environment cannot satisfy both. `.venv`
therefore holds torch 2.5.1 and everything else, and `.venv-o3dml` freezes torch 2.2.2
for the point-cloud work:

```bash
make install-o3dml
.venv-o3dml/bin/python -m scripts.pointcloud.segment_pcd --model randlanet ...
.venv-o3dml/bin/python -m scripts.pointcloud.cluster_pcd ...
```

Open3D is not installed in `.venv` at all, so both point-cloud scripts live there. The
`mapping` package resolves its Open3D-backed helpers lazily, so the pipeline stages, the
depth estimators and the evaluation all import and run without it.

### Install model checkpoints

Checkpoints are downloaded by `scripts/install_models.py` into `models/`. The default
segmentation configuration uses SAM 2.1 large; SAM 1 ViT-L is the other common choice:

```bash
python3 scripts/install_models.py sam_l
```

The local DAM pipeline uses MobileSAM plus DAM-3B:

```bash
python3 scripts/install_models.py mobile_sam dam_3b
```

See [Segmentation → Install script](#install-script) for the full model list, and
[Getting the weights](#getting-the-weights) only if you opt into gated SAM 3.

### Configure the `.env` file

Credentials are read from environment variables via `python-dotenv`. Copy the checked-in
template to the project root (the resulting `.env` is git-ignored):

```bash
cp .env.example .env
```

```dotenv
# .env
AZURE_OPENAI_ENDPOINT=https://<your-resource-name>.openai.azure.com/
AZURE_OPENAI_API_KEY=<your-azure-openai-api-key>
HF_TOKEN=<your-hugging-face-token>
ULTRALYTICS_API_KEY=<your-ultralytics-platform-api-key>
```

| Variable                | Read by                                                | Description                                       |
|-------------------------|--------------------------------------------------------|---------------------------------------------------|
| `AZURE_OPENAI_ENDPOINT` | [LLM/LLMAzureOpenAI/](LLM/LLMAzureOpenAI/LLMAzureOpenAI.py) | Base URL of your Azure OpenAI resource        |
| `AZURE_OPENAI_API_KEY`  | [LLM/LLMAzureOpenAI/](LLM/LLMAzureOpenAI/LLMAzureOpenAI.py) | API key for that resource                     |
| `HF_TOKEN`              | Hugging Face tooling                                    | Required for gated SAM 3; optional for public model downloads |
| `ULTRALYTICS_API_KEY`   | [segmentation/vlm1_model.py](segmentation/vlm1_model.py) | Ultralytics Platform API key; only needed for VLM1 |

Those two Azure names are not hardcoded — the YAML config defines which variables to read, so
a different backend means different variables. See [LLM Backbone](#llm-backbone).

`HF_TOKEN` is not needed for the default SAM or DAM checkpoints. It is required for gated
`sam3.pt` unless `hf auth login` already stored a token. See [Getting the
weights](#getting-the-weights).

Every stage script configures [LLM/llm_base.py](LLM/llm_base.py) to load environment
variables from the root `.env`. They share these flags:

| flag | effect |
| ------ | -------- |
| *(none)* | the project root's `.env` is used |
| `--env-file other.env` | `other.env` is read instead by the pipeline and any LLM backend |
| `--no-env-file` | no file is read at all; only the shell environment is used |

## Code Structure

- `pipeline/segment.py` - first stage: segments every frame of `--input-dir` and writes the crops, boxes and masks of each object under `<output-dir>/output_segmentation`. The model, its checkpoint and its thresholds come from the YAML file of `--segmenter-config` (see [Segmentation configuration](#segmentation-configuration)).
- `pipeline/annotate.py` - second stage: reads that directory and gives every object a tag and a description, with `--annotator gpt` (remote, chosen by `--llm-config`) or `--annotator dam` (local DAM-3B).
- `pipeline/estimate_depth.py` - third stage: reads the same directory and gives every object a position and a distance, from the depth images of `--depth-dir` or from a monocular estimator.
- `plantorv.py` - runs the three in a row into one `--output-dir`, for when nothing is being swapped.
- `pipeline/` - what the stages share: `artifacts.py` defines the files they exchange, `cli.py` the options they have in common.
- `segmentation/` - `SegmentationModel` base class, `SAMModel` (SAM 1, MobileSAM, SAM 2 and SAM 2.1) and `FastSAMModel`, all run through Ultralytics to produce a background mask and per-object crops. `ConceptSegmentationModel` (`concept_model.py`) works differently: a VLM names the things in the scene and a subclass grounds those concepts, so its masks arrive already labelled. Its two subclasses are `SAM3Model`, where SAM 3 segments the phrases directly, and `VLM1Model`, where the hosted Ultralytics VLM1 detector boxes them and SAM turns each box into a mask.
- `scene_understanding/` - the shared `Annotator` interface, remote `GPTAnnotator`, local mask-based `DAMAnnotator`, and `ConceptInventory` (`inventory.py`), which asks the VLM for the concepts SAM 3 and VLM1 segment; its phrasing examples are in `scene_understanding/conf/concept_prompts.yaml`.
- `LLM/` - backend-agnostic LLM layer (`BaseLLM`, one package per provider, YAML configs in `LLM/conf/`).
- `mapping/` - RGB-D camera calibration (hardcoded Femto Mega intrinsics) and depth-to-color projection utilities.
- `aruco/` - ArUco marker detection, pose estimation, camera/config YAML files, and marker generation.
- `evaluation/` - matching, metrics, depth correlation, and result visualization.
- `utility/` - shared logging helpers (compact console + rotating file output, via `loguru`).
- `models/` - local model checkpoints, including SAM under `models/sam/`, DAM under `models/dam/`, and Open3D-ML models in their own subdirectories.
- `scripts/install_models.py` - downloads the checkpoints into `models/` (see [Install script](#install-script)).
- `scripts/PBS/` - cluster job scripts (`generation.sh`, `evaluation.sh`, `aruco_detector.sh`).
- `.dev-config/` - Ruff and Pyright settings, referenced from `pyproject.toml` (see [Development](#development)).

## LLM Backbone

The configurable remote backends used by `GPTAnnotator` and `ConceptInventory` (the
concept list for SAM 3 and VLM1) go through
[LLM/](LLM/). The local `DAMAnnotator` loads DAM directly and does not use this layer.

- [`LLM/llm_base.py`](LLM/llm_base.py) — `BaseLLM`, the interface every backend implements.
  The public surface is `from_config`, `query(message, images=...)` and `prepare`; a
  backend fills in how to build its client, send messages and read the reply. Backends that
  accept images set `SUPPORTS_IMAGES = True`, which both the annotator and `ConceptInventory`
  require and check at construction — see [Which backends accept
  images](#which-backends-accept-images). `configure_env(path, load=...)` in `llm_base` — chooses
  the environment file the whole layer reads. Every stage script calls it so `--env-file`
  and `--no-env-file` reach the backends;
  see [Configure the `.env` file](#configure-the-env-file).
- [`LLM/llm_factory.py`](LLM/llm_factory.py) — `create_llm(config_file)`, which picks the
  class. An explicit `PROVIDER` key wins; otherwise the provider is inferred from the
  config.
- `LLM/LLM<Provider>/` — one package per backend: Azure OpenAI, OpenAI, Anthropic,
  Gemini, GLM, Hugging Face, and vLLM.
- [`LLM/conf/`](LLM/conf/) — one YAML file per model, containing all the necessary configuration.

#### Which backends accept images

The annotator and SAM 3 both need an image-capable backend and check for one at
construction, so this decides which configurations can be used for either.

| backend | images | how the image travels |
| --- | --- | --- |
| Azure OpenAI, OpenAI, Anthropic, Gemini, GLM | yes | base64 in the request |
| Hugging Face | **per model** | the model's `AutoProcessor` renders it into the prompt |
| vLLM | no | the in-process engine is fed one flattened prompt string |

The Hugging Face backend is the only one whose answer depends on the checkpoint, since
the same class serves `LlamaForCausalLM` and `Qwen3_5MoeForConditionalGeneration` alike.
It reads the model configuration in `_setup` — a small file, not the weights, because the
annotators ask the question before anything is loaded — and treats a vision tower or an
image-text-to-text architecture as the answer. Put `SUPPORTS_IMAGES` in the YAML to settle
it by hand when the configuration cannot be reached, for instance offline.

A model that takes images is loaded through `AutoModelForImageTextToText` with its
`AutoProcessor`, and messages carrying an image go to `processor.apply_chat_template`
rather than being flattened to a string. Text-only exchanges keep the old path, whatever
the model.

The vLLM backend flattens every exchange into a single prompt string for the in-process
engine, so an image cannot survive the trip. To run a local multimodal model through vLLM,
serve it with vLLM's OpenAI-compatible server and point the OpenAI backend at it with
`BASE_URL`: that backend already carries images.

**The YAML file carries everything the model needs**, including which environment variables
hold the credentials, through its `ENDPOINT_ENV` and `API_KEY_NAME` keys — see
[LLM/conf/azure_gpt52.yaml](LLM/conf/azure_gpt52.yaml):

```yaml
LLM_VERSION : "gpt-5.2-chat"           # the deployment name
API_KEY_NAME : "AZURE_OPENAI_API_KEY"  # which env var holds the key
ENDPOINT_ENV : "AZURE_OPENAI_ENDPOINT" # which env var holds the endpoint
API_VERSION : "2024-12-01-preview"

# The gpt-5 family rejects temperature/top_p and renamed the token cap.
LLM_CONFIG:
  max_completion_tokens: 16384
  seed: 42
```

Whatever sits under `LLM_CONFIG` is forwarded to the provider request as-is, which is why a
model wanting `max_completion_tokens` and one wanting `max_tokens` differ only by their
config file rather than by a flag in the code.

So the deployment name, the API version, the credentials and the request parameters all
live in configuration, and switching model or provider is a matter of pointing
`--llm-config` somewhere else:

```bash
python3 -m pipeline.annotate --llm-config LLM/conf/gemini_2-0_flash.yaml
```

## Segmentation

Every segmentation model implements `SegmentationModel`
([segmentation/segmentation.py](segmentation/segmentation.py)), which is two calls:
`obtain_bg` returns the background-masked frame plus its binary mask, and `individual_mask`
returns one cropped RGB image and bounding box per object. `pipeline/segment.py` calls them in
that order, so the models are interchangeable from the pipeline's point of view.

The concept backends, `SAM3Model` and `VLM1Model`, also implement them, but their real
interface is `segment`, which additionally returns the concept each mask was found by — see
[SAM 3](#sam-3) and [VLM1](#vlm1).

### Segmentation configuration

Which model runs, and everything that decides what it produces, comes from a YAML file in
[segmentation/conf/](segmentation/conf/), the way `LLM/conf/` selects an LLM. Swapping model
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
[segmentation/sam_model.py](segmentation/sam_model.py) and constants in
[segmentation/fastsam_model.py](segmentation/fastsam_model.py); they are now per-backend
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

### Install script

Checkpoints are fetched by [scripts/install_models.py](scripts/install_models.py) into
`models/`. Run `make install` first: the installer uses the project's logging and dotenv
packages, plus `huggingface-hub` for multi-file repositories such as DAM-3B. An interrupted
download resumes where it stopped.

```bash
python3 scripts/install_models.py sam3 sam_h   # download by name
python3 scripts/install_models.py --list       # show what is available
python3 scripts/install_models.py --all        # download everything
python3 scripts/install_models.py              # choose interactively
```

`--all` includes the roughly 7.1 GB DAM-3B repository and every public checkpoint. It
skips gated SAM 3 when no Hugging Face token is available.

Ultralytics fetches its own checkpoints on first use if they are missing, so for those the
script is optional — `SAMModel("sam2.1_l.pt")` works with no setup. Note that Ultralytics
downloads into the **current working directory**, not into `models/`, so using the script
keeps the checkpoints together and makes runs independent of where they are launched from.

Two checkpoints are exceptions Ultralytics cannot fetch at all: `sam_h.pt`, which it
publishes in no release, and the gated `sam3.pt`.

### SAMModel

[`SAMModel`](segmentation/sam_model.py) drives SAM 1 and SAM 2 through
[Ultralytics](https://docs.ultralytics.com/models/sam/), which picks the architecture from
the **checkpoint file name**. The name must therefore end with one of the names in
`SAM_CHECKPOINTS` ([segmentation/sam_model.py](segmentation/sam_model.py)); `SAMModel`
rejects anything else with an explanatory error. The path in front of it is free.

The same class drives both generations — the checkpoint name also selects the matching
Ultralytics predictor, so there is no separate SAM 2 class to import:

```python
sam = SAMModel("models/sam/sam_b.pt", save_dir=..., device="cuda")     # SAM 1
sam = SAMModel("models/sam/sam2.1_l.pt", save_dir=..., device="cuda")  # SAM 2.1
```

#### SAM 1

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

#### SAM 2 and SAM 2.1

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
> (see [Useful Commands](#useful-commands)) and re-check those thresholds first.

### FastSAMModel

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
[segmentation/fastsam_model.py](segmentation/fastsam_model.py). FastSAM has no
`points_stride`; use `conf`, `iou` and `imgsz` instead.

> **`obtain_bg` works differently here, by necessity.** FastSAM is a *thing* detector: it
> proposes object instances and never emits "stuff" regions like walls or tables. So
> SAM's rule — background is the *biggest* masks — finds nothing at any threshold. FastSAM
> instead takes the background to be the **complement of every mask**, which is exactly
> right for a model that only masks objects, and needs no threshold to tune.

### SAM 3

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
[segmentation/sam3_model.py](segmentation/sam3_model.py), which drives Ultralytics'
`SAM3SemanticPredictor`. Like [VLM1](#vlm1) it builds on `ConceptSegmentationModel`
([segmentation/concept_model.py](segmentation/concept_model.py)) and takes a `ConceptInventory`
([scene_understanding/inventory.py](scene_understanding/inventory.py)) in its constructor —
the inventory shows the scene to a VLM, which decides what the phrases should be:

```python
from LLM.llm_factory import create_llm
from scene_understanding.inventory import ConceptInventory
from segmentation.sam3_model import SAM3Model

inventory = ConceptInventory(create_llm("LLM/conf/azure_gpt52.yaml"))
sam = SAM3Model(inventory, "models/sam/sam3.pt", save_dir=..., device="cuda")
masks, bboxes, labels = sam.segment(image)   # labels[i] is the concept that found masks[i]
```

`obtain_bg` and `individual_mask` still work, so `pipeline/segment.py` runs unchanged, but they throw
the labels away — `segment` is the real interface. SAM 3 needs **`ultralytics >= 8.4.114`**;
the feature landed in 8.3.237, but `SAM3SemanticPredictor` crashed on every call until
8.4.114. `requirements.txt` pins the working floor.

#### Getting the weights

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
   [Configure the `.env` file](#configure-the-env-file)).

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
> [scene_understanding/inventory.py](scene_understanding/inventory.py), and the good/bad
> phrasing examples it injects are in
> [scene_understanding/conf/concept_prompts.yaml](scene_understanding/conf/concept_prompts.yaml).
>
> As a safety net, `ConceptSegmentationModel` (so both SAM 3 and VLM1) merges masks that
> share a concept and touch, which puts a row of bricks returned brick-by-brick back
> together. Tune it with `merge_gap` (measured in pixels, `0` disables the functionality).

### VLM1

Docs: [Ultralytics VLM1 2B](https://platform.ultralytics.com/models/vlm-2b),
[Platform API](https://docs.ultralytics.com/platform/api/).

| model | `VLM_MODEL` | runs on | config |
|-------|-------------|---------|--------|
| Ultralytics VLM1 2B | `vlm-2b` | Ultralytics' servers | [segmentation/conf/vlm1-2b.yaml](segmentation/conf/vlm1-2b.yaml) |
| Ultralytics VLM1 4B | `vlm-4b` | Ultralytics' servers | [segmentation/conf/vlm1-4b.yaml](segmentation/conf/vlm1-4b.yaml) |

`VLM1Model` ([segmentation/vlm1_model.py](segmentation/vlm1_model.py)) is SAM 3's sibling: the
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
([segmentation/concept_model.py](segmentation/concept_model.py)), which holds everything
except the grounding step: the inventory call, the merging of touching regions, the cache,
the crops, `obtain_bg`/`individual_mask` and the `--view-masks` viewer. A subclass implements
two methods, `_load` (check the checkpoint and build the predictor) and `_infer` (phrases in,
masks, boxes and labels out).

VLM1 needs an Ultralytics Platform API key (Settings > API Keys on
[platform.ultralytics.com](https://platform.ultralytics.com)), stored in `.env` as
`ULTRALYTICS_API_KEY`; see [Configure the `.env` file](#configure-the-env-file). The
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

## Scene Understanding

Both annotators implement
[`Annotator.annotate`](scene_understanding/annotator.py), return the same JSON-compatible
dictionary, and accept both crops and masks. This lets the surrounding segmentation and
depth stages keep the same interface.

### Remote vision LLM

[`GPTAnnotator`](scene_understanding/gpt_annotator.py) turns the crops from segmentation
into text. For each object it sends **two images** — the full scene and the crop — so the
model can describe the object using the rest of the workspace as context, and place it
relative to its neighbours:

```python
from scene_understanding.gpt_annotator import GPTAnnotator

gpt = GPTAnnotator.from_config("LLM/conf/azure_gpt52.yaml")
image_dict = gpt.annotate(image, rgb_masks, bboxes, masks=sam.last_masks)
```

The result is one entry per mask, keyed `mask_0`, `mask_1`, …:

```json
{
  "mask_0": {
    "tag": "Metallic Wrench",
    "description": "a wrench lying to the left of the red box",
    "bbox": [829, 431, 129, 210]
  }
}
```

Two prompts live at the top of the module and are chosen by the `prompt` argument:

| prompt | behaviour |
|--------|-----------|
| `ANNOTATION_PROMPT` (default) | `tag` must come from a fixed list of workspace objects, with `"Unknown object"` as the fallback |
| `FREEFORM_ANNOTATION_PROMPT` | no fixed list; the tag is free text and asked to be ultra-specific |

A malformed or missing reply is logged and becomes a placeholder entry rather than raising,
so one bad answer costs one object rather than the whole run. The backend is whatever
`--llm-config` selects, and it must support images.

Run this path with:

```bash
python3 -m pipeline.annotate --input-dir output/output_segmentation --output-dir output
```

### Local Describe Anything

[`DAMAnnotator`](scene_understanding/dam_annotator.py) runs NVIDIA DAM-3B locally and
describes each binary mask in the context of the full image. It does not require an Azure
or other remote LLM account. Download the model and the memory-conscious MobileSAM default,
then annotate a segmentation run with it:

```bash
python3 scripts/install_models.py mobile_sam dam_3b
python3 -m pipeline.segment --segmenter-config segmentation/conf/mobile_sam.yaml --output-dir output
python3 -m pipeline.annotate --annotator dam --input-dir output/output_segmentation --output-dir output
```

DAM-3B occupies about 7.1 GB on disk and its generation path requires CUDA. Segmenting with
MobileSAM keeps both models within a 12 GB GPU when the two stages run back to back; run
them separately, or point `--segmenter-config` at a larger checkpoint, when there is more
VRAM to spare.
`--dam-model` accepts either a local directory or a Hugging Face repository ID, and the
generation settings are exposed through `--dam-query`, `--dam-temperature`, `--dam-top-p`,
and `--dam-max-new-tokens`. Note that NVIDIA distributes the DAM-3B weights under its
noncommercial model license.

## Depth estimation

[`mapping/`](mapping/) attaches a 3D position to each annotated object. The depth and colour
sensors of the Femto Mega do not share a viewpoint, so a depth pixel and a colour pixel with
the same coordinates are not the same point in the scene: the depth frame has to be
reprojected into the colour frame first.

- [`mapping/camera_model.py`](mapping/camera_model.py) holds the calibration as module
  constants — per-sensor intrinsics, Brown-Conrady distortion coefficients, and the
  rotation/translation between the two sensors. They are hardcoded for the Femto Mega, so a
  different camera means editing this file.
- [`mapping/rgbd_mapper.py`](mapping/rgbd_mapper.py) does the reprojection: undistort depth
  pixels to normalised coordinates, transform them into the colour frame, project back
  through the colour intrinsics, and keep the points that land inside the image.

`main_coords` is the entry point the pipeline uses. It takes the RGB frame, the depth frame
and the annotation dictionary, and adds three keys per object:

```python
from depth.depth_provider import main_coords

image_dict = main_coords(image, depth_path, image_dict)
# image_dict["mask_0"]["coord_center&depth"]    == [center_x, center_y, depth_mm]
# image_dict["mask_0"]["object_depth_mm"]       == depth_mm
# image_dict["mask_0"]["depth_association"]     == "bbox-center"
# image_dict["mask_0"]["object_point_camera_m"] == [x, y, z]   # metres, camera frame
# image_dict["mask_0"]["object_point_world_m"]  == [x, y, z]   # metres, world frame (when recorded)
# image_dict["mask_0"]["object_point_pixel"]    == [u, v]
```

The centre is always the middle of the object's bounding box. How the single depth value is
obtained is selected by `--depth-association`, which reaches `attach_object_depths` (the
function `main_coords` builds on) as its `association` argument:

- `bbox-center` (default) reads the aligned depth image at the centre pixel, and falls back
  to the smallest valid depth in a one-pixel-radius square around it when that pixel carries
  no measurement. This is the original behaviour, so runs that do not pass the flag stay
  reproducible.
- `mask-median` takes the median of the depths under the object's segmentation mask, keeping
  only the pixels that satisfy `mask & np.isfinite(depth) & (depth > 0)`. Zero, negative, NaN
  and infinite depths are excluded. A mask that covers no valid depth at all falls back to
  `bbox-center` for that object, which is logged at debug level.

Under `mask-median`, `(center_x, center_y)` is **only the object's image-space reference
centre**: the depth is estimated over the whole mask rather than sampled at that pixel.

`coord_center&depth` is kept unchanged for backwards compatibility — the first two elements
are still the bounding-box centre and the third is still the object's depth in millimetres,
which is what [`evaluation/depth_correlation.py`](evaluation/depth_correlation.py) reads.
`object_depth_mm` holds the same number under a name that does not claim where it was
measured, and `depth_association` records which strategy actually produced it (`bbox-center`
for an object that fell back).

### The 3D point

`object_point_camera_m` is the object as `[x, y, z]` **metres in the colour camera's optical
frame**: x to the right of the image, y down it, z along the optical axis, origin at the
colour sensor. It is obtained by undistorting one pixel to normalised coordinates through the
colour intrinsics and scaling by the depth, so `z` is the same number `object_depth_mm`
carries, in metres. `object_point_pixel` is the `[u, v]` it was back-projected through.

### World-frame coordinates

Run this once after the camera and robot have been brought up, and again whenever either one
moves:

```bash
ros2 launch plantorv_ros save_camera_world_transform.launch.py
```

The one-shot node waits for TF's `world <- static_camera_color_optical_frame` transform and
saves it as `plantorv_bringup/config/camera_to_world_transform.yaml`. The mapping pipeline
then adds `object_point_world_m` for every object with a valid camera point. It is `None` until
that file exists. Set `PLANTORV_CAMERA_TO_WORLD_TRANSFORM` or pass
`camera_to_world_file=...` to `main_coords` / `attach_object_depths` to use a different file.
The stored transform maps the camera point as `world_point = R * camera_point + t`; it must
therefore be captured from the same physical camera and robot placement as the image.

The intrinsics are looked up by frame size from `rgb_calibration_for_size`, which reads the
same hardcoded colour calibration the reprojection uses. This works for either
`--depth-source`, because both hand `attach_object_depths` a depth map already registered to
the RGB frame and therefore the size of it.

[`mapping/camera_model.py`](mapping/camera_model.py) records the colour intrinsics at
**640x360** and **640x480** only, but the camera streams colour at larger sizes of those two
aspect ratios — 1280x720 is 640x360 sampled twice as finely, and `RGBDMapper` already aligns
depth into 640x360 and lets `SensorDepthProvider` resample the result up to the frame. A frame
whose size is a uniform scaling of a recorded one therefore gets the recorded intrinsics
scaled by `scale_intrinsics`: the focal lengths scale with the sampling density and the
principal point follows the convention OpenCV resizes with, `(c + 0.5) * scale - 0.5`. The
distortion coefficients act on normalised coordinates and are the same at any size. A frame of
an aspect ratio neither entry shares leaves `object_point_camera_m` at `None` rather than
inventing intrinsics, as does an object with no valid depth. Pass
`rgb_calibration=(intrinsics, distortion)` to `attach_object_depths` to override the lookup.

Which pixel the point is back-projected through depends on the association:

- `bbox-center` uses the centre of the bounding box, the pixel the depth was read at.
- `mask-median` cannot use the bounding-box centre: the depth is a median over the mask, and
  pairing it with a centre that lies at a different distance would describe a point the scene
  does not contain. The mask's **centroid** is used when the centroid's own depth is within
  0.1 mm (1e-4 m) of the median, and otherwise the **valid mask pixel nearest to the centroid
  whose depth is within that tolerance**. When the median matches no pixel at all — which the
  median of an even number of depths allows — the candidates become the mask pixels whose
  depth is closest to the median, and the nearest of those to the centroid is taken. The
  reported `z` stays the median in every case.

Note that the monocular backend scales its prediction with `--depth-focal-length-px`, whose
default is neither of the calibrated colour focal lengths, so a monocular `z` is metric on its
own focal rather than on the calibration the back-projection uses.

The masks come from `SegmentationModel.last_masks`, which `individual_mask` fills in the same
order as the crops and boxes it returns; `pipeline/segment.py` stores them next to the crops, and
`pipeline/estimate_depth.py` reads them back and passes them along whichever `--depth-source` is in
use. A mask whose shape differs from the aligned depth image is an error rather than
something to resize. The enriched objects are written to `<output-dir>/output_img<N>.json`,
alongside the tags and descriptions `pipeline/annotate.py` puts there.

```python
from mapping.rgbd_mapper import attach_object_depths

image_dict = attach_object_depths(
    image_dict,
    aligned_depth_mm,
    masks=sam.last_masks,
    association="mask-median",
)
```

## PLANTOR integration

[PLANTOR](https://github.com/icosac/plantor_tp)'s web GUI can drive this pipeline
directly: its first workflow step takes one picture of the workspace, runs
segmentation, annotation and depth over it, and plans against the objects that come back. The bridge is the scene service in
`ros_ws/src/plantorv/plantorv_ros/plantorv_ros/scene_service.py`, an HTTP server
that runs one capture per request in this environment:

```shell
ros2 run plantorv_ros scene_service --port 8010
```

It starts no camera unless a request asks it to and stops none, so it can be used
while an experiment is running. See [INTEGRATION.md](../INTEGRATION.md) for the
whole flow, the defaults it captures with, and its HTTP reference.

## Useful Commands

### Main pipelines

The pipeline is three scripts, each reading what the previous one left on disk:

```bash
python3 -m pipeline.segment        --input-dir dataset/rgb --output-dir output
python3 -m pipeline.annotate       --input-dir output/output_segmentation --output-dir output
python3 -m pipeline.estimate_depth --input-dir output/output_segmentation --output-dir output
```

Segmenting is the expensive step and only the first script does it, so trying another
annotator or another depth backend costs one run of that stage alone:

```bash
python3 -m pipeline.annotate --input-dir output/output_segmentation --output-dir output \
    --llm-config LLM/conf/azure_claude-opus46.yaml
```

Run all three in a row when nothing is being swapped:

```bash
python3 plantorv.py --input-dir dataset/rgb --output-dir output
```

Frames are read as numbered PNGs and identified by the number their name ends with, so
`rgb_dataset_7.png` is frame 7 in every stage. Segmentation writes the crops, boxes and
masks of each frame under `<output-dir>/output_segmentation/frame_<N>/`; annotation and
depth estimation each fill their own fields of `<output-dir>/output_img<N>.json`, which is
what `evaluation/run_evaluation.py` reads. Neither of the two owns that file, so they can
run in either order and either can run again on its own.

Shared options:

| Flag | Default | Purpose |
|------|---------|---------|
| `--input-dir` | stage-dependent | RGB frames for segmentation, the segmentation directory for the other two |
| `--depth-dir` | `dataset/depth` | Matching sensor-depth frames; unused with inferred depth |
| `--output-dir` | `output` | JSON and segmentation output directory |
| `--env-file` | `.env` | Environment file to load |
| `--no-env-file` | off | Use only variables already exported in the shell |
| `--device` | `cuda` | Segmentation device: `cuda` or `cpu` |
| `--log-level` | `DEBUG` | Accepted by every script, but not currently applied to the logger |
| `--debug-masks` | off | Save every mask before filtering and log filter decisions |
| `--view-masks` | off | Use the SAM 3 HTML viewer, with a SAM 3 `--segmenter-config` |
| `--depth-source` | `sensor` | `sensor`, `depth-anything-v2`, or `monocular` |
| `--depth-association` | `bbox-center` | `bbox-center` or `mask-median`: how one depth is taken per object |
| `--depth-model` | source-dependent | Override the inferred-depth checkpoint ID |
| `--depth-device` | auto | Inferred-depth device, independent of segmentation |
| `--depth-focal-length-px` | `1138.1085` | Focal length used for Depth Anything 3 metric scaling |
| `--depth-process-res` | `504` | Depth Anything 3 processing resolution |

Every flag belongs to the stage that uses it, and `plantorv.py` accepts all of them.
`pipeline/annotate.py` takes `--llm-config` (default: `LLM/conf/azure_gpt52.yaml`) for
`--annotator gpt`, and `--dam-model`, `--dam-device`, `--dam-query`, `--dam-temperature`,
`--dam-top-p` and `--dam-max-new-tokens` for `--annotator dam`. `pipeline/segment.py` takes
`--segmenter-config`; run any script with `--help` for the exact defaults.

Every stage writes what it was configured with next to what it produced --
`segmentation_config.yaml` inside `output_segmentation/`, `annotation_config.yaml` and
`depth_config.yaml` in the run directory. Nothing reads them back; they are there so that
two runs can be told apart. See [Segmentation configuration](#segmentation-configuration).

Inspect what the segmentation model is producing before filtering:

```bash
python3 -m pipeline.segment --debug-masks
```

This writes overlays and individual masks under
`<output-dir>/segmentation_outputs/debug/` and logs why each mask was kept or dropped.
`--view-masks` is different: it writes a self-contained view of the final masks, but only
the concept backends (`SAM3Model`, `VLM1Model`) implement that viewer. With any configuration
other than a SAM 3 or VLM1 one, the flag has no output.

### Depth utilities

Choose how each object gets its single depth value. The strategy is independent of
`--depth-source`, so any combination of the two works:

```bash
python3 -m pipeline.estimate_depth --depth-source sensor --depth-association bbox-center
python3 -m pipeline.estimate_depth --depth-source sensor --depth-association mask-median
python3 -m pipeline.estimate_depth --depth-source depth-anything-v2 --depth-association mask-median
```

`bbox-center` is the default and reproduces earlier results; `mask-median` takes the median
of the valid depths under the object's segmentation mask, which is more robust when the
centre of the bounding box does not fall on the object. See
[Depth estimation](#depth-estimation) above for what the two write into the JSON.

Use the indoor metric Depth Anything V2 backend instead of camera depth:

```bash
python3 -m pip install -e ".[depth-anything]"
python3 -m pipeline.estimate_depth --depth-source depth-anything-v2
```

The default checkpoint is
`depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf`. Use `--depth-model`
to select another metric Transformers checkpoint and `--depth-device cpu|cuda`
to override automatic device selection. Model predictions are produced directly
in the RGB image plane, so they bypass Femto depth-to-colour registration.

#### Monocular Depth Anything 3

Depth Anything 3 is not installed by the main requirements file. Install the prerequisites
from its [upstream instructions](https://github.com/ByteDance-Seed/Depth-Anything-3#-installation),
including an `xformers` build compatible with this project's pinned PyTorch version. Then,
from the PLANTORV repository root, clone it into the local `models/` folder and install that
checkout as an editable package (`models/` is git-ignored):

```bash
mkdir -p models
git clone https://github.com/ByteDance-Seed/Depth-Anything-3 \
  models/depth-anything-3
python3 -m pip install -e models/depth-anything-3
```

Then run the Depth Anything 3 monocular metric path:

```bash
python3 -m pipeline.estimate_depth --depth-source monocular
```

For a quick model smoke test on a single image, run:

```bash
python3 -m scripts.monocular_depth [path/to/image.png]
```

The test prints depth statistics and saves a colorized preview to
`output/monocular_depth_preview.png`.

This uses `depth-anything/da3metric-large`, loads the model once, converts its
focal-normalized output to millimetres, and resizes it into the RGB image plane.
The default focal length (1138.1085 px) is the mean of the calibrated 1920x1080
Femto RGB values in `aruco/camera.yaml`. For another camera or resolution, pass
the matching value with `--depth-focal-length-px`; use `--depth-process-res` to
trade inference detail for speed and memory. The `depth-anything-3` Python package
must be installed as described by its upstream project.

### Point-cloud utilities

Create a coloured point cloud from a Femto Mega RGB/depth pair. The command aligns
the raw depth frame to the RGB camera before passing both images and the calibrated
RGB intrinsics to Open3D:

```bash
python3 -m scripts.pointcloud.cluster_pcd \
  dataset/rgb/rgb_dataset_1.png \
  dataset/depth/depth_dataset_1.png \
  --output results/scene_1.ply \
  --cluster-output results/scene_1_clusters.ply \
  --labels-output results/scene_1_geometric_labels.npy
```

Use `--no-visualize` on a headless machine. If the stored depth values are not
millimetres, pass their conversion factor with `--depth-unit-scale`. Plane RANSAC
and DBSCAN can be tuned with `--plane-distance`, `--min-plane-points`,
`--cluster-eps`, and `--cluster-min-points`. In the saved label image, clusters are
numbered from `0`, unclustered/background pixels are `-1`, and planes start at `-2`.


#### Point-cloud semantic segmentation

For a step-by-step guide covering both this Open3D-ML route and the Pointcept PTv3 route,
see [scripts/pointcloud/README.md](scripts/pointcloud/README.md).

`scripts/pointcloud/segment_pcd.py` selects the Open3D-ML architecture from `model.name` in the
configuration file. The same interface therefore works with either RandLA-Net
or PointTransformer; no model-specific command-line flag is needed. Model files are not
checked in under `models/`.

Install the supported RandLA-Net S3DIS checkpoint and matching Open3D configuration, then
run CPU or GPU inference:

```bash
python3 scripts/install_models.py randlanet_s3dis
python3 -m scripts.pointcloud.segment_pcd \
  dataset/rgb/rgb_dataset_1.png \
  dataset/depth/depth_dataset_1.png \
  --config models/randla_net/randlanet_s3dis.yml \
  --checkpoint models/randla_net/randlanet_s3dis_202201071330utc.pth \
  --device gpu \
  --semantic-output results/randla_semantic.ply \
  --labels-output results/randla_labels.npy \
  --confidence-output results/randla_confidence.npy
```

Use `--device cpu` instead if CUDA is unavailable. PointTransformer S3DIS is installed
the same way, into `models/point_transformer/`, and needs `--device gpu`:

```bash
python3 scripts/install_models.py pointtransformer_s3dis
python3 -m scripts.pointcloud.segment_pcd \
  dataset/rgb/rgb_dataset_1.png \
  dataset/depth/depth_dataset_1.png \
  --config models/point_transformer/pointtransformer_s3dis.yml \
  --checkpoint models/point_transformer/pointtransformer_s3dis_202109241350utc.pth \
  --device gpu \
  --semantic-output results/pointtransformer_semantic.ply \
  --labels-output results/pointtransformer_labels.npy \
  --confidence-output results/pointtransformer_confidence.npy
```

The interface transparently handles Open3D 0.19's PointTransformer inference
limitations: it uses a single-cloud batch, moves the complete batch to CUDA,
and pads KNN neighborhoods when deep encoder levels contain fewer than 16
points. Open3D's KNN and furthest-point sampling operations for this model are
CUDA-only, so `--device cpu` is rejected with an explanatory error.

The outputs are:

- `--semantic-output`: point cloud colored by predicted semantic class.
- `--labels-output`: `int32` image containing a class ID for every valid-depth
  pixel and `-1` where no point exists.
- `--confidence-output`: `float32` image containing the highest class score for
  every valid-depth pixel and `0` where no point exists.
- `--output`: optional original RGB point cloud before semantic coloring.

Add `--no-visualize` on a headless machine. By default, camera-frame points are
rotated into a gravity-aligned Z-up frame before inference; pass `--no-z-up` to
disable that rotation. `--depth-unit-scale` and `--depth-trunc` have the same
meaning as in the geometric point-cloud command above.

Generate ArUco annotations from the configured RGB/marker image folders:

```bash
python3 aruco/aruco_detector.py \
  --clean_dir dataset/rgb_aruco \
  --tag_dir dataset/rgb_aruco \
  --out_dir output_aruco \
  --camera_yaml aruco/camera.yaml \
  --config_yaml aruco/config.yaml
```

Run the evaluation after `output/` and `output_aruco/` exist:

```bash
python3 -m evaluation.run_evaluation
```

Submit the existing cluster jobs:

```bash
qsub scripts/PBS/generation.sh
qsub scripts/PBS/aruco_detector.sh
qsub scripts/PBS/evaluation.sh
```

Clean generated outputs if you want a fresh run:

```bash
make clean_output
```

## Citing

This repository accompanies the paper
[*VLMs Can Describe, But Not Measure: Object-Centric Scene Understanding for Robotic Manipulation*](https://arxiv.org/abs/2609.28184).
If you use PLANTORV, its code, or its results in your research, please cite it.

PLANTORV is the vision component of the PLANTOR planning framework
([code](https://github.com/icosac/plantor_tp), [paper](https://arxiv.org/abs/2502.19135)).
If you also use PLANTOR to plan from the detected scene, please cite the PLANTOR paper as well.

### BibTeX

```bibtex
@misc{plantorv,
  title         = {{VLMs} Can Describe, But Not Measure: Object-Centric Scene Understanding for Robotic Manipulation},
  author        = {Saccon, Enrico and Faraci, Tommaso and De La Ossa Zarzuelo, I{\~n}igo and Palopoli, Luigi and Roveri, Marco and Saveriano, Matteo},
  year          = {2026},
  eprint        = {2609.28184},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  doi           = {10.48550/arXiv.2609.28184},
  url           = {https://arxiv.org/abs/2609.28184},
}

@misc{plantor,
  title         = {Combining Large Language Models and Symbolic Reasoning for Multi-Robot Temporal Planning through Explainable Knowledge Bases},
  author        = {Saccon, Enrico and Saveriano, Matteo and Lamon, Edoardo and Palopoli, Luigi and Roveri, Marco},
  year          = {2025},
  eprint        = {2502.19135},
  archivePrefix = {arXiv},
  primaryClass  = {cs.AI},
  doi           = {10.48550/arXiv.2502.19135},
  url           = {https://arxiv.org/abs/2502.19135},
}
```

### APA

- Saccon, E., Faraci, T., De La Ossa Zarzuelo, I., Palopoli, L., Roveri, M., & Saveriano, M.
  (2026). *VLMs can describe, but not measure: Object-centric scene understanding for robotic
  manipulation* (arXiv:2609.28184). arXiv. <https://doi.org/10.48550/arXiv.2609.28184>
- Saccon, E., Saveriano, M., Lamon, E., Palopoli, L., & Roveri, M. (2025). *Combining large
  language models and symbolic reasoning for multi-robot temporal planning through explainable
  knowledge bases* (arXiv:2502.19135). arXiv. <https://doi.org/10.48550/arXiv.2502.19135>

## Development

Format, lint, and type-check (via the `Makefile`):

```bash
make check      # format-check + lint + typecheck
make format     # ruff format .
make lint       # ruff check .
make typecheck  # pyright
```

The same checks also run on commit via [pre-commit](https://pre-commit.com/).
`make install-dev` enables the git hook for you; to enable it in an existing clone:

```bash
pre-commit install
```

Note the two are deliberately different, not redundant:

- `make check` is **read-only** and covers the **whole repo** — use it to verify.
- the commit hook **auto-fixes** (`ruff --fix`, `ruff-format`) and, apart from `pyright`,
  only looks at **staged files**.

Because of the auto-fix, `pre-commit run --all-files` will rewrite files; use
`make check` when you want to inspect without changing anything.

`pyright` runs against the environment that's active when `git commit` is run (not an
isolated pre-commit env), so make sure `make install-dev` was run in the `.venv` you
commit from.

### Tool configuration

Ruff and Pyright settings live in [.dev-config/](.dev-config/) rather than in
`pyproject.toml`, which only holds two pointers:

```toml
[tool.ruff]
extend = ".dev-config/ruff.toml"

[tool.pyright]
extends = ".dev-config/pyrightconfig.json"
```

Both tools follow these on their own, so `ruff`, `pyright`, the `Makefile`, pre-commit,
and editor language servers all work with no extra flags.

**NOTICE** that the two files resolve relative paths **differently**:

| file | paths resolve against | so `include`/`exclude` are written as |
| --- | --- | --- |
| `.dev-config/ruff.toml` | the project root | `dataset`, `.venv`, … |
| `.dev-config/pyrightconfig.json` | **its own directory** | `../dataset`, `../.venv`, … |

If you drop the `../` prefixes in the Pyright config it will match nothing, analyze
**zero files, and still exit 0** — a passing check that verified nothing. Keep the
prefixes when editing that file.
