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

The pipeline is three stages, each a script reading what the previous one left on disk,
plus an evaluation against ArUco ground truth. Every component has its own README:

| stage | what it does | script | details |
|-------|--------------|--------|---------|
| Segmentation | turns a frame into per-object masks and crops | `pipeline/segment.py` | [segmentation/](segmentation/README.md) |
| Scene understanding | gives each segmented object a tag and a description | `pipeline/annotate.py` | [scene_understanding/](scene_understanding/README.md) |
| Depth estimation | attaches a depth and a 3D position to each object | `pipeline/estimate_depth.py` | [depth/](depth/README.md) |
| Evaluation | scores the result against ArUco ground truth | `evaluation/run_evaluation.py` | [evaluation/](evaluation/README.md) |

The default segmentation models are geometric and do not use an LLM. SAM 3 and VLM1 use
the backend-agnostic [LLM backbone](docs/llm_backbone.md) to name concepts before segmentation;
the remote scene annotator uses the same layer.

----

## Table of Contents

- [Table of Contents](#table-of-contents)
- [How it works](#how-it-works)
  - [Architecture](#architecture)
  - [Example on one frame](#example-on-one-frame)
- [Requirements](#requirements)
- [Setup](#setup)
  - [Install dependencies](#install-dependencies)
  - [Install model checkpoints](#install-model-checkpoints)
  - [Configure the `.env` file](#configure-the-env-file)
- [Quick start](#quick-start)
- [Repository layout](#repository-layout)
- [PLANTOR integration](#plantor-integration)
- [Citing](#citing)
  - [BibTeX](#bibtex)
  - [APA](#apa)
- [Development](#development)

## How it works

### Architecture

[![The PLANTORV pipeline: a VLM enumerates the objects, SAM segments them, an annotation VLM describes them, and metric depth places them, giving object-centric representations for task planning](docs/assets/diagram.png)](docs/assets/diagram.pdf)

*From the paper; click for the PDF.* How the blocks map onto the code:

| block in the figure | code | stage |
|---------------------|------|-------|
| Semantic Preconditioning VLM, Enumerated Objects | `ConceptInventory` in [scene_understanding/](scene_understanding/README.md) | `pipeline/segment.py` |
| SAM, Instance Masks | `SAM3Model` or `VLM1Model` in [segmentation/](segmentation/README.md); `SAMModel` and `FastSAMModel` segment without the enumeration step | `pipeline/segment.py` |
| Annotation VLM | `GPTAnnotator`, or the local `DAMAnnotator`, in [scene_understanding/](scene_understanding/README.md) | `pipeline/annotate.py` |
| Metric Depth, Centroid Estimation, Geometric-Semantic Association | [depth/](depth/README.md) and [mapping/](mapping/README.md) | `pipeline/estimate_depth.py` |
| Object-Centric Representations | `output_img<N>.json`: tag, description, box, distance and 3D point per object | |
| Task Planning | [PLANTOR](#plantor-integration) | |

Each stage writes its result to disk and the next one reads it, so any stage can be rerun
with another model without redoing the ones before it. Both VLMs go through the
[LLM backbone](docs/llm_backbone.md), so the provider is a configuration file.

### Example on one frame

`dataset/rgb/rgb_dataset_20.png` through the whole pipeline. Segmentation used VLM1 2B
with SAM 2.1 (`segmentation/conf/vlm1-2b.yaml`), the concepts and the annotations came from
GPT-5.2, and depth came from the sensor with the default `bbox-center` association:

![The pipeline on one frame: the input, one numbered mask per object, and each object's tag and distance from the camera](docs/assets/example_pipeline.jpg)

1. **Input.** One RGB frame from the Femto Mega.
2. **Segmentation.** The VLM named four things, `silver robotic arm`,
   `red lego wall`, `green lego tower` and `blue lego block`. VLM1 found one box for each
   and SAM turned each box into a mask.
3. **Annotation and depth.** The annotator gave each object a tag and a
   description, and the depth stage a distance and a 3D point in the camera frame. The cross
   marks where the depth was read: the centre of the bounding box, which is why the arm's
   cross falls between its links. `--depth-association mask-median` reads it from the mask
   instead.

This is what the frame's `output_img20.json` holds for the blue block (abridged):

```json
"mask_2": {
    "tag": "Small blue Lego block",
    "description": "The small blue Lego block is near the front center of the table, positioned in front of the wide red Lego block and to the left of the green Lego block. It is also to the right of the robotic arm.",
    "bbox": [940, 703, 105, 160],
    "object_depth_mm": 725.71,
    "object_point_camera_m": [0.019, 0.163, 0.726],
    "object_point_pixel": [992, 783]
}
```

To reproduce it, or try another model, run the three stages on that one frame:

```bash
mkdir -p one_image && cp dataset/rgb/rgb_dataset_20.png one_image/
python3 -m pipeline.segment --input-dir one_image --output-dir output_example \
    --segmenter-config segmentation/conf/vlm1-2b.yaml
python3 -m pipeline.annotate --input-dir output_example/output_segmentation --output-dir output_example
python3 -m pipeline.estimate_depth --input-dir output_example/output_segmentation --output-dir output_example
```

Add `--device cpu` on a machine without CUDA, and `--view-masks` to the first command to see
the masks in the browser.

## Requirements

- Python 3.10, 3.11, or 3.12
- An NVIDIA GPU with CUDA is the default. The remote-LLM pipeline supports
  `--device cpu`, but DAM generation and PointTransformer inference require CUDA.
- For `pipeline/annotate.py --annotator gpt`: an Azure OpenAI resource with a vision-capable
  chat deployment, or another image-capable backend from the [LLM backbone](docs/llm_backbone.md)
- For `pipeline/annotate.py --annotator dam`: the local DAM-3B checkpoint (no remote LLM
  credentials needed)
- For SAM 3 only: a Hugging Face account with approved access to the gated weights (see
  [Getting the weights](segmentation/README.md#getting-the-weights))
- For VLM1 only: an Ultralytics Platform API key and network access to
  `api.ultralytics.com` (see [VLM1](segmentation/README.md#vlm1))

## Setup

### Install dependencies

The LLM layer is a git submodule, [llm_interface/](llm_interface/), so clone with
`--recurse-submodules`, or fetch it in an existing clone:

```bash
git clone --recurse-submodules git@github.com:idra-lab/PLANTORV.git
git submodule update --init llm_interface   # in a clone made without the flag
```

Then install:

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

| target | runs |
| --- | --- |
| `make install` | upgrade pip, then `pip install -r requirements.txt` |
| `make install-dev` | `make install`, then `pip install -e ".[dev]"` and `pre-commit install` |
| `make install-o3dml` | create `.venv-o3dml` and install `requirements-o3dml.txt` into it |

The editable package metadata does not declare the runtime dependency stack, so
`pip install -e .` by itself is not a replacement for `make install`.

Everything runs in `.venv` except the point-cloud scripts, which need Open3D and therefore
torch 2.2 in a second environment, `.venv-o3dml`. Only create it if you use
[scripts/pointcloud/](scripts/pointcloud/README.md#why-there-are-two-environments).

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

See [scripts/](scripts/README.md#model-checkpoints) for the full model list, and
[Getting the weights](segmentation/README.md#getting-the-weights) only if you opt into
gated SAM 3.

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

| Variable | Read by | Description |
|----------|---------|-------------|
| `AZURE_OPENAI_ENDPOINT` | [llm_interface/LLMAzureOpenAI/](llm_interface/LLMAzureOpenAI/LLMAzureOpenAI.py) | Base URL of your Azure OpenAI resource |
| `AZURE_OPENAI_API_KEY` | [llm_interface/LLMAzureOpenAI/](llm_interface/LLMAzureOpenAI/LLMAzureOpenAI.py) | API key for that resource |
| `HF_TOKEN` | Hugging Face tooling | Required for gated SAM 3; optional for public model downloads |
| `ULTRALYTICS_API_KEY` | [segmentation/vlm1_model.py](segmentation/vlm1_model.py) | Ultralytics Platform API key; only needed for VLM1 |

Those two Azure names are not hardcoded — each LLM YAML file says which variables to read,
so a different backend means different variables. See [LLM backbone](docs/llm_backbone.md#credentials).

`HF_TOKEN` is not needed for the default SAM or DAM checkpoints. It is required for gated
`sam3.pt` unless `hf auth login` already stored a token.

Every stage script reads the root `.env`. Pass `--env-file other.env` to read another file
instead, or `--no-env-file` to use only the shell environment.

## Quick start

Run the three stages, each reading what the previous one left on disk:

```bash
python3 -m pipeline.segment        --input-dir dataset/rgb --output-dir output
python3 -m pipeline.annotate       --input-dir output/output_segmentation --output-dir output
python3 -m pipeline.estimate_depth --input-dir output/output_segmentation --output-dir output
```

or all three in a row when nothing is being swapped:

```bash
python3 plantorv.py --input-dir dataset/rgb --output-dir output
```

The model each stage uses comes from a flag, so trying another one reruns that stage alone:

| stage | choose with | for example |
|-------|-------------|-------------|
| Segmentation | `--segmenter-config segmentation/conf/<model>.yaml` | `sam21-l`, `fastsam-s`, `sam3`, `vlm1-2b` |
| Scene understanding | `--annotator gpt --llm-config llm_interface/conf/<model>.yaml`, or `--annotator dam` | `azure_gpt52`, `claude-46-opus` |
| Depth estimation | `--depth-source`, `--depth-association` | `sensor` / `monocular`, `bbox-center` / `mask-median` |

Add `--device cpu` on a machine without CUDA. Frames are numbered PNGs; the results end up in
`<output-dir>/output_img<N>.json`. The shared options, the output layout and how to run a
single frame are in [pipeline/](pipeline/README.md).

To score a run, annotate the ArUco markers once and run the evaluation:

```bash
python3 aruco/aruco_detector.py --clean_dir dataset/rgb_aruco --tag_dir dataset/rgb_aruco \
  --out_dir output_aruco --camera_yaml aruco/camera.yaml --config_yaml aruco/config.yaml
python3 -m evaluation.run_evaluation
```

See [aruco/](aruco/README.md) and [evaluation/](evaluation/README.md).

## Repository layout

| folder | what it holds | README |
|--------|---------------|--------|
| `pipeline/` | The three stage scripts and what they share: output layout, common options, run records. `plantorv.py` at the root runs all three | [pipeline/](pipeline/README.md) |
| `segmentation/` | `SAMModel` (SAM 1, MobileSAM, SAM 2, SAM 2.1) and `FastSAMModel`, which segment everything and filter; `SAM3Model` and `VLM1Model`, which segment the concepts a VLM names. YAML configs in `segmentation/conf/` | [segmentation/](segmentation/README.md) |
| `scene_understanding/` | The annotators, remote `GPTAnnotator` and local `DAMAnnotator`, and `ConceptInventory`, which names the concepts SAM 3 and VLM1 segment | [scene_understanding/](scene_understanding/README.md) |
| `depth/` | Depth sources (sensor, Depth Anything V2 and 3) and the per-object depth and 3D point | [depth/](depth/README.md) |
| `mapping/` | Femto Mega calibration, depth-to-colour reprojection, point-cloud generation | [mapping/](mapping/README.md) |
| `llm_interface/` | Git submodule ([idra-lab/llm_interface](https://github.com/idra-lab/llm_interface)): the backend-agnostic LLM layer, `BaseLLM`, one package per provider, YAML configs in `llm_interface/conf/` | [LLM backbone](docs/llm_backbone.md) |
| `aruco/` | ArUco marker detection and generation, the ground truth of the evaluation | [aruco/](aruco/README.md) |
| `evaluation/` | Matching, metrics, the VLM-only baseline and the paper tables | [evaluation/](evaluation/README.md) |
| `scripts/` | Checkpoint installer, depth and mask previews, cluster jobs | [scripts/](scripts/README.md) |
| `scripts/pointcloud/` | Point clouds, geometric clustering and semantic segmentation (Open3D-ML, Pointcept) | [scripts/pointcloud/](scripts/pointcloud/README.md) |
| `utility/` | Shared logging (compact console and rotating file, via `loguru`), JSON and mask helpers | |
| `tests/` | Headless unit tests | [tests/](tests/README.md) |
| `ros_ws/` | ROS 2 workspace: bringup, behaviour trees, planner bridge, scene service | [ros_ws/src/plantorv/](ros_ws/src/plantorv/README.md) |
| `models/` | Local checkpoints (git-ignored), filled by `scripts/install_models.py`: SAM under `models/sam/`, DAM under `models/dam/`, Open3D-ML models in their own subdirectories | [scripts/](scripts/README.md#model-checkpoints) |
| `docs/` | Sphinx API reference, built with `make docs` | |
| `.dev-config/` | Ruff and Pyright settings | [.dev-config/](.dev-config/README.md) |

## PLANTOR integration

[PLANTOR](https://github.com/icosac/plantor_tp)'s web GUI can drive this pipeline
directly: its first workflow step takes one picture of the workspace, runs
segmentation, annotation and depth over it, and plans against the objects that come back.
The bridge is the scene service in
`ros_ws/src/plantorv/plantorv_ros/plantorv_ros/scene_service.py`, an HTTP server
that runs one capture per request in this environment:

```shell
ros2 run plantorv_ros scene_service --port 8010
```

It starts no camera unless a request asks it to and stops none, so it can be used
while an experiment is running. See [INTEGRATION.md](../INTEGRATION.md) for the
whole flow, the defaults it captures with, and its HTTP reference.

The world-frame coordinates PLANTOR plans with need the camera pose, recorded once per
camera or robot placement; see [World-frame coordinates](depth/README.md#world-frame-coordinates).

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

Format, lint, type-check and test (via the `Makefile`):

```bash
make check      # format-check + lint + typecheck
make format     # ruff check --fix, then ruff format
make lint       # ruff check .
make typecheck  # pyright
make test       # pytest, see tests/README.md
make docs       # Sphinx API reference into docs/_build/html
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

Ruff and Pyright read their settings from [.dev-config/](.dev-config/README.md). Read that
README before editing the Pyright config: its paths resolve differently from Ruff's, and
getting them wrong makes Pyright check zero files and still pass.
