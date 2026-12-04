# Pipeline

The stage scripts and what they share. The pipeline is three scripts, each reading what the
previous one left on disk:

```bash
python3 -m pipeline.segment        --input-dir dataset/rgb --output-dir output
python3 -m pipeline.annotate       --input-dir output/output_segmentation --output-dir output
python3 -m pipeline.estimate_depth --input-dir output/output_segmentation --output-dir output
```

| stage | script | details |
|-------|--------|---------|
| Segmentation | [segment.py](segment.py) | [segmentation/](../segmentation/README.md) |
| Scene understanding | [annotate.py](annotate.py) | [scene_understanding/](../scene_understanding/README.md) |
| Depth estimation | [estimate_depth.py](estimate_depth.py) | [depth/](../depth/README.md) |

The rest of the package is what the stages have in common:

- [artifacts.py](artifacts.py) defines the files the stages exchange.
- [cli.py](cli.py) defines the options they share.
- [provenance.py](provenance.py) writes the record of what each stage was configured with.
- [run.py](run.py) runs the three stages back to back; the root `plantorv.py` calls it.

- [Running the stages](#running-the-stages)
- [Frames and outputs](#frames-and-outputs)
- [Options](#options)
- [Run records](#run-records)
- [Inspecting the segmentation](#inspecting-the-segmentation)

## Running the stages

Segmenting is the expensive step and only the first script does it, so trying another
annotator or another depth backend costs one run of that stage alone:

```bash
python3 -m pipeline.annotate --input-dir output/output_segmentation --output-dir output \
    --llm-config llm_interface/conf/azure_claude-opus46.yaml
```

Run all three in a row when nothing is being swapped:

```bash
python3 plantorv.py --input-dir dataset/rgb --output-dir output
```

The stages read whole directories. To try a single frame, put it in a folder of its own
(copy it, or link it with an absolute path; a relative symlink resolves from the folder
the link is in):

```bash
mkdir -p one_image && cp dataset/rgb/rgb_dataset_20.png one_image/
python3 -m pipeline.segment --input-dir one_image --output-dir output_one --view-masks
```

Without CUDA, add `--device cpu`; the default `cuda` stops the stage when no GPU is found.

Clean generated outputs if you want a fresh run (this removes `output/`, `results/` and
the root `*.log` files):

```bash
make clean_output
```

## Frames and outputs

Frames are read as numbered PNGs and identified by the number their name ends with, so
`rgb_dataset_7.png` is frame 7 in every stage. Segmentation writes the crops, boxes and
masks of each frame under `<output-dir>/output_segmentation/frame_<N>/`; annotation and
depth estimation each fill their own fields of `<output-dir>/output_img<N>.json`, which is
what `evaluation/run_evaluation.py` reads. Neither of the two owns that file, so they can
run in either order and either can run again on its own.

## Options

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
| `--view-masks` | off | Write and open the HTML mask viewer; SAM 3 and VLM1 configurations only |
| `--depth-source` | `sensor` | `sensor`, `depth-anything-v2`, or `monocular` |
| `--depth-association` | `bbox-center` | `bbox-center` or `mask-median`: how one depth is taken per object |
| `--depth-model` | source-dependent | Override the inferred-depth checkpoint ID |
| `--depth-device` | auto | Inferred-depth device, independent of segmentation |
| `--depth-focal-length-px` | `1138.1085` | Focal length used for Depth Anything 3 metric scaling |
| `--depth-process-res` | `504` | Depth Anything 3 processing resolution |

Every flag belongs to the stage that uses it, and `plantorv.py` accepts all of them.
`pipeline/annotate.py` takes `--llm-config` (default: `llm_interface/conf/azure_gpt52.yaml`) for
`--annotator gpt`, and `--dam-model`, `--dam-device`, `--dam-query`, `--dam-temperature`,
`--dam-top-p` and `--dam-max-new-tokens` for `--annotator dam`. `pipeline/segment.py` takes
`--segmenter-config`; run any script with `--help` for the exact defaults.

## Run records

Every stage writes what it was configured with next to what it produced --
`segmentation_config.yaml` inside `output_segmentation/`, `annotation_config.yaml` and
`depth_config.yaml` in the run directory. Nothing reads them back; they are there so that
two runs can be told apart. See
[Segmentation configuration](../segmentation/README.md#segmentation-configuration).

## Inspecting the segmentation

Inspect what the segmentation model is producing before filtering:

```bash
python3 -m pipeline.segment --debug-masks
```

This writes overlays and individual masks under
`<output-dir>/segmentation_outputs/debug/` and logs why each mask was kept or dropped.
`--view-masks` is different: it writes a self-contained view of the final masks, but only
the concept backends (`SAM3Model`, `VLM1Model`) implement that viewer. With any configuration
other than a SAM 3 or VLM1 one, the flag has no output.

To draw the masks of a finished run over its frames, use
[scripts/viz_mask_overlay.py](../scripts/README.md#other-scripts).
