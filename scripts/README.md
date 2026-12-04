# Scripts

Helpers around the pipeline: downloading checkpoints, previewing data, point clouds, and
cluster jobs. Run them from the repository root.

| script | what it does |
|--------|--------------|
| [install_models.py](install_models.py) | Downloads model checkpoints into `models/`. See [Model checkpoints](#model-checkpoints) |
| [monocular_depth.py](monocular_depth.py) | Smoke test of the Depth Anything 3 model on one image. See [depth/](../depth/README.md#monocular-depth-anything-3) |
| [depth_preview.py](depth_preview.py) | Turns raw 16-bit depth PNGs into viewable colour previews |
| [viz_mask_overlay.py](viz_mask_overlay.py) | Draws the masks of a segmentation run over its frames |
| [pointcloud/](pointcloud/README.md) | Point clouds from RGB-D pairs: geometric clustering and semantic segmentation |
| [PBS/](PBS/), [sbatch/](sbatch/) | Cluster jobs. See [Cluster jobs](#cluster-jobs) |

- [Model checkpoints](#model-checkpoints)
- [Other scripts](#other-scripts)
- [Cluster jobs](#cluster-jobs)

## Model checkpoints

Checkpoints are fetched by [scripts/install_models.py](install_models.py) into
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

What each checkpoint is for:

| checkpoints | used by | details |
|-------------|---------|---------|
| `sam_h`, `sam_l`, `sam_b`, `mobile_sam`, `sam2*`, `sam2.1*`, `FastSAM-*` | segmentation | [segmentation/](../segmentation/README.md) |
| `sam3` (gated) | segmentation with SAM 3 | [Getting the weights](../segmentation/README.md#getting-the-weights) |
| `dam_3b` | the local `DAMAnnotator` | [scene_understanding/](../scene_understanding/README.md#local-describe-anything) |
| `randlanet_s3dis`, `pointtransformer_s3dis` | point-cloud semantic segmentation | [pointcloud/](pointcloud/README.md) |

## Other scripts

Make the raw depth frames viewable. They store millimetres in a uint16 PNG, so an image
viewer shows them almost black; this rescales each map over its own valid range and applies
a colormap, optionally next to the matching RGB frame:

```bash
python3 -m scripts.depth_preview dataset/depth --rgb-dir dataset/rgb   # writes output/depth_preview/
```

Draw the masks of a segmentation run over its frames, one colour per mask:

```bash
python3 -m scripts.viz_mask_overlay output/output_segmentation --boxes   # writes output/mask_overlay/
```

Both take a single file or frame directory as well as a directory of them, and `--show`
to open a window per image. Run them with `--help` for the remaining options.

## Cluster jobs

PBS jobs for the university cluster, each loading the Python and CUDA modules and the
repository's `.venv`:

```bash
qsub scripts/PBS/generation.sh       # the whole pipeline (plantorv.py)
qsub scripts/PBS/aruco_detector.sh   # the ArUco annotations
qsub scripts/PBS/evaluation.sh       # the evaluation
```

[sbatch/sbatch.sh](sbatch/sbatch.sh) is the Slurm job used for the full experiment grid: it
runs the root `exec_eval.sh`, which loops over the segmentation configurations, LLM
configurations, depth sources and depth associations listed at its top.
