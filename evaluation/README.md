# Evaluation

Scores a pipeline run against the [ArUco ground truth](../aruco/README.md): matches every
detected object to the marker on it, then measures how well it was named, placed and ranged.

| module | what it does |
|--------|--------------|
| [run_evaluation.py](run_evaluation.py) | The evaluation itself: matching, metrics, CSV tables, `summary.json` and figures |
| [matching.py](matching.py), [metrics.py](metrics.py), [depth_correlation.py](depth_correlation.py), [visualization.py](visualization.py) | Its building blocks |
| [only_vlm.py](only_vlm.py) | The VLM-only baseline: one model call per frame replaces the whole pipeline |
| [build_table_pipeline.py](build_table_pipeline.py), [build_table_depth_ablation.py](build_table_depth_ablation.py), [build_table_baseline.py](build_table_baseline.py) | LaTeX tables for the paper, built from finished runs |

## Run the evaluation

Run it after the pipeline output (`output/`) and the ArUco annotations (`output_aruco/`)
exist:

```bash
python3 -m evaluation.run_evaluation
```

| flag | default | meaning |
|------|---------|---------|
| `--seg-dir` | `output` | The pipeline run to score: its `output_img<N>.json` files |
| `--aruco-dir` | `output_aruco` | The ArUco annotations |
| `--rgb-dir` | `dataset/rgb` | The frames, for the figures |
| `--output-dir` | `results` | Where the tables, `summary.json` and figures go |
| `--images` | frames 1 to 104 | Which frames to score |

Localization is measured twice. In pixels, between the bounding box centre and the ArUco
tag box centre. In millimetres, between the 3D point the depth stage estimated for the
object (`object_point_camera_m`, which depends on the depth association the run used) and
the ArUco object position, both in the camera frame. `evaluation.csv` holds both positions
of every match, `depth_evaluation.csv` the depth errors, and `summary.json` the statistics
of both errors, variances included, together with the depth metrics.

On the cluster, `qsub scripts/PBS/evaluation.sh` runs the same evaluation (see
[scripts/](../scripts/README.md#cluster-jobs)).

## VLM-only baseline

[only_vlm.py](only_vlm.py) asks a single vision LLM, once per frame, to list the objects,
box them and estimate their distance, so its result can be compared file by file with the
pipeline's:

```bash
python3 -m evaluation.only_vlm                      # query every frame, then evaluate
python3 -m evaluation.only_vlm --skip-annotation    # rebuild tables and figures only
python3 -m evaluation.only_vlm --rebuild-from-raw   # re-read earlier raw answers, no queries
```

Annotations already on disk are reused, so an interrupted run only pays for the frames that
are missing; `--overwrite` queries every frame again. The model is chosen with
`--llm-config`, as for the annotator (see [LLM backbone](../docs/llm_backbone.md)).

## Paper tables

Each run is expected under `results/results_<segmentation>_<vlm>[_<depth>]_<association>`
(the baseline under `results/results_only_<vlm>`). The table builders read the metrics left
there and print the LaTeX body:

```bash
python -m evaluation.build_table_pipeline --depth sensor --association mask-median
python -m evaluation.build_table_depth_ablation --segmentation sam3 --vlm gpt54
python -m evaluation.build_table_baseline --models gpt54 gpt55 --confidence-intervals
```

`--confidence-intervals` adds a percentile bootstrap interval after every error, and
`--ci-maths` writes the interval on the value instead. The pipeline and depth-ablation
tables also take `--position-mm`, which adds the metric position error. Run any of them with
`--help` for the rest.
