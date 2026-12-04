# ArUco ground truth

The evaluation compares the pipeline's objects against ArUco markers placed on them. This
folder detects those markers and turns them into per-frame annotations, and generates the
marker images to print.

| file | what it is |
|------|------------|
| [aruco_detector.py](aruco_detector.py) | Detects the markers in each frame, estimates their pose, and writes one annotation per frame |
| [generate_aruco.py](generate_aruco.py) | Generates printable marker images |
| [camera.yaml](camera.yaml) | Colour camera matrix and distortion used for pose estimation |
| [config.yaml](config.yaml) | Marker size, which marker is the world origin and the robot base, and which object each marker sits on |

## Annotate the dataset

Generate ArUco annotations from the configured RGB/marker image folders:

```bash
python3 aruco/aruco_detector.py \
  --clean_dir dataset/rgb_aruco \
  --tag_dir dataset/rgb_aruco \
  --out_dir output_aruco \
  --camera_yaml aruco/camera.yaml \
  --config_yaml aruco/config.yaml
```

Frames are paired by the number their file name ends with. Add `--display-images` to look at
each detection before moving on; it is off by default so batch and headless runs are not
interrupted. The output directory is what the [evaluation](../evaluation/README.md) reads
through its `--aruco-dir` (default `output_aruco`).

On the cluster, `qsub scripts/PBS/aruco_detector.sh` runs the same detection (see
[scripts/](../scripts/README.md#cluster-jobs)).

## Markers and objects

[config.yaml](config.yaml) maps every marker ID to the object it is stuck to, with the
transform from the tag to the object (`T_object_tag`). The markers are 9.5 cm wide
(`marker_size_m`), marker 1 is the world origin and marker 2 the robot base. Adding an object
to the scene means adding its marker ID here.

## Generate markers

```bash
python3 aruco/generate_aruco.py 12 --size 800 --description "Small red Lego block"
python3 aruco/generate_aruco.py --validate
```

Markers come from `DICT_6X6_250` unless `--dictionary` says otherwise. Every generated
image is recorded in a JSON dictionary with its ID and description; `--validate` checks that
the files it lists still exist.

The generated images are listed in `aruco_markers.json` unless `--output-dictionary` names
another file.

This folder lists its own dependency, `opencv-contrib-python`, in
[requirements.txt](requirements.txt); the main `requirements.txt` installs
`opencv-python` instead.
