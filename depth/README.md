# Depth estimation

Third stage of the pipeline: gives every object a depth, a 3D point in the camera frame and,
when the camera pose is recorded, a 3D point in the robot's world frame. `pipeline/estimate_depth.py`
reads the segmentation output and fills its fields of `<output-dir>/output_img<N>.json`:

```bash
python3 -m pipeline.estimate_depth --input-dir output/output_segmentation --output-dir output
```

Two independent choices decide the result:

| flag | values | decides |
|------|--------|---------|
| `--depth-source` | `sensor` (default), `depth-anything-v2`, `monocular` | where the depth map comes from: the Femto Mega depth frames of `--depth-dir`, or a model run on the RGB frame. See [Depth sources](#depth-sources) |
| `--depth-association` | `bbox-center` (default), `mask-median` | how one depth is taken per object. See [Depth association](#depth-association) |

The depth providers live in this package ([depth_provider.py](depth_provider.py),
[depth_anything.py](depth_anything.py), [depth_factory.py](depth_factory.py)); the camera
calibration and the depth-to-colour reprojection they use live in
[mapping/](../mapping/README.md).

- [Depth association](#depth-association)
- [The 3D point](#the-3d-point)
- [World-frame coordinates](#world-frame-coordinates)
- [Depth sources](#depth-sources)
  - [Monocular Depth Anything 3](#monocular-depth-anything-3)

## Depth association

[`mapping/`](../mapping/) attaches a 3D position to each annotated object. The depth and colour
sensors of the Femto Mega do not share a viewpoint, so a depth pixel and a colour pixel with
the same coordinates are not the same point in the scene: the depth frame has to be
reprojected into the colour frame first.

- [`mapping/camera_model.py`](../mapping/camera_model.py) holds the calibration as module
  constants — per-sensor intrinsics, Brown-Conrady distortion coefficients, and the
  rotation/translation between the two sensors. They are hardcoded for the Femto Mega, so a
  different camera means editing this file.
- [`mapping/rgbd_mapper.py`](../mapping/rgbd_mapper.py) does the reprojection: undistort depth
  pixels to normalised coordinates, transform them into the colour frame, project back
  through the colour intrinsics, and keep the points that land inside the image.

`main_coords` is the entry point the pipeline uses. It takes the RGB frame, the depth frame
and the annotation dictionary, and adds these keys per object:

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
which is what [`evaluation/depth_correlation.py`](../evaluation/depth_correlation.py) reads.
`object_depth_mm` holds the same number under a name that does not claim where it was
measured, and `depth_association` records which strategy actually produced it (`bbox-center`
for an object that fell back).

## The 3D point

`object_point_camera_m` is the object as `[x, y, z]` **metres in the colour camera's optical
frame**: x to the right of the image, y down it, z along the optical axis, origin at the
colour sensor. It is obtained by undistorting one pixel to normalised coordinates through the
colour intrinsics and scaling by the depth, so `z` is the same number `object_depth_mm`
carries, in metres. `object_point_pixel` is the `[u, v]` it was back-projected through.

## World-frame coordinates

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

[`mapping/camera_model.py`](../mapping/camera_model.py) records the colour intrinsics at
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


## Depth sources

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
[Depth association](#depth-association) above for what the two write into the JSON.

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

### Monocular Depth Anything 3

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

