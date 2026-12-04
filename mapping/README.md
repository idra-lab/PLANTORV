# Mapping

Camera geometry for the Femto Mega: its calibration, the reprojection of depth frames into
the colour frame, and the conversion of RGB-D pairs into point clouds. The
[depth stage](../depth/README.md) uses the first two to give every object a depth and a 3D
point; the [point-cloud scripts](../scripts/pointcloud/README.md) use the last.

The depth and colour sensors of the Femto Mega do not share a viewpoint, so a depth pixel
and a colour pixel with the same coordinates are not the same point in the scene: the depth
frame has to be reprojected into the colour frame first.

| module | what it holds | needs Open3D |
|--------|---------------|--------------|
| [camera_model.py](camera_model.py) | The calibration as module constants: per-sensor intrinsics, Brown-Conrady distortion coefficients, and the rotation/translation between the two sensors. Also the intrinsic scaling, back-projection and camera-to-world helpers | no |
| [rgbd_mapper.py](rgbd_mapper.py) | `RGBDMapper`, which reprojects depth into the colour frame, and `attach_object_depths`, which gives each object its depth and 3D point | no |
| [rgbd_pointcloud.py](rgbd_pointcloud.py) | `RGBDPointCloudGenerator`: an RGB-D pair to a coloured point cloud | yes |
| [geometric_clustering.py](geometric_clustering.py) | Plane removal (RANSAC), DBSCAN clustering and label-image comparison | yes |

## Calibration

The calibration is hardcoded for the Femto Mega, so a different camera means editing
[camera_model.py](camera_model.py). The colour intrinsics are recorded at **640x360** and
**640x480** only; a frame whose size is a uniform scaling of one of them gets scaled
intrinsics, and a frame of any other aspect ratio gets none. The details, and how the
reprojection and the back-projection use them, are in
[depth/README.md](../depth/README.md#world-frame-coordinates).

The camera-to-world transform is not part of the calibration: it changes whenever the camera
or the robot moves, so it is recorded by a ROS node into
`plantorv_bringup/config/camera_to_world_transform.yaml`. See
[World-frame coordinates](../depth/README.md#world-frame-coordinates).

## Reprojection

`RGBDMapper` undistorts depth pixels to normalised coordinates, transforms them into the
colour frame, projects them back through the colour intrinsics, and keeps the points that
land inside the image. `attach_object_depths` builds on the aligned depth map:

```python
from mapping.rgbd_mapper import attach_object_depths

image_dict = attach_object_depths(
    image_dict,
    aligned_depth_mm,
    masks=sam.last_masks,
    association="mask-median",
)
```

## Open3D

Open3D is not installed in the main `.venv` (see
[Why there are two environments](../scripts/pointcloud/README.md#why-there-are-two-environments)).
The package therefore resolves its Open3D-backed helpers lazily: importing the camera model or
the mapper works without Open3D, and reaching `RGBDPointCloudGenerator` or the clustering
helpers without it raises an `ImportError` that names the environment to use.
