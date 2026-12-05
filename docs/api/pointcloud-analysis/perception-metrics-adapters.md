# Perception box record adapter

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUPerceptionBoxRecordAdapter`

Add the [box fitter](./object-boxes-3d.md), the adapter, and
[`GPUPerceptionMetrics`](../gpu-raster/perception-metrics.md#gpuperceptionmetrics) in one command graph. Pass the fitter’s
`output.boxes` directly to the adapter. The constructor imports the canonical v1 record layout and
accepts both OK and partial fits. `getGPUPerceptionBoxRecordParameterValues` packs a common origin,
up, projected horizontal axis, and angular tolerance as expressed in the records’ frame. The adapter
projects centres into these axes, rebases yaw, and maps the v1 full extents from [heading, up,
cross] to [heading, cross, up]. Pass `centerYaw` and `size` into the metric and `confidence` into
the AP score port. Unusable fits and boxes outside the common gravity tolerance produce NaN geometry
and confidence with `output.validity = 0`. Choose caller-owned scene IDs and class grouping as
needed.
