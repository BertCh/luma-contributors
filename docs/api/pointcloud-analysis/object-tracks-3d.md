# 3D object tracks

Lift video masks or point tracks into metric trajectories with velocity and gap status.

Import the public API from `@luma-contributors/analysis/pointcloud-analysis`.

## `GPUObjectTracks3D`

Add `GPUObjectTracks3D` to a command graph with `graph.add(producer)`. Use
`GPUObjectTracks3DOperation` to connect named single-chunk values in a mixed GPUGraph. The default
ID is `gpu-object-tracks-3d`. The caller owns the views. Each destination has exactly
`objectIds.length * frameCount` trajectory rows in object-major order, then frame-major order. The
stamp destination packs four scalar uint32 words per trajectory row. Each clip uses the same pixel
grid for geometry, labels and tracks.

| Input | Layout |
| --- | --- |
| `objectIds` | One `uint32` per output object, strictly ascending and unique in `[0, 0xfffffffe]`. |
| `frameStamps` | Packed `uint32[frame, word]` using `GPU_FRAME_STAMP_LAYOUT`. Unsigned frame indices and signed integer microsecond timestamps both increase strictly. Irregular spacing is supported. |
| `labels` | Optional `uint32` raster stack, indexed `[frame, y, x]`. `labelEncoding` defaults to `'slot'`, indexing `objectIds` or the per-frame map. Explicit `'object-id'` accepts stable-ID rasters such as propagated labels. `0xffffffff` is background in either encoding. |
| `labelSlotObjectIds` | Optional packed `uint32[frame, label slot]` stable-ID table for slot-mode `labels`. The slot count is inferred from its length. A slot can refer to a different stable ID in each frame. The missing sentinel and unselected mapped IDs admit no samples. Zero is a valid ID. |
| `pointTracks` | Optional packed scalar float32 `positions[query, frame, xy]` in integer-centre coordinates and float32 `occlusion[query, frame]` logits. Supply `validity[query, frame]` and one caller-associated ID per query. A finite logit above zero marks hidden, including a prediction outside the image. |
| `geometry` | Provide either `depth[frame, y, x]` plus `intrinsics[frame]` as float32x4 `(fx, fy, cx, cy)`, or a float32x3 `pointMap[frame, y, x]`. Optional per-pixel validity is uint32. Depth is positive axial Z in metres. |
| `cameraToWorld` | Optional `transform[frame, 3, 4]` as row-major float32 `[R \| t]`, where translation is in metres. The contributor rejects nonfinite poses and rotations that fail the row Gram, column Gram or determinant checks at the shared 0.002 rigidity tolerance. Optional `validity[frame]` can also exclude a frame. Rejected frames contribute no geometry. |
| `inputComplete` | Optional one-word clip certificate. One permits `output.status.complete = 1` if the ID and stamp tables are also accepted. Partial observations remain available when the certificate is zero. |

Positions and intrinsics use the shared integer-centre convention with the first pixel centre at
`(0, 0)`. Pixel `(i, j)` has half-open extents `[i - 0.5, i + 0.5)` and `[j - 0.5, j + 0.5)`. A
point query reads its containing cell. The depth route uses the fractional query to define the
pinhole ray with the shared `unprojectPinhole` math. The point-map route gathers the cell's XYZ
directly. Both require finite camera XYZ and positive camera Z. Without poses the reported
coordinate differences are between per-frame camera coordinates and include apparent motion induced
by a moving camera.

Each admitted labeled pixel and visible query receives equal weight. Repeated queries and pixels
seen by both sources contribute independently. The contributor computes one median in each output
axis and averages the middle two values for even populations. It uses published `GPUSort` for the
stable coordinate-first, object/frame-second sorts, shared segment offsets to find each group, and
published `GPUScan` to link each valid observation to its immediate valid predecessor. Velocity
subtracts the 64-bit microsecond timestamps before converting the difference to seconds, including
across skipped frames. The first observation and missing observations carry NaN velocity and zero
`velocityValidity`. There is no gap interpolation.

With poses, the median `m` is computed after rotation and the published float32 XYZ is `m + t`. A
translation common to all samples commutes with the coordinate-wise median. The velocity numerator
is `(m_current - m_previous) + (t_current - t_previous)`, so a constant large origin cancels before
it can erase small motions. The even-median remainder can recover low bits exposed by translation.
With equal translations, velocity uses the rounded medians unless cancellation with the common
translation makes a discarded midpoint bit visible in a published position. Published XYZ
rounds to the precision of its world coordinates.

Use `validity` for usable spatial observations and `gap` for missing rows. `occlusion` is one on
missing rows with a valid hidden query and no valid visible in-frame query. A missing mask alone is
a gap. Missing triples contain NaNs. Output `frameStamps` copies the four input words at each
trajectory row, including gaps. An incorrectly ordered stamp table suppresses all velocities. An
invalid ID table publishes missing IDs and gap rows. `status.complete` certifies accepted IDs, stamp
ordering and any supplied upstream completeness, and allows intentional no-data gaps. Geometry
calibration and depth scale across frames remain caller responsibilities.

Grid dimensions, counts, contexts and view topology are fixed at graph declaration. Input view
contents are updateable across submissions. Outputs must have disjoint aligned binding ranges and
must be separate from inputs. The velocity destinations also require separate physical buffers from
observation validity because the velocity pass reads validity.

## `GPUPointTrackPixelCentres`

Convert packed query-major XY pairs from the edge-origin coordinates published by
`GPUVideoPointTracking` to integer-centre coordinates for `GPUObjectTracks3D`. Add the producer to
the command graph between those two stages. The default ID is `gpu-point-track-pixel-centres`.

| Port | Layout |
| --- | --- |
| `positions` | Packed scalar `float32` XY pairs in `[query, frame, xy]` order. Supply 1 to 4,194,304 pairs. |
| `output` | A packed `float32` destination of the same length in a separate buffer from `positions`. |

The conversion subtracts 0.5 from each coordinate and preserves pair order. A negative edge
coordinate that would round to −0.5 uses the next lower float32 value to keep it outside the image.
Pass the tracker’s
validity and occlusion views directly to the consumer. The input and output views are fixed at
declaration and can be reused across submissions.

## `GPUObjectTracks3DOperation`

Bind named single-chunk inputs and outputs in a `GPUGraph`. Declare the object count, common grid
and frame count, and resolve the stamped trajectory, velocity, validity and evidence outputs by
name.
