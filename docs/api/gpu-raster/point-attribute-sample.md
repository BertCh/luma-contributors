# Point attribute sampling

Sample axial depth, XYZ and surface normals at pixels, and measure point-pair distances.

Import the public API from `@luma-contributors/analysis/raster-analysis`.

## `GPUPointAttributeSample`

Pass the MoGe-2 outputs `pointMap`, `normals` and `validity` directly into the contributor. Bind
`geometry.status.complete` as `inputComplete` when the caller requires a complete upstream estimate.
A present certificate admits a frame only when its word equals one. `pixelOrigin` defaults to
`'center'`, the only supported convention. Query `(0, 0)` addresses the center of the top-left
pixel. The valid image domain is `[-0.5, width − 0.5) × [-0.5, height − 0.5)`.
Every input and output is one packed view. The output views are caller-owned and must have the exact
row counts of `points` and `pairs.indices`.

For the text-pointing handoff, bind `GPUTextPointing.output.pixelPoints` directly to the sampler's
`points`. It already contains packed integer-center XY (`float32x2`) and fills unused rows with NaN.
The four-word text-pointing record includes normalized coordinates. At a Molmo JSON boundary,
convert absolute edge-origin `x` and `y` with the shared `pixelEdgeToCentre` helper before packing
native XY. Use `pixelCentreToEdge` for the reverse conversion. [Camera geometry
contracts](../analysis-core/camera-geometry.md)

The sampler requires each nonzero-weight bilinear corner to have a nonzero validity word, finite
metric XYZ with positive Z, and a finite normal of length at least `1e-12`. It normalizes the
weighted normal. Queries in the outer half-pixels skip bilinear sampling. Those queries, missing
bilinear support and unusable blends use the inclusive
Euclidean pixel radius (`searchRadius`, integer 0–8, default 2). It resolves close squared-distance
comparisons using the exact dyadic pixel predicate, then breaks actual ties by uppermost row and
then leftmost column. A zero radius disables fallback for fractional coordinates. Out-of-image and
nonfinite queries are invalid. The radius changes the compiled loop bound. Image, query and pair
contents can change on GPU graph replay.

`output.depth` is the Z component of `output.positions` in metres. When the caller requests
`output.range`, it receives the Euclidean norm of sampled XYZ, the measurement described by Molmo
3's published Point to Depth task. For example, `(3, 0, 4)` has depth `4` and range `5`. A range
that overflows float32 is NaN and leaves axial depth, the normal and geometry validity usable.
[Molmo 3 Appendix A.2](https://allenai.org/papers/molmo3#page=30)

For valid rows, map `output.normals` to `points_normal.nx`, `.ny` and `.nz`. If `output.validity` is
zero, preserve the source query row and emit `depth: -1` and null normal components. The GPU retains
its NaN convention for missing numeric output. [Ai2 structured output
schema](https://huggingface.co/allenai/Molmo3-8B#grounding-output)

For example, a masked native query at `(1, 0)` in a 2 × 1 image with no fallback has GPU validity
`0` and NaN attributes. Its decoded entries use edge-origin coordinates.

```json
[
  {"type":"points_3d","coordinates":[{"mm_ix":0,"x":1.5,"y":0.5,"x_norm":0.75,"y_norm":0.5,"depth":-1}]},
  {"type":"points_normal","coordinates":[{"mm_ix":0,"x":1.5,"y":0.5,"x_norm":0.75,"y_norm":0.5,"nx":null,"ny":null,"nz":null}]}
]
```

Pair mode measures all three camera axes between the sampled positions. Duplicate, reversed and self
pairs are accepted. A bad index, unusable endpoint, or nonfinite rounded float32 distance yields NaN
distance and zero pair validity. Output validity is binary in both modes. The sample and optional
distance stages share the GPU-resident rows and require no scratch buffers. Outputs in separate
dispatches may share a caller buffer at disjoint logical byte ranges. Within a dispatch, writable
binding ranges must be disjoint, and a writable buffer must be separate from read-only buffers.

The sampler and pair stages use the published graph APIs and shared analysis WGSL. The published
`GPUPairwisePointDistance` accepts float32 XY and raw binary64 XY layouts. This contributor uses the
shared scaled planar norm and difference helpers to compute the XYZ norm without a premature float32
conversion. Sampling blends and metric distances follow the device's float32 arithmetic, including
its handling of subnormals.

Each axis supports up to 4,096 pixels, with a total cap of 8,388,608 pixels. Query and pair
views each support up to 65,536 rows.

## `GPUPointAttributeSampleOperation`

In a named `GPUGraph`, bind the packed point and geometry inputs by name. The operation exposes the
sampled positions, axial depth, normals and validity, with optional range and pair destinations. Its
lowering requires the same shapes and formats as the command producer.
