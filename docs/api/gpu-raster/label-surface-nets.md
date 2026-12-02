---
title: Label surface nets
description: Extract shared indexed interfaces between labels in a 3D categorical volume.
---

# Label surface nets

## `GPULabelSurfaceNets`

Import `GPULabelSurfaceNets` from `@luma-contributors/analysis/raster-analysis` and attach it
with `graph.add(new GPULabelSurfaceNets(props))`. Supply the grid dimensions `nx`, `ny`,
`nz` and packed `uint32` labels. Sample `(x, y, z)` uses row `x + nx * (y + ny * z)`.
Each axis needs 2–1,024 samples, with at most 2,097,152 samples in total.

An optional packed `uint32` validity view uses the same row order. A zero validity word or
a label of `0xffffffff` marks a missing sample. Zero is a usable label. A cell touching a
missing sample is ineligible. The contributor accepts a local planar spatial context with a
native metric. Positions are in unit sample-index coordinates. Apply the volume transform
to the positions to recover their physical coordinates.

### Mesh construction and capacity

Each eligible cell with differing corner labels contributes one vertex at the mean of its
crossing-edge midpoints. A sample edge with different endpoint labels contributes a quad
when all four incident cells exist and are eligible. Both labels share the quad. Its diagonal
runs from the highest-row incident cell to the opposite cell. Vertices are ordered by
x-fastest cell row. Triangles are ordered by owning cell and then by edge axis X, Y, Z.

| Output view | Packed format | Rows |
| --- | --- | --- |
| `positions` | `float32x3` | Vertex capacity |
| `triangles` | `uint32x3` | Triangle capacity |
| `labelPairs` | `uint32x2` | Triangle capacity, with each pair in ascending order |
| `sourceCellRows` | `uint32` | Triangle capacity, with each row identifying the owning cell in the `(nx - 1, ny - 1, nz - 1)` grid |
| Each `status` view | `uint32` | One |

Triangle index order follows the interface direction from the lower label to the higher
label. Reverse the order to take the other side. A zero-area triangle has no geometric
normal.

Allocate distinct one-row views for the nine status fields.

| Status view | Meaning |
| --- | --- |
| `vertexCount` | Stored position prefix, clamped to vertex capacity. |
| `count` | Stored prefix of triangles, label pairs and source rows. It ends at triangle capacity or the first triangle referencing an unavailable vertex. |
| `requiredVertexCount`, `requiredCount` | Exact vertex and triangle totals before truncation. |
| `overflow` | One when either capacity drops rows. |
| `complete` | One when the full eligible mesh fits at the attained smoothing iteration. |
| `iterationCount` | Number of smoothing sweeps executed. |
| `converged` | One when smoothing is enabled and the mesh is empty or a sweep leaves positions unchanged. |
| `iterationLimitReached` | One when the last permitted sweep still moves vertices. The contributor publishes the resulting mesh. |

The two primary capacities are independent and capped at 11,184,810 rows each, subject
to device binding limits. Dense label changes can require more triangles than one binding
can hold. Zero capacity can be used to query the exact totals. An odd triangle capacity can
retain one triangle of the last quad. Output rows beyond the reported prefixes are
unspecified.

### Smoothing and replay

`maximumIterations` defaults to zero and accepts integers up to 32. Each Jacobi sweep proposes
moving a vertex halfway toward the mean of its eligible neighbors across crossed faces, then
clamps the proposal to its generating cell. The sweep accepts a move only when it preserves
incident triangle winding for every combination of old and proposed positions at the other
vertices of those triangles. Smoothing preserves indices and label pairs.
A sweep that leaves float32 positions unchanged stops subsequent sweeps. An empty mesh
converges in zero sweeps. All three smoothing status words are zero when smoothing is
disabled.

Label and validity contents can change between submissions. The dimensions, optional
view presence, all view identities and shapes, spatial context and smoothing budget are
fixed at construction.

Supply a shell of a real background label around a foreground to extract its exterior.
Volume boundaries and missing data can produce open edges or unreferenced vertices.
At material junctions, multiple surfaces can meet at an edge or vertex. Checkerboard
faces can give a single pair four incident triangles on one edge. Disconnected interfaces
in the same cell share its vertex. Smoothing may create coincident vertices or zero-area
triangles. The `complete` word certifies extraction coverage under these rules.

See [A High-Performance SurfaceNets Discrete Isocontouring Algorithm](https://arxiv.org/abs/2401.14906) by Schroeder, Tsalikis, Halle and Frisken.

{/* lens:GPULabelSurfaceNets */}
