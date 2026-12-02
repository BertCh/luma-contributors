---
title: Physarum transport network
---

# Physarum transport network

## `GPUPhysarumNetwork`

Import `GPUPhysarumNetwork` from `@luma-contributors/analysis/raster-analysis` and attach it with
`graph.add(new GPUPhysarumNetwork(props))`. Each simulated time step advances the agents against
the previous trail, collects their deposits and diffuses and decays the resulting concentration.

Initialize the caller-owned buffers before the first submission. Pass distinct writable buffers for
`state.positions`, `state.headings`, `state.trail.storage.values`, `state.step` and each output view.
Keep writable buffers disjoint from the read-only inputs. The same compiled graph can advance the
same state over repeated submissions.

| Port | Layout |
| --- | --- |
| `state.positions` | One `float32x2` (column, row) per agent. Cell (0, 0) is centered at (0.5, 0.5). |
| `state.headings` | One `float32` heading in radians per agent, initially in [−2π, 2π]. Positive angles turn toward increasing row. |
| `state.trail` | Row-major buffer band of raw `float32` concentrations. Optional band `validity` intersects `mask`. |
| `state.step` | One `uint32` time counter. Initialize it to zero or a saved step. It wraps modulo 2³². |
| `mask` | Optional row-major `uint32` grid. Zero excludes a cell. |
| `attractor` | Optional aligned `float32` band with validity, no-data sentinel and calibration. |
| `output.validity` | Optional one `uint32` per cell for the combined trail domain. |

Positions and distances use raster-cell units. For area pixels, apply `grid.affine` directly
to `(column, row)`. For point pixels, apply it to `(column - 0.5, row - 0.5)`. With affine
`[10, 0, 100, 0, -10, 200]`, agent position `(0.5, 0.5)` gives `(105, 195)` for area pixels
and `(100, 200)` for point pixels. The raster uses the same row order as the input grid.

### Submission settings

Use `GPUParameterBuffer` with `getGPUPhysarumNetworkParameterValues(settings)` and
`getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed})`. Write both packed arrays before
submitting the graph. The grid dimensions, agent count, `maximumSteps`, view shapes and optional
port presence are fixed when constructing the operator.

| Float32 setting | Range | Default |
| --- | --- | --- |
| `sensorDistance` | 0–128 cells | 3 |
| `sensorAngle` | 0–π radians | π/4 |
| `rotationAngle` | 0–π radians | π/4 |
| `stepDistance` | 0–1 cell | 1 |
| `depositAmount` | 0–16, quantized to 1/256 | 1 |
| `decay` | 0–1 fraction removed after diffusion | 0.05 |
| `attractorWeight` | 0–1,024 | 1 |

Each agent coordinate rounds to float32 after every step and the next step starts from that
stored value. A displacement along an axis must exceed half the spacing to the next float32
coordinate in its direction to guarantee a change from rounding. At exactly half that spacing,
ties round to even. At column 32768.5, the eastward spacing is 1/256 cell. Eastward steps of
1/1024 cell round away and a step of 1/256 cell advances one representable position.

An agent compares the trail plus weighted attractor at the forward, left and right sensors. A
strictly strongest forward sample preserves the heading. If both sides are stronger than forward,
Philox chooses the turn. Otherwise the agent turns toward the stronger side, including a tie
between that side and forward. Equal side readings in this last case preserve the heading.
Missing attractor samples contribute zero. The raw float32 no-data sentinel is tested before
calibration. Invalid or negative concentrations contribute zero, and positive inputs cap at `1e30`.

Walls and edges leave the agent in place and choose a seeded heading. Crossing a cell corner
requires that both intervening side cells are passable. Every valid agent deposits once, even on a
blocked move. Agents can share a cell. Invalid agents stay unchanged and contribute no deposit.
The 3 × 3 mean returns unavailable shares to their source cell, conserving mass up to float32
rounding before decay. Diagonal diffusion checks the source and destination cells. Excluded cells
are written as `NaN`.

### Status and limits

| `output.status` view | Meaning |
| --- | --- |
| `iterationCount` | Time steps executed in this submission. |
| `iterationLimitReached` | One when `stepCount` exceeds `maximumSteps`. |
| `invalidCount` | Agents skipped for an invalid position or heading in the first step. |
| `converged` | Always zero. |

Each status view holds one `uint32`. A zero-step request updates status and preserves state and
validity. The random schedule uses the agent row and absolute step, so it is preserved when a
request is split over submissions with the same seed. Longer trajectories can differ across devices
due to float32 sensing and trigonometry.

The graph supports 1–1,000,000 agents, dimensions of 1–65,535 with at most 33,554,432 cells total,
and 0–64 compiled steps per submission. Device dispatch and storage binding limits also apply.

The model is based on [Jones (2010), Characteristics of Pattern Formation and Evolution in
Approximations of Physarum Transport Networks](https://doi.org/10.1162/artl.2010.16.2.16202).
This synchronous variant allows agents to share cells and deposits at the current cell when a
wall or edge blocks movement. Jones's motor stage requires an empty destination and deposits only
on a successful move (p. 133). Repeated blocked moves in this variant can build up trail near walls.

{/* lens:GPUPhysarumNetwork */}

{/* parameters: GPUPhysarumNetwork generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUPhysarumNetwork` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPUPhysarumNetwork`.

- Packer: `getGPUPhysarumNetworkParameterValues(settings?)`, writes `GPU_PHYSARUM_NETWORK_PARAMETER_LENGTH` (7) `float32` values.
- Packer: `getGPUPhysarumNetworkUint32ParameterValues({stepCount, seed = 0})`, writes `GPU_PHYSARUM_NETWORK_UINT32_PARAMETER_LENGTH` (2) `uint32` values.

Parameter-buffer settings packed by `getGPUPhysarumNetworkParameterValues`:

| Field | Type | Description |
|---|---|---|
| `sensorDistance` (optional) | `number` | Sensor offset in [0, 128]. Defaults to 3. |
| `sensorAngle` (optional) | `number` | Angle of each side sensor relative to the forward sensor in [0, π]. Defaults to π/4. |
| `rotationAngle` (optional) | `number` | Steering angle in [0, π]. Defaults to π/4. |
| `stepDistance` (optional) | `number` | Travel distance in [0, 1]. Defaults to 1. Each axis rounds to float32 on every step. A displacement of at least the gap to the next representable coordinate in its direction survives position rounding. With round-to-nearest, a displacement below half that gap rounds away. Every step starts from the stored coordinate. At column 32768.5, the eastward gap is 1/256 cell, and a displacement of 1/1024 cell can round away on every step. |
| `depositAmount` (optional) | `number` | Deposit per valid agent in [0, 16], rounded to the nearest 1/256. Defaults to 1. |
| `decay` (optional) | `number` | Fraction of trail removed after diffusion in [0, 1]. Defaults to 0.05. |
| `attractorWeight` (optional) | `number` | Multiplier of the optional attractor in [0, 1024]. Defaults to 1. |

Parameter-buffer settings packed by `getGPUPhysarumNetworkUint32ParameterValues`:

| Field | Type | Description |
|---|---|---|
| `stepCount` | `number` | Requested steps. The graph executes at most its maximumSteps. |
| `seed` (optional) | `number` | 32-bit Philox seed. Defaults to zero. |

{/* /parameters */}
