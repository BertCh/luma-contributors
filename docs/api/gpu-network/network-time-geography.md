# Network time geography

Import from `@luma-contributors/analysis/gpu-network`.

Two contributors on top of the routing already in the package.

## `GPUNetworkPotentialPathArea`

The network potential path area of a space-time prism: the nodes and directed edges a traveller
who leaves `a` and must be at `b` within a budget could have used. Inputs are the two trees:
`forwardCosts` (cost from `a`, a `GPUNetworkReachability` run) and `reverseCosts` (cost to `b`, the
same contributor on the reversed network), plus the per-frame `budget` row.

- An edge `(u, v)` is in the prism when `forward[u] + weight + reverse[v] <= budget`; `edgeSlack` is
  the difference. A node is in it when `forward[v] + reverse[v] <= budget`.
- The edge is whole: a directed edge is entered at `u` and left at `v`, so every point on it has
  the same slack. Two directed edges make an undirected street. Clipping partial edges applies to
  anchors in the middle of an edge, which is not supported.
- `output.summary` is `[nodes in the prism, edges in the prism]`.

Pass both `forwardComplete` and `reverseComplete` from the corresponding reachability
`status.converged` views. Either supplied zero certificate suppresses prism memberships, slack
and summary counts. Optional `output.status` contains one-word `complete` and `invalidInput` views;
malformed resident CSR offsets also suppress the result. Omitted optional tree evidence is still
accepted, so the caller remains responsible for supplying complete trees. The queued three-node
chain regression toggles each certificate independently, then restores both; it has not been run
on a GPU in this pass.

Every encoding resets edge output capacity before writing the live CSR ranges. Slots outside
those ranges have `edgeSlack = -Infinity` and `edgeInPrism = 0`, including slots that were live
on the previous submission. The summary counts only live memberships after that reset.

Verified against NetworkX 3.7 `single_source_dijkstra_path_length` on the network and its reverse
(three random directed networks, fixture `network-time-geography-mob09.json`), with the trees
computed both by NetworkX and by two `GPUNetworkReachability` runs.

{/* lens:GPUNetworkPotentialPathArea */}

## `GPUNetworkTravelTimePercentiles`

Travel-time percentiles over a regular departure window, the analogue of r5r `time_window`.
Each departure solves the same expanded-state network using FIFO costs or a
[prepared schedule](#prepared-schedules). The percentile pass takes the earliest reachable
travel time over each vertex's states and selects rank `ceil(p / 100 * n)` across the `n`
departures for the `p`-th percentile (nearest rank). Unreachable and invalid departures count
as `+Infinity`. Optional `output.reachedCounts` has one count per vertex, and `output.status`
has a packed `[valid, converged]` pair per departure.

CPU and GPU ranks use the same exact nearest-rank host calculation for the shortest round-trip
decimal `String(p)`, without an epsilon. Thus 99.9% of 1,000 CPU departures selects rank 999;
the 1,000-departure example exceeds the GPU departure cap. For travel times `[5, 90]`, percentiles immediately below 50%, at
50%, and immediately above 50% select `[5, 5, 90]`. Integer boundaries stay exact: 56% of 25
departures selects rank 14, and the next representable percentile above 56% selects rank 15.

Percentiles and output shapes are captured when a contributor or operation is constructed;
later changes to the caller's percentile array do not change that computation. Every percentile
slot must contain a finite number in `(0, 100]`; sparse lists are rejected with a named error.
Declared properties are read by name, so inherited getters (including a zero routing budget)
have the same meaning as own properties. Caller-owned GPU views retain their identities.
For FIFO costs, both backends honor `maximumRelaxations` per departure. For prepared schedules,
use `schedule.maximumIterations`. Both default to the number of states.
At zero budget, the routing incumbent reaches only the origin and leaves other travel times at
`+Infinity`, with `[valid, converged] = [1, 0]` per departure. When `output.status` is requested,
percentile aggregates of those incumbents remain available; inspect every departure certificate
before treating them as final. When status is omitted, any invalid or unconverged departure
suppresses **every** percentile travel-time row with NaN and clears every requested
`reachedCounts` row to zero. A suppressed zero count does not establish that no departure reached
the vertex. For three departures from vertex 1 at zero sweeps, requested status retains counts
`[0,3,0]`; omitting status gives `[0,0,0]` and all-NaN travel times. The pure CPU function always returns
status and incumbents; the CPU graph operation follows the requested-status suppression rule.

The percentile rule is nearest rank. r5r's exact index rule was not checked against its source, so
for small windows its percentiles may differ by one rank.

GPU declaration preflight runs before scratch allocation: 1–256 states, 0–4,096 transitions,
2–256 samples per piecewise transition, 0–65,536 sweeps per departure (default state count),
1–60 departures and 1–16 ascending percentile levels. Affine routing does not take sample controls.
These are per-window/per-departure limits, not total work across independent windows. The CPU twin
drops those GPU dimension caps, including the departure and percentile caps, while an explicit
`maximumRelaxations` still bounds each departure's sweeps.

Each departure declares one solve on a cooperative 64-lane workgroup. It commits transitions
in input order with a barrier per transition. Including window preparation and final percentile
publication, a window declares `2 + departureCount` nodes. Three departures declare five nodes.
`estimatedCommandNodeCount` reports the number of nodes declared. Departures are generated
from the first departure and a signed step.

Reached counts include only finite elapsed labels; a disconnected vertex keeps an infinite
travel time and receives no reached departure. Finiteness is classified from float32 exponent bits.

Verified against a binary64 FIFO Dijkstra with affine arrival `t + base + slope * t` (NetworkX has
no time-dependent routing), and, for slope 0, against NetworkX distances.

### Prepared schedules

Pass `schedule: {kind, temporalContext, maximumIterations?}` to `GPUNetworkTravelTimePercentiles`,
`GPUNetworkTravelTimePercentilesOperation`, `CPUNetworkTravelTimePercentilesOperation`, or
`computeNetworkTravelTimePercentilesOnCPU`. Use `kind: 'transit-timetable'` for one `[departure,
arrival]` pair per transition or `kind: 'time-windows'` for two adjacent pairs `[opening,
arrivalIfOpening]` and `[closing, arrivalIfClosing]` per transition. Pack the costs as
`float32x2` rows in transition order. The solves allow waiting and select predecessors on
strict arrival improvements, following the [schedule router](./operators.md#routes-with-departure-windows-or-timetables).
Omit `costModel`, `samplesPerTransition`, `waitingPolicy` and `maximumRelaxations` when supplying
`schedule`.

Use an irregular `schedule.temporalContext` with `encoding: 'float32-relative'`, a bigint `epoch`,
a caller-selected `unit` and `axis: {kind: 'irregular'}`. Supply `window` as two packed float32
words `[first departure, step]` on that clock. At departure index `k`, both backends round
`k * step` to nearest-even float32, add the first departure and round the sum to nearest-even
float32. Negative steps give descending windows. Each departure is checked independently, so
one window can contain valid departures and invalid negative or nonfinite departures.

The GPU keeps the accepted float32 arrival labels on the device and computes `max(0, arrival -
departure)` from each vertex's earliest finite label. Unreachable samples keep `+Infinity`.
The CPU boards using float64 arrival labels and subtracts the same packed departure from its
float64 result. An interpolated arrival at a transfer boundary can therefore change reachability
between backends. For affine and piecewise FIFO costs, the percentile pass ranks elapsed labels
directly.

The GPU reference route accepts 1–256 states, 0–4,096 transitions, 1–60 regular departures,
1–16 ascending percentile levels and 0–65,536 sweeps per departure. `schedule.maximumIterations`
defaults to the number of states. The routing kernel needs eight storage bindings and one
64-lane workgroup per departure. The CPU forms use independent dimension limits. Request
`output.status` to retain valid incumbents when a departure exhausts its budget. If status is
omitted, any invalid or unconverged departure fills all travel-time rows with NaN and clears
the reached counts. The standalone CPU helper always returns the certificates and incumbents.

To rank walk–transit–walk travel times, pass `stateVertices`, `transitions`, `costs`,
`stateCount`, `transitionCount` and `schedule` from
[`prepareGPUNetworkMultimodalTransfer`](./operators.md#walk-access-and-egress-for-timetable-routes).
Bind `endpoints[0]` as the one-row `uint32` `initialState`, use `stateCount` for `vertexCount`,
and read the vertex-major row for `endpoints[1]`. Use whole seconds for the regular departures.
The combined graph has one origin, one destination and up to 127 stops. The scheduled
GPU percentile limits above apply to its departure window and output levels.

{/* lens:GPUNetworkTravelTimePercentiles */}

## Clock units and rebasing

Percentiles are **percentages** in `(0, 100]`: write `95` for the 95th percentile, rather than the
probability fraction `0.95` (which requests the 0.95th percentile). Departures, window step, costs,
arrival samples and travel-time outputs use one consistent caller-selected time unit.

To rebase an absolute clock by `origin`, use `t′ = t - origin`. For affine arrival
`A(t) = t + base + slope * t`, use `base′ = base + slope * origin` and preserve `slope`:
`A′(t′) = t′ + base′ + slope * t′`. For example, `[base, slope] = [10, 0.5]`
at departure 100 becomes `[60, 0.5]` at departure 0 and preserves travel time 60.
For piecewise arrival samples `(departure, arrival)`, subtract
`origin` from **both** columns. Shift the window's first departure by the same origin; its step
is unchanged. Choose an origin that preserves nonnegative departures and admissible FIFO samples.
For FIFO costs, GPU `GPUNetworkTimeRouting` uses elapsed labels to choose predecessors and
publishes rounded absolute arrivals in a separate pass. The percentile graph consumes elapsed
labels directly. At departure `2^24`, a unit-cost edge contributes travel time `1` even though
the absolute arrival rounds to the departure in float32.

Pure CPU routing and percentile results include `unrepresentable`: one uint32 word per routing
state or per vertex-major selected-percentile row, respectively. It is 1 when a finite internal
float64 value overflows its float32 output payload. Two `3e38` edges can reach a destination whose
payload is Infinity and mask is 1; disconnected Infinity has mask 0. Reached counts and convergence
are separate evidence. Both CPU graph operations accept optional `output.unrepresentable`; the GPU
operations reject that CPU-only port.
