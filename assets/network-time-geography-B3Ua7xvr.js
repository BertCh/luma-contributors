var e={slug:`api/gpu-network/network-time-geography`,title:`Network time geography`,html:`<h1 id="network-time-geography">Network time geography</h1>
<p>Import from <code>@luma-contributors/analysis/gpu-network</code>.</p>
<p>Two contributors on top of the routing already in the package.</p>
<h2 id="gpunetworkpotentialpatharea"><code>GPUNetworkPotentialPathArea</code></h2>
<p>The network potential path area of a space-time prism: the nodes and directed edges a traveller
who leaves <code>a</code> and must be at <code>b</code> within a budget could have used. Inputs are the two trees:
<code>forwardCosts</code> (cost from <code>a</code>, a <code>GPUNetworkReachability</code> run) and <code>reverseCosts</code> (cost to <code>b</code>, the
same contributor on the reversed network), plus the per-frame <code>budget</code> row.</p>
<ul>
<li>An edge <code>(u, v)</code> is in the prism when <code>forward[u] + weight + reverse[v] &#x3C;= budget</code>; <code>edgeSlack</code> is
the difference. A node is in it when <code>forward[v] + reverse[v] &#x3C;= budget</code>.</li>
<li>The edge is whole: a directed edge is entered at <code>u</code> and left at <code>v</code>, so every point on it has
the same slack. Two directed edges make an undirected street. Clipping partial edges applies to
anchors in the middle of an edge, which is not supported.</li>
<li><code>output.summary</code> is <code>[nodes in the prism, edges in the prism]</code>.</li>
</ul>
<p>Pass both <code>forwardComplete</code> and <code>reverseComplete</code> from the corresponding reachability
<code>status.converged</code> views. Either supplied zero certificate suppresses prism memberships, slack
and summary counts. Optional <code>output.status</code> contains one-word <code>complete</code> and <code>invalidInput</code> views;
malformed resident CSR offsets also suppress the result. Omitted optional tree evidence is still
accepted, so the caller remains responsible for supplying complete trees. The queued three-node
chain regression toggles each certificate independently, then restores both; it has not been run
on a GPU in this pass.</p>
<p>Every encoding resets edge output capacity before writing the live CSR ranges. Slots outside
those ranges have <code>edgeSlack = -Infinity</code> and <code>edgeInPrism = 0</code>, including slots that were live
on the previous submission. The summary counts only live memberships after that reset.</p>
<p>Verified against NetworkX 3.7 <code>single_source_dijkstra_path_length</code> on the network and its reverse
(three random directed networks, fixture <code>network-time-geography-mob09.json</code>), with the trees
computed both by NetworkX and by two <code>GPUNetworkReachability</code> runs.</p>
<p>{/* lens:GPUNetworkPotentialPathArea */}</p>
<h2 id="gpunetworktraveltimepercentiles"><code>GPUNetworkTravelTimePercentiles</code></h2>
<p>Travel-time percentiles over a regular departure window, the analogue of r5r <code>time_window</code>.
Each departure solves the same expanded-state network using FIFO costs or a
<a href="#prepared-schedules">prepared schedule</a>. The percentile pass takes the earliest reachable
travel time over each vertex's states and selects rank <code>ceil(p / 100 * n)</code> across the <code>n</code>
departures for the <code>p</code>-th percentile (nearest rank). Unreachable and invalid departures count
as <code>+Infinity</code>. Optional <code>output.reachedCounts</code> has one count per vertex, and <code>output.status</code>
has a packed <code>[valid, converged]</code> pair per departure.</p>
<p>CPU and GPU ranks use the same exact nearest-rank host calculation for the shortest round-trip
decimal <code>String(p)</code>, without an epsilon. Thus 99.9% of 1,000 CPU departures selects rank 999;
the 1,000-departure example exceeds the GPU departure cap. For travel times <code>[5, 90]</code>, percentiles immediately below 50%, at
50%, and immediately above 50% select <code>[5, 5, 90]</code>. Integer boundaries stay exact: 56% of 25
departures selects rank 14, and the next representable percentile above 56% selects rank 15.</p>
<p>Percentiles and output shapes are captured when a contributor or operation is constructed;
later changes to the caller's percentile array do not change that computation. Every percentile
slot must contain a finite number in <code>(0, 100]</code>; sparse lists are rejected with a named error.
Declared properties are read by name, so inherited getters (including a zero routing budget)
have the same meaning as own properties. Caller-owned GPU views retain their identities.
For FIFO costs, both backends honor <code>maximumRelaxations</code> per departure. For prepared schedules,
use <code>schedule.maximumIterations</code>. Both default to the number of states.
At zero budget, the routing incumbent reaches only the origin and leaves other travel times at
<code>+Infinity</code>, with <code>[valid, converged] = [1, 0]</code> per departure. When <code>output.status</code> is requested,
percentile aggregates of those incumbents remain available; inspect every departure certificate
before treating them as final. When status is omitted, any invalid or unconverged departure
suppresses <strong>every</strong> percentile travel-time row with NaN and clears every requested
<code>reachedCounts</code> row to zero. A suppressed zero count does not establish that no departure reached
the vertex. For three departures from vertex 1 at zero sweeps, requested status retains counts
<code>[0,3,0]</code>; omitting status gives <code>[0,0,0]</code> and all-NaN travel times. The pure CPU function always returns
status and incumbents; the CPU graph operation follows the requested-status suppression rule.</p>
<p>The percentile rule is nearest rank. r5r's exact index rule was not checked against its source, so
for small windows its percentiles may differ by one rank.</p>
<p>GPU declaration preflight runs before scratch allocation: 1–256 states, 0–4,096 transitions,
2–256 samples per piecewise transition, 0–65,536 sweeps per departure (default state count),
1–60 departures and 1–16 ascending percentile levels. Affine routing does not take sample controls.
These are per-window/per-departure limits, not total work across independent windows. The CPU twin
drops those GPU dimension caps, including the departure and percentile caps, while an explicit
<code>maximumRelaxations</code> still bounds each departure's sweeps.</p>
<p>Each departure declares one solve on a cooperative 64-lane workgroup. It commits transitions
in input order with a barrier per transition. Including window preparation and final percentile
publication, a window declares <code>2 + departureCount</code> nodes. Three departures declare five nodes.
<code>estimatedCommandNodeCount</code> reports the number of nodes declared. Departures are generated
from the first departure and a signed step.</p>
<p>Reached counts include only finite elapsed labels; a disconnected vertex keeps an infinite
travel time and receives no reached departure. Finiteness is classified from float32 exponent bits.</p>
<p>Verified against a binary64 FIFO Dijkstra with affine arrival <code>t + base + slope * t</code> (NetworkX has
no time-dependent routing), and, for slope 0, against NetworkX distances.</p>
<h3 id="prepared-schedules">Prepared schedules</h3>
<p>Pass <code>schedule: {kind, temporalContext, maximumIterations?}</code> to <code>GPUNetworkTravelTimePercentiles</code>,
<code>GPUNetworkTravelTimePercentilesOperation</code>, <code>CPUNetworkTravelTimePercentilesOperation</code>, or
<code>computeNetworkTravelTimePercentilesOnCPU</code>. Use <code>kind: 'transit-timetable'</code> for one <code>[departure, arrival]</code> pair per transition or <code>kind: 'time-windows'</code> for two adjacent pairs <code>[opening, arrivalIfOpening]</code> and <code>[closing, arrivalIfClosing]</code> per transition. Pack the costs as
<code>float32x2</code> rows in transition order. The solves allow waiting and select predecessors on
strict arrival improvements, following the <a href="/luma-contributors/docs/api/gpu-network/operators#routes-with-departure-windows-or-timetables">schedule router</a>.
Omit <code>costModel</code>, <code>samplesPerTransition</code>, <code>waitingPolicy</code> and <code>maximumRelaxations</code> when supplying
<code>schedule</code>.</p>
<p>Use an irregular <code>schedule.temporalContext</code> with <code>encoding: 'float32-relative'</code>, a bigint <code>epoch</code>,
a caller-selected <code>unit</code> and <code>axis: {kind: 'irregular'}</code>. Supply <code>window</code> as two packed float32
words <code>[first departure, step]</code> on that clock. At departure index <code>k</code>, both backends round
<code>k * step</code> to nearest-even float32, add the first departure and round the sum to nearest-even
float32. Negative steps give descending windows. Each departure is checked independently, so
one window can contain valid departures and invalid negative or nonfinite departures.</p>
<p>The GPU keeps the accepted float32 arrival labels on the device and computes <code>max(0, arrival - departure)</code> from each vertex's earliest finite label. Unreachable samples keep <code>+Infinity</code>.
The CPU boards using float64 arrival labels and subtracts the same packed departure from its
float64 result. An interpolated arrival at a transfer boundary can therefore change reachability
between backends. For affine and piecewise FIFO costs, the percentile pass ranks elapsed labels
directly.</p>
<p>The GPU reference route accepts 1–256 states, 0–4,096 transitions, 1–60 regular departures,
1–16 ascending percentile levels and 0–65,536 sweeps per departure. <code>schedule.maximumIterations</code>
defaults to the number of states. The routing kernel needs eight storage bindings and one
64-lane workgroup per departure. The CPU forms use independent dimension limits. Request
<code>output.status</code> to retain valid incumbents when a departure exhausts its budget. If status is
omitted, any invalid or unconverged departure fills all travel-time rows with NaN and clears
the reached counts. The standalone CPU helper always returns the certificates and incumbents.</p>
<p>To rank walk–transit–walk travel times, pass <code>stateVertices</code>, <code>transitions</code>, <code>costs</code>,
<code>stateCount</code>, <code>transitionCount</code> and <code>schedule</code> from
<a href="/luma-contributors/docs/api/gpu-network/operators#walk-access-and-egress-for-timetable-routes"><code>prepareGPUNetworkMultimodalTransfer</code></a>.
Bind <code>endpoints[0]</code> as the one-row <code>uint32</code> <code>initialState</code>, use <code>stateCount</code> for <code>vertexCount</code>,
and read the vertex-major row for <code>endpoints[1]</code>. Use whole seconds for the regular departures.
The combined graph has one origin, one destination and up to 127 stops. The scheduled
GPU percentile limits above apply to its departure window and output levels.</p>
<p>{/* lens:GPUNetworkTravelTimePercentiles */}</p>
<h2 id="clock-units-and-rebasing">Clock units and rebasing</h2>
<p>Percentiles are <strong>percentages</strong> in <code>(0, 100]</code>: write <code>95</code> for the 95th percentile, rather than the
probability fraction <code>0.95</code> (which requests the 0.95th percentile). Departures, window step, costs,
arrival samples and travel-time outputs use one consistent caller-selected time unit.</p>
<p>To rebase an absolute clock by <code>origin</code>, use <code>t′ = t - origin</code>. For affine arrival
<code>A(t) = t + base + slope * t</code>, use <code>base′ = base + slope * origin</code> and preserve <code>slope</code>:
<code>A′(t′) = t′ + base′ + slope * t′</code>. For example, <code>[base, slope] = [10, 0.5]</code>
at departure 100 becomes <code>[60, 0.5]</code> at departure 0 and preserves travel time 60.
For piecewise arrival samples <code>(departure, arrival)</code>, subtract
<code>origin</code> from <strong>both</strong> columns. Shift the window's first departure by the same origin; its step
is unchanged. Choose an origin that preserves nonnegative departures and admissible FIFO samples.
For FIFO costs, GPU <code>GPUNetworkTimeRouting</code> uses elapsed labels to choose predecessors and
publishes rounded absolute arrivals in a separate pass. The percentile graph consumes elapsed
labels directly. At departure <code>2^24</code>, a unit-cost edge contributes travel time <code>1</code> even though
the absolute arrival rounds to the departure in float32.</p>
<p>Pure CPU routing and percentile results include <code>unrepresentable</code>: one uint32 word per routing
state or per vertex-major selected-percentile row, respectively. It is 1 when a finite internal
float64 value overflows its float32 output payload. Two <code>3e38</code> edges can reach a destination whose
payload is Infinity and mask is 1; disconnected Infinity has mask 0. Reached counts and convergence
are separate evidence. Both CPU graph operations accept optional <code>output.unrepresentable</code>; the GPU
operations reject that CPU-only port.</p>`};export{e as default};