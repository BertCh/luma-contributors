var e={slug:`api/gpu-raster/video-point-tracking`,title:`BootsTAPIR video point tracking`,html:`<h1 id="bootstapir-video-point-tracking">BootsTAPIR video point tracking</h1>
<h2 id="gpuvideopointtracking"><code>GPUVideoPointTracking</code></h2>
<p>Track caller-selected image points through an offline RGB clip with BootsTAPIR v2.
Import <code>GPUVideoPointTracking</code> from <code>@luma-contributors/analysis/raster-analysis</code> and
add it with <code>graph.add(new GPUVideoPointTracking(props))</code>.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>device</code></td>
<td>The WebGPU device used by the command graph.</td>
</tr>
<tr>
<td><code>grid</code>, <code>frameCount</code></td>
<td>Source width and height, up to 4096 pixels per axis, and 1–64 frames.</td>
</tr>
<tr>
<td><code>queryCount</code>, <code>queries</code></td>
<td>1–256 queries, packed <code>float32</code> rows as (frame, y, x).</td>
</tr>
<tr>
<td><code>video</code>, <code>mask</code></td>
<td>Packed <code>float32</code> in [frame, y, x, RGB] order, normalized to [−1, 1]. An optional packed <code>uint32</code> mask has one row per pixel per frame.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>Packed <code>float32</code> tensor views keyed by PyTorch state-dict name. Use <code>getBootsTapirWeightLayout()</code> for shapes and names.</td>
</tr>
<tr>
<td><code>initialGrid</code></td>
<td>Defaults to 256 × 256. Each model axis is 16–512 pixels in multiples of 16.</td>
</tr>
<tr>
<td><code>refinementGrids</code></td>
<td>One to three ordered model grids. Defaults to a single grid at <code>initialGrid</code>.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>From zero through four rounds per scheduled grid. Defaults to the full schedule.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Required caller-owned destinations listed below.</td>
</tr>
</tbody>
</table>
<p>Frame indices are zero-based integers. Coordinates use the upper-left edge as the origin and
the first pixel center at (0.5, 0.5). The optional <code>spatialContext</code> is planar with metric
<code>none</code>, without a spatial frame or datum. Frame order is the time axis.</p>
<p>The pinned offline PyTorch architecture uses 218 tensor views and 54,699,335 float32
parameters, about 209 MiB of weights. Preserve contiguous OI, OIHW and grouped OIK
coefficient order. Weight tensors can share read-only storage. Split them across buffers to fit
device limits. The caller supplies the weights and loads any checkpoint.</p>
<p>The preactivation ResNet V2 with instance normalization and five extra convolution blocks
produces the features. Dense low-resolution query-to-frame correlation initializes position.
The initializer takes the first maximum of a temperature-20 float32 softmax and computes a
probability centroid within a strict radius of five feature-grid cells. On the query frame,
initialization uses the supplied anchor. The learned temporal mixer can then move it while
updating position, occlusion, expected distance and descriptors. Each round samples three 7 × 7
correlation neighborhoods.</p>
<p>When advancing to another refinement grid, positions carry forward, logits reset to the
initialization values and descriptors are sampled again. The result is the mean of the visited
grids' final predictions. A partially run grid contributes its last executed round. Zero rounds
publish initialization.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>positions</code></td>
<td><code>2 * queryCount * frameCount</code> packed floats as x, y in source raster coordinates. Finite positions can be outside the source frame.</td>
</tr>
<tr>
<td><code>occlusion</code></td>
<td>One occlusion logit per query and frame. Larger logits indicate higher occlusion risk.</td>
</tr>
<tr>
<td><code>expectedDistance</code></td>
<td>One logit per query and frame for the risk of localization error.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code> per query and frame. One means the prediction is usable.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One if the full schedule ran and every trajectory row is valid.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Number of executed refinement rounds.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>One if the round budget shortened the configured schedule.</td>
</tr>
</tbody>
</table>
<p>Each status is a one-row <code>uint32</code> view. Supply distinct backing storage for writable outputs,
separate from inputs. The caller can classify a valid row as visible using
<code>(1 - sigmoid(occlusion)) * (1 - sigmoid(expectedDistance)) > 0.5</code>.</p>
<p>An invalid RGB sample or zero mask word invalidates the entire clip. A malformed query
invalidates its own trajectory. A failed shared neural-stage certificate invalidates the
submission, including failures in intermediate descriptors. Invalid rows have NaN float
outputs and zero validity. Clip-wide evidence resets on replay. Refinement follows the
configured schedule without a data-dependent convergence test.</p>
<p>Square model grids define the pinned PyTorch parity scope. Rectangular grids use independent
axis scaling, while the pinned sampler uses feature height for both axes. Keep terminal
position and logit components within absolute magnitude <code>1e38</code> to keep their sum in float32
range across three grids. A nonfinite sum invalidates its row. Storage and dispatch limits can
narrow the supported combinations of frame count, pixel count, model axes and query count.</p>
<p>{/* lens:GPUVideoPointTracking */}</p>
<h2 id="gpuvideopointtrackingoperation"><code>GPUVideoPointTrackingOperation</code></h2>
<p>Use this form in a <code>GPUGraph</code> with <code>VideoPointTrackingOperationProps</code>. Pass logical graph names
for <code>video</code>, <code>queries</code>, the optional <code>mask</code> and each weight tensor. Provide names for all four
trajectory destinations and all three status fields. The operation declares the output shapes
from the frame and query counts. Both forms allow input buffer contents to change on replay
with the same topology, dimensions and round budget.</p>
<h2 id="model-and-evidence">Model and evidence</h2>
<p>The implementation follows the <a href="https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/torch/tapir_model.py">pinned Apache-2.0 PyTorch model</a>
and its <a href="https://github.com/google-deepmind/tapnet/blob/ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b/tapnet/torch/nets.py">network definitions</a>.
The GPU regression fixture compares sparse, deterministic weights against the unmodified
offline model in CPU PyTorch 2.10.0. It exercises real encoder taps, distinct-frame query
extraction, dense cost-volume order and a nonzero final mixer block. The published checkpoint
bytes still need independent layout and parity verification. The website preview uses
deterministic illustrative weights.</p>`};export{e as default};