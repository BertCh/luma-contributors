var e={slug:`api/gpu-raster/optical-flow`,title:`Raster optical flow`,html:`<h1 id="raster-optical-flow">Raster optical flow</h1>
<h2 id="gpurasteropticalflow"><code>GPURasterOpticalFlow</code></h2>
<p><code>GPURasterOpticalFlow</code> estimates dense displacement from the first of two co-registered
images to the second using torchvision RAFT Small. Import it from
<code>@luma-contributors/analysis/raster-analysis</code>. The caller establishes co-registration and
supplies the checkpoint weights. The operation works in image-grid coordinates.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Shared <code>width</code> and <code>height</code>. Each axis is a multiple of eight from 64 through 512, and the grid contains at most 65,536 pixels.</td>
</tr>
<tr>
<td><code>first</code>, <code>second</code></td>
<td>Each image has one grey or three planar RGB bands with packed row-major <code>float32</code> values. Grey is replicated into RGB. The images may have different channel counts.</td>
</tr>
<tr>
<td><code>normalization</code></td>
<td>Use <code>'zero-to-one'</code> to map calibrated values from [0, 1] to [−1, 1], or <code>'minus-one-to-one'</code> for values already in that domain.</td>
</tr>
<tr>
<td><code>weights</code></td>
<td>A packed <code>float32</code> view and the corresponding <code>RaftSmallWeightLayout</code>. Use <code>getRaftSmallWeightLayout()</code> for the torchvision tensor order.</td>
</tr>
<tr>
<td><code>maximumIterations</code></td>
<td>Fixed refinement budget from 1 through 24. Defaults to 12.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned flow rasters and optional validity, refinement history and status views.</td>
</tr>
</tbody>
</table>
<p>Pack the 106 named tensors as exactly 990,162 finite <code>float32</code> values. Each convolution
kernel uses output channel, input channel, kernel row and kernel column order. Biases are
indexed by output channel. A custom layout can reorder tensors if their shapes match and
their ranges are contiguous and disjoint. Offsets count elements from the beginning of the
supplied view. Every supplied buffer needs <code>Buffer.STORAGE</code> usage.</p>
<p>Supply optional per-band <code>uint32</code> validity masks for finite no-data sentinels. A zero mask,
nonfinite sample or out-of-range sample invalidates the whole pair because normalization and
matching use information across the image. For an invalid pair the GPU skips refinement and
publishes NaN in both flow components, zero validity and zero status words.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>flow.u</code>, <code>flow.v</code></td>
<td>Two <code>float32</code> views with one row per input pixel. Pixel <code>(column, row)</code> maps to <code>(column + u, row + v)</code> in the second image. Positive columns go right and positive rows go down.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>Optional <code>uint32</code> view with one row per pixel. A nonfinite final result writes NaN in both components and zero validity at the affected cell.</td>
</tr>
<tr>
<td><code>perIteration.u</code>, <code>perIteration.v</code></td>
<td>Optional <code>float32</code> views of <code>maximumIterations * width * height</code> rows each. Records begin after the first refinement and are ordered by refinement, row and column.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One when the full budget ran and every final flow cell is finite.</td>
</tr>
<tr>
<td><code>status.iterationCount</code></td>
<td>Number of refinements the GPU executed.</td>
</tr>
<tr>
<td><code>status.iterationLimitReached</code></td>
<td>One when the refinement budget ran.</td>
</tr>
<tr>
<td><code>status.converged</code></td>
<td>Always zero. Refinement runs for a fixed budget.</td>
</tr>
</tbody>
</table>
<p>Each optional status is a one-row <code>uint32</code> view. Grid dimensions, normalization, weight
layout, refinement budget and view shapes are fixed at construction. Sample values, validity
masks and weight contents can be refreshed before each submission.</p>
<p>The feature encoder uses instance-normalized bottleneck blocks at one-eighth resolution.
A context encoder processes the first frame for the ConvGRU. Published <code>GPUTranspose</code> and
<code>GPUMatMul</code> form an all-pairs volume of <code>(width * height / 64)²</code> correlations. Three
average-pooled levels complete the pyramid. Refinement samples each level bilinearly with
radius 3 and zero padding. This implementation supports singleton axes at the coarsest
level. Use axes of at least 128 pixels for direct torchvision parity. RAFT Small upsamples
with corner-aligned bilinear interpolation and converts the vectors to input-pixel units.</p>
<p>The WebGPU device needs limits of at least 256 invocations per workgroup, workgroup-axis
sizes of 256 × 16 × 1 and 2,048 bytes of workgroup storage. Scratch allocations and supplied
views must fit the device's storage binding limits.</p>
<p>Add the contributor with <code>graph.add(new GPURasterOpticalFlow(props))</code>. Follow the
<a href="/luma-contributors/docs/api#first-run-exact-distance-field">command-graph walkthrough</a> for submission and resource ownership.</p>
<p>{/* lens:GPURasterOpticalFlow */}</p>
<h2 id="gpurasteropticalflowoperation"><code>GPURasterOpticalFlowOperation</code></h2>
<p>Use the operation in a <code>GPUGraph</code> when inputs and outputs are named graph values. Supply
the same grid, normalization, weight layout and refinement budget. Provide a value name for
each image band, optional mask and the packed weights. The operation declares the named
flow outputs and any requested validity, refinement history and status views.</p>
<h2 id="model-and-evidence">Model and evidence</h2>
<p>The architecture follows torchvision <code>raft_small</code> (BSD-3-Clause) and Teed and Deng,
<em>RAFT: Recurrent All-Pairs Field Transforms for Optical Flow</em> (ECCV 2020).
The torchvision <code>C_T_V2</code> checkpoint used FlyingChairs and FlyingThings3D. Checkpoint
redistribution rights remain unresolved, so the caller supplies the model parameters.
The GPU specs use deterministic synthetic weights by default and include an optional
comparison against sampled NumPy reference outputs. Set <code>VITE_RAFT_SMALL_WEIGHTS</code> to the file
path of the caller-supplied checkpoint packed in canonical float32 order to enable it.</p>
<h2 id="gpurastermaskwarp"><code>GPURasterMaskWarp</code></h2>
<p>Use <code>GPURasterMaskWarp</code> from <code>@luma-contributors/analysis/raster-analysis</code> to propagate one
previous-frame instance ID or probability band into a target frame. Add the contributor with
<code>graph.add(new GPURasterMaskWarp(props))</code>. Both frames use the same caller-aligned grid. A
target center at <code>(column, row)</code> gathers from <code>(column + u, row + v)</code> in the previous frame.
Positive <code>u</code> moves the sample toward increasing columns and positive <code>v</code> toward increasing rows.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>id</code></td>
<td>Optional contributor identifier. Defaults to <code>raster-mask-warp</code>.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>Shared <code>width</code> and <code>height</code> from 1 through 8,388,608, with at most 16,777,216 pixels total.</td>
</tr>
<tr>
<td><code>input</code></td>
<td>One packed <code>uint32</code> ID band or one packed <code>float32</code> probability band with finite values in [0, 1]. Use identity calibration. Optional <code>input.validity</code> is a <code>uint32</code> band with zero for missing samples. <code>uint32</code> ID 0 is background and <code>0xffffffff</code> is reserved for no data. The band may declare this sentinel as <code>noDataValue</code>.</td>
</tr>
<tr>
<td><code>flow</code></td>
<td>Packed <code>float32</code> <code>u</code> and <code>v</code> bands on the target grid, measured in pixels and pointing into the previous frame.</td>
</tr>
<tr>
<td><code>flowValidity</code></td>
<td>Optional target-aligned <code>uint32</code> band. Zero marks unusable flow.</td>
</tr>
<tr>
<td><code>visibility</code></td>
<td>Required target-aligned <code>uint32</code> band. Zero marks occlusion. Nonzero requests sampling.</td>
</tr>
<tr>
<td><code>inputComplete</code>, <code>flowComplete</code></td>
<td>Optional one-row <code>uint32</code> views. Each supplied word must equal one for a visible cell to be sampled.</td>
</tr>
<tr>
<td><code>sampling</code></td>
<td>Required. Use <code>'nearest'</code> for IDs or probabilities. Use <code>'bilinear'</code> for probabilities.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned packed <code>values</code> in the input format, packed <code>uint32</code> <code>validity</code> and <code>coverage</code>, and optional one-row <code>uint32</code> status views.</td>
</tr>
</tbody>
</table>
<p>Nearest resolves half-pixel ties toward increasing index. On an axis of length <code>n</code>, the nearest
domain is <code>[-0.5, n - 0.5)</code>. Bilinear uses the closed interval between the outermost centers and
requires every positive-weight tap to be valid. Sampling exactly at an outer center uses only
in-grid taps. The gather computes bounds, tap offsets and weights from the displacement before
adding the integer pixel origin. Devices may treat subnormal <code>float32</code> displacements with
magnitude below 2⁻¹²⁶ as zero.</p>
<table>
<thead>
<tr>
<th>Coverage code</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>RASTER_MASK_WARP_COVERAGE.covered</code> (1)</td>
<td>A usable sample, including valid background or probability zero. <code>validity</code> is one.</td>
</tr>
<tr>
<td><code>RASTER_MASK_WARP_COVERAGE.uncovered</code> (0)</td>
<td>A visible target with unavailable source or flow evidence, an out-of-bounds sample, or a supplied completeness word other than one.</td>
</tr>
<tr>
<td><code>RASTER_MASK_WARP_COVERAGE.occluded</code> (2)</td>
<td>The caller supplied zero visibility. This takes precedence over source and flow evidence.</td>
</tr>
</tbody>
</table>
<p>Uncovered and occluded cells write zero validity and <code>0xffffffff</code> for IDs or NaN for
probabilities. Optional <code>status.unresolvedCount</code> counts both states. Optional <code>status.complete</code>
equals one when every target pixel is covered. These outputs stay on the GPU.</p>
<p>Each band or mask is packed row-major with exactly <code>width × height</code> rows. Use disjoint output
storage ranges and keep them separate from input storage. Device binding limits apply. The
sampling kernel uses at most seven storage bindings. A warp uses at most seven command nodes
including the optional status reduction. Grid dimensions, sampling, format and bound views are
fixed at construction. The graph reads the current contents of those views on each submission.
Use distinct contributor IDs to propagate multiple bands in one graph.</p>
<p>For RAFT, supply the target frame as the first image and the previous frame as the second. Pass
RAFT’s output <code>flow</code> and connect <code>validity</code> and <code>status.complete</code> to <code>flowValidity</code> and
<code>flowComplete</code> when available. Convert SAM video <code>maskLogits</code> to an explicit ID or probability band
and pass its <code>status.complete</code> as <code>inputComplete</code> when available. <code>GPUModelTensorOutput.classIdBand</code>
and <code>GPUModelMaskDecoder.classIdBand</code> can be passed directly to the command contributor with their
<code>0xffffffff</code> no-data declaration. Supply target visibility separately.</p>
<h3 id="associate-warped-and-current-frame-instances">Associate warped and current-frame instances</h3>
<p>For a nearest-neighbor <code>uint32</code> warp, supply <code>association</code> and <code>output.association</code> together.
<code>association.currentInstances</code> is an identity-calibrated, packed <code>uint32</code> buffer band on the
target grid. Zero is observed background, <code>0xffffffff</code> is no data, and zero in the optional
<code>uint32</code> validity band excludes the pixel. If supplied, <code>association.currentComplete</code> is a
one-row <code>uint32</code> certificate that must equal one, like <code>inputComplete</code> and <code>flowComplete</code>.</p>
<p>Set <code>previousInstanceCapacity</code> and <code>currentInstanceCapacity</code> to the exact lengths of their
packed <code>uint32</code> <code>previousInstanceIds</code> and <code>currentInstanceIds</code> views. Each table contains
strictly increasing positive application IDs, followed by optional <code>0xffffffff</code> padding. An
all-padding table represents an empty dictionary. Each capacity is 1 through
<code>MAXIMUM_RASTER_MASK_ASSOCIATION_INSTANCE_COUNT</code> (256). The graph reads the bands, dictionaries,
masks and certificates on each submission. Association adds seven command nodes and up to
270,348 bytes of scratch before alignment. The device must support at least seven storage
buffer bindings per shader stage. Warp grid and storage binding limits also apply.</p>
<p>The association domain contains pixels with a covered warp sample and a valid current sample.
Occluded and uncovered pixels contribute to neither instance area. Observed background on one
side contributes to the instance area on the other. For pairs with a positive intersection,
intersection over union (IoU) is <code>intersection / (previous area + current area - intersection)</code>.
Each instance selects its unique highest IoU by exact integer cross multiplication. Only a
reciprocal selection publishes a match. Ties and nonreciprocal selections are <code>ambiguous</code>.
An instance without positive overlap is <code>unmatched</code>.</p>
<p>Provide these packed views in both <code>output.association.previous</code> and
<code>output.association.current</code>, with one row per slot of the corresponding dictionary in input
order. Keep output ranges disjoint from input storage. Output views used in separate dispatches
can share an allocation when their logical ranges are disjoint. Views bound together for
association publication must also have disjoint aligned binding ranges.</p>
<table>
<thead>
<tr>
<th>View</th>
<th>Format</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>matchedInstanceIds</code></td>
<td><code>uint32</code></td>
<td>Opposite application ID for a match. Otherwise <code>0xffffffff</code>.</td>
</tr>
<tr>
<td><code>intersectionOverUnion</code></td>
<td><code>float32</code></td>
<td>IoU for a match. Otherwise NaN.</td>
</tr>
<tr>
<td><code>associationStatus</code></td>
<td><code>uint32</code></td>
<td><code>unmatched</code> (0), <code>matched</code> (1), <code>ambiguous</code> (2), <code>unavailable</code> (3) or <code>unused</code> (4). Use <code>RASTER_MASK_ASSOCIATION_STATUS</code> or <code>decodeRasterMaskAssociationStatus</code> to interpret the word.</td>
</tr>
</tbody>
</table>
<p>Provide two packed one-row <code>uint32</code> views in <code>output.association.status</code>. <code>complete = 1</code>
certifies the jointly observed domain, even when it is empty or contains ambiguous or unmatched
rows. Padding rows are <code>unused</code> on a complete submission. A failed certificate, malformed
dictionary or undeclared ID at a jointly observed pixel sets <code>complete = 0</code> and marks every
association row <code>unavailable</code>. <code>invalidCount</code> counts malformed dictionary rows once each,
including zero IDs, every live row after the first padding word and live IDs that are less than
or equal to their predecessor. When both dictionaries and all supplied certificates are valid,
<code>invalidCount</code> counts jointly observed pixels with an undeclared nonzero ID on either side once
per pixel. A failed certificate with valid dictionaries yields <code>invalidCount = 0</code>. Warp coverage
and <code>output.status</code> continue to describe the warp. Association results stay on the GPU.</p>
<h4 id="use-labels-from-addinstancesegmentationrecipe">Use labels from <code>addInstanceSegmentationRecipe</code></h4>
<p>Convert each frame’s <code>output.labels</code> before supplying the previous warp input or the current
association band. Encode each live recipe root, including root <code>0</code>, as <code>root + 1</code> in both
rasters and both ID dictionaries. Encode observed recipe background (<code>0xffffffff</code>) as
association background (<code>0</code>) in the rasters. Carry missing coverage in <code>input.validity</code> and
<code>association.currentInstances.validity</code>. Use per-pixel coverage from the caller, such as the
observed tile footprint. The recipe’s lineage validity is per prompt. Keep <code>0xffffffff</code> as
padding in the dictionaries.</p>
<p>The example uses identity flow and a visibility word of one at each pixel. <code>B</code> denotes recipe
background and <code>–</code> denotes dictionary padding. Both are <code>0xffffffff</code>. Pixels with validity zero
are excluded from the association domain regardless of the label payload.</p>
<table>
<thead>
<tr>
<th>Frame</th>
<th>Recipe labels</th>
<th>Per-pixel validity</th>
<th>Association labels</th>
<th>Association dictionary</th>
</tr>
</thead>
<tbody>
<tr>
<td>Previous</td>
<td><code>[0, 0, B, 2, 0, B]</code></td>
<td><code>[1, 1, 1, 1, 0, 1]</code></td>
<td><code>[1, 1, 0, 3, 1, 0]</code></td>
<td><code>[1, 3, –]</code></td>
</tr>
<tr>
<td>Current</td>
<td><code>[4, B, 4, 0, 4, 4]</code></td>
<td><code>[1, 1, 1, 1, 1, 0]</code></td>
<td><code>[5, 0, 5, 1, 5, 5]</code></td>
<td><code>[1, 5, –]</code></td>
</tr>
</tbody>
</table>
<p>The jointly observed indices are <code>{0, 1, 2, 3}</code>. Previous root <code>0</code> (ID <code>1</code>) and current root
<code>4</code> (ID <code>5</code>) intersect at <code>{0}</code>. Their union is <code>{0, 1, 2}</code>, giving an IoU of <code>1/3</code>. Previous
root <code>2</code> (ID <code>3</code>) and current root <code>0</code> (ID <code>1</code>) match at <code>{3}</code> with IoU <code>1</code>.</p>
<p>{/* lens:GPURasterMaskWarp */}</p>
<h2 id="gpurastermaskwarpoperation"><code>GPURasterMaskWarpOperation</code></h2>
<p>Use <code>GPURasterMaskWarpOperation</code> in a <code>GPUGraph</code> with the same grid and sampling contract.
Supply <code>input.format</code> and graph value names for <code>input.values</code>, <code>flow.u</code>, <code>flow.v</code> and
<code>visibility</code>, plus names for any optional validity or completeness views. The named operation
declares <code>output.values</code> in the input format, <code>output.validity</code> and <code>output.coverage</code> as
<code>uint32</code> raster views, and any requested one-row <code>output.status.complete</code> and
<code>output.status.unresolvedCount</code> views.</p>
<p>For instance association, supply graph value names for both ID dictionaries,
<code>association.currentInstances.values</code>, optional <code>association.currentInstances.validity</code>, optional
<code>association.currentComplete</code> and every <code>output.association</code> destination. Dictionary capacities,
row order, formats and status semantics follow the command contributor contract.</p>
<h2 id="gpurastersceneflow"><code>GPURasterSceneFlow</code></h2>
<p>Add <code>graph.add(new GPURasterSceneFlow(props))</code> to compute one XYZ displacement in metres per
first-image pixel. Import the contributor and its parameter packer from
<code>@luma-contributors/analysis/raster-analysis</code>. Use <code>flow.u</code> and <code>flow.v</code> from <code>GPURasterOpticalFlow</code>
or another forward-flow producer with the same convention. Positive flow points right and down.
Both depth grids hold undistorted camera-axis Z in metres, with identity scale and offset and
no-data indicated by NaN or a zero band-validity word.</p>
<table>
<thead>
<tr>
<th>Prop</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>grid</code></td>
<td>Shared integer <code>width</code> and <code>height</code> from 1 through 8192 and at most 8,388,608 pixels.</td>
</tr>
<tr>
<td><code>flow</code></td>
<td>Packed <code>float32</code> views <code>u</code> and <code>v</code>, each with one row per source pixel.</td>
</tr>
<tr>
<td><code>firstDepth</code>, <code>secondDepth</code></td>
<td>Packed <code>GPURasterBufferBand&#x3C;'float32'></code> with one value per pixel and optional <code>uint32</code> validity.</td>
</tr>
<tr>
<td><code>predictedSecondDepth</code></td>
<td>Optional packed <code>GPURasterBufferBand&#x3C;'float32'></code> of independently predicted second-camera Z, indexed by first-image pixel, with optional <code>uint32</code> validity. Supply with <code>output.rowStatus</code>.</td>
</tr>
<tr>
<td><code>mask</code></td>
<td>Optional source-aligned <code>uint32</code> view. Zero excludes the row on either route.</td>
</tr>
<tr>
<td><code>inputComplete</code></td>
<td>Optional one-row <code>uint32</code> view. Exactly one allows classification.</td>
</tr>
<tr>
<td><code>parameters</code></td>
<td>Packed <code>float32</code> view from <code>getGPURasterSceneFlowParameterValues</code>. Use 34 words for the mask-only route and 35 words for paired-depth visibility.</td>
</tr>
<tr>
<td><code>spatialContext</code></td>
<td>Native planar metric with metre units, the default.</td>
</tr>
<tr>
<td><code>output</code></td>
<td>Caller-owned packed displacement, validity and frame status. Supply a packed <code>rowStatus</code> view with <code>predictedSecondDepth</code>. Writable bindings must be disjoint.</td>
</tr>
</tbody>
</table>
<p>Use a caller-owned <code>GPUParameterBuffer</code> with format <code>float32</code> and length
<code>GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH</code> for the mask-only route or
<code>GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH</code> for paired-depth visibility. The cameras use
row-major 3 × 3 zero-skew intrinsics with integer pixel centres and row-major 3 × 4
world-to-camera extrinsics in the same right-handed metre frame. Camera axes point right,
down and forward. The packer also accepts <code>GPUSplatPerspectiveCamera</code> records and converts
their half-integer principal coordinates to this grid.
Near and far depths are inclusive and ordered within [2⁻¹²⁶, 2¹²⁶]. The host packer recovers each
camera centre from the original matrix before correcting the ray basis and subtracts the centres in
host precision before float32 encoding. Flow, depth, mask, calibration and certificate contents
may change on replay.</p>
<p>The operator checks finite flow against the inclusive centre-to-centre image extent. It keeps an
integer destination anchor and signed subpixel offsets and samples only depth taps with positive
bilinear weight. All contributing depths must be usable. The destination uses inverse-depth
interpolation. <code>maximumDepthDifference</code> rejects footprints whose contributing camera-Z depths
spread farther than the threshold in metres. Zero requires equal depths. Omission allows any
spread in the accepted range. Supply a source mask when correspondence visibility is known. The
optional <a href="#checking-visibility-with-paired-depths">paired-depth check</a> compares the sampled depth
with a caller-supplied prediction.</p>
<p>Each depth uses its own camera. The GPU differences the scene-space anchor points and accounts for
camera translation before adding the rotated fractional destination ray. This preserves small
off-centre motions that could round away when subtracting full endpoints. The float32 envelope
bounds the magnitude of principal coordinates, pixel offsets, normalized ray components and
camera-space endpoints by 2¹²⁴. It covers the anchor, fractional term and their sum. Above one metre
the normalized ray limit decreases in proportion to reciprocal depth.</p>
<table>
<thead>
<tr>
<th>Output</th>
<th>Contract</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>displacement</code></td>
<td>Packed <code>float32x3</code> source-grid displacement. Unknown motion is three NaNs.</td>
</tr>
<tr>
<td><code>validity</code></td>
<td>One <code>uint32</code> per source pixel. One marks a usable vector, including a valid zero.</td>
</tr>
<tr>
<td><code>status.complete</code></td>
<td>One <code>uint32</code>. One certifies accepted calibration and upstream certificate, when supplied, and classification of all rows, including unknown motion.</td>
</tr>
<tr>
<td><code>status.approximation</code></td>
<td>One <code>uint32</code>. One identifies inverse-depth resampling on accepted frames, including exact-centre matches.</td>
</tr>
</tbody>
</table>
<p>Rejected frames publish zero in both status words and classify all pixels as unknown. At the
maximum image size the packed XYZ output uses 96 MiB and the graph scratch uses 32 MiB. The
mask-only route uses three dispatches. Paired-depth visibility uses four dispatches and the same
scratch plane, plus a caller-owned <code>rowStatus</code> band of up to 32 MiB. Both routes use at most eight
storage bindings per dispatch. Inputs stay read-only and all bound ranges must fit the device.
Execution requires no readback.</p>
<h3 id="checking-visibility-with-paired-depths">Checking visibility with paired depths</h3>
<p>Supply <code>predictedSecondDepth</code> and <code>output.rowStatus</code> together to enable the check. Each prediction
is the independently predicted second-camera axial Z of the transported source point in metres.
Index it by <strong>first-image pixel</strong>. Use identity band scale and offset and a finite positive depth
within the second camera's inclusive near/far interval. A zero band-validity word or NaN marks
missing prediction evidence. <code>output.rowStatus</code> is a separate packed <code>uint32</code> view with one word
per source pixel.</p>
<p>Pass <code>visibilityDepthTolerance</code> to <code>getGPURasterSceneFlowParameterValues</code> to append the absolute
tolerance in metres to the existing 34 calibration and spread-threshold words. The encoded
tolerance must be zero or a positive normal float32 in [2⁻¹²⁶, 3.4028234663852886 × 10³⁸]. At zero
tolerance the GPU compares the positive depth words directly, including when their difference is
subnormal. The packer rejects values that encode as nonzero subnormals. A raw parameter view
with a nonzero subnormal tolerance rejects the frame. Prediction, validity and tolerance contents
can change on replay.</p>
<p>The GPU compares the prediction with the inverse-depth bilinear sample of <code>secondDepth</code> at the
forward-flow destination. Every positive-weight tap must be usable and the footprint must satisfy
<code>maximumDepthDifference</code>. A nearer observation beyond the tolerance indicates an occlusion. A
farther observation beyond the tolerance leaves the predicted point unobserved. The tolerance
boundary is inclusive. Admitted rows use the original observed sample and the same displacement
calculation as the mask-only route. Classification depends on prediction quality and the sampling
footprint, especially along depth boundaries.</p>
<table>
<thead>
<tr>
<th><code>GPU_RASTER_SCENE_FLOW_ROW_STATUS</code></th>
<th align="right">Value</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>unobserved</code></td>
<td align="right">0</td>
<td>Frame or mask rejected the row, depth evidence was missing or inconsistent, flow was nonfinite, or the lift yielded no usable motion.</td>
</tr>
<tr>
<td><code>valid</code></td>
<td align="right">1</td>
<td>Paired depths agree and the vector is usable, including zero motion.</td>
</tr>
<tr>
<td><code>occluded</code></td>
<td align="right">2</td>
<td>The observed surface is nearer than the prediction by more than the tolerance.</td>
</tr>
<tr>
<td><code>outsideImage</code></td>
<td align="right">3</td>
<td>Finite forward flow leaves the rectangle of sampleable second-image pixel centres.</td>
</tr>
</tbody>
</table>
<p>Frame and mask rejection take precedence. Bounds are checked before depth evidence. Each rejected
row has zero validity and three NaNs for displacement. Rejected calibration, tolerance or input
completeness clears both frame status words and publishes <code>unobserved</code> for every row.</p>
<p>{/* lens:GPURasterSceneFlow */}</p>
<p>{/* parameters: GPURasterSceneFlow generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurastersceneflow-parameters"><code>GPURasterSceneFlow</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterSceneFlow</code>.</p>
<ul>
<li>Packer: <code>getGPURasterSceneFlowParameterValues({ firstCamera, secondCamera, maximumDepthDifference = FLOAT32_MAXIMUM, visibilityDepthTolerance })</code>, writes <code>GPU_RASTER_SCENE_FLOW_PARAMETER_LENGTH</code> (34) without <code>visibilityDepthTolerance</code> or <code>GPU_RASTER_SCENE_FLOW_VISIBILITY_PARAMETER_LENGTH</code> (35) with <code>visibilityDepthTolerance</code> <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURasterSceneFlowParameterValues({   firstCamera,   secondCamera,   maximumDepthDifference = FLOAT32_MAXIMUM,   visibilityDepthTolerance })</code>:</p>
<table>
<thead>
<tr>
<th>Field</th>
<th>Type</th>
<th>Description</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>firstCamera</code></td>
<td><code>GPUSplatPerspectiveCamera | RasterSceneFlowCalibration</code></td>
<td>Cameras share a right-handed scene frame in metres. Splat records retain their native grid.</td>
</tr>
<tr>
<td><code>secondCamera</code></td>
<td><code>GPUSplatPerspectiveCamera | RasterSceneFlowCalibration</code></td>
<td>-</td>
</tr>
<tr>
<td><code>maximumDepthDifference</code> (optional)</td>
<td><code>number</code></td>
<td>Maximum spread in metres among destination depths with positive interpolation weight. Zero requires equal depths. Omission allows any spread.</td>
</tr>
<tr>
<td><code>visibilityDepthTolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Absolute camera-Z tolerance in metres. The packed float32 value must be zero or positive normal.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurastersceneflowoperation"><code>GPURasterSceneFlowOperation</code></h2>
<p>Use this operation in a <code>GPUGraph</code> with the same dimensions and named graph values. Supply each
depth as <code>{values, validity?}</code> and <code>flow</code> as <code>{u, v}</code>. The operation resolves the optional mask and
certificate and the packed parameters by name. It declares the same displacement and validity
formats and the two one-word status outputs.</p>
<p>For paired-depth visibility, pass the named <code>predictedSecondDepth</code> band as <code>{values, validity?}</code>
and give <code>output.rowStatus</code> a graph value name. Use the 35-word parameter view. The operation
declares one <code>uint32</code> status word per source pixel.</p>`};export{e as default};