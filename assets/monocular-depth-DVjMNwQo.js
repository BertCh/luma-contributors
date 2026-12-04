var e={slug:`api/gpu-raster/monocular-depth`,title:`Monocular depth`,html:`<h1 id="monocular-depth">Monocular depth</h1>
<h2 id="gpurastermonoculardepth"><code>GPURasterMonocularDepth</code></h2>
<p><code>GPURasterMonocularDepth</code> estimates relative inverse depth from one RGB image using
the Depth Anything V2 Small architecture. Import it from
<code>@luma-contributors/analysis/raster-analysis</code>. Larger values indicate nearer surfaces
within the image. The values have no metric calibration, and the output follows the input
pixel grid.</p>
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
<td>WebGPU device of the target command graph.</td>
</tr>
<tr>
<td><code>grid</code></td>
<td>Input <code>width</code> and <code>height</code>, each from 1 through <code>maximumInputSize</code>.</td>
</tr>
<tr>
<td><code>image</code></td>
<td>Red, green and blue buffer bands in order. Each holds <code>width * height</code> row-major <code>float32</code> values in [0, 1]. Use identity scale and offset. Translate source no-data values into optional per-band <code>uint32</code> validity masks, with zero for missing.</td>
</tr>
<tr>
<td><code>model</code></td>
<td>Architecture matching the supplied weights. Defaults to <code>MONOCULAR_DEPTH_SMALL_MODEL</code>.</td>
</tr>
<tr>
<td><code>maximumInputSize</code></td>
<td>Per-axis limit in pixels, divisible by 14. Defaults to 518.</td>
</tr>
<tr>
<td><code>weights.buffers</code></td>
<td>Aligned packed <code>float32</code> views in the shard order returned by <code>getMonocularDepthWeightLayout</code>.</td>
</tr>
<tr>
<td><code>weights.maximumBufferBytes</code></td>
<td>Same packing limit used to prepare the shards. Defaults to 32 MiB.</td>
</tr>
<tr>
<td><code>output.depth</code></td>
<td>Caller-owned <code>float32</code> view with one row per input pixel.</td>
</tr>
<tr>
<td><code>output.validity</code></td>
<td>Optional caller-owned <code>uint32</code> view with one row per input pixel.</td>
</tr>
<tr>
<td><code>output.status.complete</code></td>
<td>Required caller-owned one-row <code>uint32</code> view. One means every RGB sample is present and in range and every final depth value is finite.</td>
</tr>
</tbody>
</table>
<p>The encoder applies ImageNet channel normalization. Each axis rounds independently to
the nearest 14-pixel multiple, with ties rounded up and a 14-pixel minimum. Patch-aligned
inputs bypass the initial resize. Other inputs use half-pixel bicubic sampling with
replicated boundaries. Depth returns to the original grid by align-corners bilinear
interpolation. This resolution policy preserves native scale up to patch rounding.</p>
<p>Attention spans all image patches and the class token. Any masked, nonfinite or
out-of-range RGB sample, or any nonfinite final depth, produces NaN throughout depth,
zero throughout validity and zero in <code>complete</code>. The GPU clears the invalid flag before
every submission and publishes status without readback. Dimensions, model, shard layout
and view topology are fixed at construction. Callers can refresh input and weight contents
before each submission.</p>
<p>Add the contributor with <code>graph.add(new GPURasterMonocularDepth(props))</code>. Follow the
<a href="/luma-contributors/docs/api#first-run-exact-distance-field">command-graph walkthrough</a> for submission and
resource ownership.</p>
<p>{/* lens:GPURasterMonocularDepth */}</p>
<h2 id="gpurastermonoculardepthoperation"><code>GPURasterMonocularDepthOperation</code></h2>
<p>Use the operation in a <code>GPUGraph</code> when inputs and outputs are named graph values.
Pass the target device for preflight, one value name for each RGB band and supplied
validity mask, and a name for each packed weight shard. The operation declares the named
depth and completeness outputs and the validity output when requested.</p>
<h2 id="weights-and-resource-limits">Weights and resource limits</h2>
<p>The default model uses 12 DINOv2 ViT-S/14 blocks with width 384, six attention heads
and an MLP width of 1,536. Its trained position table holds a 37 × 37 patch grid plus
the class token. Four DPT feature taps follow blocks 3, 6, 9 and 12. Custom block counts
use quartile taps and can share normalized features. The checkpoint is caller-supplied.
The Depth Anything V2 Small repository and checkpoint declare Apache-2.0.
<a href="https://github.com/DepthAnything/Depth-Anything-V2/blob/main/LICENSE">Repository license</a>
<a href="https://huggingface.co/depth-anything/Depth-Anything-V2-Small">Small model card</a></p>
<p><code>getMonocularDepthWeightLayout(model, maximumBufferBytes)</code> gives each tensor's shard,
float offset and shape. Weight groups start at 256-byte boundaries. Dense matrices,
including patch embedding, use K × N order. DPT convolutions keep checkpoint OIHW or IOHW
order. Pack zero biases for the four biasless DPT scratch convolutions. The layout retains
the unused mask token and deepest skip unit.</p>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/extract-depth-anything-small.py">offline converter</a>
reads the pinned original Small ZIP and emits a tensor layout and four little-endian
<code>.f32</code> shards with the default packing limit. It interprets the checkpoint's tensor metadata
without executing pickle instructions.</p>
<p>At 518 × 518 with the default model, the plan reports 207 command nodes, 99,142,144 bytes
of weights, a 34,345,472-byte largest bound range and 68,690,948 bytes of peak live logical
activations. The activation total excludes imported views and allocator slack, and attention
uses 6,000 bytes of workgroup storage. Each tensor binding and backing allocation must fit
its device limit. A shard can exceed the binding limit because each stage binds tensor
subviews. Construction also checks dispatch, workgroup and command-node limits.
Global attention work grows quadratically with patch count.</p>
<h2 id="numerical-coverage">Numerical coverage</h2>
<p>The <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.node.spec.ts">Node spec</a>
checks the packed layout, resource limits and constructor refusals. The
<a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/gpu-raster-monocular-depth.spec.ts">WebGPU spec</a>
uses the <a href="https://github.com/visgl/luma-contributors/blob/master/modules/analysis/test/gpu-raster/monocular-depth/monocular-depth-reference.py">independent float64 NumPy oracle</a>
for resized and native grids. It also covers masked input and replay with invalid RGB and
nonfinite final depth. Set <code>VITE_DEPTH_ANYTHING_SMALL_WEIGHTS</code> to the directory of packed
shards to enable the original-checkpoint comparison, including the packed projection
mutation check. The website generates illustrative weights in the scene. Supply real weights
for real output.</p>`};export{e as default};