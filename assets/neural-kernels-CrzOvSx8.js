var e={slug:`api/analysis-core/neural-kernels`,title:`Neural compute kernels`,html:`<h1 id="neural-compute-kernels">Neural compute kernels</h1>
<p>Import these command-graph contributors from <code>@luma-contributors/analysis/analysis-core</code>. They
operate on caller-supplied packed tensor views. The <a href="/luma-contributors/docs/api/analysis-catalog">analysis catalog</a>
lists their pipeline roles and evidence.</p>
<h2 id="gpuneuralkernelset"><code>GPUNeuralKernelSet</code></h2>
<p>Select a kernel with <code>new GPUNeuralKernelSet({kind, props})</code> or instantiate its named class.
Give each contributor a unique ID within the graph and add it with <code>graph.add(contributor)</code>.
Supply the graph's WebGPU device and exact-length, four-byte <code>float32</code> or <code>uint32</code> views.
Writable buffers must be distinct from each other and from all input buffers.</p>
<p>The graph reads the current view contents on replay. Changing a shape, a layout, an activation
or the presence of an optional view requires a new contributor. Construction checks shape and
dispatch arithmetic against WGSL integer ranges and the device's buffer, binding and workgroup
limits. Aligned binding prefixes and final dispatch tiles count toward those bounds.</p>
<p>Each kernel writes packed <code>output.values</code> and a one-word uint32 <code>output.status.complete</code> on
every submission. A one certifies that all requested result values are finite, including the
optional LayerNorm residual sum. This certificate describes the output values. Applications
track input provenance and completeness separately.</p>
<p>Computation lens coverage for these kernels is pending. A planned scenario compares an odd,
padded grouped and depthwise convolution with the corresponding CPU results.</p>
<h2 id="gpuneuralactivation"><code>GPUNeuralActivation</code></h2>
<p>Use <code>kind: 'activation'</code> with packed <code>[rowCount, width]</code> input and output. Supported
activations are <code>identity</code>, <code>relu</code>, tanh-approximate <code>gelu</code>, <code>silu</code>, <code>sigmoid</code> and <code>tanh</code>.
The epilogue adds the optional per-channel bias before activation and the optional same-shape
residual afterward. Matrix multiplication and convolution use the same epilogue order.</p>
<h2 id="gpuneuralconvolution"><code>GPUNeuralConvolution</code></h2>
<p>Use <code>kind: 'convolution'</code> for grouped NCHW cross-correlation. Weight groups divide both channel
counts. Each output channel has a weight row covering its group's input channels, kernel rows
and kernel columns in that order. The implicit matrix product reads source pixels as needed
and samples zero beyond the input extent. Padded coordinates fit signed 32-bit integers.</p>
<p>Use <code>getNeuralConvolutionOutputShape(shape)</code> to size the NCHW result. For each axis the length is
<code>1 + floor((input + 2 * padding - dilation * (kernel - 1) - 1) / stride)</code>. Padding is symmetric
on each axis. Stride and dilation default to one, and padding defaults to zero. The same layout
and sizing rules apply to depthwise and deformable convolution.</p>
<h2 id="gpuneuraldeformableconvolution"><code>GPUNeuralDeformableConvolution</code></h2>
<p>Use <code>kind: 'deformable-convolution'</code> for DCNv2 cross-correlation. The independent
<code>offsetGroups</code> divides the input channels. Each tap in each offset group takes adjacent Y and X
planes in <code>offsets</code>, with one value per output pixel. Offsets are measured in input pixels.
The sampler uses bilinear interpolation with zero extension. Optional <code>modulation</code> supplies
one multiplier per tap and output pixel.</p>
<p>Padded spatial extents are limited to 2²³. The sampler combines the integral displacement with
the integer pixel index before using the signed fractional displacement for interpolation.
Nonfinite offsets invalidate the affected outputs even when an activation is fused.</p>
<h2 id="gpuneuraldepthwiseconvolution"><code>GPUNeuralDepthwiseConvolution</code></h2>
<p>Use <code>kind: 'depthwise-convolution'</code> for direct per-channel NCHW cross-correlation. Each input
channel has the same positive number of output channels. The packed weight layout is
<code>[outputChannels, 1, kernelHeight, kernelWidth]</code>.</p>
<h2 id="gpuneuralflashattention"><code>GPUNeuralFlashAttention</code></h2>
<p>Use <code>kind: 'flash-attention'</code> with packed <code>[batch, head, query, queryWidth]</code> queries,
<code>[batch, head, key, queryWidth]</code> keys and <code>[batch, head, key, valueWidth]</code> values.
The result is <code>[batch, head, query, valueWidth]</code>. An additive mask can broadcast any batch,
head, query or key dimension by declaring that dimension as one. Negative infinity excludes
the key. A fully excluded row yields finite zeros. Nonfinite unmasked logits invalidate the
affected row.</p>
<p>Use <code>getGPUNeuralAttentionParameterValues(scale?, queryPositionOffset?, keyPositionOffset?)</code>
to write the optional three-word uint32 parameter view. The first word contains the float32
scale bits, with zero selecting <code>1 / sqrt(queryWidth)</code>. The other words contain unsigned
position offsets that default to zero. Optional rotary tables follow the standalone rotary
layout below. Each replay validates the full positioned intervals before indexing them.</p>
<p>A tile contains at most 16 keys. The dot product uses exponent and significand terms and
applies the scale before conversion to float32. Each tile accumulates relative probabilities
and range-scaled values, and adjacent summaries merge in a fixed binary tree. An odd summary
advances to the next level unchanged. Multiple tiles use up to two graph-owned summary
buffers. The largest holds <code>batchSize * headCount * queryCount * tileCount * (valueWidth + 3)</code>
float32 words. Both allocations must fit the device limits.</p>
<h2 id="gpuneuralmatmul"><code>GPUNeuralMatMul</code></h2>
<p>Use <code>kind: 'mat-mul'</code> with a row-major <code>[rowCount, innerWidth]</code> left operand and a
<code>[innerWidth, columnCount]</code> right operand. Set <code>transposeRight</code> for a
<code>[columnCount, innerWidth]</code> right operand. The row-major result has
<code>[rowCount, columnCount]</code> shape. Plain multiplication with the untransposed float32 layout
uses luma.gl's published <code>GPUMatMul</code>. The custom routes tile the input and apply an optional
bias, activation and residual.</p>
<p>Quantized right operands require <code>transposeRight</code> so each output column has its own weight
row. Quantized convolution and matrix multiplication use the packed formats below.</p>
<h2 id="gpuneuralresiduallayernorm"><code>GPUNeuralResidualLayerNorm</code></h2>
<p>Use <code>kind: 'residual-layer-norm'</code> with packed <code>[rowCount, width]</code> input and optional
same-shape residual. If requested, <code>output.residualSum</code> contains the rounded float32 sum
(or a copy of the input without a residual). With a residual and no published sum, the graph
allocates one float32 scratch tensor of <code>rowCount * width</code> elements. Optional per-channel
scale and shift follow normalization.</p>
<p>Use <code>getGPUNeuralLayerNormParameterValues(epsilon?)</code> for the required one-float parameter view.
Epsilon defaults to 1e-5 and must be finite and at least 2⁻¹²⁶. The kernel subtracts the first
channel before a power-of-two rescaling and fixed-order reduction. It uses population variance,
with the row width as divisor. Invalid epsilon makes the result nonfinite.</p>
<h2 id="gpuneuralrotaryembedding"><code>GPUNeuralRotaryEmbedding</code></h2>
<p>Use <code>kind: 'rotary-embedding'</code> with packed <code>[sequenceCount, positionCount, width]</code> input and
output. The rotary prefix width is even and at most the row width. Cosine and sine tables both
have shape <code>[rotary.positionCount, rotary.rotaryWidth / 2]</code>. Split-half pairing is the default.
Select <code>interleaved</code> for adjacent pairs.</p>
<p>Use <code>getGPUNeuralRotaryParameterValues(positionOffset?)</code> for the optional one-word uint32
parameter view. The offset defaults to zero. If the positioned interval falls outside the table
on replay, the result is nonfinite.</p>
<h2 id="quantized-weights-and-safetensors">Quantized weights and safetensors</h2>
<p>Use <code>packNeuralQuantizedWeights</code> to prepare one packed uint32 view. Int8 values are signed
two's-complement bytes. Int4 nibbles store the signed value plus eight, with the lower nibble
first. Each weight row has one binary16 scale per group of columns, including a final short
group. Groups restart at the next row. The little-endian scale words begin immediately after
the final packed value word. The kernels expand scales using shader-f16 when available and
unpack to float32 on other devices. Subnormal scales also use the float32 unpack path.
Accumulation is float32 throughout.</p>
<p><code>parseNeuralSafetensors</code> validates the UTF-8 JSON header, unique decoded keys, tensor dtype,
shape, byte ranges and full payload coverage. Tensor data is a borrowed, potentially unaligned
little-endian <code>DataView</code>. Use <code>getNeuralSafetensorsFloat32</code> to extract F16, BF16 or F32 values
for upload. <code>getNeuralSafetensorsQuantizedWeight</code> resolves a Rigi metadata name to its U8
<code>.qweight</code> and F16 <code>.qscale</code> tensors and returns the shape, format, group size and packed
words. The application supplies model bytes and uploads the returned data.</p>
<p>The GPU implementations draw on Rigi's <code>src/lib/nn</code> GEMM, attention, fused and spatial
kernels, quantization and safetensors reader, and CPU references (MIT, Robert Christie and
Rigi contributors).</p>`};export{e as default};