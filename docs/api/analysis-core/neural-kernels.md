# Neural compute kernels

Import these command-graph contributors from `@luma-contributors/analysis/analysis-core`. They
operate on caller-supplied packed tensor views. The [analysis catalog](../analysis-catalog.md)
lists their pipeline roles and evidence.

## Autoregressive decoding

- [Neural decoder kernels](./neural-decode.md)
- [Byte-pair tokenization](./byte-pair-tokenizer.md)

## `GPUNeuralKernelSet`

Select a kernel with `new GPUNeuralKernelSet({kind, props})` or instantiate its named class.
Give each contributor a unique ID within the graph and add it with `graph.add(contributor)`.
Supply the graph's WebGPU device and exact-length, four-byte `float32` or `uint32` views.
Writable buffers must be distinct from each other and from all input buffers.

The graph reads the current view contents on replay. Changing a shape, a layout, an activation
or the presence of an optional view requires a new contributor. Construction checks shape and
dispatch arithmetic against WGSL integer ranges and the device's buffer, binding and workgroup
limits. Aligned binding prefixes and final dispatch tiles count toward those bounds.

Each kernel writes packed `output.values` and a one-word uint32 `output.status.complete` on
every submission. A one certifies that all requested result values are finite, including the
optional LayerNorm residual sum. This certificate describes the output values. Applications
track input provenance and completeness separately.

Computation lens coverage for these kernels is pending. A planned scenario compares an odd,
padded grouped and depthwise convolution with the corresponding CPU results.

## `GPUNeuralActivation`

Use `kind: 'activation'` with packed `[rowCount, width]` input and output. Supported
activations are `identity`, `relu`, tanh-approximate `gelu`, `silu`, `sigmoid` and `tanh`.
The epilogue adds the optional per-channel bias before activation and the optional same-shape
residual afterward. Matrix multiplication and convolution use the same epilogue order.

## `GPUNeuralConvolution`

Use `kind: 'convolution'` for grouped NCHW cross-correlation. Weight groups divide both channel
counts. Each output channel has a weight row covering its group's input channels, kernel rows
and kernel columns in that order. The implicit matrix product reads source pixels as needed
and samples zero beyond the input extent. Padded coordinates fit signed 32-bit integers.

Use `getNeuralConvolutionOutputShape(shape)` to size the NCHW result. For each axis the length is
`1 + floor((input + 2 * padding - dilation * (kernel - 1) - 1) / stride)`. Padding is symmetric
on each axis. Stride and dilation default to one, and padding defaults to zero. The same layout
and sizing rules apply to depthwise and deformable convolution.

## `GPUNeuralDeformableConvolution`

Use `kind: 'deformable-convolution'` for DCNv2 cross-correlation. The independent
`offsetGroups` divides the input channels. Each tap in each offset group takes adjacent Y and X
planes in `offsets`, with one value per output pixel. Offsets are measured in input pixels.
The sampler uses bilinear interpolation with zero extension. Optional `modulation` supplies
one multiplier per tap and output pixel.

Padded spatial extents are limited to 2²³. The sampler combines the integral displacement with
the integer pixel index before using the signed fractional displacement for interpolation.
Nonfinite offsets invalidate the affected outputs even when an activation is fused.

## `GPUNeuralDepthwiseConvolution`

Use `kind: 'depthwise-convolution'` for direct per-channel NCHW cross-correlation. Each input
channel has the same positive number of output channels. The packed weight layout is
`[outputChannels, 1, kernelHeight, kernelWidth]`.

## `GPUNeuralFlashAttention`

Use `kind: 'flash-attention'` with packed `[batch, head, query, queryWidth]` queries,
`[batch, head, key, queryWidth]` keys and `[batch, head, key, valueWidth]` values.
The result is `[batch, head, query, valueWidth]`. An additive mask can broadcast any batch,
head, query or key dimension by declaring that dimension as one. Negative infinity excludes
the key. A fully excluded row yields finite zeros. Nonfinite unmasked logits invalidate the
affected row.

Use `getGPUNeuralAttentionParameterValues(scale?, queryPositionOffset?, keyPositionOffset?)`
to write the optional three-word uint32 parameter view. The first word contains the float32
scale bits, with zero selecting `1 / sqrt(queryWidth)`. The other words contain unsigned
position offsets that default to zero. Optional rotary tables follow the standalone rotary
layout below. Each replay validates the full positioned intervals before indexing them.

A tile contains at most 16 keys. The dot product uses exponent and significand terms and
applies the scale before conversion to float32. Each tile accumulates relative probabilities
and range-scaled values, and adjacent summaries merge in a fixed binary tree. An odd summary
advances to the next level unchanged. Multiple tiles use up to two graph-owned summary
buffers. The largest holds `batchSize * headCount * queryCount * tileCount * (valueWidth + 3)`
float32 words. Both allocations must fit the device limits.

## `GPUNeuralMatMul`

Use `kind: 'mat-mul'` with a row-major `[rowCount, innerWidth]` left operand and a
`[innerWidth, columnCount]` right operand. Set `transposeRight` for a
`[columnCount, innerWidth]` right operand. The row-major result has
`[rowCount, columnCount]` shape. Plain multiplication with the untransposed float32 layout
uses luma.gl's published `GPUMatMul`. The custom routes tile the input and apply an optional
bias, activation and residual.

Quantized right operands require `transposeRight` so each output column has its own weight
row. Quantized convolution and matrix multiplication use the packed formats below.

## `GPUNeuralResidualLayerNorm`

Use `kind: 'residual-layer-norm'` with packed `[rowCount, width]` input and optional
same-shape residual. If requested, `output.residualSum` contains the rounded float32 sum
(or a copy of the input without a residual). With a residual and no published sum, the graph
allocates one float32 scratch tensor of `rowCount * width` elements. Optional per-channel
scale and shift follow normalization.

Use `getGPUNeuralLayerNormParameterValues(epsilon?)` for the required one-float parameter view.
Epsilon defaults to 1e-5 and must be finite and at least 2⁻¹²⁶. The kernel subtracts the first
channel before a power-of-two rescaling and fixed-order reduction. It uses population variance,
with the row width as divisor. Invalid epsilon makes the result nonfinite.

## `GPUNeuralRotaryEmbedding`

Use `kind: 'rotary-embedding'` with packed `[sequenceCount, positionCount, width]` input and
output. The rotary prefix width is even and at most the row width. Cosine and sine tables both
have shape `[rotary.positionCount, rotary.rotaryWidth / 2]`. Split-half pairing is the default.
Select `interleaved` for adjacent pairs.

Use `getGPUNeuralRotaryParameterValues(positionOffset?)` for the optional one-word uint32
parameter view. The offset defaults to zero. If the positioned interval falls outside the table
on replay, the result is nonfinite.

## Quantized weights and safetensors

Use `packNeuralQuantizedWeights` to prepare one packed uint32 view. Int8 values are signed
two's-complement bytes. Int4 nibbles store the signed value plus eight, with the lower nibble
first. Each weight row has one binary16 scale per group of columns, including a final short
group. Groups restart at the next row. The little-endian scale words begin immediately after
the final packed value word. The kernels expand scales using shader-f16 when available and
unpack to float32 on other devices. Subnormal scales also use the float32 unpack path.
Accumulation is float32 throughout.

`parseNeuralSafetensors` validates the UTF-8 JSON header, unique decoded keys, tensor dtype,
shape, byte ranges and full payload coverage. Tensor data is a borrowed, potentially unaligned
little-endian `DataView`. Use `getNeuralSafetensorsFloat32` to extract F16, BF16 or F32 values
for upload. `getNeuralSafetensorsQuantizedWeight` resolves a Rigi metadata name to its U8
`.qweight` and F16 `.qscale` tensors and returns the shape, format, group size and packed
words. The application supplies model bytes and uploads the returned data.

The GPU implementations draw on Rigi's `src/lib/nn` GEMM, attention, fused and spatial
kernels, quantization and safetensors reader, and CPU references (MIT, Robert Christie and
Rigi contributors).
