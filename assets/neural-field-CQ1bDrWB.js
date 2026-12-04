var e={slug:`api/gpu-raster/neural-field`,title:`Raster neural fields`,html:`<h1 id="raster-neural-fields">Raster neural fields</h1>
<h2 id="gpurasterneuralfield"><code>GPURasterNeuralField</code></h2>
<p>Fit a coordinate network to a multiband raster and evaluate it on a grid in the fitted frame.
Import <code>GPURasterNeuralField</code> from <code>@luma-contributors/analysis/raster-analysis</code>, construct it
with <code>mode: 'fit'</code> or <code>mode: 'decode'</code>, and add it to a <code>GPUCommandGraph</code> with <code>graph.add(producer)</code>.</p>
<h3 id="model-buffers-and-coordinates">Model buffers and coordinates</h3>
<p>Both modes take a <code>model</code> with <code>bandCount</code>, <code>hiddenWidths</code>, <code>encoding</code> and an optional
<code>coordinateFrame</code>, which defaults to <code>'planar'</code>.</p>
<ul>
<li><code>{kind: 'fourier', frequencyCount}</code> encodes normalized planar coordinates with interleaved
cosine and sine features from a fixed Gaussian basis. The optional hidden layers use tanh.</li>
<li><code>{kind: 'siren'}</code> applies sine activations and requires at least one hidden layer. Its input
is either normalized planar coordinates or a WGS84 unit vector.</li>
</ul>
<p>Both have a linear final layer. <code>initializeGPURasterNeuralField(model, settings)</code> returns
<code>initialWeights</code>, <code>denseControls</code>, <code>minibatchParameters</code>, and <code>frequencies</code> for Fourier models.
Set <code>seed</code> to two uint32 words for repeatable initialization. Fourier <code>frequencyScale</code> defaults
to 0.5 cycles per normalized coordinate unit and accepts values in (0, 32]. SIREN
<code>sineFrequency</code> defaults to 12 and accepts values in [1e-6, 1e6]. Fourier phases are limited to
±8,192 radians and reduced modulo one cycle before trigonometry. Rounded SIREN phases are
limited to ±128 radians.</p>
<p><code>getGPURasterNeuralFieldLayout(model)</code> returns the packed buffer lengths. Each dense layer
stores row-major weights followed by biases. The first unit-sphere SIREN layer reads three
input components.</p>
<p>For a planar model, pack the six affine coefficients in <code>gridParameters</code> with
<code>getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid)</code>. For fitting, omit
<code>referenceGrid</code> to use the training grid itself. For decoding, use the destination as <code>grid</code>
and supply the original training grid as <code>referenceGrid</code>. The affine controls row orientation,
rotation and shear. Both grids must share a CRS. Pixel-center shifts are applied in reference
pixels after composing the linear transforms. Cell centers lie inside the normalized training
footprint for area and point rasters. Decode can sample outside that footprint within the
encoding's phase limits. Reconstruction accuracy depends on the model and training samples.</p>
<h3 id="fit-and-decode-a-field-on-the-unit-sphere">Fit and decode a field on the unit sphere</h3>
<p>Set <code>model.encoding.kind</code> to <code>'siren'</code> and <code>model.coordinateFrame</code> to <code>'unit-sphere'</code>.
Declare a grid affine whose first output is longitude and second output is WGS84 latitude,
both in degrees. The optional grid CRS authority is <code>EPSG:4326</code> or <code>OGC:CRS84</code>. If you supply
<code>spatialContext</code>, use <code>coordinateSpace: 'longitude-latitude'</code>, <code>metric: 'none'</code> and, if needed,
a WGS84 datum declaration. The affine sets axis order, orientation and shear. Area grids add
half a pixel on both axes. Point grids use the declared sample points.</p>
<p>Call <code>getGPURasterNeuralFieldSphereGridParameterValues(grid)</code> for each fit or decode grid.
The packer returns six float32 affine coefficients in longitude-first order and wraps the
first center longitude into <code>[-180, 180)</code> before rounding. This preserves cell offsets even
for large finite longitude origins. After that reduction, center longitudes must lie within
±720 degrees and center latitudes within ±90 degrees. The shader wraps longitude before
trigonometry and evaluates the unit vector
<code>[cos(latitude) cos(longitude), cos(latitude) sin(longitude), sin(latitude)]</code>.
The axes point through longitude 0 degrees, longitude 90 degrees east and the north pole,
respectively. Both poles have zero horizontal components. A small-angle evaluation preserves
the horizontal components near the poles. To allow for float32 affine rounding, the shader
tolerates longitude overshoot of up to <code>2^-11</code> degrees and clamps outward latitude overshoot of
up to <code>2^-14</code> degrees to the pole.</p>
<p>On replay, the shader checks all six affine words for finiteness before applying the affine.
Coefficients that contribute to an evaluated cell must have magnitude at most <code>2^100</code> degrees.
Invalid coefficients or coordinates outside the supported angular ranges fail the evaluation.
Check the named status before using the weights or predictions.</p>
<h3 id="reuse-or-store-the-fitted-model">Reuse or store the fitted model</h3>
<p>The fit instance exposes <code>fittedModel</code>, which pairs the model shape and coordinate frame with
the fitted weight, control and completeness views and any Fourier coefficients. Add the fit
producer before the decode producer. After checking that <code>fit.fittedModel</code> is defined, spread
it into the decode props and supply the destination grid, its packed <code>gridParameters</code> and
the caller-owned decode output. A zero <code>fitComplete</code> suppresses decode.</p>
<p>For storage, persist the model metadata with the fitted weight and control bytes and any
Fourier coefficients. For planar storage, also persist <code>fittedModel.trainingGrid</code> and use it
as <code>referenceGrid</code> when packing the destination grid. With the global unit-sphere frame,
packing coordinates requires only the destination grid.</p>
<h3 id="fit">Fit</h3>
<p>Supply one packed float32 buffer band per output channel in model order. A cell is eligible
when all bands pass their optional <code>validity</code> masks and raw NoData tests and have finite
calibrated values. Each graph execution copies <code>initialWeights</code> and resets Adam state and loss
history. <code>minibatchParameters</code> packs <code>[seedLow, seedHigh, epoch]</code> as uint32 words. Minibatches
take consecutive blocks of the Philox-shuffled eligible rows, wrapping between batches. Padding
repeats an eligible coordinate with zero contribution to the gradient and loss.</p>
<p>The six float32 slots in <code>adamParameters</code> hold <code>learningRate</code>, <code>beta1</code>, <code>beta2</code>, <code>epsilon</code>,
relative plateau <code>tolerance</code>, and <code>skipZeroGradient</code> (0 or 1), in that order. The defaults are
<code>[0.001, 0.9, 0.999, 1e-8, 0, 0]</code>. Plateau convergence applies when the batch covers all
eligible cells. Smaller minibatches run to the iteration budget unless the fit becomes invalid.
The MSE is reduced relative to the largest residual exponent before restoring its float32 scale.</p>
<p>Allocate <code>output.weights</code> with <code>parameterCount</code> float32 values and <code>output.lossHistory</code> with
<code>maximumIterations + 1</code> float32 values. History row <code>i</code> is minibatch MSE after <code>i</code> Adam updates.
The final budget row evaluates the next scheduled minibatch at the final weights. Unwritten
rows hold NaN. Each status field is a distinct one-row <code>uint32</code> view.</p>
<table>
<thead>
<tr>
<th>Status field</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>iterationCount</code></td>
<td>Adam updates completed.</td>
</tr>
<tr>
<td><code>converged</code></td>
<td>One when the full-batch loss meets the plateau tolerance.</td>
</tr>
<tr>
<td><code>iterationLimitReached</code></td>
<td>One when a finite fit uses the full budget without converging. The weights are usable.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>One for an empty fit, invalid parameters or numerical failure.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when the model and loss are finite at the reported iterate.</td>
</tr>
<tr>
<td><code>approximation</code></td>
<td>One for this neural representation.</td>
</tr>
</tbody>
</table>
<p>The fit instance reports <code>compression.ratio</code> as the number of original float32 samples
divided by the number of stored weights, biases and Fourier coefficients. It excludes masks,
grid metadata and scalar controls. Small inputs or large models can produce a ratio below one.</p>
<h3 id="decode">Decode</h3>
<p>Use the same model shape, dense controls and Fourier coefficients as the fit. Supply
<code>output.values</code> with <code>grid.width * grid.height * bandCount</code> float32 values. Bands are
interleaved within each row-major cell. Decode writes <code>complete</code> and <code>approximation</code> status
words. A failed evaluation or a zero <code>fitComplete</code> writes NaN predictions and clears <code>complete</code>.
Each writable view uses a separate caller-owned buffer, distinct from the stage's inputs.</p>
<h3 id="fit-aligned-frames-and-query-time">Fit aligned frames and query time</h3>
<p>Set <code>model.temporalLayout</code> to <code>'aligned-frames'</code> and use <code>GPURasterNeuralFieldTemporalFitProps</code>
with <code>frames.layout: 'frame-major'</code>. Supply <code>frames</code> in place of <code>bands</code>. All frames share one
grid, including its affine, CRS, pixel interpretation, dimensions, and cell order. Pack calibrated
<code>float32</code> values into <code>frames.values</code> at <code>(frame * cellCount + cell) * bandCount + band</code>. An
optional packed <code>uint32</code> <code>frames.mask</code> has one row per frame and cell. A zero mask word or any
nonfinite band excludes the whole observation.</p>
<p>Supply at least two acquisition times in <code>frames.observationTimes</code>, with one packed <code>uint32x2</code>
row per frame. Put the low word first and the high word second. Times are signed Int64 ticks
in strictly increasing order. Set <code>frames.temporalContext</code> to <code>encoding: 'int64-words'</code> and
<code>axis: {kind: 'irregular'}</code> and declare the tick unit and epoch. A regularly sampled series can
use this explicit axis. Use <code>getInt64TimeWords</code> from <code>@luma-contributors/analysis/dataframe-analysis</code>
to pack a <code>BigInt64Array</code>, or upload the words from a matching Arrow timestamp column.</p>
<p>Allocate <code>output.timeNormalization</code> as a distinct writable <code>uint32x2</code> view of two rows. Fit
stores the first and last times as four original words. The descriptor retains this view and
the temporal context alongside the weights. The appended coordinate is
<code>(instant - first) / (last - first)</code>. The kernels subtract the timestamps in integer words
before converting the differences to float32 for division. The first and last times evaluate
at exactly zero and one. Nearby instants on a wide interval can round to the same coordinate.
Time is the final coordinate for planar and WGS84 SIREN. Each planar temporal Fourier basis
frequency stores three coefficients in horizontal, vertical, time order. Use
<code>getGPURasterNeuralFieldLayout(model)</code> to size the buffers.</p>
<p>To decode, spread the fitted descriptor into the decode props and supply <code>queryTime</code> as a
one-row <code>uint32x2</code> view in the fitted unit and epoch. For planar fields, use the training grid as
the reference in <code>getGPURasterNeuralFieldGridParameterValues</code>. For WGS84 SIREN, pack the
destination grid with <code>getGPURasterNeuralFieldSphereGridParameterValues</code>. Each submission
evaluates a single band-interleaved destination grid. In a decode-only graph, change the query
row and submit again while reusing the fitted buffers. The network evaluates between
acquisitions and can extrapolate outside the interval subject to the encoding's phase limits.</p>
<p>Duplicate or decreasing times prevent optimizer updates and write <code>complete = 0</code> and
<code>invalidCount = 1</code>. Decode with an invalid normalization interval or a supplied zero
<code>fitComplete</code> writes NaN predictions and <code>complete = 0</code>. Fit and decode reject unsupported
status destinations, including non-enumerable status views. Archive completed fits with the
model shape, spatial metadata, weights, controls, any Fourier coefficients, the temporal
context, and the exact normalization words. Preserve bigint epochs exactly when archiving as
JSON. For a single-frame model, omit <code>temporalLayout</code> and use the spatial fit and decode props.</p>
<p>The aligned stack is limited to 1,048,576 cell observations before masking, counted as the
number of frames times the cells per frame. A batch may use up to the smaller of 4,096 and
the observation count. The model, iteration, command, work, and scratch limits below apply.
The reported model-scalar compression ratio excludes the normalization words and metadata.</p>
<h3 id="limits">Limits</h3>
<p>Each grid can contain up to 1,048,576 cells and 16 bands. The model supports up to 256 Fourier
frequencies and four hidden layers of up to 512 channels. The stored model, including fixed
Fourier coefficients, is limited to 100,000 scalars. Fit accepts 1–4,096 rows per batch and
1–512 Adam updates, further bounded by 32,768 declared command nodes, five billion planned
multiply-accumulates, 512 MiB of estimated logical graph scratch, and device and binding limits.
Bands requiring calibration or validity canonicalization must also fit the radius-zero raster
dispatch, which uses 8 × 8 workgroups.</p>
<p>{/* lens:GPURasterNeuralField */}</p>
<p>{/* parameters: GPURasterNeuralField generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterneuralfield-parameters"><code>GPURasterNeuralField</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterNeuralField</code>.</p>
<ul>
<li>Packer: <code>getGPURasterNeuralFieldGridParameterValues(grid, referenceGrid?)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
<li><code>referenceGrid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
<li>Packer: <code>getGPURasterNeuralFieldSphereGridParameterValues(grid)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>grid</code> (<code>GPURasterMetadata</code>): the frame grid, which supplies the cell size and row edges</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>
<h2 id="gpurasterneuraltilecodec"><code>GPURasterNeuralTileCodec</code></h2>
<p>Fit a coordinate network per tile of one planar raster band, quantize the models to int8, and
reconstruct the field from overlapping tiles. Import <code>GPURasterNeuralTileCodec</code> from
<code>@luma-contributors/analysis/raster-analysis</code> and add the encoder or decoder with
<code>graph.add(producer)</code>. Both modes take the original <code>grid</code>, <code>model</code>, <code>tileSize</code>, <code>haloSize</code>,
<code>denseControls</code>, and Fourier <code>frequencies</code> when applicable. The grid affine allows rotation and
shear and determines cell placement for area and point rasters.</p>
<h3 id="encode-a-slice">Encode a slice</h3>
<p>Call <code>getGPURasterNeuralTileCodecLayout(grid, model, tileSize, haloSize)</code> to size the caller-owned
model and validity views. Supply a packed float32 buffer band with optional validity, raw
NoData sentinel, scale and offset. Use <code>initializeGPURasterNeuralField</code> for <code>initialWeights</code>,
<code>denseControls</code>, <code>minibatchParameters</code> and the optional Fourier basis. Pack <code>adamParameters</code> with <code>getGPUAdamStepParameterValues</code> and
<code>errorParameters</code> with <code>getGPURepresentationErrorReportParameterValues</code>. The optimizer starts
with fresh moments in each clipped halo. Omit <code>warmStart</code> to use the initializer for every tile.
Set <code>{kind: 'neighbor'}</code> to initialize from the tile on the left, or the tile above at the start
of a row. Use <code>{kind: 'previous', models}</code> to use the corresponding model from a previous slice
with the same grid, tile sizes, topology, dense controls and Fourier basis. Empty, failed and
malformed predecessors fall back to the complete supplied initializer. Neighbor weights retain
their learned pattern relative to the new tile's origin.</p>
<p>Each tile in <code>output.encoded.models</code> has a float32 magnitude header and signed int8 parameters
in dense-network order, packed four per uint32 word beginning at the low byte. The magnitude
maps signed codes from −127 to 127. The code −128 is reserved and unused bytes are zero.
Subnormal parameters encode as zero. A zero or entirely subnormal model uses a zero header and
zero codes. Header <code>0x7fc00000</code> denotes an empty training halo and <code>0x7f800000</code> denotes a failed
fit. <code>output.encoded.validity</code> packs one bit per source cell in row order, low bit first, with
zero tail bits.</p>
<p><code>output.reconstruction</code> decodes the quantized models on the original grid. <code>output.error.tiles</code>
reports maximum absolute error, RMSE, PSNR, bias, tolerance exceedance and NoData agreement
for row-major core tiles. <code>output.error.global</code> summarizes the whole raster weighted by paired
cells. <code>layout.ratio</code> divides the original float32 sample bytes by the combined byte size of the
model words, validity words, dense controls and Fourier basis for one slice. This accounts
for packed padding and tile headers. Grid metadata and container framing are outside the byte count. For an 8 × 8
constant field with one direct Fourier tile and one basis vector <code>(0, 0)</code>, 36 encoded bytes
represent 256 float32 sample bytes, about 7.11×. Error depends on the fitted model and the
samples. Source-grid error does not certify other resolutions or times.</p>
<h3 id="decode-a-slice-or-interpolate-in-time">Decode a slice or interpolate in time</h3>
<p>Pass the encoded slice as <code>encoded</code> and reuse the encoding configuration. <code>resolution</code> defaults
to the source dimensions. A resize changes cell spacing on the same outer footprint and
preserves the CRS and pixel interpretation. Use <code>codec.outputGrid</code> for the output affine.
Identity resolution preserves overview metadata, and a genuine resize drops <code>level</code> and
<code>levelZeroOrigin</code>. Halo predictions are feathered in both axes. The containing source cell's
validity determines which output cells are eligible. An unusable positive-weight tile
contribution clears completeness and can leave a partial reconstruction. Invalid output cells
have NaN values and zero validity.</p>
<p>For temporal decode, pass the earlier slice as <code>encoded</code>, the later slice as <code>temporal.upper</code>,
and one declared epoch and tick unit with <code>temporal.temporalContext.encoding</code> set to
<code>'float32-relative'</code>. Pack <code>[lowerTime, upperTime, time]</code> with
<code>getGPURasterNeuralTileCodecTimeParameterValues</code>. A finite positive normal float32 interval
must bracket the query. At an endpoint, only that slice determines completeness and validity.
At interior times, both samples must be valid and their reconstructed values are interpolated
linearly. Invalid time parameters write NaN, zero validity and zero completeness.</p>
<h3 id="status-and-limits">Status and limits</h3>
<p>Use distinct one-row uint32 status views. Both modes set <code>approximation</code> to one. Encode
sets <code>complete</code> when the fits, validity-preserving reconstruction and error report are complete.
Decode sets it when every required contribution is usable. During encode, <code>iterationCount</code> is
the maximum number of updates across tiles. <code>converged</code> requires at least one nonempty fit
and convergence of all nonempty fits. <code>iterationLimitReached</code> marks any usable fit that
exhausted its budget. <code>invalidCount</code> counts unusable nonempty fits. All-NoData input produces
empty models without a fit failure.</p>
<p>Tile sides support 2–64 cells, halo sizes support 1 through half the tile side, and there may
be up to 64 tiles. Models support up to two hidden layers of at most 32 channels and up to
16 Fourier frequencies. <code>batchSize</code> accepts 1–4096 and is clipped to each training window.
<code>maximumIterations</code> accepts 1–128. Each fit is limited to five billion planned
multiply-accumulates and 512 MiB of logical scratch. The graph has a 32,768 declared-node
limit. Inspect <code>codec.estimatedCommandNodeCount</code> before adding the producer. Decode supports
up to 4,096 cells per axis, 1,048,576 cells overall and 262,144 cells per tile evaluation
window, subject to device limits. Grid, topology, mode, view layouts, fit budgets, warm-start selection and
resolution are fixed at construction. The bound data, optimizer, error and time buffers may
change on replay.</p>
<p>The <a href="/luma-contributors/docs/api/gpu-raster/representation-error#comparing-codec-size-and-error">reconstruction error lens</a>
compares this codec's single-update fit and decoded raster with a block codec round trip on
the same synthetic field.</p>
<p>{/* lens:GPURasterNeuralTileCodec */}</p>
<h3 id="neural-globe-showcase">Neural Globe showcase</h3>
<p>The showcase fits five synthetic scalar frames on a 48 × 24 longitude–latitude grid spanning
168° W to 168° E and 72° S to 72° N. The codec fits in planar tile coordinates with two 24 × 24
cores, three-cell halos, three fixed Fourier frequencies, a single linear output, and up to 16
Adam updates per tile. The first requested frame starts from a fixed initializer. Each later frame
starts from the preceding frame's quantized tile weights with fresh Adam moments. The view plays
discrete frames and shows source, decoded and absolute-error maps with cell samples across the
tile seam. <a href="https://github.com/visgl/luma-contributors/blob/master/examples/deck/spatial-analysis-showcase/src/scenes/raster/neural-globe.scene.ts">Neural Globe example source</a></p>
<p>The same view supports fractional playback. The showcase option <code>frameIndex</code> is zero-based,
and the controls display positions from 1 to 5. Finite positions clamp to <code>[0, 4]</code> and round
to float32 before slice selection. Nonfinite positions select the first frame. An integer
position reuses the completed frame's source, decoded values, absolute errors and validity.
The slider and autoplay use 0.05-frame steps. Paused seeks retain off-step positions at
float32 precision.</p>
<p>For an interior position, the playback receiver waits for the two adjacent completed slices.
It checks each packet for exactly six model words and 36 packed validity words before
uploading either slice, then updates the three float32 time values on a reusable decode graph.
The codec linearly blends the decoded values and requires both slices to be valid at each cell.
The source map evaluates the analytic wave at the requested position. The absolute-error map,
RMSE and maximum error compare the interpolated decode with that source over jointly valid cells.
The two-slice size readout compares 372 encoded bytes with 9,216 source bytes, counting both
model and validity payloads and one copy of the shared Fourier basis and dense controls.</p>
<p>The scene keeps the last complete display visible while required slices or a readback are
pending. It allows one playback decode in flight and publishes its result only if the scene
is still active and the request still matches the current position. Autoplay waits until
all five frames are ready and pauses advancement during a decode. Scene replacement or
abort suppresses updates from the old stream. Playback receiver resources are released
after active readbacks settle.</p>
<p><code>createNeuralGlobeFrames(device, options?)</code> yields CPU snapshots of the source, decoded values,
validity, absolute error and packed model and validity words. It defaults to the full sequence
and accepts a contiguous range via <code>startFrameIndex</code> and <code>frameCount</code>. An <code>AbortSignal</code> closes
the iterator, with cleanup after active readbacks settle. The receiver uploads the packed words
verbatim to a separate decode graph. An incomplete encode or decode stops publication, and the
scene retains its last complete frame. A complete fit can use the full iteration budget.</p>
<p>One standalone slice accounts for 204 bytes of model and validity words, dense controls and
Fourier coefficients, compared with 4,608 bytes of float32 source values. With shared settings
resident, the receiver uploads 168 bytes per frame. Both counts exclude grid metadata and
container framing. RMSE and maximum absolute error describe the lossy reconstruction at source
cell centers. The scene reports decode wall time from submission through values, validity and
status readbacks, including preceding GPU queue delay. The host uses the live graphs for
execution statistics, and the scene opts out of replay timing.</p>
<p>{/* parameters: GPURasterNeuralTileCodec generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurasterneuraltilecodec-parameters"><code>GPURasterNeuralTileCodec</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURasterNeuralTileCodec</code>.</p>
<ul>
<li>Packer: <code>getGPURasterNeuralTileCodecTimeParameterValues(lowerTime, upperTime, time)</code>, writes the <code>float32</code> parameter view.
<ul>
<li><code>lowerTime</code> (<code>number</code>)</li>
<li><code>upperTime</code> (<code>number</code>)</li>
<li><code>time</code> (<code>number</code>)</li>
</ul>
</li>
</ul>
<p>{/* /parameters */}</p>`};export{e as default};