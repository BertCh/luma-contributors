var e={slug:`api/gpu-raster/representation-error`,title:`Raster reconstruction error`,html:`<h1 id="raster-reconstruction-error">Raster reconstruction error</h1>
<h2 id="gpurepresentationerrorreport"><code>GPURepresentationErrorReport</code></h2>
<p>Compare a reconstructed raster with a full-resolution reference on the same <code>GPURasterMetadata</code>
grid. Check alignment before extracting the bands. The report uses the grid's affine and compares
corresponding cells without resampling or row reversal.</p>
<p>Both bands accept packed buffers or sampled single-layer textures. A buffer sample view and each
optional <code>uint32</code> validity view have one row per cell in raster order. A zero validity word,
native NoData sentinel, nonfinite sample, or calibrated value that rounds to infinity in float32
marks that band as NoData at the cell. Texture inputs require <code>Texture.SAMPLE</code> and preserve their
native scalar format. The contributor encodes calibration coefficients as float32 and then
applies them exactly to native samples before differencing. This preserves differences between
adjacent 32-bit integers that would round to the same float32 sample.</p>
<p>For a one-cell grid, use native <code>FLOAT32_MAX</code> in both bands, a reference offset of <code>1</code>, and
identity calibration for the reconstruction. The exact calibrated reference exceeds
<code>FLOAT32_MAX</code> but rounds to it, so both bands are valid. Differencing still uses the exact
values. With <code>tileSize = 1</code>, <code>tolerance = 1</code>, and <code>dataRange = 1</code>, the tile and global counts
are both <code>[1, 0, 0, 0]</code>, and the signed bias is <code>-1</code>.</p>
<h3 id="report-layout">Report layout</h3>
<p>Choose an integer <code>tileSize</code> from 1 to 64 cells per side. Allocate
<code>ceil(grid.width / tileSize) * ceil(grid.height / tileSize)</code> rows for <code>output.tiles</code> and one row
for <code>output.global</code>. Tile rows are ordered left to right and top to bottom. The last column and
row of tiles clip to the grid boundary. Each table has three caller-owned packed columns.</p>
<table>
<thead>
<tr>
<th>Column</th>
<th>Format</th>
<th>Component order</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>metrics</code></td>
<td><code>float32x4</code></td>
<td>Maximum absolute error, RMSE, PSNR in dB, mean signed bias</td>
</tr>
<tr>
<td><code>counts</code></td>
<td><code>uint32x4</code></td>
<td>Both valid, both NoData, reference valid only, reconstruction valid only</td>
</tr>
<tr>
<td><code>diagnostics</code></td>
<td><code>uint32x4</code></td>
<td><code>aboveToleranceCount</code>, <code>psnrInfinite</code>, <code>validity</code>, <code>numericFailureCount</code></td>
</tr>
</tbody>
</table>
<p>Signed error is reconstruction minus reference, in calibrated sample units. Only cells with two
valid samples contribute. A cell exceeds <code>tolerance</code> when its exact absolute error is strictly
greater than the packed float32 threshold. The displayed maximum may round to that same threshold.
Global RMSE and bias weight each paired cell equally. PSNR is <code>20 log10(dataRange / RMSE)</code>, where
<code>dataRange</code> is the declared range width in the same units as the bands.</p>
<p>A valid row with exactly zero error publishes <code>+Infinity</code> PSNR and <code>psnrInfinite = 1</code>. A row with
no paired cells reports NaN for all metrics and validity 0. Overflowing or nonzero subnormal
errors increment <code>numericFailureCount</code> and invalidate both the affected tile and global metrics.
The four NoData and validity counts still partition the tile. An unusable live parameter word
invalidates all metrics. An unusable tolerance also clears exceedance counts.</p>
<p>Pass one-row <code>uint32</code> views for each field in <code>output.status</code>.</p>
<table>
<thead>
<tr>
<th>Status</th>
<th>Meaning</th>
</tr>
</thead>
<tbody>
<tr>
<td><code>validity</code></td>
<td>One when the report is complete and has at least one paired cell.</td>
</tr>
<tr>
<td><code>complete</code></td>
<td>One when both settings are usable and there are no numeric failures. NoData is classified and can coexist with completeness.</td>
</tr>
<tr>
<td><code>invalidCount</code></td>
<td>Cells without a valid pair plus paired cells with numeric failures.</td>
</tr>
</tbody>
</table>
<h3 id="replay-and-limits">Replay and limits</h3>
<p>Pack <code>{dataRange, tolerance}</code> with <code>getGPURepresentationErrorReportParameterValues</code> and write the
two words to a <code>float32</code> <code>GPUParameterBuffer</code>. <code>tolerance</code> defaults to zero and must round to zero
or a positive normal float32. <code>dataRange</code> must be positive normal float32. You can change values,
mask contents and the packed settings on each replay. Rebuild for changes to the grid, tile size,
band metadata, view shape or presence of a mask. Use disjoint output binding ranges on buffers
separate from the inputs. The report writes every output word on each encoding.</p>
<p>The grid is limited to 4,294,967,232 cells and 67,108,863 tiles by uint32 addressing. All storage
bindings must fit device limits. The largest tile scratch binding uses 104 bytes per tile, which
allows up to 1,290,555 tiles at a 128 MiB binding limit. Texture gathers require an 8 × 8 workgroup
and a two-dimensional dispatch.</p>
<p>A fixed reduction tree merges per-tile partials before normalization. Scaled square sums avoid
overflow from squaring large errors. Bias uses an exact signed sum across 18 uint32 words and
rounds after division by the paired count. RMSE and PSNR use float32 arithmetic, with explicit
encoding for subnormal RMSE. The measurements describe the supplied grid and settings.</p>
<h3 id="comparing-codec-size-and-error">Comparing codec size and error</h3>
<p>The reconstruction error lens runs <a href="/luma-contributors/docs/api/gpu-raster/operations#gpurasterblockcodec">the block codec</a> and
<a href="/luma-contributors/docs/api/gpu-raster/neural-field#gpurasterneuraltilecodec">the neural tile codec</a> on the same 7 × 3 float32
raster with an explicit uint32 validity mask. The 2 m cells span x = 100 to 114 and y = 194 to
200. Both routes use clipped 4 × 4 report tiles, a nominal PSNR range of 14, and a strict
absolute-error tolerance of 0.5. The neural fit uses a one-cell halo, one Fourier frequency,
and a one-update budget per tile.</p>
<p>Read <code>blockTileMetrics</code> and <code>neuralTileMetrics</code> in raster tile order. Each row stores maximum
absolute error, RMSE, PSNR in decibels, and mean signed bias. The <code>*GlobalMetrics</code> rows use
every paired valid cell. The counts describe source and reconstruction validity, and the
diagnostics give tolerance exceedances and numeric status. A valid row with zero error has
infinite PSNR.</p>
<p>The <code>representationBytes</code> rows list the source, block codec, and neural tile codec in that order.
The result table also places each codec total alongside its global metrics.</p>
<table>
<thead>
<tr>
<th>Representation</th>
<th align="right">Samples or codec words</th>
<th align="right">Separate validity</th>
<th align="right">Shared decoder data</th>
<th align="right">Total</th>
</tr>
</thead>
<tbody>
<tr>
<td>Source</td>
<td align="right">84</td>
<td align="right">84</td>
<td align="right">0</td>
<td align="right">168</td>
</tr>
<tr>
<td>Block codec</td>
<td align="right">32 (includes inline validity)</td>
<td align="right">0</td>
<td align="right">0</td>
<td align="right">32</td>
</tr>
<tr>
<td>Neural tile codec</td>
<td align="right">16</td>
<td align="right">4</td>
<td align="right">20</td>
<td align="right">40</td>
</tr>
</tbody>
</table>
<p>The byte counts exclude grid and container metadata. The record retains the block words,
neural model and packed validity words, shared dense controls and Fourier coefficients, and
both decoded rasters with validity and exact binary32 words. For replay, keep the raster
geometry, tile size, halo, and model topology with the payloads and decoder data. The
comparison covers one operating point per codec on the fitting field. Matched-rate external
codec comparisons and held-out field measurements remain open.</p>
<p>{/* lens:GPURepresentationErrorReport */}</p>
<p>{/* parameters: GPURepresentationErrorReport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}</p>
<h3 id="gpurepresentationerrorreport-parameters"><code>GPURepresentationErrorReport</code> parameters</h3>
<p>Import from <code>@luma-contributors/analysis/raster-analysis</code>: <code>GPURepresentationErrorReport</code>.</p>
<ul>
<li>Packer: <code>getGPURepresentationErrorReportParameterValues(settings)</code>, writes <code>GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH</code> (2) <code>float32</code> values.</li>
</ul>
<p>Parameter-buffer settings packed by <code>getGPURepresentationErrorReportParameterValues</code>:</p>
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
<td><code>dataRange</code></td>
<td><code>number</code></td>
<td>Declared data range (nominal upper value minus lower value), in [2^-126, float32 max].</td>
</tr>
<tr>
<td><code>tolerance</code> (optional)</td>
<td><code>number</code></td>
<td>Strict exceedance threshold. Defaults to 0. Positive thresholds must be normal float32.</td>
</tr>
</tbody>
</table>
<p>{/* /parameters */}</p>
<h2 id="gpurepresentationerrorreportoperation"><code>GPURepresentationErrorReportOperation</code></h2>
<p>The named GPU command operation accepts buffer-backed <code>RepresentationErrorReportOperationBand</code>
inputs. Supply graph value names for both sample views, any validity views, and the packed
parameter view. Name the three columns for each table and the three status views in
<code>RepresentationErrorReportOperationProps</code>. Shapes, component order and replay behavior match the
direct contributor.</p>`};export{e as default};