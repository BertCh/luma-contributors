# Raster reconstruction error

## `GPURepresentationErrorReport`

Compare a reconstructed raster with a full-resolution reference on the same `GPURasterMetadata`
grid. Check alignment before extracting the bands. The report uses the grid's affine and compares
corresponding cells without resampling or row reversal.

Both bands accept packed buffers or sampled single-layer textures. A buffer sample view and each
optional `uint32` validity view have one row per cell in raster order. A zero validity word,
native NoData sentinel, nonfinite sample, or calibrated value that rounds to infinity in float32
marks that band as NoData at the cell. Texture inputs require `Texture.SAMPLE` and preserve their
native scalar format. The contributor encodes calibration coefficients as float32 and then
applies them exactly to native samples before differencing. This preserves differences between
adjacent 32-bit integers that would round to the same float32 sample.

For a one-cell grid, use native `FLOAT32_MAX` in both bands, a reference offset of `1`, and
identity calibration for the reconstruction. The exact calibrated reference exceeds
`FLOAT32_MAX` but rounds to it, so both bands are valid. Differencing still uses the exact
values. With `tileSize = 1`, `tolerance = 1`, and `dataRange = 1`, the tile and global counts
are both `[1, 0, 0, 0]`, and the signed bias is `-1`.

### Report layout

Choose an integer `tileSize` from 1 to 64 cells per side. Allocate
`ceil(grid.width / tileSize) * ceil(grid.height / tileSize)` rows for `output.tiles` and one row
for `output.global`. Tile rows are ordered left to right and top to bottom. The last column and
row of tiles clip to the grid boundary. Each table has three caller-owned packed columns.

| Column | Format | Component order |
| --- | --- | --- |
| `metrics` | `float32x4` | Maximum absolute error, RMSE, PSNR in dB, mean signed bias |
| `counts` | `uint32x4` | Both valid, both NoData, reference valid only, reconstruction valid only |
| `diagnostics` | `uint32x4` | `aboveToleranceCount`, `psnrInfinite`, `validity`, `numericFailureCount` |

Signed error is reconstruction minus reference, in calibrated sample units. Only cells with two
valid samples contribute. A cell exceeds `tolerance` when its exact absolute error is strictly
greater than the packed float32 threshold. The displayed maximum may round to that same threshold.
Global RMSE and bias weight each paired cell equally. PSNR is `20 log10(dataRange / RMSE)`, where
`dataRange` is the declared range width in the same units as the bands.

A valid row with exactly zero error publishes `+Infinity` PSNR and `psnrInfinite = 1`. A row with
no paired cells reports NaN for all metrics and validity 0. Overflowing or nonzero subnormal
errors increment `numericFailureCount` and invalidate both the affected tile and global metrics.
The four NoData and validity counts still partition the tile. An unusable live parameter word
invalidates all metrics. An unusable tolerance also clears exceedance counts.

Pass one-row `uint32` views for each field in `output.status`.

| Status | Meaning |
| --- | --- |
| `validity` | One when the report is complete and has at least one paired cell. |
| `complete` | One when both settings are usable and there are no numeric failures. NoData is classified and can coexist with completeness. |
| `invalidCount` | Cells without a valid pair plus paired cells with numeric failures. |

### Replay and limits

Pack `{dataRange, tolerance}` with `getGPURepresentationErrorReportParameterValues` and write the
two words to a `float32` `GPUParameterBuffer`. `tolerance` defaults to zero and must round to zero
or a positive normal float32. `dataRange` must be positive normal float32. You can change values,
mask contents and the packed settings on each replay. Rebuild for changes to the grid, tile size,
band metadata, view shape or presence of a mask. Use disjoint output binding ranges on buffers
separate from the inputs. The report writes every output word on each encoding.

The grid is limited to 4,294,967,232 cells and 67,108,863 tiles by uint32 addressing. All storage
bindings must fit device limits. The largest tile scratch binding uses 104 bytes per tile, which
allows up to 1,290,555 tiles at a 128 MiB binding limit. Texture gathers require an 8 × 8 workgroup
and a two-dimensional dispatch.

A fixed reduction tree merges per-tile partials before normalization. Scaled square sums avoid
overflow from squaring large errors. Bias uses an exact signed sum across 18 uint32 words and
rounds after division by the paired count. RMSE and PSNR use float32 arithmetic, with explicit
encoding for subnormal RMSE. The measurements describe the supplied grid and settings.

### Comparing codec size and error

The reconstruction error lens runs [the block codec](./operations.md#gpurasterblockcodec) and
[the neural tile codec](./neural-field.md#gpurasterneuraltilecodec) on the same 7 × 3 float32
raster with an explicit uint32 validity mask. The 2 m cells span x = 100 to 114 and y = 194 to
200. Both routes use clipped 4 × 4 report tiles, a nominal PSNR range of 14, and a strict
absolute-error tolerance of 0.5. The neural fit uses a one-cell halo, one Fourier frequency,
and a one-update budget per tile.

Read `blockTileMetrics` and `neuralTileMetrics` in raster tile order. Each row stores maximum
absolute error, RMSE, PSNR in decibels, and mean signed bias. The `*GlobalMetrics` rows use
every paired valid cell. The counts describe source and reconstruction validity, and the
diagnostics give tolerance exceedances and numeric status. A valid row with zero error has
infinite PSNR.

The `representationBytes` rows list the source, block codec, and neural tile codec in that order.
The result table also places each codec total alongside its global metrics.

| Representation | Samples or codec words | Separate validity | Shared decoder data | Total |
| --- | ---: | ---: | ---: | ---: |
| Source | 84 | 84 | 0 | 168 |
| Block codec | 32 (includes inline validity) | 0 | 0 | 32 |
| Neural tile codec | 16 | 4 | 20 | 40 |

The byte counts exclude grid and container metadata. The record retains the block words,
neural model and packed validity words, shared dense controls and Fourier coefficients, and
both decoded rasters with validity and exact binary32 words. For replay, keep the raster
geometry, tile size, halo, and model topology with the payloads and decoder data. The
comparison covers one operating point per codec on the fitting field. Matched-rate external
codec comparisons and held-out field measurements remain open.

{/* lens:GPURepresentationErrorReport */}

{/* parameters: GPURepresentationErrorReport generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURepresentationErrorReport` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURepresentationErrorReport`.

- Packer: `getGPURepresentationErrorReportParameterValues(settings)`, writes `GPU_REPRESENTATION_ERROR_REPORT_PARAMETER_LENGTH` (2) `float32` values.

Parameter-buffer settings packed by `getGPURepresentationErrorReportParameterValues`:

| Field | Type | Description |
|---|---|---|
| `dataRange` | `number` | Declared data range (nominal upper value minus lower value), in [2^-126, float32 max]. |
| `tolerance` (optional) | `number` | Strict exceedance threshold. Defaults to 0. Positive thresholds must be normal float32. |

{/* /parameters */}

## `GPURepresentationErrorReportOperation`

The named GPU command operation accepts buffer-backed `RepresentationErrorReportOperationBand`
inputs. Supply graph value names for both sample views, any validity views, and the packed
parameter view. Name the three columns for each table and the three status views in
`RepresentationErrorReportOperationProps`. Shapes, component order and replay behavior match the
direct contributor.
