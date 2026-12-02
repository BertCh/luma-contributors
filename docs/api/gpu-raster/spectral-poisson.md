# Spectral raster Poisson solve

## `GPURasterSpectralPoisson`

`GPURasterSpectralPoisson` from `@luma-contributors/analysis/raster-analysis` solves
`(-Δₕ + α)u = f` on a complete planar raster using the discrete five-point stencil. The lengths
of the input affine's column and row basis vectors determine the stencil spacing. Uniform grids
can have unequal axis lengths, rotations and reflections as long as the axes are orthogonal.
Recognized geographic CRS identifiers, angular WKT and angular PROJJSON metadata are rejected.

Pass the forcing as a packed `GPURasterBufferBand<'float32'>`. The solve applies the optional
scale, offset, raw no-data sentinel and `uint32` validity before transforming. Raw and calibrated
forcing must be zero or finite normal float32. Stored bits identify raw subnormals even on devices
that flush them to zero. The caller owns the views and submits the compiled graph.

| `boundary` | Outer cell face convention | Raster cells per axis |
| --- | --- | --- |
| `periodic` | Wrap to the opposite cell. | Power of two, 2–2048 |
| `neumann` | Ghost equals the adjacent interior value, giving zero normal flux. | Power of two, 1–1024 |
| `dirichlet` | Ghost equals the negative of the adjacent value, giving zero at the face midpoint. | Power of two, 1–1024 |

Neumann reflects evenly and Dirichlet reflects oddly across the outer faces. Both extensions
double the raster size along each axis. The published `GPUFFT2D` transforms the extended or
periodic field. For transform dimensions `transformWidth` and `transformHeight` and affine axis
lengths `columnSpacing` and `rowSpacing`, each retained mode `(k, l)` is divided by

```text
alpha + 4 sin²(π k / transformWidth) / columnSpacing²
      + 4 sin²(π l / transformHeight) / rowSpacing²
```

The inverse FFT normalizes the result, which is cropped to the original affine order. The formula
gives the exact discrete eigenvalues, evaluated in float32. FFT work is proportional to
`transformWidth * transformHeight * (log(transformWidth) + log(transformHeight))`. Scratch grows
linearly with the number of transform cells.

The packed parameter view holds one float32 `alpha` in inverse squared affine units. Use
`getGPURasterSpectralPoissonParameterValues({alpha})` to initialize or update the buffer between
submissions. `alpha` defaults to zero. Positive values must lie in `[2^-126, 2^124]`. The grid,
boundary, band metadata and view layouts are fixed at construction. Forcing, validity and `alpha`
can change on each submission.

Periodic and Neumann solves suppress the FFT's DC coefficient and sum the calibrated forcing
exactly in signed integer bins before rounding its mean. At `alpha = 0`, the solver projects out
that mean and chooses a zero-mean solution. At positive `alpha`, it adds `mean / alpha` to the
reconstructed nonconstant solution. Before the forward FFT, the solver subtracts the endpoint
nearest zero when all calibrated values have one sign and their magnitudes differ by at most a
factor of two. This translation is exact and leaves the nonconstant modes unchanged. The
removed-mean diagnostic is rounded directly from the exact sum to binary32.

| Output | Layout and meaning |
| --- | --- |
| `output.values` | One float32 solution per input cell, in the same affine order. |
| `output.validity` | One uint32 per cell, all ones on success or all zeros on failure. |
| `output.removedMean` | Optional one-row float32. The projected forcing mean in a singular solve, zero for screened or Dirichlet solves. |
| `output.status.invalidCount` | Optional one-row uint32. Counts missing, nonfinite or unsupported raw or calibrated forcing cells. |
| `output.status.complete` | Optional one-row uint32. One when every cell is solved within the supported range. |

Any unsupported forcing cell, invalid `alpha` or detected range failure invalidates the whole
output. Invalid results receive NaN values and removed mean, zero validity and `complete = 0`.
Periodic and Neumann frames are incomplete when the largest nonconstant-mode divisor divided
by the smallest exceeds 2^22. Both divisors include the submitted alpha. Transform and
reconstruction range failures preserve the input `invalidCount`. Padding in
output views is untouched. Preflight checks the aligned ranges of bound raster and parameter
prefixes and separately validates their backing allocation sizes.

Both FFT inputs use power-of-two scaling to keep butterflies in range. The maximum exponent
of the original forcing and the maximum exponent of the spectral response each scale their
respective FFT input to at most 48. The
affine axis coefficients and spectral divisors must fit the supported normal range. The solver
combines constant and nonconstant terms with separate exponent arithmetic before final float32
encoding, with explicit range checks on division, rescaling and reconstruction.

Each complex field uses eight bytes per transform cell. Mirroring increases complex storage
fourfold versus a periodic solve of the same raster size. The graph declares four complex working
fields and one scratch field per FFT. A `2048 × 2048` transform uses 32 MiB per field, or 192 MiB
of logical complex fields before transient reuse, plus raster-sized forcing and candidate results,
small parameter buffers and caller storage. Every field must fit device storage limits. Kernels
use up to six storage bindings, or seven with all periodic or Neumann diagnostics.

{/* lens:GPURasterSpectralPoisson */}

{/* parameters: GPURasterSpectralPoisson generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPURasterSpectralPoisson` parameters

Import from `@luma-contributors/analysis/raster-analysis`: `GPURasterSpectralPoisson`.

- Packer: `getGPURasterSpectralPoissonParameterValues(settings?)`, writes `GPU_RASTER_SPECTRAL_POISSON_PARAMETER_LENGTH` (1) `float32` values.

Parameter-buffer settings packed by `getGPURasterSpectralPoissonParameterValues`:

| Field | Type | Description |
|---|---|---|
| `alpha` (optional) | `number` | Screen strength in inverse squared affine units. Zero (default) selects Poisson. |

{/* /parameters */}
