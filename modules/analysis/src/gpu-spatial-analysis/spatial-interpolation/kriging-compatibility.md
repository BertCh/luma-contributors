<!--
SPDX-License-Identifier: MIT
SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
-->

# GPUKriging and GPULocalKriging compatibility (DUP-01)

The two contributors must remain separate until a compatibility adapter can preserve the contracts
below. Sharing the analysis-core LU factorization does not make their statistical models or outputs
interchangeable.

| Contract | GPUKriging | GPULocalKriging |
| --- | --- | --- |
| Query/output shape | Raster cells and optional sample leave-one-out diagnostics | Packed or chunked support quadrature; point, block, drift and multivariate predictions |
| Model | Ordinary semivariogram model, with process nugget and normalized total sill | Covariance/coregionalization model plus independent observation-error variances |
| Duplicate observations | Coalesces identical positions among retained neighbors by their mean; duplicates occupy neighbor slots before coalescing | Preserves independent observations; zero-error duplicate systems can be singular |
| Exact hits | Returns the coalesced observation mean and variance zero before solving | Solves the covariance system; measurement error can smooth an exact hit |
| Coordinates | Raster/index-relative planar coordinates and supported geographic metrics | Native planar coordinates only |
| Selection | Indexed nearest neighbors ordered by squared distance and source row; distinct-position minimum | Supplied candidates, bounded scan or shared sample grid; Euclidean-distance ties by source row |
| Minimum neighborhood | Default `minimumNeighborCount = 3` distinct positions after duplicate coalescing (the exact-hit branch precedes this check) | One usable sample for simple/ordinary (simple allows zero only with `emptyNeighborhood: 'prior'`); universal needs at least 3 for its affine design, or `driftCount` supplied columns; external drift needs `driftCount`; known-mean co-kriging needs one usable sample of any variable; ordinary co-kriging needs at least its active variable constraints, including the target; each design must also have full rank |
| Conditioning | Pivots and pivot ratios tested on the normalized semivariogram augmented system, before any equilibration (none is applied) | Four symmetric Ruiz equilibration passes precede pivot and pivot-ratio tests on the covariance/design system; the same numeric ratio threshold therefore tests a different scaled matrix |
| Diagnostics | Raster validity and invalid/uncertain counts, plus optional cross-validation | Per-query success, insufficient-neighborhood or rank-failure status; retained count and pivot ratio; optional weights |

A future adapter should construct raster-center supports without CPU readback, retain the raster
contributor's duplicate and exact-hit policy as an explicit compatibility mode, translate the
semivariogram/nugget convention into covariance without changing measurement-error semantics, and
preserve both status layouts. Geographic distances require a separate supported metric route; simply
projecting callers' coordinates changes their contract. Tie handling, duplicate truncation and
minimum-neighbor rules need independent oracle cases before selecting a common default. Existing
exact-hit, small-lag, duplicate and conditioning specs remain the acceptance tests.

The private-system neighbor limits are 16 for GPUKriging and 32 for GPULocalKriging.
GPULocalKriging's `solver: 'tiled'` accepts up to 48 neighbors, with one workgroup per query,
one reusable pipeline across batches, and device-size prechecks. It shares the private
solver's symmetric scaling and pivot policy. The 64 support points still bound the separate
quadratic quadrature calculation.

IN05's local RBF degree 2 uses six centered/scaled polynomial columns and is the default for
the quintic kernel. `GPULocalRBF` now builds a shared grid for usable samples by default above
4,096 samples when no neighborhoods are supplied. Exact per-query fallback preserves
`(distance(), source row)` ordering at squared-distance rounding ties or uncertified extents.
The explicit scan and grid fallback share a 2³² pair ceiling across all query chunks.
STD-10's private LU factorization remains shared with raster kriging.

`GPUGlobalRBF` fits one bounded polynomial-free system for a positive-definite radial kernel
using published GPU PCG. Indexed joint/global covariance kriging remains open.
