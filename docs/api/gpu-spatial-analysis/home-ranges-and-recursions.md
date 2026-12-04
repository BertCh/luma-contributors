# Home ranges and recursions

Brownian bridge utilization distributions with volume isopleths, and recursion analysis (revisits,
residence time, first passage time) of trajectories. Planar only. Out of scope: continuous-time
movement models and autocorrelated kernel density estimation (ctmm).

None of this was checked against the R packages `move` or `recurse`: R is not installed here, the
licence of `move` is not verified, and both are used only as definitions. Tests use binary64 CPU
references written from the formulas below, and cases with hand-computable answers.

## `GPUBrownianBridgeUtilization`

The utilization distribution of Horne et al. (Ecology 2007). Between fixes `a` and `b`, `T` apart
in time, the position `alpha T` after `a` is bivariate normal with mean `a + alpha (b - a)` and
variance `T alpha (1 - alpha) sigma^2 + (1 - alpha)^2 delta_a^2 + alpha^2 delta_b^2`, with `sigma^2`
the Brownian motion variance (length squared per time unit) and `delta` the location errors. The
density of a cell is the duration-weighted average, over all segments, of the time average of that
normal density at the cell centre. The time average over a segment is the midpoint rule with
`subStepCount` steps (default 15).

The dynamic Brownian bridge (Kranstauber et al. 2012) differs only in giving a variance per
segment: `motionVariances` has one row per fix, the variance of the segment that starts there. The
CPU helpers `estimateBrownianMotionVariance` and `estimateWindowedBrownianMotionVariance` produce
it (binary64, a leave-one-out maximum likelihood in the manner of Horne et al.). The likelihood
predicts every second fix from its two neighbours with variance
`T alpha (1 - alpha) sigma^2 + (1 - alpha)^2 delta_a^2 + alpha^2 delta_b^2 + delta_i^2`: the last
term is the location error of the predicted fix itself, which the three-term bridge variance of
`BBMM` and `move` leaves out. With a location error above 0 the estimate is therefore lower than
theirs (15.6 against 28.5 on a simulated walk of true variance 15 and location error 20); with no
location error the two are the same. The windowed estimate fits a single variance per window.
Use `estimateDynamicBrownianMotionVariance` for the change-point fit below.
Both estimators include the exact lower bound of zero motion variance. For diagnostics,
`estimateBrownianMotionVarianceWithStatus` returns `{motionVariance, status: {lowerBoundReached}}`;
the flag is true when the estimate is zero. `estimateWindowedBrownianMotionVarianceWithStatus`
returns `{motionVariances, segmentStatus}`, with the same diagnostic for each segment's window.
If at least one bridge has zero error variance and all zero-error bridges have zero residual,
the likelihood grows without bound as motion variance approaches zero. Both APIs return exactly
zero with `lowerBoundReached: true` for that limit, even when other bridges have positive error.
Any nonzero residual on a zero-error bridge rules out this singular boundary.
Windows with fewer than three fixes, unusable terms (including non-finite coordinates, times or
location errors), or no finite likelihood candidate return NaN and `lowerBoundReached: false`.
Boundary comparisons use stable likelihood differences, including when coordinates and errors
are rescaled or the optimum is positive but very near zero. The likelihood difference
keeps a small-change series near zero and uses log/reciprocal-variance differences for large ratios,
so heterogeneous location errors do not erase the boundary likelihood. The scan includes the
individual terms' error-transition and positive-optimum scales and refines each detected local
peak; it does not assume the mean residual scale brackets the best peak. Zero-residual terms skip
the reciprocal penalty, including for subnormal positive error variances. The estimator uses the
closed-form mean residual scale when all location errors are zero. For nonzero errors,
overlapping logarithmic scan intervals are merged before scoring; the interval from zero to the
first positive sample is refined even when that sample has a lower likelihood than zero. Thus a
positive optimum below the scan spacing is not labelled as a boundary optimum. The numeric-only helper
does not retain a per-segment diagnostic array. The original
helpers still return a number or `Float64Array`. The CPU and GPU utilization operations both
accept zero motion variance; positive location error still supplies the bridge's uncertainty.

The windowed helpers return one variance per segment (`fixCount - 1`), while utilization requires
one row per fix. Allocate the per-fix column and copy each track's segment variances at its first
fix row, leaving that track's unused final row zero. For one three-fix track:

```ts
import {estimateWindowedBrownianMotionVariance} from '@luma-contributors/analysis/gpu-spatial-analysis';

const track = {x: [0, 1, 0], y: [0, 0, 0], times: [0, 1, 2]};
const segmentVariances = estimateWindowedBrownianMotionVariance(track, {locationError: 1});
const motionVariances = new Float32Array(track.times.length);
motionVariances.set(segmentVariances); // [0, 0, 0], including the unused final row
```

For packed tracks, use `motionVariances.set(segmentVariances, trackOffsets[trackRow])` for each
separately estimated track. Do not concatenate the segment columns without the final rows.

| Prop | Meaning |
| --- | --- |
| `positions`, `timestamps`, `trackOffsets` | The trajectory port |
| `motionVariances`, `locationErrors` | One float32 per fix |
| `gridSize`, `parameters` | Grid size (compile-time) and extent from `getGPUBrownianBridgeUtilizationParameterValues` |
| `output.density` | Density per unit area at each cell centre, row 0 at the smallest y |

`density` is cell-centre density in inverse square coordinate units, not probability per cell.
The area-weighted raster sum approximates captured mass and can exceed one on coarse grids.
For two stationary fixes at `(0, 0)`, times `[0, 1]`, location errors `[1, 1]`, zero motion variance
and one midpoint substep, the midpoint variance is `1/2`; the centre density is `1 / π`.
One cell spanning `[-5, -5, 5, 5]` estimates mass `100 / π ≈ 31.8309886`, despite the analytic
Gaussian total mass being 1. Refine the grid to reduce spatial quadrature error; expand the extent
to capture more tails, then check stability of both mass and isopleths under further refinement.
If extent endpoints collapse after float32 packing, translate coordinates to a local planar origin
and pack the translated extent; increasing `gridSize` cannot recover collapsed coordinates.

`tailPolicy: 'truncate-at-seven-sigma'` skips segments outside a conservative seven-sigma
support box for that cell; `tailPolicy: 'full'` retains the full Gaussian tail. An explicit policy
applies to the direct GPU class and both GPU/CPU operation forms. Historical omitted defaults remain
GPU `'truncate-at-seven-sigma'` and CPU `'full'`; supply the same policy to compare backends.
The first and last segments are used (`move` omits them by default). The tier is reference: every cell loops over
all fixes, so the GPU fix count is limited to 16,384 total fixes across all tracks.
The CPU utilization reference's default retains all positive-variance midpoint Gaussian tails.
An explicit `subStepCount` applies to both forms (default 15), as does an explicit `tailPolicy`.
Neither form renormalizes bridge density to the chosen extent.

Kepler's `trajectory-brownian-bridge` and `trajectory-isopleths` bindings accept one fix when
padding gives a valid float32 extent. With no bridge segment the requested grid is all zero;
the isopleth selects no cells. Both summaries retain `gridWidth`, `gridHeight` and numeric
`empty` (1 for zero positive density, otherwise 0), independently of the published `cellCount`.

### Dynamic Brownian motion variance

Import `estimateDynamicBrownianMotionVariance` from
`@luma-contributors/analysis/gpu-spatial-analysis`. It fits one planar track on the CPU in
binary64. Supply equal-length `x`, `y` and `times` columns with finite coordinates and strictly
increasing times. Optional `locationError` is a nonnegative finite standard deviation, given
as a scalar or one value per fix. Use an odd `windowSize` from 7 through 127 (default 31).
Use an odd `margin` from 3 through `floor((windowSize - 1) / 2)`. The default is the largest
admissible odd margin up to 11.

For each full window, the estimator compares a pooled fit with fits that allow one change
point. It predicts every other fix from its neighbors and considers splits at shared bridge
endpoints, so the pooled and split fits score the same residuals. The location error in each
likelihood comes from the two endpoints. A split wins when twice its log-likelihood gain
exceeds `log(windowSize)`. Tied winning splits keep the earlier fix.
[Kranstauber et al. (2012)](https://doi.org/10.1111/j.1365-2656.2012.01955.x)
[Reference BIC calculation](https://github.com/cran/move/blob/master/R/brownianmotionvariancedyn.R#L89-L109)

`windowChangePointRows[windowStart]` holds the selected fix row, or `0xffffffff` when the
window has no selected split. Invalid input, a singular pooled or admissible split fit, or a
nonfinite fit or score makes that window indeterminate and increments `status.invalidCount`.
Where the optimizer forms its initial variance estimate, the sum of squared residuals divided
individually by twice their bridge weights must fit in binary64, even when the mean would fit.
A track shorter than `windowSize` has no full windows.

Each window contributes only to the segments between its margin boundaries. A segment gets
`validity = 1` and the mean of its covering estimates when it has the maximum coverage
available on the track and all covering fits are usable. Other `motionVariances` entries are
`NaN`. Variance is in squared coordinate units per time unit. For utilization, pack each
contiguous valid segment run as a separate track with its endpoint fixes and one unused
variance at the terminal fix. This keeps durations of rejected segments out of normalization.

```ts
import {estimateDynamicBrownianMotionVariance} from '@luma-contributors/analysis/gpu-spatial-analysis';

const track = {
  x: [0, 1, 0, 1, 0, 4, 0, 4, 0],
  y: [0, 0, 0, 0, 0, 0, 0, 0, 0],
  times: [0, 1, 2, 3, 4, 5, 6, 7, 8]
};
const fit = estimateDynamicBrownianMotionVariance(track, {windowSize: 9, margin: 3});
// Segments 2 through 5 are valid in this fixture, with a split at fix 4.
const motionVariances = new Float32Array(5); // Fixes 2 through 6, with one terminal slot.
motionVariances.set(fit.motionVariances.subarray(2, 6));
```

{/* lens:GPUBrownianBridgeUtilization */}

{/* parameters: GPUBrownianBridgeUtilization generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUBrownianBridgeUtilization` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUBrownianBridgeUtilization`.

- Packer: `getGPUBrownianBridgeUtilizationParameterValues(settings)`, writes `GPU_BROWNIAN_BRIDGE_UTILIZATION_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUBrownianBridgeUtilizationParameterValues`:

| Field | Type | Description |
|---|---|---|
| `extent` | `readonly [number, number, number, number]` | Grid extent `[minX, minY, maxX, maxY]`; the cells are `gridSize` equal rectangles, row 0 at the smallest y. |

{/* /parameters */}

## `GPUUtilizationVolumeIsopleths`

Normalizes over the supplied raster's positive finite density, not over the unobserved plane.
With equal-area cells this is the area-weighted raster normalization; it does not repair coarse-grid
quadrature or restore mass outside the extent. Nonpositive or nonfinite rows have volume 1 and
inside 0; an all-empty raster selects no cells. All grid rows are written; there is no compact tail.

Sorts the cells by density and takes a cumulative sum, giving each cell the share of total mass
held by the cells at least as dense as it, its own mass included (`output.volume`), and a mask
`output.inside` of the smallest set of densest cells whose mass reaches `level`. A cell of zero
density has volume 1, so `volume <= level` includes empty cells at `level: 1`.
Use `output.inside` for membership. Level 1 includes every positive finite cell, even when float32
rounding makes the preceding mass equal to the total. For densities `[7, 3, 0]`, volumes are `[0.7, 1, 1]` and
`inside = [1, 1, 0]` at level 1; the volume threshold alone would select all three cells.
Cells of equal density are
ordered by cell index. Sums are float32 in a fixed order. When the density and cell count indicate
a risk of overflow, a common power-of-two scale keeps sums finite for normalization and membership.
Optional `output.totalMass` reports the raw float32 total and yields positive infinity on overflow.
The volume raster of `move`
(`getVolumeUD`) serves the same purpose; whether it counts a cell's own mass was not checked, so
values can differ from it by one cell's share.

{/* lens:GPUUtilizationVolumeIsopleths */}

{/* parameters: GPUUtilizationVolumeIsopleths generated by modules/analysis/test/analysis-core/doc-parameters.ts from the TSDoc; do not edit */}

### `GPUUtilizationVolumeIsopleths` parameters

Import from `@luma-contributors/analysis/gpu-spatial-analysis`: `GPUUtilizationVolumeIsopleths`.

- Packer: `getGPUUtilizationVolumeIsoplethsParameterValues(settings)`, writes `GPU_UTILIZATION_VOLUME_ISOPLETHS_PARAMETER_LENGTH` (4) `float32` values.

Parameter-buffer settings packed by `getGPUUtilizationVolumeIsoplethsParameterValues`:

| Field | Type | Description |
|---|---|---|
| `level` | `number` | Isopleth level in `(0, 1]`, for example 0.95 for the 95% home range. |

{/* /parameters */}

## `GPUTrajectoryRecursions`

For a circle of radius `r` around each fix (several radii in one pass), after Bracis et al.
(`recurse::getRecursions`, Ecography 2018). The path between fixes is a straight segment at
constant speed. The GPU uses the float32 quadratic for ordinary crossings. For ill-scaled
crossings or ambiguous discriminants, it computes and clips the chord of the closed disc and
keeps time scaled until converting the clipped interval to residence or first passage time.
Ambiguous stationary cases compare squared distances using the widened arithmetic. A tangent
reached from outside counts as a visit with zero residence time.

Recovery uses bounded dyadic arithmetic with 32 base-65,536 digits. Intermediates spanning more
than 512 bits retain their leading bits, so endpoint membership can lose a small residual even
for finite coordinates and times. A recovered subnormal time can flush to zero when converted
to float32.

`CPUTrajectoryRecursionsOperation` and `computeTrajectoryRecursionsOnCPU` compute intersections
and accumulate residence in float64, then publish times in float32. When the intersection solver
accepts a chord with a positive half-width and its clipped endpoint fractions coincide, residence
uses the chord width clipped against both segment ends relative to the chord centre. The result
is multiplied by the segment duration. Revisit and first-passage calculations still use the
float64 interval and endpoint membership.

At extreme scales, float64 rounding can erase a perpendicular separation and give an interior
miss positive residence, round a true near-tangent crossing to zero width, or cancel the small
remaining width near a segment end. These precision limits can occur with `candidateOverflow`
equal to zero.

The GPU reference tier supports up to 32 radii and a `maximumTrackSegments` setting of up to
65,536. The optional `output.status.candidateOverflow` must be exactly one uint32 row. Like every
output, it must be disjoint from the retained inputs. The named operation form declares it as a
one-row uint32 output.

| Output | Definition |
| --- | --- |
| `revisits` | Entries into the closed disc, not counting the visit that contains the fix |
| `residenceTimes` | Total time inside the disc over the whole track |
| `firstPassageTimes` | Time from the fix until the track first leaves the disc; if the track ends inside, the time to the end |
| `firstPassageCensored` | 1 where the previous value is the time to the end |

`firstPassageTimes` is the forward leg only: from the fix at the centre to the first exit. The
first passage time of Fauchald and Tveraa (2003) and of `adehabitatLT::fpt` is the time to cross the
whole circle, backward leg plus forward leg; on a straight track at constant speed `v` that is
`2 r / v` against `r / v` here. Add the value of the reversed track to get the two-sided time.

Only the fix's own track is examined, and each fix examines at most `maximumTrackSegments` segments
(GPU default 4,096; CPU omission examines the whole track); a longer track is examined in a
window around the fix and sets
`status.candidateOverflow`. Not provided: polygon locations, a minimum time outside to end a visit,
and interval residence time.

`CPUTrajectoryRecursionsOperation` honours an explicit `maximumTrackSegments` with the same
centred windows and `candidateOverflow` meaning. `computeTrajectoryRecursionsOnCPU` accepts this
cap, a positive safe integer, in its optional second argument. When omitted, both CPU forms
examine whole tracks. An explicit window censors first passage at its last segment endpoint if
no exit was found.

Both graph operations capture their window budget, dimensions and timestamp format at
construction. Each declared caller field is read once, including inherited and non-enumerable
output/status getters. Spatial metadata and the temporal descriptor, including its axis, are
copied before validation and lowering. Changing the original props or context objects later
does not change an existing operation; construct a new operation to change these settings.
Input buffer contents remain per-frame. Recursion result rows are fix-major/radius-minor, with
exactly `rowCount * radiusCount` entries; every requested row is written, so there is no compact
tail. The radius predicate is `radius > 0`: nonpositive or NaN radii produce zero times/counts and
censored 1. A radius of positive infinity passes that predicate and includes the whole examined track/window;
it is not rejected as an invalid radius. Rows outside tracks also produce zero times/counts and
censored 1.
For bridge density, every grid cell is written; allocation capacity beyond these logical views
is outside the output contract.

{/* lens:GPUTrajectoryRecursions */}

The synthetic crossing uses a 2 m disc and a window of at most two segments per fix. Each fix
examines its own track in a local planar metre frame. The moving track's first fix (row 2) has
one revisit and 4 s of residence across two visits. Its forward passage takes 2 s. At the final
fix on that track, passage is censored with zero time remaining. The contributor supports up to
32 radii and uses a bounded reference-tier scan. The lens refuses to publish a result when the
segment window truncates the search.

::lens{scenario=gpu-spatial-analysis.trajectory-recursions rung=result caption="Visits and time inside a two-metre disc centred on each fix"}

::lens{scenario=gpu-spatial-analysis.trajectory-recursions rung=datum datum=2 caption="The moving track's first fix has one revisit and four seconds of residence"}

::lens{scenario=gpu-spatial-analysis.trajectory-recursions rung=formula datum=2 caption="Residence, revisits and forward passage from the disc intersection intervals"}

::lens{scenario=gpu-spatial-analysis.trajectory-recursions rung=kernel caption="The kernels that count visits and find the first forward exit"}

::lens{scenario=gpu-spatial-analysis.trajectory-recursions rung=graph caption="Fix-to-track bounds and the residence and exit calculations"}

## Operation forms

`GPUBrownianBridgeUtilizationOperation` and `CPUBrownianBridgeUtilizationOperation` accept the
same logical input names for planar positions, timestamps, track offsets, per-fix motion variances
and location errors, and the extent parameter vector. Set `timestampFormat` to `float32` (relative
time, the default) or `uint32x2` (signed Int64 words) with the matching `temporalContext`.
`rowCount`, `gridSize` and `subStepCount` are construction settings. The sole output is `density`:
there is no packed status output. For example, `output: {density: 'bridgeDensity'}` names the graph
value consumed by a later isopleth stage. The GPU reference route accepts at most 16,384 total
fixes across all tracks; this is an input-row limit, not a per-track or per-grid-cell allowance.

`GPUTrajectoryRecursionsOperation` and `CPUTrajectoryRecursionsOperation` take logical names for
planar positions, timestamps in either encoding, track offsets and radii. Supply `rowCount` and
`radiusCount`; each selected result has `rowCount * radiusCount` entries. Outputs are optional
`revisits`, `residenceTimes`, `firstPassageTimes`, `firstPassageCensored`, and the scalar
`output.status.candidateOverflow`. The GPU's `maximumTrackSegments` bounds the window examined
for each fix, and that flag marks an incomplete search. An explicit cap bounds both backends.
With the cap omitted, the CPU examines the whole track and the GPU defaults to 4,096 segments
per fix. A truncated window sets `candidateOverflow` and censors an unobserved first passage
at the window's last segment endpoint.

The graph compiler lowers the GPU operation stages directly. These forms preserve
the contributor's first-passage and censoring definitions above.
