# Radar deformation diagnostics

These six contributors check interferogram triplets, estimate decorrelation noise,
convert already unwrapped phase to displacement and relate observations to local east,
north and up motion. They operate independently on co-registered cells. Scene registration,
phase unwrapping, atmospheric modeling and selection of a stable reference remain caller tasks.

Import the classes from `@luma-contributors/analysis/raster-analysis`. Each takes
`{id?, grid, input, output}`. Use one `GPURasterMetadata` grid and packed
`GPURasterBufferBand<'float32'>` inputs. Calibration follows the raw no-data check.
Provide separate caller-owned buffers for all float32 result views and the contributor's
uint32 `output.validity`, one value per cell. A missing, masked or out-of-domain input or
nonfinite result produces validity zero and NaN in all result fields. Validity one means the
calculation succeeded. Physical interpretation still depends on the assumptions below.

## `GPURasterPhaseClosure`

For acquisition times 1, 2 and 3, supply consistently ordered phase bands in radians.
[GPURasterInterferometricCoherence](./remote-sensing.md#gpurasterinterferometriccoherence)
computes the argument of the summed products of the reference signal and the conjugate
secondary signal. Use the earlier acquisition as reference for each pair. Its optional
`phase` can be NaN even with valid magnitude when the complex sum vanishes.

The triangle sum is `firstToSecondPhase + secondToThirdPhase − firstToThirdPhase`.
Its principal remainder `wrappedClosure` lies in [−π, π). The integer-valued
`closureCycles` counts the full 2π periods removed. For a sum of 2π + 0.25 radians,
the outputs are 0.25 and 1. Each input is limited to ±65,536 radians to bound float32
spacing. Compensated addition preserves small residuals when large terms cancel. It cannot
restore information lost before upload. Roundoff in phase storage and reduction near odd
multiples of π can change the reported cycle by one.

With wrapped inputs, use only `wrappedClosure` to inspect phase consistency. With
**already unwrapped**, consistently referenced inputs, nonzero cycles flag potential
unwrapping errors. A triangle alone cannot locate the faulty edge, and phase noise
can also affect the count. See [Yunjun, Fattahi and Amelung, equations 8–9](https://yunjunz.github.io/files/Yunjun-2019-mintpy.pdf#page=5).

## `GPURasterInterferometricPrecision`

Supply coherence `magnitude` in (0, 1], effective `independentLooks` above four and
positive radar `wavelength` in metres. The independent-look estimate may be fractional.
Correlated samples in the same window reduce independent information. The coherence
contributor's `validCount` counts paired samples and cannot establish independence.

[ESA TM-19, part C, equation 1.18](https://www.esa.int/esapub/tm/tm19/TM-19_ptC.pdf#page=10)
gives a Cramér–Rao bound. Substituting measured coherence `g` and look count `L` gives
`phaseStandardDeviation = sqrt((1 − g²) / (2L)) / g` radians.
`displacementStandardDeviation` multiplies this by `wavelength / (4π)` to give metres.
The estimate omits atmospheric, reference and unwrapping errors. It can be optimistic at
low coherence or with few looks. Even a single nonzero pair can yield measured magnitude
one, which gives a zero model estimate regardless of actual displacement uncertainty.

For example, reuse the previous result's magnitude and validity without copying them.
The caller supplies the other bands and allocates the three output views.

```ts
import {
  GPURasterInterferometricPrecision,
  makeGPURasterBand,
  type GPURasterInterferometricCoherenceOutput,
  type GPURasterInterferometricPrecisionProps
} from '@luma-contributors/analysis/raster-analysis';

export function createInterferometricPrecision(
  grid: GPURasterInterferometricPrecisionProps['grid'],
  acquisition: Omit<GPURasterInterferometricPrecisionProps['input'], 'magnitude'>,
  coherenceOutput: GPURasterInterferometricCoherenceOutput,
  precisionOutput: GPURasterInterferometricPrecisionProps['output']
) {
  return new GPURasterInterferometricPrecision({
    grid,
    input: {
      ...acquisition,
      magnitude: makeGPURasterBand(coherenceOutput.magnitude, grid, {
        validity: coherenceOutput.validity
      })
    },
    output: precisionOutput
  });
}
```

## `GPURasterPhaseDisplacement`

Require positive `wavelength` in metres. All phase bands are in radians.
`unwrappedPhase` must already resolve the cycle ambiguities. Subtract
`referencePhase` (the selected benchmark's phase), then `modeledPhase` (the caller's
modeled nuisance phase **relative to that same benchmark**). Supply zero bands for
corrections already applied. Use a common phase convention where increasing range
produces positive residual phase.

The result `lineOfSightDisplacement = −residual × wavelength / (4π)` is positive
toward the sensor. One positive fringe at a wavelength of 0.056 m gives −0.028 m.
This follows the [ASF HyP3 phase reference and line-of-sight conversion](https://hyp3-docs.asf.alaska.edu/hyp3-docs/guides/insar_product_guide/).

Check the product convention first. [ARIA-S1-GUNW and ARIA-tools outputs](https://github.com/aria-tools/ARIA-tools)
use the later pass as reference and positive phase toward the sensor. Reverse the sign of
each phase band using that convention before binding it here, including any reference and
modeled terms that use the same sign. A band with identity calibration can use `scale: -1`.

## `GPURasterLineOfSightProjection`

Supply `eastDisplacement`, `northDisplacement` and `upDisplacement` in common units.
`incidenceDegrees` is the angle from local up to the sensor in [0, 90].
`sensorAzimuthDegrees` is the **ground-to-sensor bearing** clockwise from north in
[0, 360]. Flight heading describes along-track motion and cannot be used directly.
Convert product-specific look angles first. For the
[HyP3 look vector files](https://hyp3-docs.asf.alaska.edu/hyp3-docs/guides/insar_product_guide/),
use `90 − degrees(lv_theta)` for incidence and normalize `90 − degrees(lv_phi)`
to [0, 360) for azimuth.

For incidence `i` and bearing `a`, the unit vector in local east, north and up order is
`(sin(i) sin(a), sin(i) cos(a), cos(i))`. Its dot product with displacement gives
`lineOfSightDisplacement` toward the sensor, preserving units.
See [the multi-track InSAR review, section on 3D displacement retrieval](https://www.mdpi.com/2076-3417/7/12/1264)
for the projection approach. The equations here use the ground-to-sensor sign throughout.

## `GPURasterEastUpObservation`

Run once for each view, using the same time interval, reference, displacement units and
assumed `northDisplacement`. Use zero north motion only when justified. For one
`lineOfSightDisplacement` and the two angles above, write the unit vector as
`(e, n, u)`. The two outputs describe a linear equation in east and up motion.

| Result | Calculation |
| --- | --- |
| `eastCoefficient` | `e / u` |
| `adjustedDisplacement` | `(lineOfSightDisplacement − n × northDisplacement) / u` |

Reject `u` below 0.01 to cap the amplification from dividing by a small up component.
An error in assumed north motion carries through both observations.

## `GPURasterEastUpDecomposition`

Bind each observation as `firstEastCoefficient`, `firstAdjustedDisplacement`,
`secondEastCoefficient` and `secondAdjustedDisplacement`. The kernel solves the two
equations `coefficient × east + up = adjustedDisplacement`, returning
`eastDisplacement` and `upDisplacement`. Two views cannot also determine north motion.

For coefficients `a` and `b`, `geometrySeparation` is the normalized absolute determinant
`abs(a − b) / (sqrt(1 + a²) × sqrt(1 + b²))`. One means orthogonal rows.
Nearly parallel rows amplify observation errors. The contributor rejects a separation
below 0.01 or a coefficient magnitude above 100. These numerical guards do not certify
the geometry for a given measurement accuracy.

For an example in millimetres, take east 2, north 3 and up 4. At incidence 45° and
bearings 45° and 315°, the projections are 5.32843 and 3.32843 mm. Holding north at
3 mm gives coefficients ±1/√2 and adjusted displacements 4 ± √2 mm. The solution is
east 2 mm and up 4 mm, with separation about 0.943.
