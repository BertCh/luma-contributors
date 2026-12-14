# River hydraulics and sediment mobility

Use a depth and speed snapshot to map flow regimes, estimate drag and compare moving water
with the resistance of a known sediment class. These local diagnostics leave the bed and
water state unchanged. They estimate transport capacity under stated assumptions. Actual
transport also depends on sediment supply, channel history and material entering adjacent cells.

Import the six contributors from `@luma-contributors/analysis/raster-analysis`. All take
`{id?, grid, input, output}`. Supply co-registered float32 buffer bands under `input`, including
material properties. Allocate a separate packed float32 view per result and a shared uint32
`output.validity` per contributor, each with one entry per cell. Band masks, raw no-data,
nonfinite values and invalid domains produce NaN in every result and zero validity at that
cell. The kernels use SI units with gravity `g = 9.81 m/s²`.

For a `GPUTerrainSurfaceRunoff` snapshot, wrap `state.depth` and `output.velocityMagnitude`
using `makeGPURasterBand` with `output.validity`. Check `output.status.complete` for the
requested step count. Accumulate `output.status.simulatedTime` (seconds advanced per encoding)
to locate each snapshot in time. Resolve any fallback roughness used by the runoff model
before supplying a roughness band here. Masked roughness invalidates the shear estimate. The depth
band contains the primary float32 depth, excluding its sub-ulp correction. Exclude shallow
films through band validity if they lie outside the model's useful range.

## `GPURasterOpenChannelFlow`

Supply positive water `depth` in metres and nonnegative depth-averaged `speed` in m/s.
Assume a rectangular channel and a kinetic energy correction factor of one. For depth
`h` and mean speed `U`, the three results follow the
[USGS open-channel definitions](https://pubs.usgs.gov/of/1988/0707/report.pdf#page=80).

| Output | Formula | Interpretation |
| --- | --- | --- |
| `unitDischarge` | `h U` | Flow magnitude per unit width in m²/s |
| `froudeNumber` | `U / sqrt(g h)` | Below one is subcritical, above one is supercritical |
| `specificEnergy` | `h + U² / (2g)` | Energy head in metres above the bed |

At the critical speed of `sqrt(g h)`, specific energy equals `1.5 h`. Dry cells are
invalid. A wet cell at rest has zero discharge and energy head equal to its depth.

## `GPURasterManningBedShear`

Supply the same `depth` and `speed`, nonnegative Manning `roughness` in s/m^(1/3) and
positive `waterDensity` in kg/m³. For wide channels approximate the hydraulic radius by
the water depth. Following [HEC-RAS equations 2-125 to 2-129](https://www.hec.usace.army.mil/software/hec-ras/documentation/HEC-RAS_6.0_Reference_Manual.pdf#page=76),
`frictionSlope = (roughness × speed)² / depth^(4/3)`. This gives unsigned
`shearVelocity = sqrt(g × depth × frictionSlope)` in m/s and
`bedShearStress = waterDensity × shearVelocity²` in Pa. Zero roughness disables drag.

At 1 m depth, 1 m/s, roughness 0.03 and water density 1,000 kg/m³ the outputs are
0.0009, 0.09396 m/s and 8.829 Pa. **Total drag can include vegetation and bedforms.**
Use this stress directly for grain mobility only when the roughness represents grain
resistance. Otherwise provide an independently partitioned grain shear stress.

## `GPURasterGrainSettling`

For a noncohesive grain, supply positive `grainDiameter` in metres, positive
`kinematicViscosity` in m²/s, and densities in kg/m³ with
`sedimentDensity > waterDensity > 0`. In the following formulas `d` is diameter,
`ν` is viscosity and `R = (sedimentDensity − waterDensity) / waterDensity`.

The [Soulsby clear-water formula](https://www.hec.usace.army.mil/confluence/rasdocs/d2sd/ras2dsedtr/latest/model-description/fall-velocity-and-settling/particle-settling-velocity)
uses `dimensionlessDiameter = d × (R g / ν²)^(1/3)`. With this value denoted by `D*`,
the downward speed in m/s is
`settlingVelocity = (ν / d) × (sqrt(10.36² + 1.049 D*³) − 10.36)`.
The shader rationalizes the difference to preserve small settling speeds.
This relation assumes dilute suspension and omits flocculation and hindered settling.

For a 0.5 mm grain of density 2,650 kg/m³ in water of density 1,000 kg/m³ and
viscosity 10⁻⁶ m²/s, `D*` is 12.648 and the settling velocity is about 0.07372 m/s.

## `GPURasterGrainMobility`

Supply the same `grainDiameter`, `sedimentDensity` and `waterDensity` as above,
the corresponding positive `dimensionlessDiameter`, and nonnegative grain
`bedShearStress` in Pa. The [Soulsby–Whitehouse criterion](https://www.hec.usace.army.mil/confluence/rasdocs/d2sd/ras2dsedtr/latest/model-description/critical-thresholds-for-transport-and-erosion)
compares two dimensionless quantities.

- `shieldsParameter = bedShearStress / ((sedimentDensity − waterDensity) × g × d)`
- `criticalShieldsParameter = 0.3 / (1 + 1.2 D*) + 0.055 × (1 − exp(−0.02 D*))`

The first exceeding the second indicates potential motion. The comparison assumes a
noncohesive bed without slope or grain hiding corrections. At 8.829 Pa the example
0.5 mm grain has Shields stress 1.091 and critical stress 0.03084 in dimensionless units.

Pass grain properties and the size calculation together to keep the two diameters consistent.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPURasterGrainSettling,
  GPURasterGrainMobility,
  makeGPURasterBand,
  type GPURasterGrainSettlingProps,
  type GPURasterGrainMobilityProps
} from '@luma-contributors/analysis/raster-analysis';

export function addGrainDiagnostics(
  graph: GPUCommandGraph,
  settling: GPURasterGrainSettlingProps,
  bedShearStress: GPURasterGrainMobilityProps['input']['bedShearStress'],
  output: GPURasterGrainMobilityProps['output']
) {
  const {grid, input} = settling;
  graph.add(new GPURasterGrainSettling(settling));
  graph.add(new GPURasterGrainMobility({
    grid,
    input: {
      grainDiameter: input.grainDiameter,
      sedimentDensity: input.sedimentDensity,
      waterDensity: input.waterDensity,
      dimensionlessDiameter: makeGPURasterBand(settling.output.dimensionlessDiameter, grid, {
        validity: settling.output.validity
      }),
      bedShearStress
    },
    output
  }));
}
```

## `GPURasterPlaneBedLoad`

Use the nonnegative `shieldsParameter` and matching `grainDiameter`, `sedimentDensity`
and `waterDensity` for uniform gravel on a lower-regime plane bed.
The [Wong–Parker reanalysis](https://ascelibrary.org/doi/10.1061/%28ASCE%290733-9429%282006%29132%3A11%281159%29)
includes a [fixed-exponent fit](https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/computing-transport-capacity/sediment-transport-potential-functions/meyer-peter-mueller)
with its own threshold, independent of the preceding incipient-motion estimate.

The Einstein number is `dimensionlessBedLoad = 3.97 × max(shieldsParameter − 0.0495, 0)^1.5`.
Multiplying by `sqrt(R g d³)` gives `unitBedLoad`, a solid volume transport capacity per
unit width in m²/s. A value of zero below threshold is valid. For 5 mm gravel with the
densities above and grain stress of 8.829 Pa, the predicted capacity is about 0.00008215 m²/s.

## `GPURasterRouseProfile`

Estimate relative suspended concentration in equilibrium using a
[Rouse profile](https://www.hec.usace.army.mil/confluence/rasdocs/rassed1d/1d-sediment-transport-technical-reference-manual/bed-change/rouse-diffusion-method).
Supply positive `shearVelocity` and `settlingVelocity` in m/s, water `depth` and two heights
above the bed in metres, with `0 < referenceHeight ≤ sampleHeight < depth`.
The turbulent Schmidt number is one and the von Kármán constant is 0.4.

The exponent is `rouseNumber = settlingVelocity / (0.4 × shearVelocity)`. For reference
height `a` and sample height `z`, the ratio of concentration at the sample to concentration
at the reference level is `concentrationRatio = ((a / z) × ((depth − z) / (depth − a)))^rouseNumber`.
With `a = depth / 4`, `z = depth / 2` and Rouse number two, the ratio is 1/9.
A ratio near zero may underflow to zero in float32. Absolute concentration requires a
reference measurement.
