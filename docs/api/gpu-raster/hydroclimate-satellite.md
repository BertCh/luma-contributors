# Thermal retrieval and vegetation stress

Choose the temperature product to match the question.

- To monitor **vegetation condition**, compare weekly top-of-atmosphere brightness temperature
  and NDVI with the climatology for each cell and week. Cooler and greener observations increase
  the vegetation health score.
- To estimate **water use**, start from land surface temperature. Supply an existing surface
  temperature product or correct thermal radiance for the atmosphere and surface emissivity
  before converting to kelvin.

Import the contributors from `@luma-contributors/analysis/raster-analysis`. Each accepts a
common `grid`, co-registered float32 buffer bands under `input`, and separate caller-owned
float32 views plus one uint32 `validity` view under `output`. Coefficients are also bands.
Fill a band with the same value across a scene when the coefficient is constant. Attach
cloud and quality masks as band validity before evaluation. A missing input, domain error or
nonfinite result gives zero validity and NaN in every result for that cell.

## `GPURasterSurfaceBlackbodyRadiance`

Recover the blackbody radiance that corresponds to the land surface temperature. Supply
`topOfAtmosphereRadiance`, `upwellingRadiance` and `downwellingRadiance` in W m⁻² sr⁻¹ μm⁻¹
for the same thermal band. Use nonnegative atmospheric radiances and `transmittance` and
`emissivity` in (0, 1]. The caller supplies atmospheric estimates matched to the observation.

The [single-channel radiative transfer equation, Eq. 1](https://www.tandfonline.com/doi/full/10.1080/17538947.2020.1862319)
gives `blackbodyRadiance = ((topOfAtmosphereRadiance − upwellingRadiance) / transmittance
− (1 − emissivity) × downwellingRadiance) / emissivity`. A nonpositive result is invalid.
For sensor radiance 8.36, path radiance 1, sky radiance 2, transmittance 0.8 and emissivity
0.9, the corrected radiance is 10 in the same units.

## `GPURasterBrightnessTemperature`

Apply the [USGS Landsat thermal calibration](https://www.usgs.gov/landsat-missions/using-usgs-landsat-level-1-data-product)
to positive `radiance` and band-specific positive `thermalConstant1` and `thermalConstant2`
from the scene metadata. K1 uses the radiance units above and K2 is in kelvin.
The output is `temperatureKelvin = K2 / ln(1 + K1 / radiance)`. Calibrate digital numbers
to radiance first, for example with the band's scale and offset.

With K1 = 774.8853 and K2 = 1321.0789, sensor radiance 8.36 gives 290.99 K at the top of
the atmosphere. Using the corrected radiance 10 from the preceding example gives a surface
estimate of 302.79 K. The [Landsat retrieval comparison](https://www.mdpi.com/2072-4292/10/9/1450)
describes this two-step inversion. Pass the corrected values and their validity to the next
contributor together.

```ts
import type {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPURasterBrightnessTemperature,
  GPURasterSurfaceBlackbodyRadiance,
  type GPURasterBrightnessTemperatureProps,
  type GPURasterSurfaceBlackbodyRadianceProps
} from '@luma-contributors/analysis/raster-analysis';

export function addSurfaceTemperature(
  graph: GPUCommandGraph,
  correction: GPURasterSurfaceBlackbodyRadianceProps,
  constants: Omit<GPURasterBrightnessTemperatureProps['input'], 'radiance'>,
  output: GPURasterBrightnessTemperatureProps['output']
) {
  graph.add(new GPURasterSurfaceBlackbodyRadiance(correction));
  graph.add(new GPURasterBrightnessTemperature({
    grid: correction.grid,
    input: {
      ...constants,
      radiance: {
        id: 'surface-blackbody-radiance',
        format: 'float32',
        storage: {kind: 'buffer', values: correction.output.blackbodyRadiance},
        validity: correction.output.validity
      }
    },
    output
  }));
}
```

## `GPURasterVegetationCondition`

Use `ndvi`, `minimumNdvi` and `maximumNdvi` in [−1, 1]. The [NOAA VIIRS vegetation
health algorithm, Eqs. 3.1–3.3](https://www.star.nesdis.noaa.gov/jpss/documents/ATBD/ATBD_VIIRS_VH_v2.1.pdf#page=14)
uses smoothed weekly values and the multi-year extrema for the same week and pixel. Prepare
these bands upstream, using consistent sensors, masks and smoothing. See
[NDVI inputs](./spectral-indices.md) for band preparation.

The output `vegetationCondition` (VCI) is `100 × (ndvi − minimumNdvi) / (maximumNdvi − minimumNdvi)`.
An NDVI of 0.35 relative to 0.2 and 0.8 gives 25. Both condition contributors require
strictly increasing extrema and saturate new records at 0 or 100. They discard the magnitude
by which an observation exceeds the historical range.

## `GPURasterTemperatureCondition`

Supply positive `brightnessTemperatureKelvin`, `minimumTemperatureKelvin` and
`maximumTemperatureKelvin` with the same weekly alignment as VCI. The output
`temperatureCondition` (TCI) is `100 × (maximum − observation) / (maximum − minimum)`.
A 290 K observation in a 280–320 K range gives 75. A rise to 310 K lowers the score to 25.

## `GPURasterVegetationHealth`

For valid `vegetationCondition` and `temperatureCondition` scores in [0, 100] and
`vegetationWeight` in [0, 1], the output `vegetationHealth` (VHI) is
`vegetationWeight × VCI + (1 − vegetationWeight) × TCI`. Both components must be valid
even at the weight endpoints. NOAA's equal weight of 0.5 yields 50 for VCI 25 and TCI 75.
A low score can indicate vegetation stress. Screen snow, water and nonvegetated areas
before interpreting it as a drought signal.

## `GPURasterThermalEvapotranspiration`

Use the [SSEBop equations in Senay et al., 2016, Eqs. 1–2](https://water.usgs.gov/watercensus/file/Evaluating-Landsat-8-evapotranspiration-for-water-use-mapping-in-the-Colorado-River-Basin_2016_Remote-Sensing-of-Environment.pdf#page=5)
with externally estimated hot/dry and cold/wet boundaries for the location and date. The
thermal limits represent idealized surface conditions, distinct from the historical
brightness temperature extrema used for TCI. Supply positive `surfaceTemperatureKelvin`,
`hotTemperatureKelvin` and `coldTemperatureKelvin`, with the hot limit above the cold limit.

- `fraction` is `(hot − surface) / (hot − cold)` clipped to [0, 1.05] following that study.
  Screen clouds before evaluation because anomalously cold clouds can reach the wet cap.
- `actualEvapotranspiration` is `fraction × referenceCoefficient × referenceEvapotranspiration`.
  Supply a positive reference scaling coefficient and nonnegative reference ET for the
  interval represented by the fraction. The result retains the reference depth units.

For a clear-sky surface at 305 K between 300 K and 320 K, the fraction is 0.75. A daily
reference of 4 mm and a coefficient of 1.2 give 3.6 mm of estimated water use for that day.
The coefficient of 1.2 is illustrative. The cited Colorado River Basin study used 1.0.
This estimate depends on the boundary calibration and on how well the overpass represents
the day. The contributor does not infer thermal limits or fill gaps between overpasses.
