# Coastal and ocean water optics

Choose the workflow by what the sensor can see.

- In clear, shallow water, remove sun glint from each visible band. Use local soundings to
  calibrate a depth transform or compute a depth-invariant feature for mapping the seabed.
- In sediment-rich coastal water, estimate turbidity from red and near-infrared reflectance.
  The near-infrared signal here can come from the water itself, so the shallow-water glint
  correction can remove useful signal.
- In optically deep ocean water, use the sensor-specific band ratios below to estimate
  chlorophyll-a and light attenuation. Bottom reflectance can distort both estimates.

Import these contributors from `@luma-contributors/analysis/raster-analysis`. Each takes
`{id?, grid, input, output}`. Co-register float32 buffer bands on a single raster grid.
Coefficients are also bands. Broadcast a fitted value across the area where it applies.
Mask land, clouds, poor atmospheric correction and unsuitable optical conditions through band
validity. Use separate packed float32 output views and a shared uint32 `output.validity`
view per contributor. Missing, nonfinite or out-of-domain inputs and nonfinite results set
validity to zero and every result to NaN for that pixel.

Validity reports whether the formula evaluated. Assess spatial transfer, calibration error
and extrapolation independently. The models use corrected reflectance rather than digital
numbers. Check the wavelength and reflectance convention before choosing a model.

## `GPURasterSunGlintCorrection`

Fit visible reflectance against near-infrared reflectance over optically deep pixels with
varying glint. Supply the fitted `regressionSlope`, reference minimum `minimumNearInfrared`,
and paired `visible` and `nearInfrared` observations, all nonnegative. Use the same
reflectance convention throughout. The [Hedley correction in NOAA equation 2](https://repository.library.noaa.gov/view/noaa/899/noaa_899_DS1.pdf#page=20)
gives `correctedReflectance = visible − regressionSlope × (nearInfrared − minimumNearInfrared)`.
The method assumes negligible water-leaving near-infrared signal and a linear glint response.

For visible 0.06, infrared 0.05, minimum 0.01 and slope 0.5 the result is 0.04. Negative
residuals remain visible for quality review. Run one instance with a distinct ID per band.

## `GPURasterOpticalBathymetry`

The [Stumpf ratio transform](https://pubs.usgs.gov/publication/70122952) estimates depth
from deglinted `blue` and `green` reflectance in clear water where the bottom contributes
to both bands. Supply local calibration from paired observations and soundings.

```text
logRatio = ln(logScale × blue) / ln(logScale × green)
depth = depthScale × logRatio − zeroDepthOffset
```

Use positive `depthScale`, `logScale` and reflectances. Both products inside the logarithms
must exceed one. Ratios become unstable as the scaled green value approaches one. Preserve
the scale used in fitting. With blue 0.016, green 0.004 and log scale 1000 the ratio is
two. A depth scale of 10 m and offset of 7 m yield 13 m. Negative fitted values are retained
to expose extrapolation near the offset. Verify against independent soundings in the same
vertical datum. The output is an empirical estimate, unsuitable for navigation.

## `GPURasterDepthInvariantIndex`

The [ESA Sen2Coral implementation notes](https://step.esa.int/main/wp-content/help/versions/11.0.0/snap-supported-plugins/org.esa.sen2coral.sen2coral.algorithms/depthInvariantIndices/DepthInvariantIndicesAlgoSpec.html)
describe how to estimate the deep-water baselines and the ratio of attenuation coefficients.
Fit the ratio over the same bottom type at several depths. This contributor evaluates the
Lyzenga index from those supplied fields.

```text
depthInvariantIndex = ln(firstReflectance − firstDeepWater)
                    − attenuationRatio × ln(secondReflectance − secondDeepWater)
```

Use a positive ratio in first-to-second order. Each band must exceed its nonnegative
deep-water baseline. Under constant optical properties, the depth terms cancel. For example,
a ratio of two gives the same index, ln(2), for baseline-corrected pairs (0.08, 0.2)
and (0.02, 0.1). Use the signed feature for benthic classification. Small differences near
the deep-water signal are sensitive to noise.

## `GPURasterWaterTurbidity`

Supply nonnegative dimensionless water reflectance `redReflectance` at 645 nm and
`nearInfraredReflectance` at 859 nm. Convert remote sensing reflectance in sr⁻¹ to water
reflectance by multiplying by π. The [Dogliotti et al. algorithm](https://www.sciencedirect.com/science/article/pii/S0034425714003654)
uses the [two-band switch and constants](https://ornldaac.github.io/airborne/notebooks/prism/prism-bioscape-l2a-water-quality-1/)
below. Each single-band estimate is `A × reflectance / (1 − reflectance / C)`.

| Band | A | C | Selection by red reflectance |
| --- | --- | --- | --- |
| 645 nm | 228.1 | 0.1641 | Red only through 0.05 |
| 859 nm | 3078.9 | 0.2112 | Infrared only from 0.07 |

Between those thresholds the infrared weight rises linearly from zero to one. Whenever
infrared contributes, its reflectance must be below 0.2112. The unused red pole cannot
invalidate an infrared-only estimate. The output `turbidity` uses formazin nephelometric
units (FNU). At red 0.06 and infrared 0.01 it is approximately 26.95 FNU. Estimates above
the study range of 1000 FNU are extrapolations. No suspended-mass conversion is applied.

## `GPURasterOceanChlorophyll`

Use positive `reflectance443`, `reflectance488` and `reflectance547` in sr⁻¹. The
[MODIS-Aqua OC3M-547 model](https://pace.oceansciences.org/docs/brewin2016.pdf#page=7)
returns near-surface `chlorophyll` in mg/m³. This is the specified empirical polynomial
alone. It omits the low-concentration color-index blend used in other products.

```text
x = log10(max(reflectance443, reflectance488) / reflectance547)
log10(chlorophyll) = 0.2424 − 2.7423x + 1.8017x² + 0.0015x³ − 1.2280x⁴
```

At equal blue and green signals the concentration is about 1.7474 mg/m³. Colored dissolved
material and suspended sediment can bias this open-ocean relationship.

## `GPURasterDiffuseAttenuation`

Use positive `reflectance490` and `reflectance555` in sr⁻¹. The
[SeaWiFS formulation in Appendix B](https://ntrs.nasa.gov/api/citations/20190028659/downloads/20190028659.pdf#page=36)
estimates the diffuse attenuation coefficient for downwelling irradiance at 490 nm.

```text
x = log10(reflectance490 / reflectance555)
p = −0.8515 − 1.8263x + 1.8714x² − 2.4414x³ − 1.0690x⁴
attenuation490 = 0.0166 + 10ᵖ
onePercentDepth = ln(100) / attenuation490
```

Equal signals give about 0.15737 m⁻¹ and 29.26 m. The depth assumes exponential decay at
constant attenuation. It applies only to 490 nm irradiance. Broadband photosynthetically
active radiation requires additional spectral information. Both polynomial contributors
reject a nonpositive or nonfinite ratio or exponential term. Extreme valid ratios can
still be outside their empirical ranges.
