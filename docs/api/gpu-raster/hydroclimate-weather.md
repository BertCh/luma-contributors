# Daily weather and reference evapotranspiration

Use `GPURasterPenmanMonteith` to estimate daily evaporative demand for a well-watered grass
reference surface. Supply measured net radiation and vapor pressure deficit directly, or build
them from co-registered weather bands with the four daily contributors below. With only
temperature extrema, latitude and date, `GPURasterHargreaves` provides a limited-data estimate.
Actual crop water loss also depends on crop characteristics and water availability.

All six classes come from `@luma-contributors/analysis/raster-analysis`. Each takes
`{id?, grid, input, output}`. Use a common `GPURasterMetadata` grid and one
`GPURasterBufferBand<'float32'>` per input. Match cells and local observation days before
binding them. Calibration applies after checking raw no-data. Output fields are caller-owned
packed float32 views with a shared uint32 `validity` view for that contributor. Use separate
buffers for each output. A masked, missing or out-of-domain input or a nonfinite result sets
all results for that cell to NaN and validity to zero. A valid cell has validity one.

Temperatures are daily 2 m air temperatures in °C. Supply `minimumTemperature` ≤
`maximumTemperature`. These kernels accept temperatures from −100 to 100 °C and land
`elevation` from −500 to 9,000 m above sea level. Those bounds catch out-of-range inputs.
They do not establish a calibrated range for the empirical formulas. All radiation bands
use MJ/m²/day on a horizontal surface. Grid orientation and cell area do not enter the formulas.

## `GPURasterDailyVaporPressure`

Supply both temperature extrema and `minimumRelativeHumidity` ≤ `maximumRelativeHumidity`
in percent, from 0 to 100. The estimator pairs maximum humidity with minimum temperature
and minimum humidity with maximum temperature. It uses saturation pressure
`e(T) = 0.6108 exp(17.27 T / (T + 237.3))`. For each pair, multiply saturation pressure by
the humidity fraction to get actual pressure and by the complementary fraction to get
the deficit. Average the two pairs to obtain `actualVaporPressure` and
`vaporPressureDeficit` in kPa. See [FAO-56 Chapter 3, equations 11, 12 and 17](https://www.fao.org/4/X0490E/x0490e07.htm).

## `GPURasterDailyExtraterrestrialRadiation`

Supply `latitudeDegrees` in [−90, 90], positive north, and integer `dayOfYear` in [1, 366].
The caller resolves latitude and local calendar day. Day 1 is January 1. The annual phase
uses a 365-day denominator even for day 366. Outputs are `extraterrestrialRadiation` and
`daylightHours`. The calculation integrates the positive solar elevation sine, with explicit
branches for 0 and 24 hours of daylight. For example, at 20°S on day 246 the outputs are
about 32.19 MJ/m²/day and 11.67 h. FAO cautions that winter estimates beyond 55° latitude
have limited validity. See [equations 21–25 and 34](https://www.fao.org/4/X0490E/x0490e07.htm).

## `GPURasterDailySolarRadiation`

Supply land `elevation` and three nonnegative bands, `extraterrestrialRadiation`,
`daylightHours` and `sunshineHours`. Sunshine duration must lie between zero and daylight
duration, with at most 24 hours of daylight. Multiply extraterrestrial radiation by each factor
in the table using [FAO-56 equations 35 and 37](https://www.fao.org/4/X0490E/x0490e07.htm).

| Result | Factor |
| --- | --- |
| `solarRadiation` | `0.25 + 0.50 × sunshineHours / daylightHours` using the default Angström coefficients |
| `clearSkyRadiation` | `0.75 + 0.00002 × elevation` |

With zero daylight the contributor requires zero sunshine and zero extraterrestrial radiation,
then returns two zeros. Measured incoming shortwave can replace `solarRadiation` downstream.

## `GPURasterDailyNetRadiation`

Supply temperature extrema, nonnegative `actualVaporPressure` (kPa), nonnegative
`solarRadiation` and **positive** `clearSkyRadiation`. The cloud correction is undefined
at zero clear-sky radiation, including polar night. For the net outgoing longwave estimate,
average the fourth powers of the two temperatures in kelvin (°C + 273.16), then multiply by
the daily Stefan–Boltzmann constant 4.903 × 10⁻⁹ and both corrections below.

- Humidity contributes `0.34 − 0.14 × sqrt(actualVaporPressure)`.
- Cloudiness contributes `1.35 × min(1, solarRadiation / clearSkyRadiation) − 0.35`.

The signed result is `netLongwaveRadiation`. Reference grass reflects 23% of incoming
shortwave, giving `netRadiation = 0.77 × solarRadiation − netLongwaveRadiation`.
Only the ratio has an upper cap. Very low relative radiation can yield a negative longwave
estimate. See [FAO-56 equations 38–40](https://www.fao.org/4/X0490E/x0490e07.htm).

## `GPURasterPenmanMonteith`

Supply temperature extrema, nonnegative `vaporPressureDeficit` (kPa), signed `netRadiation`,
nonnegative daily average `windSpeedAtTwoMeters` (m/s) and `elevation` (m).
The kernel estimates atmospheric pressure from elevation and evaluates the saturation
pressure slope at the midpoint of the two temperatures. It applies a 0.5 m/s minimum
wind speed for calm conditions, following [FAO-56 Chapter 3](https://www.fao.org/4/X0490E/x0490e07.htm).
Daily soil heat flux is zero. `referenceEvapotranspiration` is the signed result of
[equation 6](https://www.fao.org/4/X0490E/x0490e08.htm) in mm/day. Decide how to treat
negative estimates before passing them to a water budget that requires nonnegative demand.

### Example with a resident radiation result

Reuse the values and validity of the previous contributor. The example assumes that the
caller has allocated `radiationOutput` and `evaporationOutput` and supplied the other bands.

```ts
import {
  GPURasterPenmanMonteith,
  makeGPURasterBand,
  type GPURasterDailyNetRadiationOutput,
  type GPURasterPenmanMonteithProps
} from '@luma-contributors/analysis/raster-analysis';

export function createDailyDemand(
  grid: GPURasterPenmanMonteithProps['grid'],
  weather: Omit<GPURasterPenmanMonteithProps['input'], 'netRadiation'>,
  radiationOutput: GPURasterDailyNetRadiationOutput,
  evaporationOutput: GPURasterPenmanMonteithProps['output']
) {
  return new GPURasterPenmanMonteith({
    grid,
    input: {
      ...weather,
      netRadiation: makeGPURasterBand(radiationOutput.netRadiation, grid, {
        validity: radiationOutput.validity
      })
    },
    output: evaporationOutput
  });
}
```

For [FAO-56 Example 18 in Uccle](https://www.fao.org/4/X0490E/x0490e08.htm), use 50.8°N,
day 187, 100 m elevation, temperatures of 12.3 and 21.5 °C, relative humidity extrema of
63% and 84%, 9.25 h of sunshine and 2.078 m/s wind at 2 m. The four daily contributors
give a deficit of 0.589 kPa and net radiation of 13.28 MJ/m²/day. Penman–Monteith then
gives approximately **3.88 mm/day**.

## `GPURasterHargreaves`

Supply temperature extrema and nonnegative `extraterrestrialRadiation`. With mean temperature
`T` and daily temperature range `D`, the signed `referenceEvapotranspiration` in mm/day is
`0.0023 × (T + 17.8) × sqrt(D) × 0.408 × extraterrestrialRadiation`. The factor 0.408 converts
radiation to equivalent evaporation. The Uccle inputs above give approximately 4.06 mm/day.
Compare estimates with local Penman–Monteith results before relying on the default
coefficients, as recommended in [FAO-56 equation 52](https://www.fao.org/4/X0490E/x0490e07.htm).
