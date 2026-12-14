# Daily snow and root-zone water accounting

Import these contributors from `@luma-contributors/analysis/raster-analysis`. Each class takes
`{id?, grid, input, output}`. Supply one aligned float32 buffer band per input, including
spatially varying thresholds and coefficients. Supply a separate packed float32 view for each
result and a uint32 `output.validity` view. A missing or non-finite input, an invalid combination
of inputs or a non-finite result sets validity to zero and every result to NaN at that cell.

Each submission represents one day. Carry snow water equivalent and depletion forward in
separate buffers, retaining validity. To model a missing day, decide how to reconstruct its
forcing or state before resuming. The kernels never fill gaps. All depths are in millimetres
of water over the cell. Temperature thresholds and crop coefficients require local calibration.

## `GPURasterPrecipitationPhase`

Split nonnegative `precipitation` between `snowfall` and `rainfall`. Supply the representative
air `temperature`, `snowThreshold` and `rainThreshold` in °C, with the snow threshold strictly
lower. At or below the snow threshold all precipitation is snow. At or above the rain threshold
all is rain. Between them the snow fraction is
`(rainThreshold - temperature) / (rainThreshold - snowThreshold)`. With 20 mm at 0 °C and
thresholds of −1 and 3 °C, the cell receives 15 mm as snow and 5 mm as rain.

This uses the [linear phase transition in equations 6–8](https://hess.copernicus.org/articles/24/4441/2020/index.html).
It omits humidity and temperature variation within the day.

## `GPURasterSnowBalance`

Supply nonnegative `previousSnow` and `snowfall` as water equivalents. Add them before
applying the [USACE temperature-index dry melt equation](https://www.hec.usace.army.mil/confluence/hmsdocs/hmstrm/snow-accumulation-and-melt/temperature-index-method).
The nonnegative `meltFactor` is in mm per °C day. Both `temperature` and `meltThreshold` are in °C.
This simplified step assumes zero snowpack cold content at the onset of melt.

```text
available = previousSnow + snowfall
melt = min(available, meltFactor × max(temperature − meltThreshold, 0))
snowWaterEquivalent = available − melt
```

For 3 mm carried forward, 2 mm of snowfall and potential melt of 6 mm, the cell releases
5 mm and retains zero. Melt leaves immediately. This simplified step omits refreezing,
rain-on-snow heating, sublimation and liquid storage. Combine melt and rainfall, then account
for interception and runoff before using the infiltrated depth in a root-zone balance.

## `GPURasterRootZoneCapacity`

Use [FAO-56 equations 82–83](https://www.fao.org/4/X0490E/x0490e0e.htm) to convert soil
and crop properties to water depths. `fieldCapacity` and `wiltingPoint` are volumetric
fractions with `0 ≤ wiltingPoint < fieldCapacity ≤ 1`. Supply a positive `rootDepth` in
metres and a `depletionFraction` in [0, 1). The resulting thresholds must remain distinct in float32.

```text
totalAvailableWater = 1000 × (fieldCapacity − wiltingPoint) × rootDepth
readilyAvailableWater = depletionFraction × totalAvailableWater
```

In FAO-56 example 37 a tomato crop with 0.8 m roots, field capacity 0.32, wilting point
0.12 and depletion fraction 0.40 has 160 mm total and 64 mm readily available.

## `GPURasterCropWaterStress`

Supply the two capacity outputs, with `0 ≤ readilyAvailableWater < totalAvailableWater`.
The `depletion` is the deficit relative to field capacity at the time of stress assessment,
between zero and total available water inclusive. Supply nonnegative `cropCoefficient` and
`referenceEvapotranspiration` (mm/day). If the weather model reports negative reference
evapotranspiration, account for condensation separately before using this demand model.

The `stressCoefficient` is one through the readily available threshold. Beyond it,
the coefficient is `(totalAvailableWater - depletion) / (totalAvailableWater - readilyAvailableWater)`.
Multiplying it by the crop coefficient and reference evapotranspiration gives
`cropEvapotranspiration` in mm/day. This applies [FAO-56 equations 81 and 84](https://www.fao.org/4/X0490E/x0490e0e.htm)
with a single crop coefficient, so soil evaporation shares the stress reduction.

In example 37 the crop coefficient is 1.2 and reference evapotranspiration is 5 mm/day.
Starting at 55 mm depletion with no wetting, demand is 6 mm on each of the first two days.
At 67 mm depletion the coefficient falls to 93/96 and demand becomes 5.8125 mm.

## `GPURasterRootZoneBalance`

Advance the daily balance using positive `totalAvailableWater`, `previousDepletion` between
zero and that total, nonnegative `wetting` and nonnegative `evapotranspirationDemand`.
Wetting includes infiltrated precipitation and irrigation plus any capillary supply.
Use crop evapotranspiration for the day's demand. For early wetting, assess stress at
`max(0, previousDepletion - wetting)` and still pass the original deficit to this balance.
For a changing root depth, adjust the initial deficit for the newly included or lost soil first.

Following [FAO-56 equations 85–88](https://www.fao.org/4/X0490E/x0490e0e.htm), the step
meets demand from wetting and available storage, caps extraction at available water and drains
the excess. The output satisfies

```text
depletion = previousDepletion − wetting + actualEvapotranspiration + deepPercolation
0 ≤ depletion ≤ totalAvailableWater
```

An 8 mm deficit, 20 mm wetting and 3 mm demand leave zero depletion and 9 mm drainage.
With 1 mm still available, no wetting and 3 mm demand, actual evapotranspiration is 1 mm.

## `GPURasterIrrigationDemand`

This full-refill scenario follows the [trigger in FAO-56 example 38](https://www.fao.org/4/X0490E/x0490e0e.htm).
Supply nonnegative `depletion` and `readilyAvailableWater` and a delivery `efficiency` in (0, 1].
At or above the threshold, `netIrrigation` equals the entire deficit. Below the threshold it is
zero. Divide by efficiency to obtain `grossIrrigation`, following the
[FAO irrigation scheduling guide](https://www.fao.org/4/T7202E/t7202e06.htm).
A 27 mm deficit at a 27 mm threshold with 75% efficiency needs 27 mm net and 36 mm gross.
Only add the net depth to wetting if that irrigation is actually applied. The scenario assumes
an unrestricted supply and ignores forecast rainfall.
