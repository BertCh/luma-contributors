// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphNodeProducer, GPUGraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPURasterBrightnessTemperature,
  GPURasterCropWaterStress,
  GPURasterDailyExtraterrestrialRadiation,
  GPURasterDailyNetRadiation,
  GPURasterDailySolarRadiation,
  GPURasterDailyVaporPressure,
  GPURasterDepthInvariantIndex,
  GPURasterDiffuseAttenuation,
  GPURasterEastUpDecomposition,
  GPURasterEastUpObservation,
  GPURasterForestFragmentation,
  GPURasterGrainMobility,
  GPURasterGrainSettling,
  GPURasterHargreaves,
  GPURasterInterferometricPrecision,
  GPURasterIrrigationDemand,
  GPURasterLandscapeDiversity,
  GPURasterLineOfSightProjection,
  GPURasterLocalLacunarity,
  GPURasterManningBedShear,
  GPURasterMapDisagreement,
  GPURasterOceanChlorophyll,
  GPURasterOpenChannelFlow,
  GPURasterOpticalBathymetry,
  GPURasterPenmanMonteith,
  GPURasterPhaseClosure,
  GPURasterPhaseDisplacement,
  GPURasterPlaneBedLoad,
  GPURasterPrecipitationPhase,
  GPURasterRootZoneBalance,
  GPURasterRootZoneCapacity,
  GPURasterRouseProfile,
  GPURasterSnowBalance,
  GPURasterSunGlintCorrection,
  GPURasterSurfaceBlackbodyRadiance,
  GPURasterTemperatureCondition,
  GPURasterThermalEvapotranspiration,
  GPURasterVegetationCondition,
  GPURasterVegetationHealth,
  GPURasterWaterTurbidity,
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import type {
  RasterCellOutput,
  RasterCellProps
} from '../../../src/raster-analysis/raster-grid/raster-cell-kernel';
import type {KernelAuditCase} from './kernel-audit-context';

function makeFields<Key extends string, Value>(
  keys: readonly Key[],
  create: (name: Key) => Value
): Record<Key, Value> {
  return Object.fromEntries(keys.map(key => [key, create(key)])) as Record<Key, Value>;
}

// Exercise each per-band calibration and independent validity plane. Penman–Monteith
// reaches the eight-storage-binding limit with its six input fields and two destinations.
function auditRasterCell<Input extends string, Output extends string>(
  Contributor: new (
    props: RasterCellProps<Input, RasterCellOutput<Output>>
  ) => GPUCommandGraphNodeProducer,
  inputs: readonly Input[],
  outputs: readonly Output[],
  variant: 'masked' | 'unmasked' | 'oversized' = 'masked'
): KernelAuditCase {
  return {
    exportName: Contributor.name,
    name: {
      masked: 'maximum cell plane with calibrated bands and distinct validity masks',
      unmasked: 'maximum cell plane without masks or calibration',
      oversized: 'one cell above the storage binding limit'
    }[variant],
    build({graph, construct, view, maximumRows}) {
      const cellCount =
        maximumRows(Float32Array.BYTES_PER_ELEMENT) + Number(variant === 'oversized');
      const grid = makeGPURasterMetadata({width: cellCount, height: 1});
      const input = makeFields(inputs, name =>
        makeGPURasterBand(
          view('float32', cellCount),
          grid,
          variant === 'unmasked'
            ? {id: name}
            : {
                id: name,
                scale: 0.01,
                offset: -1,
                noDataValue: -9999,
                validity: view('uint32', cellCount)
              }
        )
      );
      const output = {
        ...makeFields(outputs, () => view('float32', cellCount)),
        validity: view('uint32', cellCount)
      };
      graph.add(construct(Contributor, {grid, input, output}));
    }
  };
}

// Use a two-dimensional grid so the maximum-radius stencil has interior cells.
function auditLandscape<Input extends string, Metric extends string, Count extends string>(
  Contributor: new (props: {
    grid: GPURasterMetadata;
    radius: number;
    input: Record<Input, GPURasterBufferBand<'uint32'>>;
    output: Record<Metric, GPUGraphDataView<'float32'>> &
      Record<Count | 'validity', GPUGraphDataView<'uint32'>>;
  }) => GPUCommandGraphNodeProducer,
  inputs: readonly Input[],
  metrics: readonly Metric[],
  count: Count,
  variant: 'maximum' | 'radius' | 'oversized' = 'maximum'
): KernelAuditCase {
  return {
    exportName: Contributor.name,
    name: {
      maximum: 'maximum radius and cell plane with native no-data and separate validity masks',
      radius: 'radius above the maximum',
      oversized: 'one cell above the storage binding limit'
    }[variant],
    build({graph, construct, view, maximumRows}) {
      const cellCount =
        maximumRows(Uint32Array.BYTES_PER_ELEMENT) + Number(variant === 'oversized');
      const width = variant === 'oversized' ? cellCount : 8192;
      const grid = makeGPURasterMetadata({width, height: cellCount / width});
      const input = makeFields(inputs, id =>
        makeGPURasterBand(view('uint32', cellCount), grid, {
          id,
          noDataValue: 0xffffffff,
          validity: view('uint32', cellCount)
        })
      );
      const output = {
        ...makeFields(metrics, () => view('float32', cellCount)),
        ...makeFields<Count | 'validity', GPUGraphDataView<'uint32'>>([count, 'validity'], () =>
          view('uint32', cellCount)
        )
      };
      graph.add(
        construct(Contributor, {grid, input, output, radius: variant === 'radius' ? 9 : 8})
      );
    }
  };
}

const PENMAN_MONTEITH_INPUTS = [
  'minimumTemperature',
  'maximumTemperature',
  'vaporPressureDeficit',
  'netRadiation',
  'windSpeedAtTwoMeters',
  'elevation'
] as const;

export const HYDROCLIMATE_AUDIT_CASES: KernelAuditCase[] = [
  auditRasterCell(
    GPURasterDailyVaporPressure,
    [
      'minimumTemperature',
      'maximumTemperature',
      'minimumRelativeHumidity',
      'maximumRelativeHumidity'
    ],
    ['actualVaporPressure', 'vaporPressureDeficit']
  ),
  auditRasterCell(
    GPURasterDailyExtraterrestrialRadiation,
    ['latitudeDegrees', 'dayOfYear'],
    ['extraterrestrialRadiation', 'daylightHours']
  ),
  auditRasterCell(
    GPURasterDailySolarRadiation,
    ['extraterrestrialRadiation', 'daylightHours', 'sunshineHours', 'elevation'],
    ['solarRadiation', 'clearSkyRadiation']
  ),
  auditRasterCell(
    GPURasterDailyNetRadiation,
    [
      'minimumTemperature',
      'maximumTemperature',
      'actualVaporPressure',
      'solarRadiation',
      'clearSkyRadiation'
    ],
    ['netRadiation', 'netLongwaveRadiation']
  ),
  ...(['masked', 'unmasked', 'oversized'] as const).map(variant =>
    auditRasterCell(
      GPURasterPenmanMonteith,
      PENMAN_MONTEITH_INPUTS,
      ['referenceEvapotranspiration'],
      variant
    )
  ),
  auditRasterCell(
    GPURasterHargreaves,
    ['minimumTemperature', 'maximumTemperature', 'extraterrestrialRadiation'],
    ['referenceEvapotranspiration']
  ),
  auditRasterCell(
    GPURasterPrecipitationPhase,
    ['precipitation', 'temperature', 'snowThreshold', 'rainThreshold'],
    ['snowfall', 'rainfall']
  ),
  auditRasterCell(
    GPURasterSnowBalance,
    ['previousSnow', 'snowfall', 'temperature', 'meltThreshold', 'meltFactor'],
    ['snowWaterEquivalent', 'melt']
  ),
  auditRasterCell(
    GPURasterRootZoneCapacity,
    ['fieldCapacity', 'wiltingPoint', 'rootDepth', 'depletionFraction'],
    ['totalAvailableWater', 'readilyAvailableWater']
  ),
  auditRasterCell(
    GPURasterCropWaterStress,
    [
      'totalAvailableWater',
      'readilyAvailableWater',
      'depletion',
      'cropCoefficient',
      'referenceEvapotranspiration'
    ],
    ['stressCoefficient', 'cropEvapotranspiration']
  ),
  auditRasterCell(
    GPURasterRootZoneBalance,
    ['totalAvailableWater', 'previousDepletion', 'wetting', 'evapotranspirationDemand'],
    ['depletion', 'deepPercolation', 'actualEvapotranspiration']
  ),
  auditRasterCell(
    GPURasterIrrigationDemand,
    ['depletion', 'readilyAvailableWater', 'efficiency'],
    ['netIrrigation', 'grossIrrigation']
  ),
  auditRasterCell(
    GPURasterSurfaceBlackbodyRadiance,
    [
      'topOfAtmosphereRadiance',
      'upwellingRadiance',
      'downwellingRadiance',
      'transmittance',
      'emissivity'
    ],
    ['blackbodyRadiance']
  ),
  auditRasterCell(
    GPURasterBrightnessTemperature,
    ['radiance', 'thermalConstant1', 'thermalConstant2'],
    ['temperatureKelvin']
  ),
  auditRasterCell(
    GPURasterVegetationCondition,
    ['ndvi', 'minimumNdvi', 'maximumNdvi'],
    ['vegetationCondition']
  ),
  auditRasterCell(
    GPURasterTemperatureCondition,
    ['brightnessTemperatureKelvin', 'minimumTemperatureKelvin', 'maximumTemperatureKelvin'],
    ['temperatureCondition']
  ),
  auditRasterCell(
    GPURasterVegetationHealth,
    ['vegetationCondition', 'temperatureCondition', 'vegetationWeight'],
    ['vegetationHealth']
  ),
  auditRasterCell(
    GPURasterThermalEvapotranspiration,
    [
      'surfaceTemperatureKelvin',
      'hotTemperatureKelvin',
      'coldTemperatureKelvin',
      'referenceEvapotranspiration',
      'referenceCoefficient'
    ],
    ['fraction', 'actualEvapotranspiration']
  ),
  auditRasterCell(
    GPURasterOpenChannelFlow,
    ['depth', 'speed'],
    ['unitDischarge', 'froudeNumber', 'specificEnergy']
  ),
  auditRasterCell(
    GPURasterManningBedShear,
    ['depth', 'speed', 'roughness', 'waterDensity'],
    ['frictionSlope', 'shearVelocity', 'bedShearStress']
  ),
  auditRasterCell(
    GPURasterGrainSettling,
    ['grainDiameter', 'sedimentDensity', 'waterDensity', 'kinematicViscosity'],
    ['dimensionlessDiameter', 'settlingVelocity']
  ),
  auditRasterCell(
    GPURasterGrainMobility,
    ['dimensionlessDiameter', 'grainDiameter', 'sedimentDensity', 'waterDensity', 'bedShearStress'],
    ['shieldsParameter', 'criticalShieldsParameter']
  ),
  auditRasterCell(
    GPURasterPlaneBedLoad,
    ['shieldsParameter', 'grainDiameter', 'sedimentDensity', 'waterDensity'],
    ['dimensionlessBedLoad', 'unitBedLoad']
  ),
  auditRasterCell(
    GPURasterRouseProfile,
    ['depth', 'shearVelocity', 'settlingVelocity', 'referenceHeight', 'sampleHeight'],
    ['rouseNumber', 'concentrationRatio']
  ),
  auditRasterCell(
    GPURasterOpticalBathymetry,
    ['blue', 'green', 'logScale', 'depthScale', 'zeroDepthOffset'],
    ['logRatio', 'depth']
  ),
  auditRasterCell(
    GPURasterSunGlintCorrection,
    ['visible', 'nearInfrared', 'minimumNearInfrared', 'regressionSlope'],
    ['correctedReflectance']
  ),
  auditRasterCell(
    GPURasterDepthInvariantIndex,
    [
      'firstReflectance',
      'secondReflectance',
      'firstDeepWater',
      'secondDeepWater',
      'attenuationRatio'
    ],
    ['depthInvariantIndex']
  ),
  auditRasterCell(
    GPURasterWaterTurbidity,
    ['redReflectance', 'nearInfraredReflectance'],
    ['turbidity']
  ),
  auditRasterCell(
    GPURasterOceanChlorophyll,
    ['reflectance443', 'reflectance488', 'reflectance547'],
    ['chlorophyll']
  ),
  auditRasterCell(
    GPURasterDiffuseAttenuation,
    ['reflectance490', 'reflectance555'],
    ['attenuation490', 'onePercentDepth']
  ),
  auditRasterCell(
    GPURasterPhaseClosure,
    ['firstToSecondPhase', 'secondToThirdPhase', 'firstToThirdPhase'],
    ['wrappedClosure', 'closureCycles']
  ),
  auditRasterCell(
    GPURasterInterferometricPrecision,
    ['magnitude', 'independentLooks', 'wavelength'],
    ['phaseStandardDeviation', 'displacementStandardDeviation']
  ),
  auditRasterCell(
    GPURasterPhaseDisplacement,
    ['unwrappedPhase', 'referencePhase', 'modeledPhase', 'wavelength'],
    ['lineOfSightDisplacement']
  ),
  auditRasterCell(
    GPURasterLineOfSightProjection,
    [
      'eastDisplacement',
      'northDisplacement',
      'upDisplacement',
      'incidenceDegrees',
      'sensorAzimuthDegrees'
    ],
    ['lineOfSightDisplacement']
  ),
  auditRasterCell(
    GPURasterEastUpObservation,
    ['lineOfSightDisplacement', 'northDisplacement', 'incidenceDegrees', 'sensorAzimuthDegrees'],
    ['eastCoefficient', 'adjustedDisplacement']
  ),
  auditRasterCell(
    GPURasterEastUpDecomposition,
    [
      'firstEastCoefficient',
      'firstAdjustedDisplacement',
      'secondEastCoefficient',
      'secondAdjustedDisplacement'
    ],
    ['eastDisplacement', 'upDisplacement', 'geometrySeparation']
  ),
  auditLandscape(
    GPURasterForestFragmentation,
    ['forest'],
    ['forestDensity', 'forestConnectivity'],
    'fragmentationClass'
  ),
  auditLandscape(GPURasterLocalLacunarity, ['foreground'], ['lacunarity', 'meanMass'], 'boxCount'),
  auditLandscape(GPURasterLandscapeDiversity, ['landCover'], ['shannon', 'simpson'], 'richness'),
  ...(['maximum', 'radius', 'oversized'] as const).map(variant =>
    auditLandscape(
      GPURasterMapDisagreement,
      ['reference', 'comparison'],
      ['quantity', 'allocation'],
      'sampleCount',
      variant
    )
  )
];
