// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPURasterCellSizeMode} from '../../analysis-core/contracts/raster-grid';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  snapshotRasterBand,
  snapshotRasterGrid,
  validateRasterGrid,
  validateRasterTextureBand
} from '../../raster-analysis/raster-band-utils';
import {
  getGPUSolarIrradianceParameterValues,
  GPUSolarIrradiance
} from '../terrain-illumination/gpu-solar-irradiance';
import {
  getGPUSolarShadowMaskParameterValues,
  GPUSolarShadowMask,
  GPU_SOLAR_DISK_ANGULAR_RADIUS_DEGREES
} from '../terrain-illumination/gpu-solar-shadow-mask';
import {
  getGPUTerrainCastShadowParameterValues,
  GPUTerrainCastShadow
} from '../terrain-illumination/gpu-terrain-cast-shadow';
import {
  getGPUTerrainHorizonParameterValues,
  GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT,
  GPU_TERRAIN_HORIZON_MINIMUM_DIRECTION_COUNT,
  GPUTerrainHorizon,
  type GPUTerrainHorizonSettings
} from '../terrain-illumination/gpu-terrain-horizon';
import {validateTerrainBindings} from '../terrain-processing/terrain-binding-preflight';
import {
  GPUMeanRadiantTemperature,
  type GPUMeanRadiantTemperatureOutput,
  type GPUMeanRadiantTemperatureProps
} from './gpu-mean-radiant-temperature';
import {
  getGPUMeanRadiantTemperatureParameterValues,
  MEAN_RADIANT_TEMPERATURE_ID,
  type GPUMeanRadiantTemperatureSettings
} from './mean-radiant-temperature-parameters';

const RECIPE_ID = `${MEAN_RADIANT_TEMPERATURE_ID}-recipe`;

/** 'solar-irradiance' supplies both horizontal irradiance and disk visibility in one pass. */
export type GPUMeanRadiantTemperatureSolarSource =
  | 'solar-irradiance'
  | 'solar-shadow-mask'
  | 'terrain-cast-shadow';

type SolarInputs<Values> =
  | {source: 'solar-irradiance'; parameters: Values; sunTable: Values}
  | {source: 'solar-shadow-mask' | 'terrain-cast-shadow'; parameters: Values};

export type GPUMeanRadiantTemperatureRecipeParameterOptions = Pick<
  GPUTerrainHorizonSettings,
  'zFactor' | 'curvatureCoefficient' | 'maximumDistance'
> & {
  /** The solar graph stage for these buffers. Defaults to 'solar-irradiance'. */
  solarSource?: GPUMeanRadiantTemperatureSolarSource;
  /** Solar penumbra half-width in degrees. Defaults to the mean solar disk radius. */
  angularRadiusDegrees?: number;
};

export type GPUMeanRadiantTemperatureRecipeParameterValues = {
  parameters: Float32Array;
  horizonParameters: Float32Array;
  solar: SolarInputs<Float32Array>;
};

/**
 * Packs the same sun and weather into the MRT and selected illumination-stage layouts. Import
 * each returned array as a float32 graph view, and update all views together for each replay.
 */
export function getGPUMeanRadiantTemperatureRecipeParameterValues(
  settings: GPUMeanRadiantTemperatureSettings,
  grid: GPURasterMetadata,
  options: GPUMeanRadiantTemperatureRecipeParameterOptions = {}
): GPUMeanRadiantTemperatureRecipeParameterValues {
  const parameters = getGPUMeanRadiantTemperatureParameterValues(settings);
  const [azimuthDegrees, altitudeDegrees, directNormalIrradiance, diffuseHorizontalIrradiance] =
    parameters;
  const {zFactor, curvatureCoefficient, maximumDistance} = options;
  const horizonSettings = {zFactor, curvatureCoefficient, maximumDistance};
  for (const [name, value] of Object.entries(horizonSettings)) {
    if (value !== undefined) validateFiniteNumber(RECIPE_ID, name, value);
  }
  const radius = options.angularRadiusDegrees ?? GPU_SOLAR_DISK_ANGULAR_RADIUS_DEGREES;
  validateRequirement(
    RECIPE_ID,
    Number.isFinite(radius) && radius >= 0 && radius <= 90,
    'angularRadiusDegrees must be finite and in [0, 90]'
  );
  const angularRadiusDegrees = Math.fround(radius);
  const source = options.solarSource ?? 'solar-irradiance';
  validateSolarSource(RECIPE_ID, source);
  const horizonParameters = getGPUTerrainHorizonParameterValues(horizonSettings, grid);
  const sun = {azimuthDegrees, altitudeDegrees, angularRadiusDegrees};
  switch (source) {
    case 'solar-irradiance':
      return {
        parameters,
        horizonParameters,
        solar: {
          source,
          parameters: getGPUSolarIrradianceParameterValues({
            sampleCount: 1,
            diffuseIrradiance: diffuseHorizontalIrradiance,
            angularRadiusDegrees
          }),
          // The unit duration makes the numerical outputs insolation and sunHours equal
          // instantaneous W/m² and disk visibility for this one sample.
          sunTable: new Float32Array([azimuthDegrees, altitudeDegrees, 1, directNormalIrradiance])
        }
      };
    case 'solar-shadow-mask':
      return {
        parameters,
        horizonParameters,
        solar: {source, parameters: getGPUSolarShadowMaskParameterValues(sun)}
      };
    case 'terrain-cast-shadow':
      return {
        parameters,
        horizonParameters,
        solar: {
          source,
          parameters: getGPUTerrainCastShadowParameterValues({...horizonSettings, ...sun}, grid)
        }
      };
  }
}

function validateSolarSource(id: string, source: GPUMeanRadiantTemperatureSolarSource): void {
  validateRequirement(
    id,
    source === 'solar-irradiance' ||
      source === 'solar-shadow-mask' ||
      source === 'terrain-cast-shadow',
    'solar source must be solar-irradiance, solar-shadow-mask or terrain-cast-shadow'
  );
}

export type GPUMeanRadiantTemperatureRecipeProps = Pick<
  GPUMeanRadiantTemperatureProps,
  | 'id'
  | 'grid'
  | 'buildingMask'
  | 'obstructionModel'
  | 'directionalSurfaces'
  | 'parameters'
  | 'output'
> & {
  /** DSM with buildings for 'urban', or a bare DEM with obstructionModel 'terrain-only'. */
  elevation: GPURasterBand;
  /** Horizon search radius in pixels, also used by the terrain cast shadow route. */
  maximumRadius: number;
  /** Horizon azimuth sectors in [4, 64], default 16. */
  directionCount?: number;
  /** Ground cell size interpretation for both terrain stages. Defaults to 'uniform'. */
  cellSizeMode?: GPURasterCellSizeMode;
  /** Standard horizon parameters, from getGPUMeanRadiantTemperatureRecipeParameterValues. */
  horizonParameters: GraphDataView<'float32'>;
  /** Selected solar stage and matching parameter views. */
  solar: SolarInputs<GraphDataView<'float32'>>;
};

export type GPUMeanRadiantTemperatureRecipeResult = GPURecipeResult<
  GPUMeanRadiantTemperatureOutput,
  {
    irradianceSkyViewFactor: GraphDataView<'float32'>;
    sunVisibility: GraphDataView<'float32'>;
    /** Present on the solar-irradiance route; uses the terrain-derived sky-view factor. */
    horizontalIrradiance?: GraphDataView<'float32'>;
  }
>;

/**
 * Compose terrain irradiance sky-view, instantaneous solar exposure, and mean radiant
 * temperature. Axes are eastward columns with northward or southward rows; cell order follows
 * the supplied affine. The stages read the DSM at its cell centers and use the same radius and
 * metric. The standard layouts produce whole-grid or local-window estimates. Uniform-grid
 * horizon marching uses a conservative halo of maximumRadius + 1 for interior cells.
 * The cast-shadow route keeps a local digital-line phase and reference geometry, so
 * padding alone cannot make separate windows seamless. Latitude-dependent horizon halos
 * also require shared source placement, which this recipe does not take.
 * With directionalSurfaces, the exchange stage uses the supplied panel fractions to project
 * sky diffuse and the solar stage's disk visibility to project the direct beam.
 */
export function addMeanRadiantTemperatureRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUMeanRadiantTemperatureRecipeProps
): GPUMeanRadiantTemperatureRecipeResult {
  return addPreparedRecipe(graph, props, declareMeanRadiantTemperatureRecipe);
}

function declareMeanRadiantTemperatureRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  inputProps: GPUMeanRadiantTemperatureRecipeProps
): GPUMeanRadiantTemperatureRecipeResult {
  const props = captureConstructionFields(inputProps, [
    'id',
    'grid',
    'buildingMask',
    'obstructionModel',
    'directionalSurfaces',
    'elevation',
    'parameters',
    'horizonParameters',
    'solar',
    'output',
    'maximumRadius',
    'directionCount',
    'cellSizeMode'
  ]);
  const id = props.id ?? RECIPE_ID;
  const grid = snapshotRasterGrid(props.grid);
  const elevation = snapshotRasterBand(props.elevation);
  const cellCount = validateRasterGrid(id, grid);
  validateRasterTextureBand(`${id} elevation`, elevation, grid);
  const [columnEast, rowEast, , columnNorth, rowNorth] = grid.affine;
  validateRequirement(
    id,
    columnEast > 0 && rowNorth !== 0 && rowEast === 0 && columnNorth === 0,
    'grid.affine must have eastward columns and northward or southward axis-aligned rows'
  );
  const directionCount = props.directionCount ?? 16;
  validateCapacity(
    id,
    'directionCount',
    directionCount,
    GPU_TERRAIN_HORIZON_MINIMUM_DIRECTION_COUNT,
    GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT
  );
  const {solar, maximumRadius, cellSizeMode, horizonParameters} = props;
  const {source} = solar;
  validateSolarSource(id, source);
  const horizonLength = cellCount * directionCount;
  validateMaximumCount(id, 'horizon element count', horizonLength, 0xffffffff);
  // The horizon stage still uses an internal map when the cast-shadow route only asks for sky view.
  validateTerrainBindings(
    graph,
    id,
    {},
    {
      'horizon scratch': 4 * horizonLength,
      'per-cell irradiance and visibility scratch (per view)': 4 * cellCount
    }
  );
  const builder = new RecipeBuilder(graph);
  const horizon =
    source === 'terrain-cast-shadow'
      ? undefined
      : createTransientView(graph, `${id}-horizon-angles`, 'float32', horizonLength);
  const irradianceSkyViewFactor = createTransientView(
    graph,
    `${id}-sky-view`,
    'float32',
    cellCount
  );
  const sunVisibility = createTransientView(graph, `${id}-sun-visibility`, 'float32', cellCount);
  const horizontalIrradiance =
    source === 'solar-irradiance'
      ? createTransientView(graph, `${id}-horizontal-irradiance`, 'float32', cellCount)
      : undefined;
  const temperature = new GPUMeanRadiantTemperature({
    id: `${id}-exchange`,
    grid,
    parameters: props.parameters,
    buildingMask: props.buildingMask,
    obstructionModel: props.obstructionModel,
    directionalSurfaces: props.directionalSurfaces,
    output: props.output,
    irradianceSkyViewFactor,
    sunVisibility,
    // The solar intermediate uses terrain-derived sky diffuse. Directional exchange projects
    // diffuse from its supplied upward panel and uses the same disk visibility for the beam.
    horizontalIrradiance: props.directionalSurfaces === undefined ? horizontalIrradiance : undefined
  });
  const outputs = temperature.output;
  validateGraphOutputsDisjointFromInputs(
    id,
    {
      'output.temperature': outputs.temperature,
      'output.validity': outputs.validity,
      'output.status.approximation': outputs.status.approximation
    },
    {
      'elevation.storage.values':
        elevation.storage.kind === 'buffer' ? elevation.storage.values : undefined,
      'elevation.validity': elevation.validity,
      horizonParameters,
      'solar.parameters': solar.parameters,
      'solar.sunTable': solar.source === 'solar-irradiance' ? solar.sunTable : undefined
    }
  );
  builder.add(
    new GPUTerrainHorizon({
      id: `${id}-horizon`,
      grid,
      elevation,
      parameters: horizonParameters,
      directionCount,
      maximumRadius,
      cellSizeMode,
      parameterLayout: 'standard',
      output: horizon ? {horizon, irradianceSkyViewFactor} : {irradianceSkyViewFactor}
    })
  );
  if (solar.source === 'solar-irradiance' && horizon && horizontalIrradiance) {
    builder.add(
      new GPUSolarIrradiance({
        id: `${id}-solar`,
        grid,
        directionCount,
        horizon,
        sunTable: solar.sunTable,
        sampleCapacity: 1,
        parameters: solar.parameters,
        skyViewFactor: irradianceSkyViewFactor,
        output: {insolation: horizontalIrradiance, sunHours: sunVisibility}
      })
    );
  } else if (solar.source === 'solar-shadow-mask' && horizon) {
    builder.add(
      new GPUSolarShadowMask({
        id: `${id}-solar`,
        grid,
        directionCount,
        horizon,
        parameters: solar.parameters,
        output: {sunVisibility}
      })
    );
  } else {
    builder.add(
      new GPUTerrainCastShadow({
        id: `${id}-solar`,
        grid,
        elevation,
        maximumRadius,
        cellSizeMode,
        parameterLayout: 'standard',
        parameters: solar.parameters,
        output: {sunVisibility}
      })
    );
  }
  builder.add(temperature);
  return {
    contributors: builder.contributors,
    outputs,
    intermediates: {irradianceSkyViewFactor, sunVisibility, horizontalIrradiance},
    status: {
      stages: [
        {stage: 'terrain-horizon', status: {}},
        {stage: source, status: {}},
        {stage: 'mean-radiant-temperature', status: outputs.status}
      ]
    }
  };
}
