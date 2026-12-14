// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateNonZeroFiniteNumber,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUSolarIrradianceParameterValues,
  getGPUTerrainCastShadowParameterValues,
  getGPUTerrainHorizonParameterValues,
  GPU_SOLAR_IRRADIANCE_SUN_TABLE_STRIDE,
  GPUSolarIrradiance,
  GPUTerrainCastShadow,
  GPUTerrainHorizon
} from '../terrain-illumination/index';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {validateRasterGrid} from '../../analysis-core/graph-support/raster-grid-metadata';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  getTerrainSolarVisibilityWGSL,
  TERRAIN_ILLUMINATION_WGSL_CONSTANTS
} from '../terrain-illumination/terrain-illumination-utils';
import {validateReactionDiffusionGridUnits} from '../../raster-analysis/reaction-diffusion/reaction-diffusion-grid';
import {
  createUrbanSunPlan,
  URBAN_SUN_DIRECTION_COUNT,
  URBAN_SUN_JOURNEY_ID,
  type UrbanSunStep
} from './urban-sun-plan';

export type UrbanSunJourneyRasterOutput = {
  firstSunVisibility: GraphDataView<'float32'>;
  skyViewFactor: GraphDataView<'float32'>;
  irradianceSkyViewFactor: GraphDataView<'float32'>;
  sunHours: GraphDataView<'float32'>;
  shadowHours: GraphDataView<'float32'>;
  insolation: GraphDataView<'float32'>;
  /** Zero where the surface cell is invalid or a supplied surface status reports a loss. */
  validity: GraphDataView<'uint32'>;
};

export type UrbanSunJourneyGraphProps = {
  id?: string;
  surface: {
    /** East-advancing square cells in projected metres, with either row direction. */
    grid: GPURasterMetadata;
    band: GPURasterBufferBand<'float32'>;
    status?: {
      complete?: GraphDataView<'uint32'>;
      candidateOverflow?: GraphDataView<'uint32'>;
    };
  };
  steps: readonly UrbanSunStep[];
  diffuseIrradiance?: number;
  output: UrbanSunJourneyRasterOutput;
};

export type UrbanSunJourneyGraphResult = GPURecipeResult<
  UrbanSunJourneyRasterOutput,
  {horizon: GraphDataView<'float32'>}
> & {daylightHours: number};

type PlannedJourneyProps = Pick<UrbanSunJourneyGraphProps, 'id' | 'surface' | 'output'>;

/**
 * Declare exposure stages on the caller's graph. All destinations hold one packed row per cell.
 * The schedule and grid are fixed at declaration. Surface and status contents may change on replay.
 * Use output.validity before consuming any numeric destination. The input surface status is also
 * retained in the result by view identity. The graph owns its intermediates and parameter uploads.
 */
export function addUrbanSunJourneyRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: UrbanSunJourneyGraphProps
): UrbanSunJourneyGraphResult {
  const {id = URBAN_SUN_JOURNEY_ID, surface, output, steps, diffuseIrradiance} = props;
  const plan = createUrbanSunPlan(steps, diffuseIrradiance, id);
  return addPreparedRecipe(graph, {surface, output}, (target, captured) =>
    declareUrbanSunJourney(target, captured, id, plan)
  );
}

function declareUrbanSunJourney<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: PlannedJourneyProps,
  id: string,
  plan: ReturnType<typeof createUrbanSunPlan>
): UrbanSunJourneyGraphResult {
  const {grid, band, status} = props.surface;
  const cellCount = validateRasterGrid(id, grid);
  const [eastStep, eastShear, , northShear, northStep] = grid.affine;
  validateRequirement(
    id,
    eastShear === 0 && northShear === 0 && eastStep > 0 && eastStep === Math.abs(northStep),
    'surface.grid.affine must describe east-advancing square cells in projected metres'
  );
  validateNonZeroFiniteNumber(id, 'surface.grid.affine cell size', eastStep);
  validateReactionDiffusionGridUnits(id, grid.coordinateReferenceSystem, {
    coordinateSpace: 'planar',
    metric: 'native',
    units: 'meters'
  });

  const output = {
    firstSunVisibility: props.output.firstSunVisibility,
    skyViewFactor: props.output.skyViewFactor,
    irradianceSkyViewFactor: props.output.irradianceSkyViewFactor,
    sunHours: props.output.sunHours,
    shadowHours: props.output.shadowHours,
    insolation: props.output.insolation,
    validity: props.output.validity
  };
  const surfaceStatus = {complete: status?.complete, candidateOverflow: status?.candidateOverflow};
  const inputs = {
    'surface.band.values': band.storage.values,
    'surface.band.validity': band.validity,
    'surface.status.complete': surfaceStatus.complete,
    'surface.status.candidateOverflow': surfaceStatus.candidateOverflow
  };
  for (const [name, view] of Object.entries(output)) {
    validateViewLength(id, `output.${name}`, view, cellCount);
    validateSinglePackedView(
      view,
      [name === 'validity' ? 'uint32' : 'float32'],
      `${id} output.${name}`,
      id
    );
  }
  for (const [name, view] of Object.entries(surfaceStatus)) {
    if (!view) continue;
    validateViewLength(id, `surface.status.${name}`, view, 1);
    validateSinglePackedView(view, ['uint32'], `${id} surface.status.${name}`, id);
  }
  validateGraphViewsBelongToGraph(id, graph, [...Object.values(output), ...Object.values(inputs)]);
  validateGraphOutputsDisjointFromInputs(id, output, inputs);
  validateDisjointWritableViews(id, output, {strictAlignedBindings: true});

  const directionCount = URBAN_SUN_DIRECTION_COUNT;
  validateGPUStorageBindingByteLength(
    graph.device,
    id,
    'horizon',
    cellCount * directionCount * 4,
    'Use a smaller surface grid'
  );
  const maximumRadius = Math.ceil(Math.hypot(grid.width, grid.height));
  const builder = new RecipeBuilder(graph);
  const cast = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-cast-parameters`,
    getGPUTerrainCastShadowParameterValues(
      {
        azimuthDegrees: plan.sunTable[0],
        altitudeDegrees: plan.sunTable[1],
        angularRadiusDegrees: 0
      },
      grid
    )
  );
  const sky = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-horizon-parameters`,
    getGPUTerrainHorizonParameterValues({}, grid)
  );
  const sunTable = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-sun-table`,
    plan.sunTable
  );
  const solar = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-internal-solar-parameters`,
    getGPUSolarIrradianceParameterValues({
      sampleCount: plan.stepCount,
      angularRadiusDegrees: 0,
      diffuseIrradiance: plan.diffuseIrradiance
    })
  );
  builder.addGlue('upload-parameters', [
    ...cast.nodes,
    ...sky.nodes,
    ...sunTable.nodes,
    ...solar.nodes
  ]);
  builder.add(
    new GPUTerrainCastShadow({
      id: `${id}-cast-shadow`,
      grid,
      elevation: band,
      maximumRadius,
      parameters: cast.parameters,
      output: {sunVisibility: output.firstSunVisibility}
    })
  );

  const horizon = createTransientView(
    graph,
    `${id}-internal-horizon`,
    'float32',
    cellCount * directionCount
  );
  const solarValidity = createTransientView(
    graph,
    `${id}-internal-solar-validity`,
    'uint32',
    cellCount
  );
  builder.add(
    new GPUTerrainHorizon({
      id: `${id}-horizon`,
      grid,
      elevation: band,
      algorithm: 'sweep',
      maximumRadius,
      directionCount,
      parameters: sky.parameters,
      output: {
        horizon,
        skyViewFactor: output.skyViewFactor,
        irradianceSkyViewFactor: output.irradianceSkyViewFactor
      }
    })
  );
  builder.add(
    new GPUSolarIrradiance({
      id: `${id}-irradiance`,
      grid,
      directionCount,
      horizon,
      skyViewFactor: output.irradianceSkyViewFactor,
      sampleCapacity: plan.stepCount,
      sunTable: sunTable.parameters,
      parameters: solar.parameters,
      output: {sunHours: output.sunHours, insolation: output.insolation, validity: solarValidity}
    })
  );
  const {complete, candidateOverflow} = surfaceStatus;
  builder.addGlue(
    'shadow-hours',
    createWGSLKernelNode(graph, {
      id: `${id}-shadow-hours`,
      operation: 'UrbanSunJourney',
      invocationCount: cellCount,
      bindings: [
        {name: 'horizon', view: horizon, type: 'f32', access: 'read'},
        {name: 'sunTable', view: sunTable.parameters, type: 'f32', access: 'read'},
        {name: 'solarValidity', view: solarValidity, type: 'u32', access: 'read'},
        {name: 'shadowHours', view: output.shadowHours, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        ...(complete
          ? [{name: 'surfaceComplete', view: complete, type: 'u32', access: 'read'} as const]
          : []),
        ...(candidateOverflow
          ? [
              {
                name: 'surfaceOverflow',
                view: candidateOverflow,
                type: 'u32',
                access: 'read'
              } as const
            ]
          : [])
      ],
      declarations: `${TERRAIN_ILLUMINATION_WGSL_CONSTANTS}
${getTerrainSolarVisibilityWGSL('float32', 'horizon', directionCount)}
override STEP_COUNT: u32;
const TABLE_STRIDE: u32 = ${GPU_SOLAR_IRRADIANCE_SUN_TABLE_STRIDE}u;`,
      constants: {STEP_COUNT: plan.stepCount},
      body: `
  let usable = solarValidity[solarValidityOffset + index] != 0u
    ${complete ? '&& surfaceComplete[surfaceCompleteOffset] == 1u' : ''}
    ${candidateOverflow ? '&& surfaceOverflow[surfaceOverflowOffset] == 0u' : ''};
  validity[validityOffset + index] = select(0u, 1u, usable);
  if (!usable) {
    shadowHours[shadowHoursOffset + index] = getQuietNaN(index);
    return;
  }
  var hours = 0.0;
  // contract-allow: single-invocation The schedule is capped at 96 intervals.
  for (var interval = 0u; interval < STEP_COUNT; interval++) {
    let row = sunTableOffset + interval * TABLE_STRIDE;
    let altitude = sunTable[row + 1u];
    if (altitude > 0.0) {
      let visibility = getSolarDiskVisibility(altitude, 0.0, getHorizonAtAzimuth(index, sunTable[row]));
      hours += sunTable[row + 2u] * (1.0 - visibility);
    }
  }
  shadowHours[shadowHoursOffset + index] = hours;`
    })
  );
  const approximation = createTransientView(graph, `${id}-internal-approximation`, 'uint32', 1);
  builder.addGlue(
    'exposure-status',
    createFillNode(graph, {
      id: `${id}-exposure-status`,
      operation: 'UrbanSunJourney',
      view: approximation,
      type: 'u32',
      value: '1u'
    })
  );
  const exposureStatus = {stage: 'exposure', status: {approximation}};
  return {
    contributors: builder.contributors,
    outputs: output,
    intermediates: {horizon},
    status: {
      stages:
        complete || candidateOverflow
          ? [{stage: 'urban-surface', status: surfaceStatus}, exposureStatus]
          : [exposureStatus]
    },
    daylightHours: plan.daylightHours
  };
}
