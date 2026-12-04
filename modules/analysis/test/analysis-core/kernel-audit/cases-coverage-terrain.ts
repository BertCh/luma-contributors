// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  addViewshedCoverageMasksRecipe,
  addMeanRadiantTemperatureRecipe,
  addUrbanSunJourneyRecipe,
  addUrbanSurfaceRecipe,
  getGPUTerrainSurfaceRunoffFaceCount,
  GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT,
  GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT,
  GPU_FORCING_SCHEDULE_PARAMETER_LENGTH,
  GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT,
  GPUTerrainRunoffEnsemble,
  GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH,
  GPU_SOLAR_IRRADIANCE_PARAMETER_LENGTH,
  GPU_SOLAR_SHADOW_MASK_PARAMETER_LENGTH,
  GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH,
  GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH,
  GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT,
  GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
  GPU_RASTER_INFILTRATION_PARAMETER_LENGTH,
  GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS,
  GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH,
  GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES,
  GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH,
  GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH,
  GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT,
  GPU_TERRAIN_HORIZON_PARAMETER_LENGTH,
  GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT,
  GPU_TERRAIN_NOISE_OCTAVE_BANDS,
  GPU_TERRAIN_NOISE_PARAMETER_LENGTH,
  GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES,
  GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT,
  GPU_TERRAIN_RADIO_PARAMETER_LENGTH,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT,
  GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH,
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPU_TERRAIN_VIEWSHED_PARAMETER_LENGTH,
  GPU_TERRAIN_VIEWSHED_TOLERANCE_PARAMETER_LENGTH,
  GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT,
  GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT,
  GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT,
  GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH,
  GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH,
  GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
  GPUForcingSchedule,
  GPUMeanRadiantTemperature,
  GPURasterInfiltration,
  GPURasterInundationRecord,
  GPURasterTracerTransport,
  GPUSkyVisibilityDilution,
  GPUTerrainAdaptiveMesh,
  GPUTerrainBreach,
  GPUTerrainBranchingFlow,
  GPUTerrainFlowFractions,
  GPUTerrainDepressionHierarchy,
  GPUTerrainCatchmentSummary,
  GPUTerrainDEMCoregistration,
  GPUTerrainDEMDifference,
  GPUTerrainHydraulicErosion,
  GPUTerrainNoisePropagation,
  GPUTerrainRadioCoverage,
  GPUTerrainSedimentTransport,
  GPUTerrainShallowWaterRunoff,
  GPUTerrainStreamPowerErosion,
  GPUTerrainSurfaceRunoff,
  GPUTerrainTiledFlow,
  GPUVirtualDepthCamera,
  GPUVegetationStandModel,
  GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS,
  GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT,
  GPU_VEGETATION_STAND_PARAMETER_LENGTH,
  GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH,
  GPUViewshedCoveragePlacement
} from '../../../src/gpu-terrain/index';
import {GPUEnsembleCMAESBatch} from '../../../src/analysis-core/cma-es/index';
import {
  createGPUTerrainRunoffCMAESModel,
  GPUTerrainRunoffMultilevelMonteCarlo
} from '../../../src/gpu-terrain/surface-runoff/index';
import {
  makeForcingFixture,
  makeMonteCarloFixture,
  makeRunoffLevelFixture,
  type RunoffTestAllocate
} from '../../gpu-terrain/runoff-scenario-evaluator/runoff-scenario-fixture';
import {prepareRunoffEnsembleParameters} from '../../../src/gpu-terrain/surface-runoff/scenario-evaluator/scenario-ensemble/runoff-ensemble-kernels';
import {
  createRunoffSummary,
  createRunoffTerrain,
  createShallowWaterWorld,
  FIXTURE_GRID,
  packRunoffWorldSettings,
  WORLD_FIXTURES,
  type RunoffEnsembleTestAllocate
} from '../../gpu-terrain/runoff-scenario-ensemble/runoff-ensemble-fixture';
import {getRockfallCommandNodes} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-nodes';
import {ROCKFALL_PARAMETER_PREFIX} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH} from '../../../src/raster-analysis/polygon-rasterization/index';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import type {GPUMeanRadiantTemperatureRecipeProps} from '../../../src/gpu-terrain/index';

/** Documented correlated-grid cap: the next cell exceeds a core covariance-plane binding. */
const MAXIMUM_COREGISTRATION_CORRELATED_CELL_COUNT = 92672;

function getRunoffAuditAllocator({graph}: KernelAuditContext): RunoffTestAllocate {
  return (name, format, length) =>
    graph.createDataView(
      graph.importBuffer({id: name, usage: Buffer.STORAGE, byteLength: 4 * length}),
      {format, length}
    );
}

function makeRunoffMonteCarloAuditProps(
  context: KernelAuditContext,
  method: 'multilevel' | 'control-variate',
  pilotSampleCount: number,
  maximumSampleCount: number,
  coarseSteps: readonly number[]
) {
  const allocate = getRunoffAuditAllocator(context);
  const props = makeMonteCarloFixture(allocate);
  const stride = Math.max(pilotSampleCount, maximumSampleCount);
  const termCount = method === 'multilevel' ? 2 : 1;
  const coarse = makeRunoffLevelFixture(allocate, 'audit-coarse', false, coarseSteps);
  const fine = makeRunoffLevelFixture(
    allocate,
    'audit-fine',
    true,
    coarseSteps.map(stepCount => 2 * stepCount)
  );
  return {
    ...props,
    method,
    pilotSampleCount,
    maximumSampleCount,
    coarse,
    fine,
    output: {
      ...props.output,
      responses: allocate('audit-responses', 'float32', 8 * stride),
      mean: allocate('audit-mean', 'float32', termCount),
      variance: allocate('audit-variance', 'float32', termCount),
      pilotVariance: allocate('audit-pilot-variance', 'float32', termCount),
      sampleCount: allocate('audit-sample-count', 'uint32', termCount)
    }
  };
}

function buildShallowWaterRunoff(
  {graph, view, construct}: KernelAuditContext,
  {
    boundary,
    timeStepping,
    stepCount
  }: {
    boundary: 'open' | 'closed';
    timeStepping: 'fixed' | 'adaptive';
    stepCount: number;
  }
): void {
  const width = 257;
  const height = 2;
  const cellCount = width * height;
  const grid = makeGPURasterMetadata({width, height});
  const withForcingBands = timeStepping === 'fixed';
  const cellBand = (id: string) => makeGPURasterBand(view('float32', cellCount), grid, {id});
  const persistent = <Format extends 'float32' | 'float32x2'>(
    id: string,
    format: Format,
    length: number
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id,
        byteLength: length * (format === 'float32x2' ? 8 : 4),
        usage: Buffer.STORAGE
      }),
      {format, length}
    );
  const scalar = () => view('float32', 1);
  const flag = () => view('uint32', 1);
  const maximumRetries = timeStepping === 'adaptive' && stepCount > 0 ? 1 : 0;
  graph.add(
    construct(GPUTerrainShallowWaterRunoff, {
      grid,
      cellSizeMode: withForcingBands ? 'geographic' : 'uniform',
      elevation: makeGPURasterBand(view('float32', cellCount), grid, {
        id: 'bed',
        validity: withForcingBands ? view('uint32', cellCount) : undefined
      }),
      rainfall: withForcingBands ? cellBand('rainfall') : undefined,
      roughness: withForcingBands ? cellBand('roughness') : undefined,
      infiltration: withForcingBands ? cellBand('infiltration') : undefined,
      parameters: view('float32', GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH),
      boundary,
      timeStepping,
      stepCount,
      maximumIterations: stepCount + maximumRetries,
      maximumRetries,
      state: {
        depth: persistent('depth', 'float32', cellCount),
        depthRemainder: persistent('depth-remainder', 'float32', cellCount),
        momentum: persistent('momentum', 'float32x2', cellCount),
        maximumDepth: persistent('maximum-depth', 'float32', cellCount),
        faceDischarge: persistent(
          'face-discharge',
          'float32',
          getGPUTerrainSurfaceRunoffFaceCount(width, height)
        )
      },
      output: {
        velocityMagnitude: view('float32', cellCount),
        validity: view('uint32', cellCount),
        status: {
          complete: flag(),
          approximation: flag(),
          converged: flag(),
          iterationCount: flag(),
          iterationLimitReached: flag(),
          validity: flag(),
          cflExceeded: flag(),
          rejectionCount: flag(),
          retryLimitReached: flag(),
          minimumDurationReached: flag(),
          simulatedTime: scalar(),
          lastTimeStep: scalar(),
          massBalance: {
            initialStorage: scalar(),
            rainIn: scalar(),
            infiltrationLoss: scalar(),
            outflow: scalar(),
            stored: scalar(),
            residual: scalar()
          }
        }
      }
    })
  );
}

const makeGrid = (width: number) => ({
  width,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0] as const,
  pixelInterpretation: 'area' as const
});

function buildVegetationStand(
  {graph, view, texture, construct}: KernelAuditContext,
  width: number,
  height: number,
  speciesCount: number,
  maximumIterations: number,
  textureMoisture = false
): void {
  const grid = makeGPURasterMetadata({width, height});
  const cellCount = width * height;
  const floatBand = () =>
    makeGPURasterBand(view('float32', cellCount), grid, {validity: view('uint32', cellCount)});
  const statusWord = () => view('uint32', 1);
  graph.add(
    construct(GPUVegetationStandModel, {
      grid,
      elevation: floatBand(),
      insolation: floatBand(),
      moisture: textureMoisture
        ? {
            id: 'moisture',
            format: 'float32',
            validity: view('uint32', cellCount),
            storage: {
              kind: 'texture',
              view: graph.createTextureView(texture('r32float', width, height, 'moisture'))
            }
          }
        : floatBand(),
      parameters: view('uint32', GPU_VEGETATION_STAND_PARAMETER_LENGTH),
      speciesParameters: view(
        'float32',
        speciesCount * GPU_VEGETATION_STAND_SPECIES_PARAMETER_LENGTH
      ),
      maximumIterations,
      output: {
        species: Array.from({length: speciesCount}, () => ({
          biomass: view('float32', cellCount),
          cover: view('float32', cellCount)
        })),
        validity: view('uint32', cellCount),
        status: {
          validity: statusWord(),
          iterationCount: statusWord(),
          converged: statusWord(),
          iterationLimitReached: statusWord()
        }
      }
    })
  );
}
/** Every optional output and routing variant, with resident buffers at their binding-limited capacities. */
export const COVERAGE_TERRAIN_CASES: KernelAuditCase[] = [
  ...(
    [
      {name: 'binding-limited grid with optional inputs and approximation', statusLength: 1},
      {name: 'approximation status above one row', statusLength: 2}
    ] as const
  ).map(
    ({name, statusLength}): KernelAuditCase => ({
      exportName: 'GPUMeanRadiantTemperature',
      name,
      build: ({construct, graph, view, maximumRows}) => {
        const cellCount = maximumRows(4);
        graph.add(
          construct(GPUMeanRadiantTemperature, {
            grid: makeGrid(cellCount),
            buildingMask: {
              id: 'buildings',
              format: 'uint32',
              storage: {kind: 'buffer', values: view('uint32', cellCount)},
              validity: view('uint32', cellCount)
            },
            irradianceSkyViewFactor: view('float32', cellCount),
            sunVisibility: view('float32', cellCount),
            horizontalIrradiance: view('float32', cellCount),
            parameters: view('float32', GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH),
            output: {
              temperature: view('float32', cellCount),
              validity: view('uint32', cellCount),
              status: {approximation: view('uint32', statusLength)}
            }
          })
        );
      }
    })
  ),
  ...(['solar-irradiance', 'solar-shadow-mask', 'terrain-cast-shadow'] as const).map(
    (source): KernelAuditCase => ({
      exportName: 'addMeanRadiantTemperatureRecipe',
      name: `binding-limited horizon on the ${source} route`,
      build: ({graph, view, maximumRows}) => {
        const directionCount = GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT;
        const cellCount = maximumRows(4 * directionCount);
        const width = 512;
        const grid = makeGPURasterMetadata({width, height: cellCount / width});
        const solar: GPUMeanRadiantTemperatureRecipeProps['solar'] =
          source === 'solar-irradiance'
            ? {
                source,
                parameters: view('float32', GPU_SOLAR_IRRADIANCE_PARAMETER_LENGTH),
                sunTable: view('float32', 4)
              }
            : {
                source,
                parameters: view(
                  'float32',
                  source === 'solar-shadow-mask'
                    ? GPU_SOLAR_SHADOW_MASK_PARAMETER_LENGTH
                    : GPU_TERRAIN_CAST_SHADOW_PARAMETER_LENGTH
                )
              };
        addMeanRadiantTemperatureRecipe(graph, {
          grid,
          elevation: makeGPURasterBand(view('float32', cellCount), grid, {
            validity: view('uint32', cellCount)
          }),
          buildingMask: {
            id: 'buildings',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', cellCount)},
            validity: view('uint32', cellCount)
          },
          directionCount,
          maximumRadius: 64,
          parameters: view('float32', GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH),
          horizonParameters: view('float32', GPU_TERRAIN_HORIZON_PARAMETER_LENGTH),
          solar,
          output: {
            temperature: view('float32', cellCount),
            validity: view('uint32', cellCount),
            status: {approximation: view('uint32', 1)}
          }
        });
      }
    })
  ),
  {
    exportName: 'addUrbanSunJourneyRecipe',
    name: '96 daylight intervals with both surface status inputs',
    build: ({graph, view}) => {
      const grid = makeGPURasterMetadata({width: 8, height: 8, cellSize: 1, rowDirection: 'south'});
      const cellCount = grid.width * grid.height;
      addUrbanSunJourneyRecipe(graph, {
        surface: {
          grid,
          band: {
            id: 'urban-exposure-elevation',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', cellCount)},
            validity: view('uint32', cellCount)
          },
          status: {complete: view('uint32', 1), candidateOverflow: view('uint32', 1)}
        },
        steps: Array.from({length: 96}, () => ({
          azimuthDegrees: 90,
          altitudeDegrees: 30,
          durationHours: 0.25,
          directNormalIrradiance: 500
        })),
        output: {
          firstSunVisibility: view('float32', cellCount),
          skyViewFactor: view('float32', cellCount),
          irradianceSkyViewFactor: view('float32', cellCount),
          sunHours: view('float32', cellCount),
          shadowHours: view('float32', cellCount),
          insolation: view('float32', cellCount),
          validity: view('uint32', cellCount)
        }
      });
    }
  },
  ...(['canopy', 'crossings'] as const).map(
    (limit): KernelAuditCase => ({
      exportName: 'addUrbanSurfaceRecipe',
      name:
        limit === 'canopy'
          ? 'binding-limited canopy pairs with both raster masks'
          : 'binding-limited maximum footprint crossings',
      build: ({graph, view, maximumRows}) => {
        const withCanopy = limit === 'canopy';
        const width = withCanopy ? 4096 : 8;
        const height = withCanopy ? Math.floor(maximumRows(8) / width) : 8;
        const grid = makeGPURasterMetadata({width, height, cellSize: 1, rowDirection: 'south'});
        const cellCount = width * height;
        const elevation = makeGPURasterBand(view('float32', cellCount), grid, {
          validity: view('uint32', cellCount)
        });
        const canopyHeight = withCanopy
          ? makeGPURasterBand(view('sint32', cellCount), grid, {
              validity: view('uint32', cellCount),
              noDataValue: 32767,
              scale: 0.5
            })
          : undefined;
        addUrbanSurfaceRecipe(graph, {
          grid,
          elevation,
          canopyHeight,
          footprints: {
            polygons: {
              positions: view('float32x2', 5),
              featureOffsets: view('uint32', 2),
              polygonOffsets: view('uint32', 2),
              ringOffsets: view('uint32', 2)
            },
            heights: view('float32', 1),
            mask: view('uint32', 1),
            heightReference: withCanopy ? 'absolute' : 'ground',
            parameters: view('float32', GPU_POLYGON_RASTERIZATION_PARAMETER_LENGTH),
            crossingCapacity: withCanopy ? 64 : maximumRows(4)
          },
          output: {
            values: view('float32', cellCount),
            validity: view('uint32', cellCount),
            status: {complete: view('uint32', 1), candidateOverflow: view('uint32', 1)}
          }
        });
      }
    })
  ),
  {
    exportName: 'GPUMeanRadiantTemperature',
    name: 'binding-limit directional panels with mask validity and reconstructed irradiance',
    build: ({graph, maximumRows, view}) => {
      const cellCount = maximumRows(96);
      graph.add(
        new GPUMeanRadiantTemperature({
          grid: makeGPURasterMetadata({width: 1, height: cellCount, cellSize: 1}),
          buildingMask: {
            id: 'buildings',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', cellCount)},
            validity: view('uint32', cellCount)
          },
          directionalSurfaces: view('float32x4', 6 * cellCount),
          irradianceSkyViewFactor: view('float32', cellCount),
          sunVisibility: view('float32', cellCount),
          parameters: view('float32', GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH),
          output: {
            temperature: view('float32', cellCount),
            validity: view('uint32', cellCount),
            status: {approximation: view('uint32', 1)}
          }
        })
      );
    }
  },
  ...[
    {
      name: 'maximum candidates and mask words',
      candidateCount: GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT,
      targetCount:
        (32 * GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT) /
        GPU_VIEWSHED_COVERAGE_MAXIMUM_CANDIDATE_COUNT
    },
    {
      name: 'maximum targets and mask words',
      candidateCount:
        (32 * GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT) /
        GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT,
      targetCount: GPU_VIEWSHED_COVERAGE_MAXIMUM_TARGET_COUNT
    }
  ].map(
    ({name, candidateCount, targetCount}): KernelAuditCase => ({
      exportName: 'GPUViewshedCoveragePlacement',
      name,
      build: ({graph, view}) => {
        const maximumSiteCount = GPU_VIEWSHED_COVERAGE_MAXIMUM_SITE_COUNT;
        const selectionCapacity = maximumSiteCount - 1;
        const statusWord = () => view('uint32', 1);
        graph.add(
          new GPUViewshedCoveragePlacement({
            candidateCount,
            targetCount,
            maximumSiteCount,
            maximumIterations: selectionCapacity - 1,
            visibilityMasks: view('uint32', GPU_VIEWSHED_COVERAGE_MAXIMUM_MASK_WORD_COUNT),
            targetWeights: view('float32', targetCount),
            fixedSites: view('uint32', 1),
            costs: view('uint32', candidateCount),
            parameters: view('uint32', GPU_VIEWSHED_COVERAGE_PLACEMENT_PARAMETER_LENGTH),
            output: {
              ids: view('uint32', selectionCapacity),
              marginalGains: view('float32', selectionCapacity),
              coveredWeight: view('float32', 1),
              coverageCounts: view('uint32', targetCount),
              status: {
                count: statusWord(),
                requiredCount: statusWord(),
                overflow: statusWord(),
                complete: statusWord(),
                iterationCount: statusWord(),
                converged: statusWord(),
                iterationLimitReached: statusWord(),
                approximation: statusWord(),
                invalidCount: statusWord()
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'addViewshedCoverageMasksRecipe',
    name: 'maximum candidates and march samples with validity and tolerance',
    build: ({graph, view}) => {
      const side = Math.cbrt(GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_SAMPLES_PER_CANDIDATE);
      const targetCount = side ** 2;
      const candidateCount = GPU_VIEWSHED_COVERAGE_MASK_RECIPE_MAXIMUM_CANDIDATE_COUNT;
      const grid = makeGPURasterMetadata({width: side, height: side});
      addViewshedCoverageMasksRecipe(graph, {
        grid,
        elevation: makeGPURasterBand(view('float32', targetCount), grid, {
          validity: view('uint32', targetCount)
        }),
        candidateParameters: Array.from({length: candidateCount}, () =>
          view('float32', GPU_TERRAIN_VIEWSHED_PARAMETER_LENGTH)
        ),
        toleranceParameters: view('float32', GPU_TERRAIN_VIEWSHED_TOLERANCE_PARAMETER_LENGTH),
        output: {visibilityMasks: view('uint32', candidateCount * Math.ceil(targetCount / 32))}
      });
    }
  },
  ...[
    {
      name: 'terrain and buildings at maximum ray iterations',
      buildings: true,
      maximumIterations: 4096
    },
    {
      name: 'terrain only at default ray iterations',
      buildings: false,
      maximumIterations: undefined
    },
    {name: 'terrain only at zero ray iterations', buildings: false, maximumIterations: 0}
  ].map(
    ({name, buildings, maximumIterations}): KernelAuditCase => ({
      exportName: 'GPUVirtualDepthCamera',
      name,
      build: ({construct, graph, texture, view}) => {
        const grid = makeGPURasterMetadata({width: 8, height: 6});
        const cellCount = grid.width * grid.height;
        const imageWidth = 4;
        const imageHeight = 3;
        const pixelCount = imageWidth * imageHeight;
        const statusWord = () => view('uint32', 1);
        graph.add(
          construct(GPUVirtualDepthCamera, {
            grid,
            imageWidth,
            imageHeight,
            maximumIterations,
            elevation: makeGPURasterBand(view('float32', cellCount), grid, {
              validity: view('uint32', cellCount),
              scale: 2,
              offset: -1
            }),
            buildingHeights: buildings
              ? {
                  id: 'buildings',
                  format: 'float32',
                  storage: {
                    kind: 'texture',
                    view: graph.createTextureView(texture('r32float', grid.width, grid.height))
                  }
                }
              : undefined,
            parameters: view('uint32', GPU_VIRTUAL_DEPTH_CAMERA_PARAMETER_LENGTH),
            output: {
              depth: view('float32', pixelCount),
              incidenceAngle: view('float32', pixelCount),
              validity: view('uint32', pixelCount),
              status: {
                complete: statusWord(),
                converged: statusWord(),
                iterationCount: statusWord(),
                iterationLimitReached: statusWord()
              }
            }
          })
        );
      }
    })
  ),
  ...[
    {name: 'maximum square grid with validity and full mesh capacities', extra: 0},
    {name: 'grid side above the maximum', extra: 1}
  ].map(
    ({name, extra}): KernelAuditCase => ({
      exportName: 'GPUTerrainAdaptiveMesh',
      name,
      build: ({construct, graph, view}) => {
        const side = GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE + extra;
        const grid = makeGPURasterMetadata({width: side, height: side});
        const sampleCount = side ** 2;
        const statusWord = () => view('uint32', 1);
        graph.add(
          construct(GPUTerrainAdaptiveMesh, {
            grid,
            elevation: makeGPURasterBand(view('float32', sampleCount), grid, {
              validity: view('uint32', sampleCount),
              noDataValue: -9999
            }),
            parameters: view('float32', GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH),
            output: {
              vertices: view('float32x3', sampleCount),
              vertexSourceRows: view('uint32', sampleCount),
              triangles: view('uint32x3', 2 * (side - 1) ** 2),
              status: {
                count: statusWord(),
                requiredCount: statusWord(),
                vertexCount: statusWord(),
                requiredVertexCount: statusWord(),
                overflow: statusWord(),
                complete: statusWord(),
                validity: statusWord(),
                approximation: statusWord(),
                invalidCount: statusWord(),
                iterationCount: statusWord()
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUTerrainNoisePropagation',
    name: 'maximum receiver-source pairs and profile budget with calibrated terrain and ground',
    build: ({graph, view}) => {
      const grid = makeGPURasterMetadata({width: 64, height: 64, cellSize: 10});
      const cellCount = grid.width * grid.height;
      const sourceCount = GPU_TERRAIN_NOISE_MAXIMUM_SOURCE_COUNT;
      graph.add(
        new GPUTerrainNoisePropagation({
          grid,
          elevation: makeGPURasterBand(view('float32', cellCount), grid, {
            scale: 0.5,
            validity: view('uint32', cellCount)
          }),
          groundFactor: makeGPURasterBand(view('float32', cellCount), grid, {
            scale: 0.01,
            validity: view('uint32', cellCount)
          }),
          barrierHeight: makeGPURasterBand(view('float32', cellCount), grid, {
            scale: 0.5,
            validity: view('uint32', cellCount)
          }),
          sourcePositions: view('float32x3', sourceCount),
          sourceSoundPowerLevels: view(
            'float32',
            sourceCount * GPU_TERRAIN_NOISE_OCTAVE_BANDS.length
          ),
          parameters: view('float32', GPU_TERRAIN_NOISE_PARAMETER_LENGTH),
          maximumProfileSamples: GPU_TERRAIN_NOISE_MAXIMUM_PROFILE_SAMPLES,
          output: {
            soundPressureLevel: view('float32', cellCount),
            validity: view('uint32', cellCount),
            outOfRange: view('uint32', cellCount),
            status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
          }
        })
      );
    }
  },
  ...(
    [
      {aggregation: 'energetic-sum', diffractionMethod: 'deygout'},
      {aggregation: 'max', diffractionMethod: 'single-knife-edge'}
    ] as const
  ).map(
    ({aggregation, diffractionMethod}): KernelAuditCase => ({
      exportName: 'GPUTerrainRadioCoverage',
      name: `maximum receiver-transmitter pairs and profile budget with ${aggregation} and ${diffractionMethod}`,
      build: ({graph, view}) => {
        const grid = makeGPURasterMetadata({width: 64, height: 64, cellSize: 100});
        const cellCount = grid.width * grid.height;
        const transmitterCount = GPU_TERRAIN_RADIO_MAXIMUM_TRANSMITTER_COUNT;
        graph.add(
          new GPUTerrainRadioCoverage({
            grid,
            elevation: makeGPURasterBand(view('float32', cellCount), grid, {
              scale: 0.5,
              validity: view('uint32', cellCount)
            }),
            transmitterPositions: view('float32x3', transmitterCount),
            transmitterSignals: view('float32x2', transmitterCount),
            parameters: view('float32', GPU_TERRAIN_RADIO_PARAMETER_LENGTH),
            maximumProfileSamples: GPU_TERRAIN_RADIO_MAXIMUM_PROFILE_SAMPLES,
            aggregation,
            diffractionMethod,
            output: {
              receivedPower: view('float32', cellCount),
              bestServerIndex: view('uint32', cellCount),
              lineOfSight: view('uint32', cellCount),
              validity: view('uint32', cellCount),
              status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  ...(['float32', 'unorm16', 'dem'] as const).map(
    (route): KernelAuditCase => ({
      exportName: 'GPUSkyVisibilityDilution',
      name: `maximum satellite and sector counts with ${route} terrain`,
      build: ({graph, view}) => {
        const grid = makeGPURasterMetadata({width: 1024, height: 512, cellSize: 10});
        const cellCount = grid.width * grid.height;
        const directionCount = GPU_TERRAIN_HORIZON_MAXIMUM_DIRECTION_COUNT;
        const horizonLength = cellCount * directionCount;
        const terrain =
          route === 'dem'
            ? ({
                kind: 'dem',
                directionCount,
                horizon: view('float32', horizonLength),
                elevation: makeGPURasterBand(view('float32', cellCount), grid, {
                  scale: 0.5,
                  validity: view('uint32', cellCount)
                }),
                parameters: view('float32', GPU_TERRAIN_HORIZON_PARAMETER_LENGTH),
                maximumRadius: 32
              } as const)
            : ({
                kind: 'horizon',
                directionCount,
                horizonFormat: route,
                horizon:
                  route === 'unorm16'
                    ? view('uint32', horizonLength / 2)
                    : view('float32', horizonLength),
                validity: view('uint32', cellCount)
              } as const);
        graph.add(
          new GPUSkyVisibilityDilution({
            grid,
            terrain,
            satelliteDirections: view('float32x2', GPU_SKY_VISIBILITY_DILUTION_MAXIMUM_SATELLITES),
            parameters: view('float32', GPU_SKY_VISIBILITY_DILUTION_PARAMETER_LENGTH),
            output: {
              visibleSatelliteCount: view('uint32', cellCount),
              dilution: view('float32x4', cellCount),
              validity: view('uint32', cellCount),
              cellFlags: view('uint32', cellCount),
              status: {approximation: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  ...[
    {name: 'maximum grid and MUSCL steps with open boundaries and masked depth'},
    {name: 'grid above the maximum cell count', aboveGridLimit: true},
    {name: 'iteration budget above the maximum', extraIterations: 1}
  ].map(
    ({name, aboveGridLimit, extraIterations = 0}): KernelAuditCase => ({
      exportName: 'GPURasterTracerTransport',
      name,
      build: ({construct, graph, view}) => {
        const side = Math.sqrt(GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT);
        const width = aboveGridLimit ? GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_CELL_COUNT + 1 : side;
        const height = aboveGridLimit ? 1 : side;
        const grid = makeGPURasterMetadata({width, height});
        const cellCount = width * height;
        const statusWord = () => view('uint32', 1);
        const ledgerWord = () => view('float32', 1);
        graph.add(
          construct(GPURasterTracerTransport, {
            grid,
            depth: makeGPURasterBand(view('float32', cellCount), grid, {
              validity: view('uint32', cellCount),
              scale: 0.5,
              noDataValue: -1
            }),
            mass: view('float32', cellCount),
            faceDischargeX: view('float32', (width + 1) * height),
            faceDischargeY: view('float32', width * (height + 1)),
            parameters: view('float32', GPU_RASTER_TRACER_TRANSPORT_PARAMETER_LENGTH),
            maximumIterations: GPU_RASTER_TRACER_TRANSPORT_MAXIMUM_ITERATIONS + extraIterations,
            scheme: 'muscl',
            boundary: 'open',
            carrier: 'continuity',
            output: {
              mass: view('float32', cellCount),
              concentration: view('float32', cellCount),
              validity: view('uint32', cellCount),
              status: {
                validity: statusWord(),
                approximation: statusWord(),
                complete: statusWord(),
                iterationCount: statusWord(),
                converged: statusWord(),
                iterationLimitReached: statusWord(),
                boundViolationCount: statusWord(),
                simulatedTime: ledgerWord(),
                massBalance: {
                  initialMass: ledgerWord(),
                  totalMass: ledgerWord(),
                  inflow: ledgerWord(),
                  outflow: ledgerWord(),
                  reactionLoss: ledgerWord(),
                  residual: ledgerWord()
                }
              }
            }
          })
        );
      }
    })
  ),
  ...(
    [
      {
        name: 'linear gridded stack at both input limits',
        layout: 'gridded',
        interpolation: 'linear',
        knotCount: GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT,
        cellCount:
          GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT / GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT
      },
      {
        name: 'single hold knot at the output plane limit',
        layout: 'scalar',
        interpolation: 'hold',
        knotCount: 1,
        cellCount: GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT
      },
      {
        name: 'timestamps above the maximum knot count',
        layout: 'scalar',
        interpolation: 'hold',
        knotCount: GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT + 1,
        cellCount: 1
      },
      {
        name: 'gridded stack above the maximum value count',
        layout: 'gridded',
        interpolation: 'linear',
        knotCount: 3,
        cellCount: (GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT + 1) / 3
      },
      {
        name: 'grid above the maximum output cell count',
        layout: 'scalar',
        interpolation: 'hold',
        knotCount: 1,
        cellCount: GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT + 1
      }
    ] as const
  ).map(
    ({name, layout, interpolation, knotCount, cellCount}): KernelAuditCase => ({
      exportName: 'GPUForcingSchedule',
      name,
      build: ({construct, graph, view}) => {
        const valueCount = knotCount * (layout === 'scalar' ? 1 : cellCount);
        graph.add(
          construct(GPUForcingSchedule, {
            grid: makeGrid(cellCount),
            temporalContext: {
              encoding: 'float32-relative',
              epoch: 0n,
              unit: 'second',
              axis: {kind: 'irregular'}
            },
            unit: 'm/s',
            layout,
            interpolation,
            timestamps: view('float32', knotCount),
            values: view('float32', valueCount),
            validity: layout === 'gridded' ? view('uint32', valueCount) : undefined,
            parameters: view('float32', GPU_FORCING_SCHEDULE_PARAMETER_LENGTH),
            output: {
              values: view('float32', cellCount),
              validity: view('uint32', cellCount),
              elapsedTime: view('float32', 1),
              status: {complete: view('uint32', 1), invalidCount: view('uint32', 1)}
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPURasterInundationRecord',
    name: 'core binding-limited grid with calibrated masked bands and persistent reset',
    build: ({graph, maximumRows, view}) => {
      const cellCount = maximumRows(24);
      const grid = makeGrid(cellCount);
      const band = (id: string, scale: number) =>
        makeGPURasterBand(view('float32', cellCount), grid, {
          id,
          scale,
          noDataValue: -1,
          validity: view('uint32', cellCount)
        });
      const persistent = <Format extends 'float32' | 'uint32'>(
        id: string,
        format: Format,
        length: number
      ) =>
        graph.createDataView(
          graph.importBuffer({id, byteLength: 4 * length, usage: Buffer.STORAGE}),
          {format, length}
        );
      const output = {
        statistics: persistent('statistics', 'float32', 6 * cellCount),
        steps: persistent('steps', 'uint32', 2 * cellCount),
        validity: persistent('validity', 'uint32', cellCount)
      };
      graph.add(GPURasterInundationRecord.getResetCommandNodes(graph, output));
      graph.add(
        new GPURasterInundationRecord({
          grid,
          depth: band('depth', 0.5),
          velocityMagnitude: band('speed', 0.25),
          parameters: view('uint32', GPU_RASTER_INUNDATION_RECORD_PARAMETER_LENGTH),
          output
        })
      );
    }
  },
  ...(['green-ampt', 'scs-curve-number'] as const).map(
    (method): KernelAuditCase => ({
      exportName: 'GPURasterInfiltration',
      name: `maximum ${method} grid with masked calibrated bands and persistent state`,
      build: ({graph, view}) => {
        const width = 1024;
        const cellCount = GPU_RASTER_INFILTRATION_MAXIMUM_CELL_COUNT;
        const grid = makeGPURasterMetadata({width, height: cellCount / width});
        const band = (id: string, scale: number) =>
          makeGPURasterBand(view('float32', cellCount), grid, {
            id,
            scale,
            noDataValue: -1,
            validity: view('uint32', cellCount)
          });
        const flag = () => view('uint32', 1);
        const eventDepths = graph.createDataView(
          graph.importBuffer({
            id: 'event-depths',
            byteLength: 16 * cellCount,
            usage: Buffer.STORAGE
          }),
          {format: 'float32x4', length: cellCount}
        );
        graph.add(
          new GPURasterInfiltration({
            grid,
            rainfall: band('rainfall', 1e-6),
            model:
              method === 'green-ampt'
                ? {
                    method,
                    hydraulicConductivity: band('conductivity', 1e-6),
                    wettingFrontSuctionHead: band('suction', 0.01),
                    moistureDeficit: band('deficit', 0.01)
                  }
                : {method, curveNumber: band('curve-number', 0.1)},
            parameters: view('float32', GPU_RASTER_INFILTRATION_PARAMETER_LENGTH),
            maximumIterations: GPU_RASTER_INFILTRATION_MAXIMUM_ITERATIONS,
            state: {eventDepths},
            output: {
              infiltrationRate: view('float32', cellCount),
              cumulativeInfiltration: view('float32', cellCount),
              rainfallExcessRate: view('float32', cellCount),
              validity: view('uint32', cellCount),
              status: {
                iterationCount: flag(),
                converged: flag(),
                iterationLimitReached: flag()
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUTerrainHydraulicErosion',
    name: 'maximum geographic grid and open thermal route with validity',
    build: ({graph, view}) => {
      const width = 2048;
      const height = 2048;
      const cellCount = width * height;
      const grid = makeGPURasterMetadata({width, height, cellSize: 0.00002, origin: [7, 58]});
      const persistent = (id: string, length: number) =>
        graph.createDataView(
          graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}),
          {
            format: 'float32',
            length
          }
        );
      const scalar = () => view('float32', 1);
      const flag = () => view('uint32', 1);
      graph.add(
        new GPUTerrainHydraulicErosion({
          grid,
          cellSizeMode: 'geographic',
          boundary: 'open',
          thermalErosion: true,
          stepCount: GPU_TERRAIN_HYDRAULIC_EROSION_MAXIMUM_STEP_COUNT,
          parameters: view('float32', GPU_TERRAIN_HYDRAULIC_EROSION_PARAMETER_LENGTH),
          output: {
            elevation: makeGPURasterBand(persistent('elevation', cellCount), grid, {
              validity: view('uint32', cellCount)
            }),
            waterDepth: persistent('water-depth', cellCount),
            sediment: persistent('sediment', cellCount),
            outflowFlux: persistent('outflow-flux', 4 * cellCount),
            velocity: persistent('velocity', 2 * cellCount),
            status: {
              complete: flag(),
              approximation: flag(),
              iterationCount: flag(),
              validity: flag(),
              massBalanceExceeded: flag(),
              massBalance: {
                initialMaterial: scalar(),
                storedMaterial: scalar(),
                outflow: scalar(),
                residual: scalar()
              }
            }
          }
        })
      );
    }
  },
  ...[
    {name: 'maximum thin grid and masked velocity steps', route: 'velocity'},
    {name: 'maximum thin grid and masked discharge steps', route: 'faceDischarge'},
    {
      name: 'maximum thin grid with sources before advection',
      sourceOrder: 'before-advection' as const
    },
    {
      name: 'maximum thin grid with sources after advection',
      sourceOrder: 'after-advection' as const
    },
    {name: 'grid above the maximum cell count', extraCells: 1},
    {name: 'step count above the maximum', extraSteps: 1}
  ].map(
    ({name, route, sourceOrder, extraCells = 0, extraSteps = 0}): KernelAuditCase => ({
      exportName: 'GPUTerrainSedimentTransport',
      name,
      build: ({construct, graph, view}) => {
        const cellCount = GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_CELL_COUNT + extraCells;
        const grid = makeGPURasterMetadata({width: 1, height: cellCount, cellSize: 1});
        const band = (id: string) =>
          makeGPURasterBand(view('float32', cellCount), grid, {
            id,
            noDataValue: -1,
            validity: view('uint32', cellCount)
          });
        const depth = band('depth');
        const timeStep = view('float32', 1);
        const flag = () => view('uint32', 1);
        const forcing =
          route === 'faceDischarge' || sourceOrder
            ? {
                depth,
                timeStep,
                faceDischarge: view(
                  'float32',
                  getGPUTerrainSurfaceRunoffFaceCount(grid.width, grid.height)
                ),
                ...(sourceOrder
                  ? {
                      waterSources: {
                        sourceOrder,
                        rainfall: view('float32', cellCount),
                        infiltration: view('float32', cellCount),
                        rainfallConcentration: view('float32', cellCount),
                        depthRemainder: view('float32', cellCount),
                        status: {complete: flag(), iterationCount: flag()}
                      }
                    }
                  : {})
              }
            : {depth, timeStep, velocity: view('float32x2', cellCount)};
        const stepCount = GPU_TERRAIN_SEDIMENT_TRANSPORT_MAXIMUM_STEP_COUNT + extraSteps;
        const scalar = () => view('float32', 1);
        graph.add(
          construct(GPUTerrainSedimentTransport, {
            grid,
            elevation: band('bed'),
            sediment: view('float32', cellCount),
            flowSteps: Array.from({length: stepCount}, () => forcing),
            parameters: view('float32', GPU_TERRAIN_SEDIMENT_TRANSPORT_PARAMETER_LENGTH),
            output: {
              elevation: view('float32', cellCount),
              sediment: view('float32', cellCount),
              validity: view('uint32', cellCount),
              status: {
                complete: flag(),
                approximation: flag(),
                validity: flag(),
                stepCount: flag(),
                cflExceeded: flag(),
                massBalanceExceeded: flag(),
                massBalance: {
                  initialMaterial: scalar(),
                  storedMaterial: scalar(),
                  outflow: scalar(),
                  residual: scalar(),
                  ...(sourceOrder
                    ? {rainIn: scalar(), infiltrationLoss: scalar(), bedExchange: scalar()}
                    : {})
                }
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUTerrainStreamPowerErosion',
    name: 'masked geographic grid with multiple fluvial levels and thermal diagnostics',
    build: ({graph, view}) => {
      const width = 17;
      const height = 17;
      const cellCount = width * height;
      const grid = makeGPURasterMetadata({width, height, cellSize: 0.00002, origin: [7, 58]});
      const statusWord = () => view('uint32', 1);
      graph.add(
        new GPUTerrainStreamPowerErosion({
          grid,
          cellSizeMode: 'geographic',
          elevation: makeGPURasterBand(view('float32', cellCount), grid, {
            validity: view('uint32', cellCount)
          }),
          flowDirections: view('uint32', cellCount),
          drainageArea: view('float32', cellCount),
          parameters: view('float32', GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH),
          maximumIterations: 8,
          output: {
            elevation: view('float32', cellCount),
            validity: view('uint32', cellCount),
            status: {
              iterationCount: statusWord(),
              converged: statusWord(),
              iterationLimitReached: statusWord(),
              validity: statusWord(),
              massResidual: view('float32', 1)
            }
          }
        })
      );
    }
  },
  ...[false, true].map(
    (sweptContact): KernelAuditCase => ({
      exportName: 'GPUTerrainRockfallEnsemble',
      name: sweptContact
        ? 'full visitation binding with maximum swept-contact intervals and contact outputs'
        : 'full visitation binding with initial and gated motion samples and all outputs',
      build: ({graph, view}) => {
        const width = 1024;
        const height = 512;
        const cellCount = width * height;
        const realizationCount = 512;
        const scalar = () => view('uint32', 1);
        const motion = () => view('float32x4', 2 * realizationCount);
        // Exercise the analysis declarations without allocating the native DEM and solver.
        graph.add(
          getRockfallCommandNodes(graph, {
            id: 'audit-rockfall',
            width,
            height,
            realizationCount,
            maximumIterations: 1,
            visitationWordsPerCell: Math.ceil(realizationCount / 32),
            parameters: view('float32', ROCKFALL_PARAMETER_PREFIX + 2 * cellCount),
            motion: {
              positions: motion(),
              velocities: motion(),
              angularVelocities: motion(),
              sleepStates: motion()
            },
            physicsStep: {workload: {commandCount: 1}, encode: () => {}},
            ...(sweptContact
              ? {
                  sweptContact: {
                    maximumIterations: 256,
                    output: {
                      positionAndTime: view('float32x4', realizationCount),
                      kineticEnergy: view('float32', realizationCount)
                    }
                  }
                }
              : {}),
            output: {
              reachProbability: view('float32', cellCount),
              maximumKineticEnergy: view('float32', cellCount),
              passageCounts: view('uint32', cellCount),
              stoppingCounts: view('uint32', cellCount),
              validity: view('uint32', cellCount),
              status: {
                complete: scalar(),
                converged: scalar(),
                iterationCount: scalar(),
                iterationLimitReached: scalar(),
                unresolvedCount: scalar(),
                invalidCount: scalar(),
                approximation: scalar()
              }
            }
          })
        );
      }
    })
  ),
  ...([false, true] as const).map(
    (textureMoisture): KernelAuditCase => ({
      exportName: 'GPUVegetationStandModel',
      name: textureMoisture
        ? 'maximum grid, species and annual rounds with sampled moisture'
        : 'maximum grid, species and annual rounds with buffer bands',
      build: context =>
        buildVegetationStand(
          context,
          1024,
          1024,
          GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT,
          GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS,
          textureMoisture
        )
    })
  ),
  {
    exportName: 'GPUVegetationStandModel',
    name: 'grid above the maximum cell count',
    build: context => buildVegetationStand(context, 1025, 1024, 1, 0)
  },
  {
    exportName: 'GPUVegetationStandModel',
    name: 'species count above the maximum',
    build: context =>
      buildVegetationStand(context, 1, 1, GPU_VEGETATION_STAND_MAXIMUM_SPECIES_COUNT + 1, 0)
  },
  {
    exportName: 'GPUVegetationStandModel',
    name: 'iteration budget above the maximum',
    build: context =>
      buildVegetationStand(context, 1, 1, 1, GPU_VEGETATION_STAND_MAXIMUM_ITERATIONS + 1)
  },
  ...(
    [
      {boundary: 'open', timeStepping: 'fixed', stepCount: 2},
      {boundary: 'open', timeStepping: 'adaptive', stepCount: 2},
      {boundary: 'closed', timeStepping: 'adaptive', stepCount: 2},
      {boundary: 'closed', timeStepping: 'adaptive', stepCount: 0}
    ] as const
  ).map(
    ({boundary, timeStepping, stepCount}): KernelAuditCase => ({
      exportName: 'GPUTerrainSurfaceRunoff',
      name: `${boundary}-${timeStepping}-${stepCount}-steps`,
      build: ({graph, view}) => {
        const width = 257;
        const height = 2;
        const cellCount = width * height;
        const grid = makeGPURasterMetadata({width, height});
        const withForcingBands = timeStepping === 'fixed';
        const cellBand = (id: string) => makeGPURasterBand(view('float32', cellCount), grid, {id});
        const persistent = (id: string, length: number) =>
          graph.createDataView(
            graph.importBuffer({id, byteLength: length * 4, usage: Buffer.STORAGE}),
            {
              format: 'float32',
              length
            }
          );
        const scalar = () => view('float32', 1);
        const flag = () => view('uint32', 1);
        graph.add(
          new GPUTerrainSurfaceRunoff({
            grid,
            cellSizeMode: withForcingBands ? 'geographic' : 'uniform',
            elevation: makeGPURasterBand(view('float32', cellCount), grid, {
              id: 'elevation',
              validity: withForcingBands ? view('uint32', cellCount) : undefined
            }),
            rainfall: withForcingBands ? cellBand('rainfall') : undefined,
            roughness: withForcingBands ? cellBand('roughness') : undefined,
            infiltration: withForcingBands ? cellBand('infiltration') : undefined,
            parameters: view('float32', GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH),
            boundary,
            timeStepping,
            stepCount,
            state: {
              depth: persistent('depth', cellCount),
              depthRemainder: persistent('depth-remainder', cellCount),
              faceDischarge: persistent(
                'face-discharge',
                getGPUTerrainSurfaceRunoffFaceCount(width, height)
              ),
              maximumDepth: persistent('maximum-depth', cellCount)
            },
            output: {
              velocityMagnitude: view('float32', cellCount),
              validity: view('uint32', cellCount),
              status: {
                complete: flag(),
                approximation: flag(),
                iterationCount: flag(),
                validity: flag(),
                cflExceeded: flag(),
                simulatedTime: scalar(),
                lastTimeStep: scalar(),
                massBalance: {
                  initialStorage: scalar(),
                  rainIn: scalar(),
                  infiltrationLoss: scalar(),
                  outflow: scalar(),
                  stored: scalar(),
                  residual: scalar()
                }
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUEnsembleCMAESBatch',
    name: 'terrain runoff with four observation objectives',
    build: context => {
      const allocate = getRunoffAuditAllocator(context);
      const level = makeRunoffLevelFixture(allocate, 'calibration', false, [1, 2, 3, 4]);
      const forcing = makeForcingFixture(allocate);
      const observedVolume = allocate('observed-volume', 'float32', 4);
      context.graph.add(
        context.construct(GPUEnsembleCMAESBatch, {
          parameterCount: 1,
          populationSize: 2,
          maximumModelCommandNodes: 1024,
          parameters: allocate('population', 'float32', 2),
          seed: allocate('batch-seed', 'uint32', 1),
          scores: allocate('scores', 'float32', 2),
          addModelNodes: createGPUTerrainRunoffCMAESModel(() => ({level, forcing, observedVolume}))
        })
      );
    }
  },
  ...(
    [
      {
        name: 'multilevel runoff with maximum pilot and production paths',
        method: 'multilevel',
        pilotCount: 8,
        productionCount: 8,
        steps: [1]
      },
      {
        name: 'control-variate runoff with maximum observations',
        method: 'control-variate',
        pilotCount: 4,
        productionCount: 2,
        steps: [1, 2, 3, 4]
      },
      {
        name: 'runoff observations above the maximum',
        method: 'multilevel',
        pilotCount: 2,
        productionCount: 2,
        steps: [1, 2, 3, 4, 5]
      },
      {
        name: 'runoff production capacity above the maximum',
        method: 'multilevel',
        pilotCount: 8,
        productionCount: 9,
        steps: [1]
      }
    ] as const
  ).map(
    ({name, method, pilotCount, productionCount, steps}): KernelAuditCase => ({
      exportName: 'GPUTerrainRunoffMultilevelMonteCarlo',
      name,
      build: context => {
        const props = makeRunoffMonteCarloAuditProps(
          context,
          method,
          pilotCount,
          productionCount,
          steps
        );
        context.graph.add(context.construct(GPUTerrainRunoffMultilevelMonteCarlo, props));
      }
    })
  ),
  {
    exportName: 'GPUTerrainRunoffMultilevelMonteCarlo',
    name: 'runoff paths above the shared command limit',
    build: context => {
      const allocate = getRunoffAuditAllocator(context);
      const props = makeMonteCarloFixture(allocate);
      // A 17 × 17 fine level needs one more reduction node than the one-cell coarse level.
      const coarse = makeRunoffLevelFixture(allocate, 'budget-coarse', false, [16, 32], {
        cellSize: 17,
        timeStep: 0.375
      });
      const fine = makeRunoffLevelFixture(allocate, 'budget-fine', true, [48, 96], {
        width: 17,
        height: 17
      });
      const atLimit = context.construct(GPUTerrainRunoffMultilevelMonteCarlo, {
        ...props,
        coarse,
        fine
      });
      if (atLimit.estimatedCommandNodeCount !== 32_768) {
        throw new Error(
          `Expected the shared command limit, got ${atLimit.estimatedCommandNodeCount}`
        );
      }
      context.construct(GPUTerrainRunoffMultilevelMonteCarlo, {
        ...props,
        coarse: {
          ...coarse,
          observations: [coarse.observations[0], {...coarse.observations[1], stepCount: 33}]
        },
        fine: {
          ...fine,
          observations: [fine.observations[0], {...fine.observations[1], stepCount: 99}]
        }
      });
    }
  },
  ...[false, true].map(
    (aboveWorldLimit): KernelAuditCase => ({
      exportName: 'GPUTerrainRunoffEnsemble',
      name: aboveWorldLimit
        ? 'runoff worlds above the maximum'
        : 'adaptive shallow-water worlds with all native and fold outputs',
      build: context => {
        const {graph} = context;
        const allocate: RunoffEnsembleTestAllocate = (name, format, length) =>
          graph.createDataView(
            graph.importBuffer({
              id: name,
              usage: Buffer.STORAGE,
              byteLength: length * (format === 'float32x2' ? 8 : 4)
            }),
            {format, length}
          );
        const worlds = WORLD_FIXTURES.map((fixture, index) =>
          createShallowWaterWorld(allocate, FIXTURE_GRID, `audit-world-${index}`, fixture)
        );
        const ensemble = context.construct(GPUTerrainRunoffEnsemble, {
          solver: 'shallow-water',
          grid: FIXTURE_GRID,
          elevation: createRunoffTerrain(allocate),
          timeStepping: 'adaptive',
          stepCount: 1,
          ...createRunoffSummary(allocate),
          // World count is checked before the per-world storage identities.
          worlds: aboveWorldLimit
            ? Array.from(
                {length: GPU_TERRAIN_RUNOFF_ENSEMBLE_MAXIMUM_WORLD_COUNT + 1},
                () => worlds[0]
              )
            : worlds
        });
        for (const node of ensemble.getCommandNodes(graph)) {
          // The nested model compiles on the declaring device, outside the shader recorder.
          // Keep its resource declaration. The native shallow-water cases audit its solver kernels.
          graph.add(
            node.type === 'copy' && node.id === 'terrain-runoff-ensemble-forward'
              ? {...node, compile: () => ({encode: () => undefined})}
              : node
          );
        }
        // Record the ensemble-specific parameter preparation normally inside the nested model.
        const packed = packRunoffWorldSettings(WORLD_FIXTURES[0].settings, FIXTURE_GRID);
        const geometryWords = new Uint32Array(packed.buffer, packed.byteOffset, 4);
        graph.add(
          prepareRunoffEnsembleParameters(
            graph,
            'audit-ensemble-parameters',
            worlds[0].parameters,
            geometryWords
          ).prepare
        );
      }
    })
  ),
  ...(
    [
      {boundary: 'open', timeStepping: 'adaptive', stepCount: 2},
      {boundary: 'closed', timeStepping: 'fixed', stepCount: 2},
      {boundary: 'closed', timeStepping: 'adaptive', stepCount: 0}
    ] as const
  ).map(
    (options): KernelAuditCase => ({
      exportName: 'GPUTerrainShallowWaterRunoff',
      name: `${options.boundary}-${options.timeStepping}-${options.stepCount}-steps`,
      build: context => buildShallowWaterRunoff(context, options)
    })
  ),
  {
    exportName: 'GPUTerrainShallowWaterRunoff',
    name: 'predicted cell edges above the device binding limit',
    build: context => {
      Object.assign(context.device.limits, {maxStorageBufferBindingSize: 32768});
      buildShallowWaterRunoff(context, {boundary: 'open', timeStepping: 'adaptive', stepCount: 2});
    }
  },
  {
    exportName: 'GPUTerrainBreach',
    name: 'burn-and-breach-binding-limit',
    build: ({graph, view, maximumRows}) => {
      const count = maximumRows(24);
      graph.add(
        new GPUTerrainBreach({
          grid: makeGrid(count),
          elevation: view('float32', count),
          pitCells: view('uint32', 1),
          maximumSteps: 2,
          maximumCutDepth: 100,
          elevationDecrement: 0.5,
          burnDepth: view('float32', count),
          output: {
            elevation: view('float32', count),
            cutDepth: view('float32', count),
            modificationMask: view('uint32', count),
            pathCells: view('uint32', 3),
            pathLengths: view('uint32', 1),
            pitStatus: view('uint32', 1),
            unresolvedCount: view('uint32', 1)
          }
        })
      );
    }
  },
  ...(
    [
      'transport',
      'expected-distance',
      'minimum-distance',
      'maximum-distance',
      'fractional-catchment'
    ] as const
  ).map(
    mode =>
      ({
        exportName: 'GPUTerrainBranchingFlow',
        name: `${mode}-edge-lengths-binding-limit`,
        build: ({graph, view, maximumRows}) => {
          const count = maximumRows(32);
          graph.add(
            new GPUTerrainBranchingFlow({
              grid: makeGrid(count),
              fractions: view('float32', count * 8),
              values: view('float32', count),
              edgeLengths: view('float32', count * 8),
              mode,
              maximumIterations: 2,
              output: {
                values: view('float32', count),
                status: view('uint32', count),
                unresolvedCount: view('uint32', 1)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['d-infinity', 'mfd-freeman', 'mfd-quinn'] as const).map(
    routing =>
      ({
        exportName: 'GPUTerrainFlowFractions',
        name: `${routing}-ground-lengths-binding-limit`,
        build: ({graph, view, maximumRows}) => {
          const count = maximumRows(32);
          graph.add(
            new GPUTerrainFlowFractions({
              grid: makeGrid(count),
              elevation: view('float32', count),
              flowDirections: view('uint32', count),
              parameters: view('float32', 8),
              routing,
              cellSizeMode: 'geographic',
              output: {
                fractions: view('float32', count * 8),
                edgeLengths: view('float32', count * 8)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  {
    exportName: 'GPUTerrainDepressionHierarchy',
    name: 'all-node-stage-outputs-binding-limit',
    build: ({graph, view, maximumRows}) => {
      // Parallel activation has nine reconstruction nodes per cell and two uint32 child slots
      // per node: its 72-byte-per-cell scratch binding limits this case before the outputs do.
      const count = maximumRows(72);
      graph.add(
        new GPUTerrainDepressionHierarchy({
          grid: makeGrid(count),
          elevation: view('float32', count),
          outlets: view('uint32', count),
          stages: view('float32', 2),
          nodeCapacity: count,
          output: {
            nodes: view('uint32', count * 4),
            levels: view('float32', count * 2),
            cellNodes: view('uint32', count),
            curves: view('float32', count * 4),
            status: {
              count: view('uint32', 1),
              requiredCount: view('uint32', 1),
              overflow: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUTerrainCatchmentSummary',
    name: 'profiles-hypsometry-binding-limit',
    build: ({graph, view, maximumRows}) => {
      const count = maximumRows(16);
      graph.add(
        new GPUTerrainCatchmentSummary({
          grid: makeGrid(count),
          elevation: view('float32', count),
          basinIds: view('uint32', count),
          basinCount: 2,
          streams: view('uint32', count),
          flowDirections: view('uint32', count),
          histogramBins: 4,
          maximumSteps: 2,
          output: {
            statistics: view('float32', 12),
            hypsometry: view('float32', 8),
            profiles: view('float32', count * 3),
            profileStatus: view('uint32', count)
          }
        })
      );
    }
  },
  ...([0, 2] as const).map(
    correlationLength =>
      ({
        exportName: 'GPUTerrainDEMCoregistration',
        name: `correlation-${correlationLength}-binding-limit`,
        build: ({graph, view, maximumRows}) => {
          const count =
            correlationLength === 0
              ? maximumRows(8)
              : Math.min(maximumRows(8), MAXIMUM_COREGISTRATION_CORRELATED_CELL_COUNT);
          graph.add(
            new GPUTerrainDEMCoregistration({
              grid: makeGrid(count),
              reference: view('float32', count),
              moving: view('float32', count),
              stableMask: view('uint32', count),
              differenceVariance: view('float32', count),
              correlationLength,
              output: {
                fit: view('float32', 4),
                differences: view('float32', count * 2),
                validity: view('uint32', count),
                volume: view('float32', 3)
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...(['horizontal', 'nuth-kaab', 'tilt'] as const).map(
    model =>
      ({
        exportName: 'GPUTerrainDEMCoregistration',
        name: `registration-${model}-all-ports`,
        build: ({graph, view}) => {
          const width = model === 'nuth-kaab' ? 17 : 7;
          const height = width;
          const count = width * height;
          graph.add(
            new GPUTerrainDEMCoregistration({
              grid: {
                width,
                height,
                affine: [2, 1, 1024, -1, -3, -2048],
                pixelInterpretation: 'area'
              },
              reference: view('float32', count),
              moving: view('float32', count),
              validity: view('uint32', count),
              stableMask: view('uint32', count),
              differenceVariance: view('float32', count),
              correlationLength: model === 'horizontal' ? 2 : 0,
              registration: {
                model,
                ...(model === 'nuth-kaab' ? {maximumIterations: 3} : {}),
                ...(model === 'tilt' ? {} : {parameters: view('float32', 1)})
              },
              output: {
                fit: view('float32', 4),
                differences: view('float32', count * 2),
                validity: view('uint32', count),
                volume: view('float32', 3),
                transform: view('float32', 5),
                status: {
                  validity: view('uint32', 1),
                  converged: view('uint32', 1),
                  iterationCount: view('uint32', 1),
                  iterationLimitReached: view('uint32', 1),
                  complete: view('uint32', 1),
                  approximation: view('uint32', 1)
                }
              }
            })
          );
        }
      }) satisfies KernelAuditCase
  ),
  ...[
    {name: 'geographic grid at the maximum with both epoch masks', extraCells: 0},
    {name: 'grid above the maximum cell count', extraCells: 1},
    {
      name: 'calibrated uint32 before epoch with native nodata and both masks',
      extraCells: 0,
      calibrateBefore: true
    }
  ].map(
    ({name, extraCells, calibrateBefore}): KernelAuditCase => ({
      exportName: 'GPUTerrainDEMDifference',
      name,
      build: ({construct, graph, view}) => {
        const cellCount = GPU_TERRAIN_DEM_DIFFERENCE_MAXIMUM_CELL_COUNT + extraCells;
        const width = extraCells === 0 ? 4096 : cellCount;
        const epoch = (id: string) => ({
          id,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: view('float32', cellCount)},
          validity: view('uint32', cellCount)
        });
        graph.add(
          construct(GPUTerrainDEMDifference, {
            grid: {
              width,
              height: cellCount / width,
              affine: [1 / 65536, 0, 0, 0, -1 / 4096, 47],
              pixelInterpretation: 'point',
              coordinateReferenceSystem: {authority: 'EPSG:4326'}
            },
            cellSizeMode: 'geographic',
            before: calibrateBefore
              ? {
                  id: 'before',
                  format: 'uint32' as const,
                  storage: {kind: 'buffer' as const, values: view('uint32', cellCount)},
                  validity: view('uint32', cellCount),
                  scale: 0.5,
                  offset: -100,
                  noDataValue: 65535
                }
              : epoch('before'),
            after: epoch('after'),
            coverage: view('float32', cellCount),
            parameters: view('float32', GPU_TERRAIN_DEM_DIFFERENCE_PARAMETER_LENGTH),
            output: {
              volume: view('float32', 3),
              validity: view('uint32', 1),
              status: {
                invalidCount: view('uint32', 1),
                complete: view('uint32', 1),
                approximation: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  ...(['d8', 'branching'] as const).map(
    routing =>
      ({
        exportName: 'GPUTerrainTiledFlow',
        name: `${routing}-resident-dag-binding-limit`,
        build: ({graph, view, maximumRows}) => {
          const count = maximumRows(32);
          graph.add(
            new GPUTerrainTiledFlow({
              grid: makeGrid(count),
              routing,
              maximumIterations: 2,
              tiles: [
                {
                  column: 0,
                  row: 0,
                  width: count,
                  height: 1,
                  owned: [0, 0, count, 1],
                  flowDirections: view('uint32', count),
                  ...(routing === 'branching' ? {fractions: view('float32', count * 8)} : {}),
                  runoff: view('float32', count),
                  streams: view('uint32', count),
                  output: {
                    accumulation: view('float32', count),
                    status: view('uint32', count),
                    reachIds: view('uint32', count)
                  }
                }
              ]
            })
          );
        }
      }) satisfies KernelAuditCase
  )
];
