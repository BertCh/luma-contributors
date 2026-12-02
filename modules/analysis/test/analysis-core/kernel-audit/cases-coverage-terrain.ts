// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  getGPUTerrainSurfaceRunoffFaceCount,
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
  GPU_TERRAIN_STREAM_POWER_EROSION_PARAMETER_LENGTH,
  GPU_TERRAIN_SURFACE_RUNOFF_PARAMETER_LENGTH,
  GPU_TERRAIN_ADAPTIVE_MESH_MAXIMUM_GRID_SIZE,
  GPU_TERRAIN_ADAPTIVE_MESH_PARAMETER_LENGTH,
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
  GPUTerrainHydraulicErosion,
  GPUTerrainNoisePropagation,
  GPUTerrainRadioCoverage,
  GPUTerrainStreamPowerErosion,
  GPUTerrainSurfaceRunoff,
  GPUTerrainTiledFlow
} from '../../../src/gpu-terrain/index';
import {makeGPURasterBand, makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import type {KernelAuditCase} from './kernel-audit-context';

/** Documented correlated-grid cap: the next cell exceeds a core covariance-plane binding. */
const MAXIMUM_COREGISTRATION_CORRELATED_CELL_COUNT = 92672;

const makeGrid = (width: number) => ({
  width,
  height: 1,
  affine: [1, 0, 0, 0, 1, 0] as const,
  pixelInterpretation: 'area' as const
});

/** Every optional output and routing variant, with resident buffers at their binding-limited capacities. */
export const COVERAGE_TERRAIN_CASES: KernelAuditCase[] = [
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
