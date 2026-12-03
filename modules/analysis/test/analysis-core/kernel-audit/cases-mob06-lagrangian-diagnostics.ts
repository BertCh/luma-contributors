// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS,
  GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS,
  GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH,
  GPUFiniteSizeLyapunovExponent
} from '../../../src/gpu-spatial-analysis/finite-size-lyapunov/index';
import {
  GPUFiniteTimeLyapunovExponent,
  GPUScalarFieldRidges,
  GPULagrangianFlowMap
} from '../../../src/raster-analysis/lagrangian-diagnostics/index';
import {
  GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS,
  GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT,
  GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH,
  GPULagrangianVortexBoundaries
} from '../../../src/raster-analysis/lagrangian-vortex/index';
import {
  GPUParticleFootprint,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS,
  GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS,
  GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH
} from '../../../src/raster-analysis/particle-footprint/index';
import {
  GPUResidenceTime,
  GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
  GPU_RESIDENCE_TIME_PARAMETER_LENGTH
} from '../../../src/raster-analysis/residence-time/index';
import {
  GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS,
  GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH,
  GPUVariationalHyperbolicLCS
} from '../../../src/raster-analysis/variational-lcs/index';
import type {KernelAuditCase} from './kernel-audit-context';

const FIELD_SIDE = 2048;

/** Kernel-audit cases for Lagrangian flow maps, vortex diagnostics, residence, FTLE and FSLE. */
export const MOB06_LAGRANGIAN_DIAGNOSTICS_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPULagrangianFlowMap',
    name: 'regions, connectivity classes and residence at the maximum step count',
    build: ({graph, view, maximumRows}) => {
      const seedCount = maximumRows(16);
      graph.add(
        new GPULagrangianFlowMap({
          seeds: view('float32x2', seedCount),
          velocitiesStart: view('float32x2', FIELD_SIDE * FIELD_SIDE),
          velocitiesEnd: view('float32x2', FIELD_SIDE * FIELD_SIDE),
          fieldWidth: FIELD_SIDE,
          fieldHeight: FIELD_SIDE,
          stepCount: 8192,
          parameters: view('float32', 8),
          regions: view('uint32', FIELD_SIDE * FIELD_SIDE),
          output: {
            positions: view('float32x2', seedCount),
            validity: view('uint32', seedCount),
            regionClasses: view('uint32', 2 * seedCount),
            residenceTimes: view('float32', seedCount)
          }
        })
      );
    }
  },
  {
    exportName: 'GPULagrangianFlowMap',
    name: 'geographic positions with all diagnostics',
    build: ({graph, view}) =>
      graph.add(
        new GPULagrangianFlowMap({
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'},
          seeds: view('float32x2', 4096),
          velocitiesStart: view('float32x2', 64 * 64),
          velocitiesEnd: view('float32x2', 64 * 64),
          fieldWidth: 64,
          fieldHeight: 64,
          stepCount: 100,
          parameters: view('float32', 8),
          regions: view('uint32', 64 * 64),
          output: {
            positions: view('float32x2', 4096),
            validity: view('uint32', 4096),
            regionClasses: view('uint32', 8192),
            residenceTimes: view('float32', 4096)
          }
        })
      )
  },
  ...[
    {name: 'calibrated snapshots at core stack capacity', side: FIELD_SIDE, sliceCount: 2},
    {
      name: 'maximum number of snapshots with centre compaction',
      side: 8,
      sliceCount: GPU_LAGRANGIAN_VORTEX_MAXIMUM_SLICE_COUNT
    }
  ].map(
    ({name, side, sliceCount}): KernelAuditCase => ({
      exportName: 'GPULagrangianVortexBoundaries',
      name,
      build: ({graph, view}) => {
        const cellCount = side * side;
        const makeBand = (id: string) => ({
          id,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: view('float32', cellCount)},
          validity: view('uint32', cellCount),
          scale: 0.5,
          offset: 1
        });
        graph.add(
          new GPULagrangianVortexBoundaries({
            grid: {
              width: side,
              height: side,
              affine: [1, 0, 0, 0, -1, side],
              pixelInterpretation: 'area'
            },
            slices: Array.from({length: sliceCount}, (_, index) => ({
              u: makeBand(`east-${index}`),
              v: makeBand(`north-${index}`)
            })),
            temporalContext: {
              epoch: 0n,
              unit: 'second',
              encoding: 'float32-relative',
              axis: {kind: 'regular', step: 1}
            },
            maximumIterations: GPU_LAGRANGIAN_VORTEX_MAXIMUM_ITERATIONS,
            parameters: view('float32', GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH),
            output: {
              lavd: view('float32', cellCount),
              ivd: view('float32', cellCount),
              validity: view('uint32', cellCount),
              ivdValidity: view('uint32', cellCount),
              meanVorticity: view('float32', sliceCount),
              status: {
                approximation: view('uint32', 1),
                converged: view('uint32', 1),
                iterationCount: view('uint32', 1),
                iterationLimitReached: view('uint32', 1)
              },
              centres: {
                ids: view('uint32', cellCount),
                status: {
                  count: view('uint32', 1),
                  requiredCount: view('uint32', 1),
                  overflow: view('uint32', 1)
                }
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUResidenceTime',
    name: 'two masked velocity slices, source attribution and scalar approximation at core scratch capacity',
    build: ({graph, view, maximumRows}) => {
      const width = FIELD_SIDE;
      const height = Math.floor(maximumRows(16) / width);
      const count = width * height;
      graph.add(
        new GPUResidenceTime({
          grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
          temporalContext: {
            epoch: 0n,
            unit: 'second',
            encoding: 'float32-relative',
            axis: {kind: 'irregular'}
          },
          mask: {
            id: 'roi',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', count)},
            validity: view('uint32', count),
            noDataValue: 2
          },
          velocitiesStart: {
            values: view('float32x2', count),
            validity: view('uint32', count)
          },
          velocitiesEnd: {
            values: view('float32x2', count),
            validity: view('uint32', count)
          },
          sourceRegions: {
            id: 'sources',
            format: 'uint32',
            storage: {kind: 'buffer', values: view('uint32', count)},
            validity: view('uint32', count),
            noDataValue: 99
          },
          maximumIterations: GPU_RESIDENCE_TIME_MAXIMUM_ITERATIONS,
          parameters: view('float32', GPU_RESIDENCE_TIME_PARAMETER_LENGTH),
          output: {
            residenceTime: view('float32', count),
            exposureTime: view('float32', count),
            validity: view('uint32', count),
            censored: view('uint32', count),
            traversalLimitReached: view('uint32', count),
            originRegionId: view('uint32', count),
            status: {
              iterationCount: view('uint32', count),
              iterationLimitReached: view('uint32', count),
              approximation: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  ...[
    {
      name: 'masked releases and calibrated slices at maximum visit and arrival storage',
      releaseKind: 'mask',
      width: FIELD_SIDE,
      height: 4096,
      sliceCount: 2,
      maximumSteps: 256,
      particleCount: GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS / 257
    },
    {
      name: 'explicit releases at maximum grid axis and step budget',
      releaseKind: 'cells',
      width: GPU_PARTICLE_FOOTPRINT_MAXIMUM_GRID_AXIS,
      height: 1,
      sliceCount: 1,
      maximumSteps: GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS,
      particleCount: Math.floor(
        GPU_PARTICLE_FOOTPRINT_MAXIMUM_VISITS / (GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS + 1)
      )
    },
    {
      name: 'explicit releases with maximum slice count',
      releaseKind: 'cells',
      width: 512,
      height: 512,
      sliceCount: GPU_PARTICLE_FOOTPRINT_MAXIMUM_SLICES,
      maximumSteps: GPU_PARTICLE_FOOTPRINT_MAXIMUM_STEPS,
      particleCount: 4096
    }
  ].map(
    ({
      name,
      releaseKind,
      width,
      height,
      sliceCount,
      maximumSteps,
      particleCount
    }): KernelAuditCase => ({
      exportName: 'GPUParticleFootprint',
      name,
      build: ({graph, view}) => {
        const cellCount = width * height;
        const makeBand = (id: string) => ({
          id,
          format: 'float32' as const,
          storage: {kind: 'buffer' as const, values: view('float32', cellCount)},
          validity: view('uint32', cellCount),
          scale: 0.5,
          offset: 1,
          noDataValue: -9999
        });
        graph.add(
          new GPUParticleFootprint({
            grid: {width, height, affine: [1, 0, 0, 0, -1, height], pixelInterpretation: 'area'},
            temporalContext: {
              epoch: 0n,
              unit: 'second',
              encoding: 'float32-relative',
              axis: {kind: 'regular', step: 1}
            },
            velocitySlices: Array.from({length: sliceCount}, (_, index) => ({
              horizontal: makeBand(`east-${index}`),
              vertical: makeBand(`north-${index}`)
            })),
            release:
              releaseKind === 'mask'
                ? {kind: 'mask', mask: view('uint32', cellCount), particleCount}
                : {kind: 'cells', receptorCells: view('uint32', particleCount)},
            maximumSteps,
            parameters: view('float32', GPU_PARTICLE_FOOTPRINT_PARAMETER_LENGTH),
            output: {
              dwellTime: view('float32', cellCount),
              visitDensity: view('float32', cellCount),
              sensitivity: view('float32', cellCount),
              firstArrivalTime: view('float32', cellCount),
              status: {
                particleCount: view('uint32', 1),
                escapedCount: view('uint32', 1),
                invalidCount: view('uint32', 1),
                stepCount: view('uint32', 1),
                unresolvedCount: view('uint32', 1),
                complete: view('uint32', 1),
                approximation: view('uint32', 1)
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUFiniteTimeLyapunovExponent',
    name: 'largest geographic seed grid with explicit validity',
    build: ({graph, view}) =>
      graph.add(
        new GPUFiniteTimeLyapunovExponent({
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'},
          validity: view('uint32', FIELD_SIDE * FIELD_SIDE),
          positions: view('float32x2', FIELD_SIDE * FIELD_SIDE),
          seedWidth: FIELD_SIDE,
          seedHeight: FIELD_SIDE,
          parameters: view('float32', 4),
          output: {
            ftle: view('float32', FIELD_SIDE * FIELD_SIDE),
            validity: view('uint32', FIELD_SIDE * FIELD_SIDE)
          }
        })
      )
  },
  ...[
    {
      name: 'maximum iteration budget with masked inputs and complete status',
      seedCount: 2,
      extraIterations: 0,
      rankCurves: false
    },
    {
      name: 'maximum ranked seed and vertex capacities with masked inputs',
      seedCount: 128,
      extraIterations: 0,
      rankCurves: true
    },
    {
      name: 'diagnostics with no seeds or line capacity',
      seedCount: 0,
      extraIterations: 0,
      rankCurves: false
    },
    {
      name: 'iteration budget above the maximum',
      seedCount: 2,
      extraIterations: 1,
      rankCurves: false
    }
  ].map(
    ({name, seedCount, extraIterations, rankCurves}): KernelAuditCase => ({
      exportName: 'GPUVariationalHyperbolicLCS',
      name,
      build: ({graph, view, construct}) => {
        const statusWord = () => view('uint32', 1);
        const maximumIterations =
          GPU_VARIATIONAL_HYPERBOLIC_LCS_MAXIMUM_ITERATIONS + extraIterations;
        const vertexCapacity = seedCount * (2 * maximumIterations + 1);
        graph.add(
          construct(GPUVariationalHyperbolicLCS, {
            grid: {
              width: 9,
              height: 9,
              affine: [1, 0, -4.5, 0, -1, 4.5],
              pixelInterpretation: 'area'
            },
            positions: view('float32x2', 81),
            validity: view('uint32', 81),
            seeds: view('float32x2', seedCount),
            parameters: view('float32', GPU_VARIATIONAL_HYPERBOLIC_LCS_PARAMETER_LENGTH),
            maximumIterations,
            ...(rankCurves
              ? {
                  ranking: {
                    parameters: view('float32', 1),
                    output: {
                      positions: view('float32x2', vertexCapacity),
                      offsets: view('uint32', seedCount + 1),
                      sourceFeatureRows: view('uint32', seedCount),
                      scores: view('float32', seedCount),
                      status: {
                        count: statusWord(),
                        requiredCount: statusWord(),
                        vertexCount: statusWord(),
                        requiredVertexCount: statusWord(),
                        overflow: statusWord(),
                        complete: statusWord(),
                        validity: statusWord(),
                        approximation: statusWord(),
                        iterationLimitReached: statusWord(),
                        unresolvedCount: statusWord()
                      }
                    }
                  }
                }
              : {}),
            output: {
              eigenvalues: view('float32x2', 81),
              eigenvectors: view('float32x4', 81),
              conditionMask: view('uint32', 81),
              validity: view('uint32', 81),
              lines: {
                positions: view('float32x2', vertexCapacity),
                offsets: view('uint32', seedCount + 1),
                sourceFeatureRows: view('uint32', seedCount)
              },
              status: {
                count: statusWord(),
                requiredCount: statusWord(),
                overflow: statusWord(),
                vertexCount: statusWord(),
                requiredVertexCount: statusWord(),
                iterationCount: statusWord(),
                iterationLimitReached: statusWord(),
                converged: statusWord(),
                approximation: statusWord(),
                validity: statusWord(),
                complete: statusWord(),
                unresolvedCount: statusWord()
              }
            }
          })
        );
      }
    })
  ),
  {
    exportName: 'GPUFiniteSizeLyapunovExponent',
    name: 'steady velocity with no validity binding',
    build: ({graph, view}) =>
      graph.add(
        new GPUFiniteSizeLyapunovExponent({
          fieldWidth: 96,
          fieldHeight: 48,
          maximumSteps: 96,
          seeds: view('float32x2', 3),
          velocitiesStart: view('float32x2', 96 * 48),
          parameters: view('float32', GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH),
          output: {fsle: view('float32', 3), status: view('uint32', 3)}
        })
      )
  },
  {
    exportName: 'GPUFiniteSizeLyapunovExponent',
    name: 'two masked velocity snapshots and seed outputs at core binding capacity',
    build: ({graph, view}) => {
      const width = 4096;
      const rowCount = GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_ROWS;
      graph.add(
        new GPUFiniteSizeLyapunovExponent({
          fieldWidth: width,
          fieldHeight: rowCount / width,
          maximumSteps: GPU_FINITE_SIZE_LYAPUNOV_MAXIMUM_STEPS,
          seeds: view('float32x2', rowCount),
          velocitiesStart: view('float32x2', rowCount),
          velocitiesEnd: view('float32x2', rowCount),
          validityStart: view('uint32', rowCount),
          validityEnd: view('uint32', rowCount),
          parameters: view('float32', GPU_FINITE_SIZE_LYAPUNOV_PARAMETER_LENGTH),
          output: {fsle: view('float32', rowCount), status: view('uint32', rowCount)}
        })
      );
    }
  },
  {
    exportName: 'GPUScalarFieldRidges',
    name: 'largest binding-sized geographic field, missing slots and strength',
    build: ({graph, view, maximumRows}) => {
      const width = 8192;
      const height = Math.floor(maximumRows(4) / width);
      const count = width * height;
      graph.add(
        new GPUScalarFieldRidges({
          input: {
            id: 'density',
            format: 'float32',
            storage: {kind: 'buffer', values: view('float32', count)},
            validity: view('uint32', count)
          },
          grid: {width, height, affine: [0.01, 0, 0, 0, -0.01, 45], pixelInterpretation: 'area'},
          cellSizeMode: 'geographic',
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'},
          parameters: view('float32', 8),
          output: {
            ridges: view('uint32', count),
            validity: view('uint32', count),
            strength: view('float32', count)
          }
        })
      );
    }
  }
];
