// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE,
  GPU_SINKHORN_DIVERGENCE_MAXIMUM_ITERATIONS,
  GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH,
  GPUPointCloudSinkhorn,
  GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS,
  GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT,
  GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH,
  GPU_SPACE_TIME_HAWKES_MAXIMUM_ITERATIONS,
  GPU_SPACE_TIME_HAWKES_MAXIMUM_PARENTS,
  GPU_SPACE_TIME_HAWKES_PARAMETER_LENGTH,
  GPUSinkhornDivergence,
  GPUSpaceTimeHawkes,
  GPUTransportMorph,
  GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT,
  GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT,
  GPU_TRANSPORT_MORPH_PARAMETER_LENGTH,
  GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '../../../src/raster-analysis/raster-grid/index';
import {makeMorphOutput} from '../../gpu-spatial-analysis/transport-morph/transport-morph-test-views';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

/** Largest event count: counts are exact float32 integers up to 2^24, and the event table is 16 bytes per row. */
const MAXIMUM_HAWKES_ROWS = 8388608;

function addPointCloudSinkhorn(
  {graph, view, construct}: KernelAuditContext,
  sourceCount: number,
  targetCount: number,
  maximumIterations: number
): void {
  graph.add(
    construct(GPUPointCloudSinkhorn, {
      sourcePositions: view('float32x2', sourceCount),
      targetPositions: view('float32x2', targetCount),
      sourceMass: view('float32', sourceCount),
      targetMass: view('float32', targetCount),
      parameters: view('float32', GPU_POINT_CLOUD_SINKHORN_PARAMETER_LENGTH),
      maximumIterations,
      output: {
        sourceLogMass: view('float32', sourceCount),
        targetLogMass: view('float32', targetCount),
        sourcePotential: view('float32', sourceCount),
        targetPotential: view('float32', targetCount),
        sourceMarginal: view('float32', sourceCount),
        targetMarginal: view('float32', targetCount),
        transportCost: view('float32', 1),
        marginalError: view('float32', 1),
        validity: view('uint32', 1),
        status: {
          converged: view('uint32', 1),
          iterationCount: view('uint32', 1),
          iterationLimitReached: view('uint32', 1),
          invalidCount: view('uint32', 1)
        }
      }
    })
  );
}

function addHawkes(
  {graph, view, construct}: KernelAuditContext,
  options: {rows: number; maximumIterations?: number; maximumParents?: number; allOutputs?: boolean}
): void {
  const {rows} = options;
  graph.add(
    construct(GPUSpaceTimeHawkes, {
      positions: view('float32x2', rows),
      times: view('float32', rows),
      parameters: view('float32', GPU_SPACE_TIME_HAWKES_PARAMETER_LENGTH),
      maximumIterations: options.maximumIterations,
      maximumParents: options.maximumParents,
      output:
        options.allOutputs === false
          ? {estimates: view('float32', 4)}
          : {
              estimates: view('float32', 4),
              logLikelihood: view('float32', 1),
              backgroundProbability: view('float32', rows),
              status: {
                converged: view('uint32', 1),
                iterationLimitReached: view('uint32', 1),
                iterationCount: view('uint32', 1),
                candidateOverflow: view('uint32', 1),
                invalidCount: view('uint32', 1),
                approximation: view('uint32', 1)
              }
            }
    })
  );
}

function addSinkhorn(
  {graph, view, construct}: KernelAuditContext,
  options: {
    width: number;
    height: number;
    maximumIterations?: number;
    transportRadius?: number;
    allOutputs?: boolean;
  }
): void {
  const cells = options.width * options.height;
  graph.add(
    construct(GPUSinkhornDivergence, {
      grid: makeGPURasterMetadata({width: options.width, height: options.height}),
      source: view('float32', cells),
      target: view('float32', cells),
      parameters: view('float32', GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH),
      maximumIterations: options.maximumIterations,
      transportRadius: options.transportRadius,
      output:
        options.allOutputs === false
          ? {divergence: view('float32', 1)}
          : {
              divergence: view('float32', 1),
              components: view('float32', 3),
              marginalError: view('float32', 1),
              crossPlan: {
                sourceLogMass: view('float32', cells),
                targetLogMass: view('float32', cells),
                sourcePotential: view('float32', cells),
                targetPotential: view('float32', cells),
                epsilon: view('float32', 1)
              },
              status: {
                converged: view('uint32', 1),
                iterationLimitReached: view('uint32', 1),
                iterationCount: view('uint32', 1),
                invalidCount: view('uint32', 1),
                approximation: view('uint32', 1)
              }
            }
    })
  );
}

function addPointMorph(
  {graph, view, construct}: KernelAuditContext,
  kind: 'quantile' | 'dense'
): void {
  const rows =
    kind === 'quantile'
      ? GPU_TRANSPORT_MORPH_MAXIMUM_POINT_COUNT
      : Math.sqrt(GPU_TRANSPORT_MORPH_MAXIMUM_PAIR_COUNT);
  const capacity = kind === 'quantile' ? rows * 2 - 1 : rows * rows;
  graph.add(
    construct(GPUTransportMorph, {
      input: {
        kind: 'points',
        source: {positions: view('float32x2', rows), mass: view('float32', rows)},
        target: {positions: view('float32x2', rows), mass: view('float32', rows)},
        plan:
          kind === 'quantile'
            ? {kind}
            : {
                kind,
                values: view('float32', capacity),
                complete: view('uint32', 1),
                approximation: view('uint32', 1)
              }
      },
      parameters: view('float32', GPU_TRANSPORT_MORPH_PARAMETER_LENGTH),
      output: makeMorphOutput((name, format, length) => view(format, length, name), capacity, rows)
    })
  );
}

function addRasterMorph({graph, view, construct}: KernelAuditContext): void {
  const grid = makeGPURasterMetadata({width: 32, height: 32});
  const cells = grid.width * grid.height;
  graph.add(
    construct(GPUTransportMorph, {
      input: {
        kind: 'sinkhorn-grid',
        grid,
        source: makeGPURasterBand(view('float32', cells), grid, {
          validity: view('uint32', cells),
          noDataValue: -9999
        }),
        target: makeGPURasterBand(view('float32', cells), grid, {
          validity: view('uint32', cells),
          noDataValue: -9999
        }),
        sourcePotential: view('float32', cells),
        targetPotential: view('float32', cells),
        epsilon: view('float32', 1),
        sinkhornParameters: view('float32', GPU_SINKHORN_DIVERGENCE_PARAMETER_LENGTH),
        transportRadius: 31,
        converged: view('uint32', 1),
        invalidCount: view('uint32', 1)
      },
      parameters: view('float32', GPU_TRANSPORT_MORPH_RASTER_PARAMETER_LENGTH),
      output: makeMorphOutput(
        (name, format, length) => view(format, length, name),
        cells * cells,
        cells,
        true
      )
    })
  );
}
/** Audit cases of the space-time Hawkes EM (STM-08) and the Sinkhorn divergence (STM-09). */
export const STM08_STM09_HAWKES_AND_SINKHORN_AUDIT_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSpaceTimeHawkes',
    name: 'one million events every output default capacities',
    build: context => addHawkes(context, {rows: 1_000_000})
  },
  {
    exportName: 'GPUSpaceTimeHawkes',
    name: 'events, iterations and parents at their maximum with every output',
    build: context =>
      addHawkes(context, {
        rows: MAXIMUM_HAWKES_ROWS,
        maximumIterations: GPU_SPACE_TIME_HAWKES_MAXIMUM_ITERATIONS,
        maximumParents: GPU_SPACE_TIME_HAWKES_MAXIMUM_PARENTS
      })
  },
  {
    exportName: 'GPUSpaceTimeHawkes',
    name: 'estimates only',
    build: context => addHawkes(context, {rows: 1000, maximumIterations: 5, allOutputs: false})
  },
  {
    exportName: 'GPUSpaceTimeHawkes',
    name: 'one event above the row limit',
    build: context => addHawkes(context, {rows: MAXIMUM_HAWKES_ROWS + 1, maximumIterations: 1})
  },
  {
    exportName: 'GPUSinkhornDivergence',
    name: 'largest grid side every output',
    build: context =>
      addSinkhorn(context, {
        width: GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE,
        height: GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE,
        maximumIterations: GPU_SINKHORN_DIVERGENCE_MAXIMUM_ITERATIONS
      })
  },
  {
    exportName: 'GPUSinkhornDivergence',
    name: 'windowed blur on a wide grid divergence only',
    build: context =>
      addSinkhorn(context, {
        width: 2048,
        height: 512,
        transportRadius: 64,
        maximumIterations: 20,
        allOutputs: false
      })
  },
  {
    exportName: 'GPUSinkhornDivergence',
    name: 'one cell above the grid side limit',
    build: context =>
      addSinkhorn(context, {
        width: GPU_SINKHORN_DIVERGENCE_MAXIMUM_GRID_SIDE + 1,
        height: 4,
        maximumIterations: 1
      })
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'both clouds and the sweep budget at their limits with every output',
    build: context =>
      addPointCloudSinkhorn(
        context,
        GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT,
        GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT,
        GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS
      )
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one source point above the cloud limit',
    build: context =>
      addPointCloudSinkhorn(context, GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT + 1, 1, 1)
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one target point above the cloud limit',
    build: context =>
      addPointCloudSinkhorn(context, 1, GPU_POINT_CLOUD_SINKHORN_MAXIMUM_POINT_COUNT + 1, 1)
  },
  {
    exportName: 'GPUPointCloudSinkhorn',
    name: 'one sweep above the iteration limit',
    build: context =>
      addPointCloudSinkhorn(context, 1, 1, GPU_POINT_CLOUD_SINKHORN_MAXIMUM_ITERATIONS + 1)
  },
  {
    exportName: 'GPUTransportMorph',
    name: 'quantile at both point support limits with full atom capacity',
    build: context => addPointMorph(context, 'quantile')
  },
  {
    exportName: 'GPUTransportMorph',
    name: 'dense point plan at the Cartesian pair limit with every port',
    build: context => addPointMorph(context, 'dense')
  },
  {
    exportName: 'GPUTransportMorph',
    name: 'Sinkhorn grid at the Cartesian pair limit with masks and upstream status',
    build: addRasterMorph
  }
];
