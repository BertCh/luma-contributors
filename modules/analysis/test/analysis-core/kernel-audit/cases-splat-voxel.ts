// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatToVoxelGrid,
  GPUVolumeSplatFit,
  GPUVolumeSplatFitSequence,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS,
  GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS,
  GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS,
  GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH,
  GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES,
  GPU_VOLUME_SPLAT_FIT_TILE_SIZE,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {SPLAT_VOXEL_REJECTIONS} from './rejections-splat-voxel';

function buildVoxelGrid(
  context: KernelAuditContext,
  options: {
    dimensions: GPUSplatVoxelGrid['dimensions'];
    rowCount?: number;
    maximumReachCells?: number;
    countOnly?: boolean;
    bindingLimit?: number;
  }
) {
  const {view, graph, device} = context;
  const {
    dimensions,
    rowCount = 2,
    maximumReachCells = GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS
  } = options;
  const cellCount = dimensions.reduce((product, dimension) => product * dimension, 1);
  const contributor = context.construct(GPUSplatToVoxelGrid, {
    scene: {
      positions: view('float32x3', rowCount),
      scales: view('float32x3', rowCount),
      rotations: view('float32x4', rowCount),
      opacities: view('float32', rowCount),
      mask: view('uint32', rowCount)
    },
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions},
    parameters: view('float32', GPU_SPLAT_TO_VOXEL_GRID_PARAMETER_LENGTH),
    maximumReachCells,
    output: {
      ...(options.countOnly
        ? {}
        : {
            density: view('float32', cellCount),
            occupancy: view('float32', cellCount)
          }),
      count: view('uint32', cellCount),
      status: {
        invalidCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        approximation: view('uint32', 1),
        unresolvedCount: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  });
  if (options.bindingLimit !== undefined) {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: options.bindingLimit}
    });
  }
  context.declare(() => graph.add(contributor));
}

const EXPORT_NAME = 'GPUSplatToVoxelGrid';
const REJECTION_OPTIONS: Parameters<typeof buildVoxelGrid>[1][] = [
  {dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1, 1]},
  {dimensions: [4051, 2761, 3]},
  {dimensions: [2, 1, 1], maximumReachCells: GPU_SPLAT_MAXIMUM_VOXEL_REACH_CELLS + 1},
  {dimensions: [2, 1, 1], rowCount: GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS + 1},
  {dimensions: [2, 1, 1], bindingLimit: 55}
];

function buildVolumeFitSequence(
  {graph, view}: KernelAuditContext,
  dimensions: GPUSplatVoxelGrid['dimensions'],
  frameCount: number,
  splatCount: number,
  batchSize: number,
  maximumIterations: number
) {
  const voxelCount = dimensions.reduce((count, dimension) => count * dimension, 1);
  const tileCount = dimensions.reduce(
    (count, dimension) => count * Math.ceil(dimension / GPU_VOLUME_SPLAT_FIT_TILE_SIZE),
    1
  );
  const error = (count: number) => ({
    maximumAbsoluteError: view('float32', count),
    rootMeanSquaredError: view('float32', count),
    peakSignalToNoiseRatio: view('float32', count),
    validCount: view('uint32', count),
    precisionLimited: view('uint32', count)
  });
  const statusWord = () => view('uint32', 1);
  graph.add(
    new GPUVolumeSplatFitSequence({
      search: 'exhaustive',
      dimensions,
      splatCount,
      batchSize,
      maximumIterations,
      parameters: view('float32', GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH),
      frames: Array.from({length: frameCount}, () => ({
        volume: {values: view('float32', voxelCount), validity: view('uint32', voxelCount)},
        output: {
          splats: {
            positions: view('float32x3', splatCount),
            scales: view('float32x3', splatCount),
            rotations: view('float32x4', splatCount),
            opacities: view('float32', splatCount)
          },
          densityScale: view('float32', 1),
          error: error(tileCount),
          frameError: error(1),
          status: {
            validity: statusWord(),
            iterationCount: statusWord(),
            converged: statusWord(),
            iterationLimitReached: statusWord(),
            invalidCount: statusWord(),
            approximation: statusWord()
          }
        }
      }))
    })
  );
}

/** Maximum all-field and count-only voxel shapes, paired with cap refusals. */
export const SPLAT_VOXEL_CASES: KernelAuditCase[] = [
  {
    exportName: EXPORT_NAME,
    name: 'all fields at the core binding limit and the largest scene and reach',
    build: context =>
      buildVoxelGrid(context, {
        // 7 words per cell, floor(128 MiB / 28) = 4,793,490 cells.
        dimensions: [7230, 663, 1],
        rowCount: GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS
      })
  },
  {
    exportName: EXPORT_NAME,
    name: 'count only at the maximum grid axis and volume',
    build: context =>
      buildVoxelGrid(context, {
        dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 4096, 1],
        rowCount: GPU_SPLAT_MAXIMUM_VOXEL_SCENE_ROWS,
        countOnly: true
      })
  },
  {
    exportName: 'GPUVolumeSplatFit',
    name: 'maximum volume, splat, batch and update capacities with validity',
    build: ({graph, view}) => {
      const dimensions = [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 16, 8] as const;
      const voxelCount = GPU_VOLUME_SPLAT_FIT_MAXIMUM_VOXELS;
      const splatCount = GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS;
      const tileCount = dimensions.reduce(
        (count, size) => count * Math.ceil(size / GPU_VOLUME_SPLAT_FIT_TILE_SIZE),
        1
      );
      const statusWord = () => view('uint32', 1);
      graph.add(
        new GPUVolumeSplatFit({
          search: 'exhaustive',
          dimensions,
          volume: {values: view('float32', voxelCount), validity: view('uint32', voxelCount)},
          splatCount,
          batchSize: GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
          maximumIterations: GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS,
          parameters: view('float32', GPU_VOLUME_SPLAT_FIT_PARAMETER_LENGTH),
          output: {
            splats: {
              positions: view('float32x3', splatCount),
              scales: view('float32x3', splatCount),
              rotations: view('float32x4', splatCount),
              opacities: view('float32', splatCount)
            },
            densityScale: view('float32', 1),
            error: {
              maximumAbsoluteError: view('float32', tileCount),
              rootMeanSquaredError: view('float32', tileCount),
              peakSignalToNoiseRatio: view('float32', tileCount),
              validCount: view('uint32', tileCount),
              precisionLimited: view('uint32', tileCount)
            },
            status: {
              validity: statusWord(),
              iterationCount: statusWord(),
              converged: statusWord(),
              iterationLimitReached: statusWord(),
              invalidCount: statusWord(),
              approximation: statusWord()
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPUVolumeSplatFitSequence',
    name: 'two frames at maximum volume, splat, batch and update capacities with validity',
    build: context =>
      buildVolumeFitSequence(
        context,
        [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 16, 8],
        2,
        GPU_VOLUME_SPLAT_FIT_MAXIMUM_SPLATS,
        GPU_VOLUME_SPLAT_FIT_MAXIMUM_BATCH_SIZE,
        GPU_VOLUME_SPLAT_FIT_MAXIMUM_ITERATIONS
      )
  },
  {
    exportName: 'GPUVolumeSplatFitSequence',
    name: 'maximum frame count on a small grid within the shared command budget',
    build: context =>
      buildVolumeFitSequence(
        context,
        [2, 2, 2],
        GPU_VOLUME_SPLAT_FIT_SEQUENCE_MAXIMUM_FRAMES,
        1,
        8,
        1
      )
  },
  ...SPLAT_VOXEL_REJECTIONS.map(
    ({name, exportName}, index): KernelAuditCase => ({
      exportName,
      name,
      build: context => buildVoxelGrid(context, REJECTION_OPTIONS[index])
    })
  )
];
