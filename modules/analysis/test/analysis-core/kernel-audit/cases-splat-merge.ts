// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatVoxelMerge,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL,
  GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS,
  type GPUSplatVoxelGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect} from 'vitest';
import {makeMergeProps} from '../../gpu-splat/gpu-splat-voxel-merge-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {SPLAT_MERGE_REJECTIONS} from './rejections-splat-merge';

type MergeCaseOptions = {
  rows?: number;
  outputCapacity?: number;
  maximumRowsPerVoxel?: number;
  dimensions?: GPUSplatVoxelGrid['dimensions'];
  bindingLimit?: number;
};

function buildMerge(context: KernelAuditContext, options: MergeCaseOptions) {
  const {view, device, graph} = context;
  const props = makeMergeProps(view, options.rows, options.outputCapacity);
  if (options.dimensions) props.grid = {...props.grid, dimensions: options.dimensions};
  props.maximumRowsPerVoxel = options.maximumRowsPerVoxel;
  const contributor = context.construct(GPUSplatVoxelMerge, props);
  if (options.bindingLimit !== undefined) {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: options.bindingLimit}
    });
  }
  context.declare(() =>
    graph.add({
      getCommandNodes(targetGraph) {
        const nodes = contributor.getCommandNodes(targetGraph);
        expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
        return nodes;
      }
    })
  );
}

const REJECTION_OPTIONS: MergeCaseOptions[] = [
  {rows: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS + 1},
  {outputCapacity: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY + 1},
  {maximumRowsPerVoxel: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL + 1},
  {dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1, 1]},
  {dimensions: [4051, 2761, 3]},
  {bindingLimit: 119}
];

/** Largest accepted packed shape and refusal companions. */
export const SPLAT_MERGE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatVoxelMerge',
    name: 'maximum scene, output, voxel walk and grid dimensions with all attributes and diagnostics',
    build: context =>
      buildMerge(context, {
        rows: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_SCENE_ROWS,
        outputCapacity: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_OUTPUT_CAPACITY,
        maximumRowsPerVoxel: GPU_SPLAT_VOXEL_MERGE_MAXIMUM_ROWS_PER_VOXEL,
        dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS, 4096, 1]
      })
  },
  ...SPLAT_MERGE_REJECTIONS.map(
    ({name, exportName}, index): KernelAuditCase => ({
      name,
      exportName,
      build: context => buildMerge(context, REJECTION_OPTIONS[index])
    })
  )
];
