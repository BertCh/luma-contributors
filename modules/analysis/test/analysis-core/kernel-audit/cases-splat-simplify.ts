// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSimplify,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP,
  GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS,
  type GPUSplatSimplifyKey
} from '@luma-contributors/analysis/splat-analysis';
import {expect} from 'vitest';
import {makeSimplifyProps} from '../../gpu-splat/gpu-splat-simplify-test-utils';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {SPLAT_SIMPLIFY_REJECTIONS} from './rejections-splat-simplify';

type Options = {
  rows?: number;
  outputCapacity?: number;
  maximumRowsPerGroup?: number;
  key?: GPUSplatSimplifyKey;
  labels?: boolean;
  packedColor?: boolean;
  bindingLimit?: number;
};

function buildSimplify(context: KernelAuditContext, options: Options) {
  const {view, device, graph} = context;
  const props = makeSimplifyProps(view, options.rows, options.outputCapacity);
  props.maximumRowsPerGroup = options.maximumRowsPerGroup;
  if (options.key) props.key = options.key;
  if (options.packedColor) {
    props.scene.colors = view('unorm8x4', props.scene.positions.length);
    props.output.colors = view('unorm8x4', props.outputCapacity);
  }
  const contributor = context.construct(
    GPUSplatSimplify,
    options.labels
      ? {
          ...props,
          key: undefined,
          groupIds: view('uint32', props.scene.positions.length),
          groupStatus: {
            candidateOverflow: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1),
            complete: view('uint32', 1)
          }
        }
      : props
  );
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

const origin = [0, 0, 0] as const;
const rejectionOptions: Options[] = [
  {rows: GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS + 1},
  {outputCapacity: GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY + 1},
  {maximumRowsPerGroup: GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP + 1},
  {key: {colorLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS + 1}},
  {key: {normalLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS + 1}},
  {
    key: {
      voxel: {dimensions: [65, 1, 1], origin, cellSize: 1},
      colorLevels: 16,
      normalLevels: 8,
      semanticClass: true
    }
  },
  {key: {voxel: {dimensions: [8193, 1, 1], origin, cellSize: 1}}},
  {key: {voxel: {dimensions: [4051, 2761, 3], origin, cellSize: 1}}},
  {bindingLimit: 319}
];

/** Maximum built-in shape, alternative grouping routes and cap refusals. */
export const SPLAT_SIMPLIFY_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatSimplify',
    name: 'maximum scene, output, group walk and 62-bit key with every built-in part',
    build: context =>
      buildSimplify(context, {
        rows: GPU_SPLAT_SIMPLIFY_MAXIMUM_SCENE_ROWS,
        outputCapacity: GPU_SPLAT_SIMPLIFY_MAXIMUM_OUTPUT_CAPACITY,
        maximumRowsPerGroup: GPU_SPLAT_SIMPLIFY_MAXIMUM_ROWS_PER_GROUP
      })
  },
  {
    exportName: 'GPUSplatSimplify',
    name: 'maximum colour and normal bins with a 62-bit key and packed RGBA',
    build: context =>
      buildSimplify(context, {
        key: {
          voxel: {dimensions: [4096, 1, 1], origin, cellSize: 1},
          colorLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_COLOR_LEVELS,
          normalLevels: GPU_SPLAT_SIMPLIFY_MAXIMUM_NORMAL_LEVELS
        },
        packedColor: true
      })
  },
  {
    exportName: 'GPUSplatSimplify',
    name: 'maximum voxel axis and volume',
    build: context =>
      buildSimplify(context, {
        key: {voxel: {dimensions: [8192, 4096, 1], origin, cellSize: 1}}
      })
  },
  {
    exportName: 'GPUSplatSimplify',
    name: 'caller labels and counts-only publication',
    build: context => buildSimplify(context, {labels: true, outputCapacity: 0})
  },
  ...SPLAT_SIMPLIFY_REJECTIONS.map(
    ({name, exportName}, index): KernelAuditCase => ({
      name,
      exportName,
      build: context => buildSimplify(context, rejectionOptions[index])
    })
  )
];
