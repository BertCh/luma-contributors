// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addTrackQualityRecipe,
  GPU_TRACK_QUALITY_FLAGS
} from '../../../src/gpu-network/recipes/track-quality-recipe';
import {GPUTrajectoryTrackRelativeTimes} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-track-relative-times';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createIsochroneOracleHarness, expectOracleValues} from './isochrones-output-oracle-utils';

it('exposes similarity cap evidence and usable Hausdorff without map matching (STA-10)', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createIsochroneOracleHarness(device);
  const recipe = addTrackQualityRecipe(harness.graph, {
    trajectory: {
      positions: harness.input('float32x2', [0, 0, 1, 0, 2, 0, 0, 1, 1, 1, 2, 1]),
      timestamps: harness.input('float32', [0, 1, 2, 0, 1, 2]),
      trackOffsets: harness.input('uint32', [0, 3, 6]),
      temporalContext: {
        encoding: 'float32-relative',
        unit: 'second',
        epoch: 0n,
        axis: {kind: 'irregular'}
      }
    },
    thresholds: harness.input('float32', [100, 100]),
    similarity: {
      pairA: harness.input('uint32', [0]),
      pairB: harness.input('uint32', [1]),
      maximumFrechetVertexCount: 2
    }
  });
  const stage = recipe.status.stages.find(entry => entry.stage === 'similarity');
  expect(stage?.layout?.kind).toBe('per-pair-bits');
  expect(stage?.layout?.view === recipe.outputs.similarity!.pairStatus).toBe(true);
  expect(recipe.outputs.matching).toBeUndefined();
  for (const [name, source, format, type] of [
    ['pairStatus', stage!.layout!.view, 'uint32', 'u32'],
    ['hausdorff', recipe.outputs.similarity!.hausdorff, 'float32', 'f32'],
    ['frechet', recipe.outputs.similarity!.frechet, 'float32', 'f32']
  ] as const) {
    const destination = harness.output(name, format, 1);
    harness.graph.add(
      createWGSLKernelNode(harness.graph, {
        id: `read-${name}`,
        operation: 'track-quality-stage-test',
        invocationCount: 1,
        bindings: [
          {name: 'source', view: source, type, access: 'read'},
          {name: 'destination', view: destination, type, access: 'read_write'}
        ],
        body: 'destination[destinationOffset] = source[sourceOffset];'
      })
    );
  }
  const result = await harness.run();
  // Parallel three-vertex tracks at separation 1; 3 > cap 2, independent of Hausdorff.
  expectOracleValues(result['pairStatus'], [2]);
  expectOracleValues(result['hausdorff'], [1]);
  expect(result['frechet']).toEqual([NaN]);
});

it('gives the same default flags for word times and per-track relative times', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createIsochroneOracleHarness(device);
  const trackOffsets = harness.input('uint32', [0, 4, 9]);
  const positions = harness.input(
    'float32x2',
    [500, 1, 2, 3, 0, 1, 502, 3, 4].flatMap(position => [position, 0])
  );
  const timestamps = harness.input(
    'uint32x2',
    [0xfffffffe, 72, 0xffffffff, 72, 1, 73, 2, 73, 10, 700, 11, 700, 13, 700, 14, 700, 15, 700]
  );
  const relative = harness.output('relative', 'float32', positions.length);
  const thresholds = harness.input('float32', [5, 100]);
  harness.graph.add(
    new GPUTrajectoryTrackRelativeTimes({timestamps, trackOffsets, output: relative})
  );

  for (const [id, times] of [
    ['word-times', timestamps],
    ['relative-times', relative]
  ] as const) {
    const {outputs} = addTrackQualityRecipe(harness.graph, {
      id,
      trajectory: {positions, timestamps: times, trackOffsets},
      thresholds
    });
    for (const [name, source] of Object.entries({
      flags: outputs.flags,
      counts: outputs.flaggedCounts
    })) {
      const destination = harness.output(`${id}-${name}`, 'uint32', source.length);
      harness.graph.add(
        createWGSLKernelNode(harness.graph, {
          id: `read-${id}-${name}`,
          operation: 'track-quality-stage-test',
          invocationCount: source.length,
          bindings: [
            {name: 'source', view: source, type: 'u32', access: 'read'},
            {name: 'destination', view: destination, type: 'u32', access: 'read_write'}
          ],
          body: 'destination[destinationOffset + index] = source[sourceOffset + index];'
        })
      );
    }
  }

  const result = await harness.run();
  const speed = GPU_TRACK_QUALITY_FLAGS.excessiveSpeed;
  expect(result['relative']).toEqual([0, 1, 3, 4, 0, 1, 3, 4, 5]);
  expect(result['word-times-flags']).toEqual([speed, 0, 0, 0, 0, 0, speed, 0, 0]);
  expect(result['word-times-counts']).toEqual([1, 1]);
  expect(result['relative-times-flags']).toEqual(result['word-times-flags']);
  expect(result['relative-times-counts']).toEqual(result['word-times-counts']);
});
