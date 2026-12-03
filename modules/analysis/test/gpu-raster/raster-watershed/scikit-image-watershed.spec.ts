// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPURasterWatershedSegmentation} from '../../../src/raster-analysis/gpu-raster-watershed-segmentation';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {CPURasterWatershedSegmentationOperation} from '../../../src/raster-analysis/raster-watershed/cpu-raster-watershed-segmentation-operation';
import {
  GPURasterWatershedSegmentationOperation,
  type RasterWatershedSegmentationOperationProps
} from '../../../src/raster-analysis/raster-watershed/gpu-raster-watershed-segmentation-operation';
import {InterpolationBenchmarkScope} from '../../gpu-spatial-analysis/spatial-interpolation/interpolation-performance-harness';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  EQUAL_SEEDS_SCENE,
  WATERSHED_SCENES,
  calculateScikitImageWatershed
} from './scikit-image-watershed-reference';

for (const {name, scene, labels} of WATERSHED_SCENES) {
  it(`matches the CPU reference exactly when ${name}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const props: RasterWatershedSegmentationOperationProps = {
      grid: makeGPURasterMetadata({width: scene.width, height: scene.height}),
      input: {
        id: 'surface',
        format: 'float32',
        storage: {kind: 'buffer', values: 'values'},
        validity: 'validity',
        noDataValue: scene.noDataValue,
        scale: scene.scale,
        offset: scene.offset
      },
      markers: 'markers',
      connectivity: scene.connectivity,
      method: 'scikit-image',
      output: {labels: 'labels', status: {converged: 'converged', iterationLimitReached: 'limit'}}
    };
    const expected = calculateScikitImageWatershed(scene);
    expect(expected.labels).toEqual(labels);
    for (const Operation of [
      GPURasterWatershedSegmentationOperation,
      CPURasterWatershedSegmentationOperation
    ]) {
      const result = await runOperationGraph(device, {
        inputs: {
          values: {format: 'float32', values: Float32Array.from(scene.values)},
          markers: {format: 'uint32', values: Uint32Array.from(scene.markers)},
          validity: {
            format: 'uint32',
            values: scene.validity
              ? Uint32Array.from(scene.validity)
              : new Uint32Array(scene.values.length).fill(1)
          }
        },
        operations: [new Operation(props)],
        outputs: ['labels', 'converged', 'limit']
      });
      expect(Array.from(result['labels'])).toEqual(labels);
      expect(Array.from(result['converged'])).toEqual(expected.converged);
      expect(Array.from(result['limit'])).toEqual(expected.iterationLimitReached);
    }
  });
}

it('rewrites labels and status on replay across completion, exhaustion and no seeds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  // The queue exceeds the core workgroup memory limit while the input remains fixed-size.
  const width = 129;
  const height = 65;
  const cellCount = width * height;
  const maximumSteps = 4;
  const values = new Float32Array(cellCount);
  const validity = new Uint32Array(cellCount).fill(1, 0, 4);
  const markers = new Uint32Array(cellCount);
  markers.set(EQUAL_SEEDS_SCENE.markers);
  const scope = new InterpolationBenchmarkScope(device, 'scikit-image-watershed-replay');
  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const elevation = scope.input('elevation', values, 'float32');
    const valid = scope.input('input-validity', validity, 'uint32');
    const seedLabels = scope.input('markers', markers, 'uint32');
    scope.graph.add(
      new GPURasterWatershedSegmentation({
        grid: makeGPURasterMetadata({width, height}),
        input: {
          id: 'surface',
          format: 'float32',
          validity: valid,
          storage: {kind: 'buffer', values: elevation}
        },
        markers: seedLabels,
        method: 'scikit-image',
        maximumSteps,
        output: {
          labels: scope.output('labels', cellCount, 'uint32'),
          status: {
            converged: scope.output('converged', 1, 'uint32'),
            iterationLimitReached: scope.output('iterationLimitReached', 1, 'uint32')
          }
        }
      })
    );
    compiled = scope.graph.compile();
    for (const phase of ['complete', 'exhausted', 'empty'] as const) {
      if (phase === 'exhausted') {
        validity[4] = 1;
        markers.fill(0);
        markers[0] = 90;
      } else if (phase === 'empty') {
        markers[0] = 0;
      }
      for (const write of scope.initialWrites) write.buffer.write(write.values);
      submitGraph(device, compiled);
      const result = await scope.read();
      expect(result, phase).toEqual(
        calculateScikitImageWatershed({
          width,
          height,
          values: Array.from(values),
          validity: Array.from(validity),
          markers: Array.from(markers),
          maximumSteps
        })
      );
      expect(result['converged']).toEqual([Number(phase !== 'exhausted')]);
      expect(result['labels'].slice(0, 5)).toEqual(
        phase === 'complete'
          ? [90, 3, 70, 70, 0]
          : phase === 'exhausted'
            ? [90, ...Array(4).fill(0xfffffffe)]
            : [0, 0, 0, 0, 0]
      );
    }
  } finally {
    compiled?.destroy();
    scope.destroy();
  }
});
