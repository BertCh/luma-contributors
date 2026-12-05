// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  createTransientView,
  GPUCommandGraph,
  GPUReduction,
  type GraphDataView
} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {readMolmoGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import {SpatialPerceptionQuery} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-query';
import type {SpatialQueryPixel} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-tools';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  FIRST_PIXEL,
  INVALID_PIXEL,
  LABEL_RLE,
  LABELS,
  POINTS,
  SCENE_OBJECTS,
  SECOND_PIXEL,
  oraclePointDistance
} from './spatial-query-oracle';

it('composes GPU-resident sampled endpoints and publishes one metric distance or no result', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  let publicationCount = 0;
  const query = new SpatialPerceptionQuery<GraphDataView<'float32x4'>>({
    openQuery() {
      const graph = new GPUCommandGraph(device);
      const pointBuffer = createInputBuffer(device, POINTS);
      const distanceBuffer = createOutputBuffer(device, 2);
      const pointMap = importGraphBuffer(graph, 'point-map', pointBuffer, 'float32x4');
      let compiled: ReturnType<typeof graph.compile> | undefined;
      let sampleCount = 0;
      return {
        samplePoint(point) {
          const name = `sample-${sampleCount++}`;
          const sampled = createTransientView(graph, name, 'float32x4', 1);
          // Test adapter for the planned PointAttributeSample result. The fourth
          // word stands for the producer's validity publication.
          graph.add(
            createWGSLKernelNode(graph, {
              id: name,
              operation: 'SpatialPerceptionQueryTest',
              invocationCount: 4,
              bindings: [
                {name: 'pointMap', view: pointMap, type: 'f32', access: 'read'},
                {name: 'sampled', view: sampled, type: 'f32', access: 'read_write'}
              ],
              body: `sampled[sampledOffset + index] = pointMap[pointMapOffset + ${point.x * 4}u + index];`
            })
          );
          return sampled;
        },
        pointDistance(first, second) {
          const output = importGraphBuffer(graph, 'distance', distanceBuffer, 'float32x2');
          graph.add(
            createWGSLKernelNode(graph, {
              id: 'distance',
              operation: 'SpatialPerceptionQueryTest',
              invocationCount: 1,
              bindings: [
                {name: 'firstSample', view: first, type: 'f32', access: 'read'},
                {name: 'secondSample', view: second, type: 'f32', access: 'read'},
                {name: 'answerWords', view: output, type: 'f32', access: 'read_write'}
              ],
              body: `
let firstPosition = vec3f(firstSample[firstSampleOffset], firstSample[firstSampleOffset + 1u], firstSample[firstSampleOffset + 2u]);
let secondPosition = vec3f(secondSample[secondSampleOffset], secondSample[secondSampleOffset + 1u], secondSample[secondSampleOffset + 2u]);
let usable = firstSample[firstSampleOffset + 3u] != 0.0 && secondSample[secondSampleOffset + 3u] != 0.0;
answerWords[answerWordsOffset] = distance(firstPosition, secondPosition);
answerWords[answerWordsOffset + 1u] = select(0.0, 1.0, usable);`
            })
          );
          return {
            async read() {
              publicationCount++;
              const [distanceMeters, validity] = await readFloat32(distanceBuffer, 2);
              return {
                value: {distanceMeters: validity ? distanceMeters : null},
                status: {complete: 1}
              };
            }
          };
        },
        submit() {
          compiled = graph.compile();
          submitGraph(device, compiled);
        },
        close() {
          compiled?.destroy();
          pointBuffer.destroy();
          distanceBuffer.destroy();
        }
      };
    }
  });
  const measure = (first: SpatialQueryPixel, second: SpatialQueryPixel) =>
    query.dispatch({
      name: 'measure',
      arguments: {a: {kind: 'point', point: first}, b: {kind: 'point', point: second}}
    });
  const measured = await measure(FIRST_PIXEL, SECOND_PIXEL);
  expect(measured).toMatchObject({
    name: 'measure',
    value: {kind: 'point-to-point'},
    status: {complete: 1}
  });
  const expected = oraclePointDistance(FIRST_PIXEL, SECOND_PIXEL);
  if (measured.name !== 'measure' || expected === null) throw new Error('Missing distance fixture');
  expect(measured.value.distanceMeters).toBeCloseTo(expected, 5);
  expect(await measure(FIRST_PIXEL, INVALID_PIXEL)).toEqual({
    name: 'measure',
    value: {
      kind: 'point-to-point',
      distanceMeters: oraclePointDistance(FIRST_PIXEL, INVALID_PIXEL)
    },
    status: {complete: 1}
  });
  expect(publicationCount).toBe(2);
});

it('reads a scalar reduction for count and GPU label pixels only for requested grounding JSON', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const reads: string[] = [];
  const query = new SpatialPerceptionQuery<never, readonly number[]>({
    openQuery() {
      const graph = new GPUCommandGraph(device);
      const owned: Buffer[] = [];
      let compiled: ReturnType<typeof graph.compile> | undefined;
      return {
        countObjects(className) {
          // Fixed detector class-membership rows. In the live binding these stay on the GPU.
          expect(className).toBe('chair');
          const input = createInputBuffer(device, new Uint32Array([1, 0, 1]));
          const count = createOutputBuffer(device, 1);
          owned.push(input, count);
          graph.add(
            new GPUReduction({
              input: importGraphBuffer(graph, 'membership', input, 'uint32'),
              output: importGraphBuffer(graph, 'count', count, 'uint32'),
              operation: 'sum'
            })
          );
          return {
            async read() {
              reads.push('count');
              const [value] = await readUint32(count, 1);
              return {value, status: {complete: 1}};
            }
          };
        },
        selectObjects(className) {
          expect(className).toBe('chair');
          return {
            rows: [7],
            read() {
              reads.push('objects');
              return {value: {objects: [SCENE_OBJECTS[2]]}, status: {complete: 0, overflow: 1}};
            }
          };
        },
        selectMasks(rows) {
          expect(rows).toEqual([7]);
          const input = createInputBuffer(device, LABELS);
          const mask = createOutputBuffer(device, LABELS.length);
          owned.push(input, mask);
          graph.add(
            createWGSLKernelNode(graph, {
              id: 'publish-labels',
              operation: 'SpatialPerceptionQueryTest',
              invocationCount: LABELS.length,
              bindings: [
                {
                  name: 'sourceLabels',
                  view: importGraphBuffer(graph, 'input-labels', input, 'uint32'),
                  type: 'u32',
                  access: 'read'
                },
                {
                  name: 'answerLabels',
                  view: importGraphBuffer(graph, 'output-labels', mask, 'uint32'),
                  type: 'u32',
                  access: 'read_write'
                }
              ],
              body: 'answerLabels[answerLabelsOffset + index] = sourceLabels[sourceLabelsOffset + index];'
            })
          );
          return {
            async read() {
              reads.push('labels');
              return {
                value: [
                  {
                    labels: Uint32Array.from(await readUint32(mask)),
                    width: 4,
                    height: 3,
                    mediaIndex: 0,
                    objectId: 7,
                    labelValue: 7
                  }
                ],
                status: {complete: 1}
              };
            }
          };
        },
        submit() {
          compiled = graph.compile();
          submitGraph(device, compiled);
        },
        close() {
          compiled?.destroy();
          for (const buffer of owned) buffer.destroy();
        }
      };
    }
  });

  expect(await query.dispatch({name: 'count', arguments: {class: 'chair'}})).toEqual({
    name: 'count',
    value: 2,
    status: {complete: 1}
  });
  const find = {name: 'findObjects', arguments: {class: 'chair'}};
  expect(await query.dispatch(find)).toMatchObject({status: {complete: 0, overflow: 1}});
  expect(reads).toEqual(['count', 'objects']);
  const document = readMolmoGrounding(await query.dispatchGrounding(find, {includeMasks: true}));
  expect(document.text).toContain('Result incomplete.');
  expect(document.multi_modal).toEqual([
    {type: 'segmentation', grounding_id: 1, label: 'chair', mm_ids: [0], masks: [LABEL_RLE]}
  ]);
  expect(reads).toEqual(['count', 'objects', 'objects', 'labels']);
});
