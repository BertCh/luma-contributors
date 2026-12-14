// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphCopyNode} from '@luma.gl/graph/api';
import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  queryPointDistance,
  sampleQueryPoint
} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-geometry';
import {GPUQueryScope} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-query-scope';
import {createGPUQueryScene} from '../../../src/gpu-spatial-analysis/spatial-perception-query/gpu-spatial-query-scene';
import {readMolmoGrounding} from '../../../src/gpu-spatial-analysis/spatial-perception-query/molmo-grounding';
import {SpatialPerceptionQuery} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-query';
import type {SpatialQueryPixel} from '../../../src/gpu-spatial-analysis/spatial-perception-query/spatial-perception-tools';
import {
  createInputBuffer,
  createOutputBuffer,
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
  const lifecycle: string[] = [];
  const positions = createInputBuffer(
    device,
    Float32Array.from([0, 1, 2].flatMap(row => Array.from(POINTS.slice(row * 4, row * 4 + 3))))
  );
  const depth = createInputBuffer(device, Float32Array.of(2, 4, 2));
  const normals = createInputBuffer(device, Float32Array.of(0, -1, 0, 0, 0, -1, 0, -1, 0));
  const validity = createInputBuffer(device, Uint32Array.of(1, 1, 0));
  const complete = createInputBuffer(device, Uint32Array.of(1));
  const query = createGPUQueryScene({
    device,
    bindScene(graph) {
      lifecycle.push('bind');
      graph.add({
        type: 'copy',
        id: 'record-measurement-encode',
        compile: () => ({
          encode() {
            lifecycle.push('encode');
          },
          destroy() {
            lifecycle.push('close');
          }
        })
      } satisfies GPUCommandGraphCopyNode);
      return {
        views: new Map([
          [
            FIRST_PIXEL.view,
            {
              media: {kind: 'image', width: 3, height: 1, mediaIndex: 0},
              metricFrame: 'camera-a',
              pointGrid: {
                positions: importGraphBuffer(graph, 'point-positions', positions, 'float32x3'),
                depth: importGraphBuffer(graph, 'point-depth', depth, 'float32'),
                normals: importGraphBuffer(graph, 'point-normals', normals, 'float32x3'),
                validity: importGraphBuffer(graph, 'point-validity', validity, 'uint32'),
                status: {
                  complete: importGraphBuffer(graph, 'point-complete', complete, 'uint32')
                }
              }
            }
          ]
        ])
      };
    }
  });
  const measure = async (first: SpatialQueryPixel, second: SpatialQueryPixel) => {
    const answer = await query.dispatch({
      name: 'measure',
      arguments: {a: {kind: 'point', point: first}, b: {kind: 'point', point: second}}
    });
    lifecycle.push('publish');
    return answer;
  };
  const output = GPUQueryScope.prototype.output;
  const observeRead = vi.spyOn(GPUQueryScope.prototype, 'output').mockImplementation(function (
    this: GPUQueryScope,
    name,
    words
  ) {
    const view = output.call(this, name, words);
    if (name !== 'metric-distance') return view;
    return {
      ...view,
      read(count) {
        lifecycle.push('read');
        publicationCount++;
        return view.read(count);
      }
    };
  });
  try {
    const measured = await measure(FIRST_PIXEL, SECOND_PIXEL);
    expect(measured).toMatchObject({
      name: 'measure',
      value: {kind: 'point-to-point'},
      status: {complete: 1}
    });
    const expected = oraclePointDistance(FIRST_PIXEL, SECOND_PIXEL);
    if (expected === null) throw new Error('Missing distance fixture');
    expect(measured.value.distanceMeters).toBeCloseTo(expected, 5);
    expect(measured.value.depthPoints?.map(point => point.depth)).toEqual([2, 4]);
    expect(measured.value.normalPoints?.map(point => [point.nx, point.ny, point.nz])).toEqual([
      [0, -1, 0],
      [0, 0, -1]
    ]);
    const absent = await measure(FIRST_PIXEL, INVALID_PIXEL);
    const {depthPoints, normalPoints, ...distance} = absent.value;
    expect({name: absent.name, value: distance, status: absent.status}).toEqual({
      name: 'measure',
      value: {
        kind: 'point-to-point',
        distanceMeters: oraclePointDistance(FIRST_PIXEL, INVALID_PIXEL)
      },
      status: {complete: 1, unresolvedCount: 0}
    });
    expect(depthPoints?.[1].depth).toBe(-1);
    expect(normalPoints?.[1]).toMatchObject({nx: null, ny: null, nz: null});
    expect(publicationCount).toBe(2);
    expect(lifecycle).toEqual([
      'bind',
      'encode',
      'read',
      'close',
      'publish',
      'bind',
      'encode',
      'read',
      'close',
      'publish'
    ]);
  } finally {
    observeRead.mockRestore();
    for (const buffer of [positions, depth, normals, validity, complete]) buffer.destroy();
  }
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

it('replays GPU sampling and measurement against a float64 distance over 24 seeded frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scope = new GPUQueryScope(device, 'distance-replay');
  const positions = createInputBuffer(device, new Float32Array(18));
  const depth = createInputBuffer(device, new Float32Array(6));
  const normals = createInputBuffer(
    device,
    Float32Array.from({length: 18}, (_, word) => Number(word % 3 === 1))
  );
  const validity = createInputBuffer(device, new Uint32Array(6));
  const complete = createInputBuffer(device, Uint32Array.of(1));
  let compiled: ReturnType<typeof scope.graph.compile> | undefined;
  try {
    const {graph} = scope;
    const view = {
      media: {kind: 'image', width: 2, height: 3, mediaIndex: 1} as const,
      metricFrame: 'world',
      pointGrid: {
        positions: importGraphBuffer(graph, 'replay-positions', positions, 'float32x3'),
        depth: importGraphBuffer(graph, 'replay-depth', depth, 'float32'),
        normals: importGraphBuffer(graph, 'replay-normals', normals, 'float32x3'),
        validity: importGraphBuffer(graph, 'replay-validity', validity, 'uint32'),
        status: {complete: importGraphBuffer(graph, 'replay-complete', complete, 'uint32')}
      }
    };
    const first = sampleQueryPoint(scope, view, {x: 0.5, y: -0.5, view: 'camera'});
    const second = sampleQueryPoint(scope, view, {x: -0.5, y: 1.5, view: 'camera'});
    const result = queryPointDistance(scope, first, second);
    const replayGraph = graph.compile();
    compiled = replayGraph;
    let state = 0x7eae7101;
    const random = () => {
      state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
      return state / 2 ** 32;
    };
    const frames = Array.from({length: 24}, (_, frame) => ({
      xyz: Float32Array.from({length: 18}, () => 16 * random() - 8),
      depths: Float32Array.from({length: 6}, () => 1 + 7 * random()),
      available: Uint32Array.from({length: 6}, (_, row) => Number(frame % 6 !== 0 || row !== 4)),
      certificate: Number(frame % 8 !== 0)
    }));
    async function replay(frame: (typeof frames)[number]) {
      positions.write(frame.xyz);
      depth.write(frame.depths);
      validity.write(frame.available);
      complete.write(Uint32Array.of(frame.certificate));
      submitGraph(scope.device, replayGraph);
      const actual = await result.read();
      // Pixel (1,0) is row 1. Pixel (0,2) is row 4. The reference subtracts
      // the packed components and evaluates their Euclidean norm in binary64.
      const expected = Math.hypot(
        frame.xyz[3] - frame.xyz[12],
        frame.xyz[4] - frame.xyz[13],
        frame.xyz[5] - frame.xyz[14]
      );
      expect(actual.status).toMatchObject({
        complete: frame.certificate,
        approximation: 1,
        unresolvedCount: 0
      });
      expect(actual.value.depthPoints?.map(point => point.depth)).toEqual([
        frame.depths[1],
        frame.available[4] ? frame.depths[4] : -1
      ]);
      if (frame.available[4]) {
        expect(actual.value.distanceMeters).not.toBeNull();
        // Budget 12 binary32 unit roundoffs for the three subtractions,
        // scaled squares, sum, square root and final product.
        expect(Math.abs((actual.value.distanceMeters ?? NaN) - expected)).toBeLessThanOrEqual(
          12 * 2 ** -24 * expected
        );
        expect(actual.value.normalPoints?.[1]).toMatchObject({nx: 0, ny: 1, nz: 0});
      } else {
        expect(actual.value.distanceMeters).toBeNull();
        expect(actual.value.normalPoints?.[1]).toMatchObject({nx: null, ny: null, nz: null});
      }
      return actual;
    }
    const initial = await replay(frames[5]);
    for (const frame of frames) await replay(frame);
    expect(await replay(frames[5])).toEqual(initial);
  } finally {
    compiled?.destroy();
    scope.close();
    for (const buffer of [positions, depth, normals, validity, complete]) buffer.destroy();
  }
}, 30_000);
