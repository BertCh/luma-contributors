// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUPerceptionBoxRecordAdapter,
  GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH,
  getGPUPerceptionBoxRecordParameterValues
} from '../../../src/pointcloud-analysis/perception-metrics-adapters/index';
import {GPU_OBJECT_BOX_RECORD_LAYOUT as RECORD} from '../../../src/pointcloud-analysis/object-boxes-3d/object-box-record';
import {MAXIMUM_PERCEPTION_METRIC_INSTANCES} from '../../../src/raster-analysis/perception-metrics/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {dispatchTrackKernel} from './track-kernel-audit';

const UP = [0.267261266708374, 0.534522533416748, 0.8017837405204773] as const;

it('preserves exact matching float32 gravity words when the angle tolerance is zero', () => {
  const packed = getGPUPerceptionBoxRecordParameterValues({
    origin: [2, -3, 5],
    up: UP,
    horizontalX: [2, 0, 0],
    gravityTolerance: 0
  });
  expect(packed).toEqual(Float32Array.of(2, -3, 5, ...UP, 1, 0, 0, 0, ...UP));
});

it('validates frame settings and packs asymmetric scoring parameters', () => {
  const frame = {
    origin: [-4, 6, 9],
    up: [0, 0, 8],
    horizontalX: [3, 4, 0]
  } as const;
  const pack = (overrides = {}) =>
    getGPUPerceptionBoxRecordParameterValues({...frame, ...overrides});
  expect(pack({gravityTolerance: 0.0625})).toEqual(
    Float32Array.of(-4, 6, 9, 0, 0, 1, 0.6, 0.8, 0, Math.sin(0.0625), 0, 0, 8)
  );
  for (const [overrides, expected] of [
    [{origin: [0, 1]}, 'origin must contain exactly three finite values'],
    [{origin: [NaN, 1, 0]}, 'origin[0] must'],
    [{up: [0, Infinity, 0]}, 'up[1] must'],
    [{up: [0, 0, 0]}, 'up must be a finite nonzero direction'],
    [{horizontalX: [0, 0, 0]}, 'horizontalX must be a finite nonzero direction'],
    [{horizontalX: [0, 0, -7]}, 'horizontalX must have an up-perpendicular projection of at least'],
    [{gravityTolerance: -1}, 'gravityTolerance must'],
    [{gravityTolerance: 0.125}, 'gravityTolerance must']
  ] as const) {
    expect(() => pack(overrides)).toThrow(`perception-box-record-adapter ${expected}`);
  }
});

it('checks fixed adapter lengths, capacity, named outputs, and zero-row declaration', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const views = (count: number) => ({
    boxes: createTransientView(graph, 'boxes', 'uint32', count * RECORD.strideWords),
    parameters: createTransientView(graph, 'parameters', 'float32', 10),
    output: {
      centerYaw: createTransientView(graph, 'center-yaw', 'float32x4', count),
      size: createTransientView(graph, 'size', 'float32x3', count),
      confidence: createTransientView(graph, 'confidence', 'float32', count),
      validity: createTransientView(graph, 'validity', 'uint32', count)
    }
  });
  const props = views(MAXIMUM_PERCEPTION_METRIC_INSTANCES);
  const nodes = new GPUPerceptionBoxRecordAdapter(props).getCommandNodes(graph);
  expect(nodes).toHaveLength(1);
  expect(getParsedKernelSources(nodes).size).toBe(1);
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        boxes: createTransientView(
          graph,
          'overflow',
          'uint32',
          (MAXIMUM_PERCEPTION_METRIC_INSTANCES + 1) * RECORD.strideWords
        )
      })
  ).toThrow(
    `perception-box-record-adapter boxes.length / v1 strideWords must be an integer in [0, ${MAXIMUM_PERCEPTION_METRIC_INSTANCES}]`
  );
  expect(() => new GPUPerceptionBoxRecordAdapter({...props, output: undefined!})).toThrow(
    'perception-box-record-adapter output must supply centerYaw, size, confidence and validity'
  );
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        parameters: createTransientView(graph, 'short-parameters', 'float32', 9)
      })
  ).toThrow('perception-box-record-adapter parameters must have 10 rows');
  for (const [name, view] of Object.entries(props.output)) {
    const short = createTransientView(graph, `short-${name}`, view.format, 1);
    expect(
      () =>
        new GPUPerceptionBoxRecordAdapter({
          ...props,
          output: {...props.output, [name]: short}
        })
    ).toThrow(
      `perception-box-record-adapter output.${name} must have ${MAXIMUM_PERCEPTION_METRIC_INSTANCES} rows`
    );
  }
  const wrongFormat = (name: string, format: 'uint32' | 'float32', length: number) =>
    createTransientView(graph, `wrong-${name}`, format, length);
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        boxes: wrongFormat('boxes', 'float32', props.boxes.length) as never
      })
  ).toThrow('perception-box-record-adapter boxes must be packed, uint32-aligned uint32 GPU data');
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        parameters: wrongFormat('parameters', 'uint32', 10) as never
      })
  ).toThrow(
    'perception-box-record-adapter parameters must be packed, uint32-aligned float32 GPU data'
  );
  for (const [name, view] of Object.entries(props.output)) {
    const badFormat = wrongFormat(
      name,
      view.format === 'uint32' ? 'float32' : 'uint32',
      view.length
    );
    expect(
      () =>
        new GPUPerceptionBoxRecordAdapter({...props, output: {...props.output, [name]: badFormat}})
    ).toThrow(
      `perception-box-record-adapter output.${name} must be packed, uint32-aligned ${view.format} GPU data`
    );
  }
  const borrowedValidity = graph.createDataView(props.boxes.buffer, {
    format: 'uint32',
    length: props.output.validity.length
  });
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        output: {...props.output, validity: borrowedValidity}
      })
  ).toThrow(/perception-box-record-adapter .*validity.*boxes/);
  const overlappingSize = graph.createDataView(props.output.centerYaw.buffer, {
    format: 'float32x3',
    length: props.output.size.length
  });
  expect(
    () =>
      new GPUPerceptionBoxRecordAdapter({
        ...props,
        output: {...props.output, size: overlappingSize}
      })
  ).toThrow(/perception-box-record-adapter .*centerYaw.*size.*must not overlap/);
  const emptyGraph = new GPUCommandGraph(createNullWebGPUDevice());
  const emptyView = <Format extends 'uint32' | 'float32' | 'float32x3' | 'float32x4'>(
    id: string,
    format: Format
  ) =>
    emptyGraph.createDataView(
      emptyGraph.importBuffer({id, byteLength: 16, usage: Buffer.STORAGE}),
      {format, length: 0}
    );
  const empty = new GPUPerceptionBoxRecordAdapter({
    boxes: emptyView('empty-boxes', 'uint32'),
    parameters: createTransientView(emptyGraph, 'parameters', 'float32', 10),
    output: {
      centerYaw: emptyView('empty-center-yaw', 'float32x4'),
      size: emptyView('empty-size', 'float32x3'),
      confidence: emptyView('empty-confidence', 'float32'),
      validity: emptyView('empty-validity', 'uint32')
    }
  });
  expect(empty.getCommandNodes(emptyGraph)).toEqual([]);
});

it('packs 24 seeded asymmetric frames with dyadic origins and analytically normalized axes', () => {
  let seed = 0x790a3a4e;
  const next = (limit: number) => {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
    return (seed >>> 16) % limit;
  };
  for (let index = 0; index < 24; index++) {
    const origin = [(next(37) - 18) / 8, -(next(29) + 1) / 4, next(83) / 16] as const;
    const sign = index % 2 === 0 ? 1 : -1;
    const upScale = 1 + next(29);
    const horizontalScale = 1 + next(31);
    const gravityTolerance = (1 + next(91)) / 1024;
    expect(
      getGPUPerceptionBoxRecordParameterValues({
        origin,
        up: [0, sign * upScale, 0],
        horizontalX: [sign * 3 * horizontalScale, 0, 4 * horizontalScale],
        gravityTolerance
      })
    ).toEqual(
      Float32Array.of(
        ...origin,
        0,
        sign,
        0,
        sign * 0.6,
        0,
        0.8,
        Math.sin(gravityTolerance),
        0,
        sign * upScale,
        0
      )
    );
  }
});

it('audits the emitted box conversion for encoded yaw and ordered axis values in Node', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const boxes = new Uint32Array(2 * RECORD.strideWords);
  const floats = new Float32Array(boxes.buffer);
  for (const [row, yaw] of [2, Math.PI / 6].entries()) {
    const start = row * RECORD.strideWords;
    floats.set([5, 7, 11], start + RECORD.center);
    floats.set([4, 2, 1], start + RECORD.size);
    floats.set([1, 0, 0], start + RECORD.up);
    floats[start + RECORD.yaw] = yaw;
    floats[start + RECORD.confidence] = 1;
    boxes[start + RECORD.status] = 0;
  }
  const parameters = getGPUPerceptionBoxRecordParameterValues({
    origin: [2, -3, 5],
    up: [1, 0, 0],
    horizontalX: [0, 0, 1]
  });
  const nodes = new GPUPerceptionBoxRecordAdapter({
    boxes: createTransientView(graph, 'yaw-record', 'uint32', boxes.length),
    parameters: createTransientView(
      graph,
      'param',
      'float32',
      GPU_PERCEPTION_BOX_RECORD_PARAMETER_LENGTH
    ),
    output: {
      centerYaw: createTransientView(graph, 'yaw', 'float32x4', 2),
      size: createTransientView(graph, 'size', 'float32x3', 2),
      confidence: createTransientView(graph, 'confidence', 'float32', 2),
      validity: createTransientView(graph, 'validity', 'uint32', 2)
    }
  }).getCommandNodes(graph);
  const [kernel] = getParsedKernelSources(nodes).configurations;
  const centerYaw = new Float32Array(8);
  const sizes = new Float32Array(6);
  const confidence = new Float32Array(2);
  const validity = new Uint32Array(2);
  dispatchTrackKernel(kernel, {
    boxes,
    parameters,
    centerYaw,
    sizes,
    confidence,
    validity
  });
  expect(validity).toEqual(Uint32Array.of(0, 1));
  expect(confidence).toEqual(Float32Array.of(NaN, 1));
  expect(Array.from(centerYaw.slice(0, 7))).toEqual([NaN, NaN, NaN, NaN, 6, -10, 3]);
  expect(Array.from(sizes)).toEqual([NaN, NaN, NaN, 4, 1, 2]);
  // Axis-aligned gravity and translation are exact. Trig, atan2 and yaw encoding fit 16 rounding units.
  expect(Math.abs(centerYaw[7] - Math.PI / 6)).toBeLessThanOrEqual(16 * 2 ** -24);
  floats.set(UP, RECORD.strideWords + RECORD.up);
  for (const gravityTolerance of [0, 1e-8, 1e-4]) {
    dispatchTrackKernel(kernel, {
      boxes,
      parameters: getGPUPerceptionBoxRecordParameterValues({
        up: UP,
        horizontalX: [1, 0, 0],
        gravityTolerance
      }),
      centerYaw,
      sizes,
      confidence,
      validity
    });
    expect(validity[1], String(gravityTolerance)).toBe(1);
    expect(confidence[1]).toBe(1);
  }

  const secondRecord = RECORD.strideWords;
  floats.set([0, 0, 4], secondRecord + RECORD.center);
  floats.set([4, 2, 1], secondRecord + RECORD.size);
  floats.set([0, -1, 0], secondRecord + RECORD.up);
  floats[secondRecord + RECORD.yaw] = 0;
  for (const [up, expectedValidity] of [
    [[0, 1, 0], 0],
    [[0, -1, 0], 1]
  ] as const) {
    dispatchTrackKernel(kernel, {
      boxes,
      parameters: getGPUPerceptionBoxRecordParameterValues({up, horizontalX: [1, 0, 0]}),
      centerYaw,
      sizes,
      confidence,
      validity
    });
    expect(validity[1]).toBe(expectedValidity);
    expect(confidence[1]).toBe(expectedValidity ? 1 : NaN);
  }
});
