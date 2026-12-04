// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUModelTensorOutput} from '../../../../src/raster-analysis/model-tensor/gpu-model-tensor-output';
import {
  GPURasterMaskWarp,
  GPURasterMaskWarpOperation
} from '../../../../src/raster-analysis/optical-flow/mask-warp/index';
import {requireTestDevice} from '../../../../src/testing/require-test-device';
import {
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../../utils/mixed-execution-test-utils';
import {makeModel, ROTATED_GRID} from '../../model-tensor/model-tensor-fixtures';
import {createRasterTimeSeriesHarness} from '../../raster-time-series/raster-time-series-test-utils';
import {
  fractionalProbabilityFrame,
  maskWarpSamplingChecks,
  nearestBoundaryFrame,
  translatedMaskFrame,
  warpRasterMaskReference
} from './raster-mask-warp-reference';

it('warps a decoded label band and keeps class zero covered', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  try {
    const sourceGrid = {...ROTATED_GRID, width: 2, height: 1};
    const model = makeModel({
      input: {paddingMultiple: 1},
      output: {
        kind: 'logit',
        dtype: 'float32',
        layout: 'NCHW',
        outputStride: 1,
        classNames: ['background', 'foreground']
      }
    });
    const decoderComplete = harness.output('decoderComplete', 'uint32', 1);
    const decoder = new GPUModelTensorOutput({
      device,
      model,
      geometry: {sourceGrid, modelSize: [2, 1]},
      method: 'nearest',
      // Class zero wins the first pixel. The source mask withholds the second pixel.
      predictions: harness.floats([3, 1, 1, 3]),
      inputValidity: harness.integers([1, 1]),
      sourceValidity: harness.integers([1, 0]),
      output: {
        classIds: harness.output('decoded', 'uint32', 2),
        validity: harness.output('decoderValidity', 'uint32', 2),
        status: {complete: decoderComplete}
      }
    });
    const input = decoder.classIdBand;
    if (!input) throw new Error('Expected the decoder to provide a classIdBand');
    expect(input.noDataValue).toBe(0xffffffff);
    const zeroFlow = harness.floats([0, 0]);
    const warp = new GPURasterMaskWarp({
      grid: sourceGrid,
      input,
      inputComplete: decoderComplete,
      flow: {u: zeroFlow, v: zeroFlow},
      visibility: harness.integers([1, 1]),
      sampling: 'nearest',
      output: {
        values: harness.output('warped', 'uint32', 2),
        validity: harness.output('validity', 'uint32', 2),
        coverage: harness.output('coverage', 'uint32', 2),
        status: {
          complete: harness.output('complete', 'uint32', 1),
          unresolvedCount: harness.output('unresolvedCount', 'uint32', 1)
        }
      }
    });
    const result = await harness.run([decoder, warp]);
    expect(result).toEqual({
      decoderComplete: [1],
      decoded: [0, 0xffffffff],
      decoderValidity: [1, 0],
      warped: [0, 0xffffffff],
      validity: [1, 0],
      coverage: [1, 0],
      complete: [0],
      unresolvedCount: [1]
    });
  } finally {
    harness.destroy();
  }
});

it('warps instances and clears stale results on replay while preserving inputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const frame = translatedMaskFrame();
  const pixelCount = frame.source.length;
  const sentinel = 0xdecafbad;
  const byteOffset = Uint32Array.BYTES_PER_ELEMENT;
  function makePort<Format extends 'uint32' | 'float32'>(
    name: string,
    format: Format,
    length: number
  ) {
    // Guard the words on both sides of each deliberately unaligned subview.
    const buffer = createOutputBuffer(graph.device, length + 2);
    buffers.push(buffer);
    buffer.write(new Uint32Array(length + 2).fill(sentinel));
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return {buffer, view: graph.createDataView(handle, {format, length, byteOffset})};
  }
  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    const source = makePort('source', 'uint32', pixelCount);
    const sourceValidity = makePort('source-validity', 'uint32', pixelCount);
    const horizontal = makePort('horizontal', 'float32', pixelCount);
    const vertical = makePort('vertical', 'float32', pixelCount);
    const visibility = makePort('visibility', 'uint32', pixelCount);
    const flowValidity = makePort('flow-validity', 'uint32', pixelCount);
    const inputComplete = makePort('input-complete', 'uint32', 1);
    const flowComplete = makePort('flow-complete', 'uint32', 1);
    const values = makePort('values', 'uint32', pixelCount);
    const validity = makePort('validity', 'uint32', pixelCount);
    const coverage = makePort('coverage', 'uint32', pixelCount);
    const complete = makePort('complete', 'uint32', 1);
    const unresolvedCount = makePort('unresolved-count', 'uint32', 1);
    graph.add(
      new GPURasterMaskWarp({
        grid: frame.grid,
        input: {
          id: 'instances',
          format: 'uint32',
          storage: {kind: 'buffer', values: source.view},
          validity: sourceValidity.view
        },
        flow: {u: horizontal.view, v: vertical.view},
        flowValidity: flowValidity.view,
        visibility: visibility.view,
        inputComplete: inputComplete.view,
        flowComplete: flowComplete.view,
        sampling: 'nearest',
        output: {
          values: values.view,
          validity: validity.view,
          coverage: coverage.view,
          status: {complete: complete.view, unresolvedCount: unresolvedCount.view}
        }
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    const allVisible = new Uint32Array(pixelCount).fill(1);
    const identity = new Float32Array(pixelCount);
    const maskedFlow = allVisible.slice();
    maskedFlow[10] = 0;
    const sourceWithGap = frame.source.slice();
    sourceWithGap[1] = 0xffffffff;
    const maskedSource = allVisible.slice();
    maskedSource[0] = 0;
    const firstRun = {
      ...frame,
      inputComplete: 1,
      flowComplete: 1,
      flowValidity: allVisible,
      sourceValidity: allVisible
    };
    const runs = [
      firstRun,
      {...firstRun, flowComplete: 0},
      {...firstRun, inputComplete: 0},
      {...firstRun, sourceValidity: maskedSource},
      {...firstRun, flowValidity: maskedFlow, source: sourceWithGap},
      {...firstRun, horizontal: identity, vertical: identity, visibility: allVisible}
    ];
    for (const current of runs) {
      source.buffer.write(current.source, byteOffset);
      sourceValidity.buffer.write(current.sourceValidity, byteOffset);
      horizontal.buffer.write(current.horizontal, byteOffset);
      vertical.buffer.write(current.vertical, byteOffset);
      visibility.buffer.write(current.visibility, byteOffset);
      flowValidity.buffer.write(current.flowValidity, byteOffset);
      inputComplete.buffer.write(Uint32Array.of(current.inputComplete), byteOffset);
      flowComplete.buffer.write(Uint32Array.of(current.flowComplete), byteOffset);
      submitGraph(device, compiledGraph);
      const expected = warpRasterMaskReference(current);
      for (const [buffer, words] of [
        [values.buffer, expected.values],
        [validity.buffer, expected.validity],
        [coverage.buffer, expected.coverage],
        [complete.buffer, [expected.complete]],
        [unresolvedCount.buffer, [expected.unresolvedCount]],
        [source.buffer, current.source],
        [
          horizontal.buffer,
          new Uint32Array(current.horizontal.buffer, current.horizontal.byteOffset, pixelCount)
        ],
        [
          vertical.buffer,
          new Uint32Array(current.vertical.buffer, current.vertical.byteOffset, pixelCount)
        ]
      ] as const) {
        expect(await readUint32(buffer)).toEqual([sentinel, ...words, sentinel]);
      }
    }
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of buffers) buffer.destroy();
    }
  }
});

it.each(maskWarpSamplingChecks())('matches the literal result for $name on the GPU', async ({
  frame,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const format = frame.source instanceof Uint32Array ? 'uint32' : 'float32';
  const result = await runOperationGraph(device, {
    inputs: {
      source: {format, values: frame.source},
      horizontal: {format: 'float32', values: frame.horizontal},
      vertical: {format: 'float32', values: frame.vertical},
      visible: {format: 'uint32', values: frame.visibility}
    },
    operations: [
      new GPURasterMaskWarpOperation({
        grid: frame.grid,
        input: {format, values: 'source'},
        flow: {u: 'horizontal', v: 'vertical'},
        visibility: 'visible',
        sampling: frame.sampling,
        output: {
          values: 'warped',
          validity: 'validity',
          coverage: 'coverage',
          status: {complete: 'complete', unresolvedCount: 'unresolved'}
        }
      })
    ],
    outputs: ['warped', 'validity', 'coverage', 'complete', 'unresolved']
  });
  expect(Array.from(result['warped'])).toEqual(expected.values);
  expect(Array.from(result['coverage'])).toEqual(expected.coverage);
  expect(Array.from(result['validity'])).toEqual(expected.validity);
  expect(Array.from(result['complete'])).toEqual([expected.complete]);
  expect(Array.from(result['unresolved'])).toEqual([expected.unresolvedCount]);
});

it('matches the nearest reference for half-pixel boundaries on a one-row raster', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createRasterTimeSeriesHarness(device);
  const frame = nearestBoundaryFrame();
  const pixelCount = frame.source.length;
  const result = await harness.run(
    new GPURasterMaskWarp({
      grid: frame.grid,
      input: {
        id: 'instances',
        format: 'uint32',
        storage: {kind: 'buffer', values: harness.integers(frame.source)}
      },
      flow: {u: harness.floats(frame.horizontal), v: harness.floats(frame.vertical)},
      visibility: harness.integers(frame.visibility),
      sampling: frame.sampling,
      output: {
        values: harness.output('values', 'uint32', pixelCount),
        validity: harness.output('validity', 'uint32', pixelCount),
        coverage: harness.output('coverage', 'uint32', pixelCount)
      }
    })
  );
  const expected = warpRasterMaskReference(frame);
  expect(result).toEqual({
    values: expected.values,
    validity: expected.validity,
    coverage: expected.coverage
  });
});

it.each([
  'bilinear',
  'nearest'
] as const)('lowers and runs the %s probability warp', async sampling => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const frame = fractionalProbabilityFrame();
  const result = await runOperationGraph(device, {
    inputs: {
      probabilities: {format: 'float32', values: frame.source},
      previousValidity: {format: 'uint32', values: frame.sourceValidity},
      horizontal: {format: 'float32', values: frame.horizontal},
      vertical: {format: 'float32', values: frame.vertical},
      visible: {format: 'uint32', values: frame.visibility}
    },
    operations: [
      new GPURasterMaskWarpOperation({
        grid: frame.grid,
        input: {format: 'float32', values: 'probabilities', validity: 'previousValidity'},
        flow: {u: 'horizontal', v: 'vertical'},
        visibility: 'visible',
        sampling,
        output: {
          values: 'warped',
          validity: 'validity',
          coverage: 'coverage',
          status: {unresolvedCount: 'unresolved'}
        }
      })
    ],
    outputs: ['warped', 'validity', 'coverage', 'unresolved']
  });
  const expected = warpRasterMaskReference({...frame, sampling});
  expect(Array.from(result['coverage'])).toEqual(expected.coverage);
  expect(Array.from(result['validity'])).toEqual(expected.validity);
  expect(Array.from(result['unresolved'])).toEqual([expected.unresolvedCount]);
  const values = result['warped'];
  expect(values).toHaveLength(expected.values.length);
  for (const [index, reference] of expected.values.entries()) {
    if (expected.validity[index]) {
      expect(Number.isFinite(values[index])).toBe(true);
      expect(Math.abs(values[index] - reference)).toBeLessThanOrEqual(1e-6);
    } else {
      expect(values[index]).toBeNaN();
    }
  }
});

it('counts unavailable probabilities across the 256-row reduction boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const grid = {width: 17, height: 17};
  const pixelCount = grid.width * grid.height;
  const source = new Float32Array(pixelCount).fill(0.75);
  source[255] = NaN;
  source[256] = Infinity;
  const visibility = new Uint32Array(pixelCount).fill(1);
  visibility[288] = 0;
  const displacement = new Float32Array(pixelCount);
  const harness = createRasterTimeSeriesHarness(device);
  const result = await harness.run(
    new GPURasterMaskWarp({
      grid,
      input: {
        id: 'probabilities',
        format: 'float32',
        storage: {kind: 'buffer', values: harness.floats(source)}
      },
      flow: {u: harness.floats(displacement), v: harness.floats(displacement)},
      visibility: harness.integers(visibility),
      sampling: 'bilinear',
      output: {
        values: harness.output('values', 'float32', pixelCount),
        validity: harness.output('validity', 'uint32', pixelCount),
        coverage: harness.output('coverage', 'uint32', pixelCount),
        status: {unresolvedCount: harness.output('unresolvedCount', 'uint32', 1)}
      }
    })
  );
  const expected = warpRasterMaskReference({
    grid,
    source,
    visibility,
    horizontal: displacement,
    vertical: displacement,
    sampling: 'bilinear'
  });
  expect(expected.unresolvedCount).toBe(3);
  expect(result).toEqual({
    values: expected.values,
    validity: expected.validity,
    coverage: expected.coverage,
    unresolvedCount: [expected.unresolvedCount]
  });
});
