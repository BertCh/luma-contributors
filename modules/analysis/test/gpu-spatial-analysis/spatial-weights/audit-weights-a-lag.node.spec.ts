// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterEach, beforeEach, expect, it, vi} from 'vitest';
import * as loadBalanced from '../../../src/analysis-core/kernels/load-balanced-for-each';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUSpatialLag} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-lag';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  createLagAuditCase,
  LAG_AUDIT_EXPECTED,
  type LagAuditOptions
} from './audit-weights-a-lag-fixture';

beforeEach(() => {
  // Replace the cooperative CSR walkers, which the serial interpreter cannot execute.
  // The exponent visitor, contributions, bindings, conversion, normalization, chunk output
  // views and loss suppression all come unchanged from GPUSpatialLag.
  // This proves their mathematics/wiring against NumPy; it does not prove merge-path execution.
  vi.spyOn(loadBalanced, 'createLoadBalancedSegmentSumNodes').mockImplementation((graph, props) => {
    if (props.accumulatorType !== 'f32') throw new Error('Lag audit supports only scalar f32 sums');
    const lanes = props.laneCount ?? 1;
    return [
      createWGSLKernelNode(graph, {
        id: `${props.id}-audit-serial-sum`,
        operation: props.operation,
        invocationCount: (props.offsets.length - 1) * lanes,
        bindings: [
          {name: 'auditOffsets', view: props.offsets, type: 'u32', access: 'read'},
          ...props.bindings,
          {name: 'auditOutput', view: props.output, type: 'f32', access: 'read_write'}
        ],
        declarations: props.declarations,
        body: `let row = index / ${lanes}u;
let lane = index % ${lanes}u;
var sum = 0.0;
for (var item = min(auditOffsets[auditOffsetsOffset + row], ${props.itemCapacity}u);
     item < min(auditOffsets[auditOffsetsOffset + row + 1u], ${props.itemCapacity}u); item++) {
  sum += getLoadBalancedContribution(row, item, lane);
}
auditOutput[auditOutputOffset + index] = sum;`
      })
    ];
  });
});
beforeEach(() => {
  vi.spyOn(loadBalanced, 'createLoadBalancedForEachNode').mockImplementation((graph, props) => {
    const lanes = props.laneCount ?? 1;
    return createWGSLKernelNode(graph, {
      id: `${props.id}-audit-serial-visit`,
      operation: props.operation,
      invocationCount: (props.offsets.length - 1) * lanes,
      bindings: [
        {name: 'auditOffsets', view: props.offsets, type: 'u32', access: 'read'},
        ...props.bindings
      ],
      declarations: props.declarations,
      body: `let row = index / ${lanes}u;
let lane = index % ${lanes}u;
for (var item = min(auditOffsets[auditOffsetsOffset + row], ${props.itemCapacity}u);
     item < min(auditOffsets[auditOffsetsOffset + row + 1u], ${props.itemCapacity}u); item++) {
  visitLoadBalancedItem(row, item, lane);
}`
    });
  });
});
afterEach(() => vi.restoreAllMocks());

function executeCase(options: LagAuditOptions) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  let serial = 0;
  const fixture = createLagAuditCase(
    {
      input: (data, format) => {
        const view = createTransientView(graph, `lag-input-${serial++}`, format, data.length);
        memory.write(view, data);
        return view;
      },
      output: length => {
        const backing = createTransientView(graph, `lag-output-${serial++}`, 'float32', length + 2);
        memory.write(backing, new Float32Array(length + 2).fill(-999));
        return graph.createDataView(backing.buffer, {format: 'float32', byteOffset: 4, length});
      }
    },
    options
  );
  return {device, graph, memory, fixture};
}

for (const scenario of Object.keys(LAG_AUDIT_EXPECTED) as LagAuditOptions['scenario'][]) {
  it(`lag ${scenario}: production contribution and normalization shaders match dense oracle in every form`, () => {
    let maximumError = 0;
    for (const chunked of [false, true])
      for (const normalize of [false, true])
        for (const columnCount of [1, 2] as const)
          for (const valueFormat of ['float32', 'uint32'] as const) {
            const {device, graph, memory, fixture} = executeCase({
              scenario,
              chunked,
              normalize,
              columnCount,
              valueFormat
            });
            try {
              executeCommandNodesOnCPU(fixture.contributor.getCommandNodes(graph), memory);
              const actual = Array.from(memory.readFloat32(fixture.output));
              expect(actual.length).toBe(fixture.expected.length);
              for (const [row, value] of actual.entries()) {
                expect(Number.isFinite(value)).toBe(true);
                maximumError = Math.max(maximumError, Math.abs(value - fixture.expected[row]));
                // <=2e-6 covers one final float32 division, including the affine copy up to 41.
                expect(Math.abs(value - fixture.expected[row])).toBeLessThanOrEqual(2e-6);
              }
              const backing = new Float32Array(memory.getBuffer(fixture.output.buffer).backing);
              expect(backing[0]).toBe(-999);
              expect(backing[fixture.output.length + 1]).toBe(-999);
            } finally {
              device.destroy();
            }
          }
    process.stdout.write(`lag ${scenario} maximum absolute output error: ${maximumError}\n`);
  });
}

it('whole/chunked lag suppresses every column for either loss cause and recovers on the same graph', () => {
  for (const chunked of [false, true])
    for (const lossKind of ['overflow', 'candidateOverflow'] as const)
      for (const lossLocation of chunked ? (['outer', 'chunk'] as const) : (['outer'] as const)) {
        const {device, graph, memory, fixture} = executeCase({
          scenario: 'masked',
          chunked,
          normalize: true,
          columnCount: 2,
          valueFormat: 'uint32',
          lossKind,
          lossLocation
        });
        try {
          const nodes = fixture.contributor.getCommandNodes(graph);
          for (const loss of [1, 0]) {
            memory.write(fixture.loss!, Uint32Array.of(loss));
            executeCommandNodesOnCPU(nodes, memory);
            const actual = Array.from(memory.readFloat32(fixture.output));
            for (const [row, value] of actual.entries()) {
              if (loss) expect(value).toBeNaN();
              else {
                expect(Number.isFinite(value)).toBe(true);
                expect(Math.abs(value - fixture.expected[row])).toBeLessThanOrEqual(2e-6);
              }
            }
          }
        } finally {
          device.destroy();
        }
      }
});

it.each([false, true])('R04 F4 captures lag bindings before graph.add (chunked: %s)', chunked => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  try {
    const offsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const neighbors = createTransientView(graph, 'neighbors', 'uint32', 1);
    const weightValues = createTransientView(graph, 'weights', 'float32', 1);
    const inputLoss = createTransientView(graph, 'input-loss', 'uint32', 1);
    const chunkLoss = createTransientView(graph, 'chunk-loss', 'uint32', 1);
    const publishedLoss = createTransientView(graph, 'published-loss', 'uint32', 1);
    const replacementLoss = createTransientView(graph, 'replacement-loss', 'uint32', 1);
    const replacementInputLoss = createTransientView(graph, 'replacement-input-loss', 'uint32', 1);
    const output = createTransientView(graph, 'output', 'float32', 1);
    const replacementOutput = createTransientView(graph, 'replacement-output', 'float32', 1);
    const values = createTransientView(graph, 'values', 'float32', 2);
    const status = {overflow: inputLoss};
    const chunkStatus = {overflow: chunkLoss};
    const packed = {
      offsets,
      neighbors,
      weights: weightValues,
      status: chunked ? chunkStatus : status
    };
    const chunk = {rowStart: 0, rowCount: 1, weights: packed};
    const chunks = [chunk];
    const chunkedPort = {rowCount: 1, status, chunks};
    const props = {
      values,
      output,
      weights: chunked ? chunkedPort : packed,
      status: {overflow: publishedLoss}
    };
    memory.write(offsets, Uint32Array.of(0, 1));
    memory.write(neighbors, Uint32Array.of(0));
    memory.write(weightValues, Float32Array.of(1));
    memory.write(values, Float32Array.of(5, 7));
    memory.write(output, Float32Array.of(-1));
    memory.write(replacementOutput, Float32Array.of(-2));
    memory.write(replacementLoss, Uint32Array.of(99));
    memory.write(inputLoss, Uint32Array.of(1));
    const contributor = new GPUSpatialLag(props);
    status.overflow = replacementInputLoss;
    chunkStatus.overflow = replacementInputLoss;
    packed.neighbors = offsets;
    chunk.rowStart = 2;
    chunks.length = 0;
    props.status.overflow = replacementLoss;
    props.output = replacementOutput;
    props.weights = {...packed, neighbors, status: {overflow: replacementInputLoss}};
    const lower = vi.spyOn(contributor, 'getCommandNodes');
    graph.add(contributor);
    const nodes = lower.mock.results[0].value as ReturnType<typeof contributor.getCommandNodes>;
    expect(contributor.props.output).toBe(output);
    expect(contributor.props.status?.overflow).toBe(publishedLoss);
    for (const [outerFlag, chunkFlag] of chunked
      ? [
          [1, 0],
          [0, 1],
          [0, 0]
        ]
      : [
          [1, 0],
          [0, 0]
        ]) {
      memory.write(inputLoss, Uint32Array.of(outerFlag));
      memory.write(chunkLoss, Uint32Array.of(chunkFlag));
      executeCommandNodesOnCPU(nodes, memory);
      if (outerFlag || chunkFlag) expect(memory.readFloat32(output)[0]).toBeNaN();
      else expect(memory.readFloat32(output)[0]).toBe(5);
      expect(memory.readUint32(publishedLoss)[0]).toBe(outerFlag | chunkFlag);
      expect(memory.readFloat32(replacementOutput)[0]).toBe(-2);
      expect(memory.readUint32(replacementLoss)[0]).toBe(99);
    }
  } finally {
    device.destroy();
  }
});

const LARGE_LAG_MAGNITUDE = 2 ** 80;
const SMALL_LAG_MAGNITUDE = 2 ** -80;
const LAG_OVERFLOW_WEIGHT = 2 ** 127;

it.each([
  {
    name: 'large product',
    values: [LARGE_LAG_MAGNITUDE, 2],
    weights: [LARGE_LAG_MAGNITUDE],
    expected: LARGE_LAG_MAGNITUDE
  },
  {
    name: 'small product',
    values: [SMALL_LAG_MAGNITUDE, 2],
    weights: [SMALL_LAG_MAGNITUDE],
    expected: SMALL_LAG_MAGNITUDE
  },
  {
    name: 'denominator sum',
    values: [0.25, 0.5],
    weights: [LAG_OVERFLOW_WEIGHT, LAG_OVERFLOW_WEIGHT],
    expected: 0.375
  },
  {
    name: 'masked extremes',
    values: [SMALL_LAG_MAGNITUDE, LARGE_LAG_MAGNITUDE],
    weights: [SMALL_LAG_MAGNITUDE, LAG_OVERFLOW_WEIGHT],
    mask: [1, 0],
    expected: SMALL_LAG_MAGNITUDE
  }
])('R04 F5 normalizes $name in packed and chunked lag', ({values, weights, mask, expected}) => {
  for (const chunked of [false, true]) {
    expect(executeNormalizedRangeCase({values, weights, mask, chunked})[0]).toBe(expected);
  }
});

it.each([
  false,
  true
])('keeps the small term after large products cancel (chunked: %s)', chunked => {
  const actual = executeNormalizedRangeCase({
    values: [2 ** 120, -(2 ** 120), 2 ** -120],
    weights: [1, 1, 1],
    chunked
  });
  const expected = Float32Array.of(2 ** -120 / 3, 0);
  expect(new Uint32Array(actual.buffer)).toEqual(new Uint32Array(expected.buffer));
});

it('R04 F5 keeps the ordinary normalized lag words unchanged', () => {
  const values = Float32Array.of(0.7, -1.3);
  const weights = Float32Array.of(1.2, 0.9);
  const numerator = Math.fround(
    Math.fround(values[0] * weights[0]) + Math.fround(values[1] * weights[1])
  );
  const denominator = Math.fround(weights[0] + weights[1]);
  const expectedWords = new Uint32Array(Float32Array.of(numerator / denominator, 0).buffer);
  for (const chunked of [false, true]) {
    const actual = executeNormalizedRangeCase({values, weights, chunked});
    expect(new Uint32Array(actual.buffer)).toEqual(expectedWords);
  }
});

function executeNormalizedRangeCase(options: {
  values: ArrayLike<number>;
  weights: ArrayLike<number>;
  mask?: readonly number[];
  chunked: boolean;
}): Float32Array {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const memory = createCPUGraphMemory();
  const {values, weights, mask, chunked} = options;
  function input<Format extends 'uint32' | 'float32'>(
    id: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) {
    const view = createTransientView(graph, id, format, data.length);
    memory.write(view, data);
    return view;
  }
  try {
    const packed = {
      offsets: input(
        'offsets',
        'uint32',
        Uint32Array.from(chunked ? [0, weights.length] : [0, weights.length, weights.length])
      ),
      neighbors: input(
        'neighbors',
        'uint32',
        Uint32Array.from(weights, (_, index) => index)
      ),
      weights: input('weights', 'float32', Float32Array.from(weights))
    };
    const output = createTransientView(graph, 'output', 'float32', 2);
    const lag = new GPUSpatialLag({
      normalize: true,
      values: input('values', 'float32', Float32Array.from(values)),
      mask: mask ? input('mask', 'uint32', Uint32Array.from(mask)) : undefined,
      output,
      weights: chunked
        ? {
            rowCount: 2,
            chunks: [
              {rowStart: 0, rowCount: 1, weights: packed},
              {
                rowStart: 1,
                rowCount: 1,
                weights: {
                  ...packed,
                  offsets: input('empty-offsets', 'uint32', Uint32Array.of(0, 0))
                }
              }
            ]
          }
        : packed
    });
    executeCommandNodesOnCPU(lag.getCommandNodes(graph), memory);
    return memory.readFloat32(output);
  } finally {
    device.destroy();
  }
}
