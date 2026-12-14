// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {CPUSpatialWeightsAlgebraOperation} from '../../../src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-algebra-operation';
import {GPUSpatialWeightsAlgebraOperation} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra-operation';
import {GPUSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra';
import {GPUChunkedSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-algebra';
import {GPUSpatialWeightsTransform} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-transform';
import {GPUChunkedSpatialWeightsTransform} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transform';
import {GPUSpatialWeightsTranspose} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-transpose';
import {GPUChunkedSpatialWeightsTranspose} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transpose';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {executeCommandNodesOnCPU} from '../segment-intersection/wgsl-graph-executor';
import {createReviewSetup} from './audit-weights-a-review.test-utils';

useCPUExecutorTestHooks();

const ROUTES = [
  'algebra',
  'chunked-algebra',
  'transform',
  'chunked-transform',
  'transpose',
  'chunked-to-packed-transpose',
  'chunked-to-chunked-transpose'
] as const;

function createProducer(
  setup: ReturnType<typeof createReviewSetup>,
  route: (typeof ROUTES)[number],
  inputIncomplete?: GraphDataView<'uint32'>,
  complete?: GraphDataView<'uint32'>
) {
  const weights = {
    offsets: setup.input(Uint32Array.of(0, 1, 2), 'uint32'),
    neighbors: setup.input(Uint32Array.of(1, 0), 'uint32'),
    weights: setup.input(Float32Array.of(2, 4), 'float32'),
    status: {complete}
  };
  const range = {rowStart: 0, rowCount: 2};
  const chunked = {rowCount: 2, chunks: [{...range, weights}]};
  const status = {inputIncomplete};
  const algebra = {operation: 'selfWeight', selfWeight: 1} as const;
  const output = setup.output(2, 4);
  switch (route) {
    case 'algebra':
      return new GPUSpatialWeightsAlgebra({
        ...algebra,
        weights,
        output: {...output, status: {...output.status, ...status}}
      });
    case 'chunked-algebra':
      return new GPUChunkedSpatialWeightsAlgebra({
        ...algebra,
        weights: chunked,
        output: {status, chunks: [{...range, weights: output}]}
      });
    case 'transform':
      return new GPUSpatialWeightsTransform({operation: 'binary', weights, output: {status}});
    case 'chunked-transform':
      return new GPUChunkedSpatialWeightsTransform({
        operation: 'binary',
        weights: chunked,
        output: {status}
      });
    case 'transpose':
      return new GPUSpatialWeightsTranspose({weights, output: {...setup.weights(), status}});
    case 'chunked-to-packed-transpose':
      return new GPUChunkedSpatialWeightsTranspose({
        weights: chunked,
        output: {...setup.weights(), status}
      });
    case 'chunked-to-chunked-transpose':
      return new GPUChunkedSpatialWeightsTranspose({
        weights: chunked,
        output: {
          status,
          chunks: [
            {
              ...range,
              weights: {...output, status: {...output.status, count: setup.view('uint32', 1)}}
            }
          ]
        }
      });
  }
}

it.each(
  ROUTES
)('%s validates the diagnostic shape and refuses aliasing an input certificate', route => {
  const setup = createReviewSetup();
  try {
    const complete = setup.view('uint32', 1);
    expect(() => createProducer(setup, route, setup.view('uint32', 2), complete)).toThrow(
      /output.status.inputIncomplete length/
    );
    expect(() => createProducer(setup, route, setup.view('float32', 1) as never, complete)).toThrow(
      /output.status.inputIncomplete/
    );
    expect(() => createProducer(setup, route, complete, complete)).toThrow(
      /output.status.inputIncomplete.*conflicts/
    );
  } finally {
    setup.device.destroy();
  }
});

it.each(
  ROUTES
)('%s clears the caller destination each time when no certificate is supplied', route => {
  const setup = createReviewSetup();
  try {
    const inputIncomplete = setup.view('uint32', 1);
    const producer = createProducer(setup, route, inputIncomplete);
    expect(producer.outputWeights.status?.complete).toBeUndefined();
    expect(producer.outputWeights.status ?? {}).not.toHaveProperty('inputIncomplete');
    const nodes = producer.getCommandNodes(setup.graph);
    for (const initial of [99, 1]) {
      setup.memory.write(inputIncomplete, Uint32Array.of(initial));
      executeCommandNodesOnCPU(nodes, setup.memory);
      expect(setup.memory.readUint32(inputIncomplete)[0]).toBe(0);
    }
  } finally {
    setup.device.destroy();
  }
});

it('chunked transpose retains failures from all three diagnostic batches', () => {
  const setup = createReviewSetup();
  try {
    const chunks = Array.from({length: 15}, (_, rowStart) => ({
      rowStart,
      rowCount: 1,
      weights: {
        offsets: setup.input(Uint32Array.of(0, 1), 'uint32'),
        neighbors: setup.input(Uint32Array.of((rowStart + 1) % 15), 'uint32'),
        weights: setup.input(Float32Array.of(1), 'float32'),
        status: {complete: setup.input(Uint32Array.of(1), 'uint32')}
      }
    }));
    const weights = {rowCount: chunks.length, chunks};
    const transpose = new GPUChunkedSpatialWeightsTranspose({
      weights,
      output: setup.weights(15, 15)
    });
    const inputIncomplete = setup.view('uint32', 1);
    const withDiagnostic = new GPUChunkedSpatialWeightsTranspose({
      id: 'with-diagnostic',
      weights,
      output: {...setup.weights(15, 15), status: {inputIncomplete}}
    });
    const nodes = withDiagnostic.getCommandNodes(setup.graph);
    expect(withDiagnostic.estimatedCommandNodeCount - transpose.estimatedCommandNodeCount).toBe(3);
    expect(
      nodes.filter(node => node.id.startsWith('with-diagnostic-input-incomplete-'))
    ).toHaveLength(3);
    for (const failedIndex of [0, 7, 14, undefined]) {
      for (const [index, chunk] of chunks.entries()) {
        setup.memory.write(
          chunk.weights.status.complete,
          Uint32Array.of(Number(index !== failedIndex))
        );
      }
      const value = Number(failedIndex === undefined);
      executeCommandNodesOnCPU(nodes, setup.memory);
      expect(setup.memory.readUint32(inputIncomplete)[0]).toBe(1 - value);
      expect(
        setup.memory.readUint32(withDiagnostic.outputWeights.status!.candidateOverflow!)[0]
      ).toBe(0);
      expect(setup.memory.readUint32(withDiagnostic.outputWeights.status!.complete!)[0]).toBe(
        value
      );
    }
  } finally {
    setup.device.destroy();
  }
});

it.each([
  'packed',
  'chunked'
] as const)('%s transpose rejects a correction aliasing its aggregate certificate before lowering', layout => {
  const setup = createReviewSetup();
  try {
    const part = {rowStart: 0, rowCount: 2};
    const weights = {
      rowCount: 2,
      chunks: [
        {...part, weights: {...setup.weights(), status: {complete: setup.view('uint32', 1)}}}
      ]
    };
    const destination = setup.output(2, 2);
    const inputIncomplete = setup.view('uint32', 1);
    const status = {inputIncomplete};
    const output =
      layout === 'packed'
        ? {...setup.weights(), status}
        : {
            chunks: [
              {
                ...part,
                weights: {
                  ...destination,
                  status: {...destination.status, count: setup.view('uint32', 1)}
                }
              }
            ],
            status
          };
    const transpose = new GPUChunkedSpatialWeightsTranspose({weights, output});
    const certificate = transpose.outputWeights.status?.complete;
    expect(certificate).toBeDefined();
    status.inputIncomplete = certificate!;
    expect(() => transpose.getCommandNodes(setup.graph)).toThrow(/aggregate status.*conflicts/);
    status.inputIncomplete = inputIncomplete;
    expect(() => transpose.getCommandNodes(setup.graph)).not.toThrow();
  } finally {
    setup.device.destroy();
  }
});

it('does not let inputIncomplete overwrite a neighbor-search count', () => {
  const setup = createReviewSetup();
  try {
    const neighborCounts = setup.input(Uint32Array.of(1), 'uint32');
    const weights = {...setup.weights(1, 1), neighborCounts};
    const output = setup.output(1, 1);
    const status = {inputIncomplete: neighborCounts};
    expect(
      () => new GPUSpatialWeightsTransform({operation: 'binary', weights, output: {status}})
    ).toThrow(/output.status.inputIncomplete.*conflicts/);
    expect(
      () =>
        new GPUSpatialWeightsAlgebra({
          operation: 'union',
          left: weights,
          right: weights,
          output: {...output, status: {...output.status, ...status}}
        })
    ).toThrow(/output.status.inputIncomplete.*conflicts/);
    expect(setup.memory.readUint32(neighborCounts)[0]).toBe(1);
  } finally {
    setup.device.destroy();
  }
});

it('can retry a certified chunked transform after output validation fails', () => {
  const setup = createReviewSetup();
  try {
    const weights = {
      rowCount: 2,
      chunks: [
        {
          rowStart: 0,
          rowCount: 2,
          weights: {...setup.weights(), status: {complete: setup.view('uint32', 1)}}
        }
      ]
    };
    const props = {id: 'transform-retry', operation: 'binary' as const, weights};
    expect(() => new GPUChunkedSpatialWeightsTransform({...props, output: []})).toThrow(
      /output must hold one entry per chunk/
    );
    const corrected = new GPUChunkedSpatialWeightsTransform({
      ...props,
      output: [setup.view('float32', 2)]
    });
    expect(corrected.outputWeights.status?.complete).toBeDefined();
  } finally {
    setup.device.destroy();
  }
});

it('refuses a packed weights operand with a child-only certificate', () => {
  const setup = createReviewSetup();
  try {
    const packed = setup.weights();
    const hybrid = {
      ...packed,
      chunks: [
        {
          rowStart: 0,
          rowCount: 2,
          weights: {...packed, status: {complete: setup.input(Uint32Array.of(0), 'uint32')}}
        }
      ]
    };
    for (const name of ['left', 'right'] as const) {
      expect(
        () =>
          new GPUSpatialWeightsAlgebra({
            operation: 'union',
            left: packed,
            right: packed,
            [name]: hybrid,
            output: setup.output()
          })
      ).toThrow(new RegExp(`${name}\.chunks`));
    }
    expect(
      () =>
        new GPUSpatialWeightsAlgebra({
          operation: 'selfWeight',
          weights: hybrid,
          selfWeight: 1,
          output: setup.output()
        })
    ).toThrow(/weights\.chunks/);
  } finally {
    setup.device.destroy();
  }
});

it.each([
  GPUSpatialWeightsAlgebraOperation,
  CPUSpatialWeightsAlgebraOperation
])('%s refuses a named packed operand with a child-only certificate', Operation => {
  const packed = {offsets: 'offsetsIn', neighbors: 'neighborsIn', weights: 'weightsIn'};
  const hybrid = {
    ...packed,
    chunks: [
      {
        rowStart: 0,
        rowCount: 2,
        weights: {...packed, status: {complete: 'childComplete'}}
      }
    ]
  };
  const common = {
    rowCount: 2,
    capacity: 2,
    output: {
      offsets: 'offsetsOut',
      neighbors: 'neighborsOut',
      weights: 'weightsOut',
      status: {overflow: 'overflowOut'}
    }
  };
  for (const name of ['left', 'right'] as const) {
    expect(
      () =>
        new Operation({operation: 'union', left: packed, right: packed, [name]: hybrid, ...common})
    ).toThrow(new RegExp(`${name}\.chunks`));
  }
  expect(
    () => new Operation({operation: 'selfWeight', selfWeight: 1, weights: hybrid, ...common})
  ).toThrow(/weights\.chunks/);
});

it.each([
  'packed',
  'chunked'
] as const)('%s transform publishes and writes the first diagnostic view', layout => {
  const setup = createReviewSetup();
  try {
    const first = setup.input(Uint32Array.of(17), 'uint32');
    const second = setup.input(Uint32Array.of(23), 'uint32');
    let statusReads = 0;
    let diagnosticReads = 0;
    const status = {
      get inputIncomplete() {
        return ++diagnosticReads === 1 ? first : second;
      }
    };
    const output = {
      get status() {
        return ++statusReads === 1 ? status : undefined;
      }
    };
    const weights = setup.weights();
    const producer =
      layout === 'packed'
        ? new GPUSpatialWeightsTransform({operation: 'binary', weights, output})
        : new GPUChunkedSpatialWeightsTransform({
            operation: 'binary',
            weights: {rowCount: 2, chunks: [{rowStart: 0, rowCount: 2, weights}]},
            output
          });
    const published = producer.props.output;
    expect(published && 'status' in published && published.status?.inputIncomplete).toBe(first);
    executeCommandNodesOnCPU(producer.getCommandNodes(setup.graph), setup.memory);
    expect(setup.memory.readUint32(first)[0]).toBe(0);
    expect(setup.memory.readUint32(second)[0]).toBe(23);
    expect(statusReads).toBe(1);
    expect(diagnosticReads).toBe(1);
  } finally {
    setup.device.destroy();
  }
});

it.each([
  ['packed', 'inherited'],
  ['packed', 'non-enumerable'],
  ['chunked', 'inherited'],
  ['chunked', 'non-enumerable']
] as const)('%s transform rejects a defined %s unsupported destination', (layout, kind) => {
  const setup = createReviewSetup();
  try {
    let diagnosticReads = 0;
    let unsupportedReads = 0;
    const destination = setup.view('uint32', 1);
    const certificate = setup.view('uint32', 1);
    const status = {
      get inputIncomplete() {
        diagnosticReads++;
        return destination;
      }
    };
    const unsupported = {
      get complete() {
        unsupportedReads++;
        return certificate;
      }
    };
    if (kind === 'inherited') Object.setPrototypeOf(status, unsupported);
    else
      Object.defineProperty(status, 'complete', {
        ...Object.getOwnPropertyDescriptor(unsupported, 'complete'),
        enumerable: false
      });

    const output = {status};
    const weights = setup.weights();
    expect(() =>
      layout === 'packed'
        ? new GPUSpatialWeightsTransform({operation: 'binary', weights, output})
        : new GPUChunkedSpatialWeightsTransform({
            operation: 'binary',
            weights: {rowCount: 2, chunks: [{rowStart: 0, rowCount: 2, weights}]},
            output
          })
    ).toThrow(/output.status.complete is unsupported/);
    expect([diagnosticReads, unsupportedReads]).toEqual([1, 1]);
  } finally {
    setup.device.destroy();
  }
});

it.each([
  ['packed', 'weights port'],
  ['packed', 'status map'],
  ['chunked', 'weights port'],
  ['chunked', 'status map']
] as const)('%s algebra captures a shared %s once for both operands', (layout, shared) => {
  const setup = createReviewSetup();
  try {
    let reads = 0;
    const first = setup.input(Uint32Array.of(0), 'uint32');
    const second = setup.input(Uint32Array.of(1), 'uint32');
    const status = {
      get complete() {
        return ++reads === 1 ? first : second;
      }
    };
    const weights = {...setup.weights(2, 2), status};
    const right = shared === 'weights port' ? weights : {...weights};
    const range = {rowStart: 0, rowCount: 2};
    const leftChunks = {rowCount: 2, chunks: [{...range, weights: setup.weights(2, 2)}], status};
    const producer =
      layout === 'packed'
        ? new GPUSpatialWeightsAlgebra({
            operation: 'union',
            left: weights,
            right,
            output: setup.output(2, 4)
          })
        : new GPUChunkedSpatialWeightsAlgebra({
            operation: 'union',
            left: leftChunks,
            right: shared === 'weights port' ? leftChunks : {...leftChunks},
            output: {chunks: [{...range, weights: setup.output(2, 4)}]}
          });
    if (producer.props.operation !== 'union') throw new Error('expected union');
    expect(producer.props.left.status?.complete).toBe(first);
    expect(producer.props.right.status?.complete).toBe(first);
    expect(reads).toBe(1);
  } finally {
    setup.device.destroy();
  }
});

it('chunked-to-packed transpose plans and lowers from one status capture per wiring', () => {
  const setup = createReviewSetup();
  try {
    const first = setup.input(Uint32Array.of(0), 'uint32');
    const second = setup.input(Uint32Array.of(1), 'uint32');
    const destination = setup.view('uint32', 1);
    const unused = setup.view('uint32', 1);
    let certificateReads = 0;
    let destinationReads = 0;
    const weights = {
      rowCount: 2,
      chunks: [{rowStart: 0, rowCount: 2, weights: setup.weights(2, 2)}],
      status: {
        get complete() {
          return ++certificateReads === 1 ? first : second;
        }
      }
    };
    const output = {
      ...setup.weights(2, 4),
      status: {
        get inputIncomplete() {
          return ++destinationReads === 1 ? destination : unused;
        }
      }
    };
    const transpose = new GPUChunkedSpatialWeightsTranspose({weights, output});
    expect([certificateReads, destinationReads]).toEqual([1, 1]);
    certificateReads = destinationReads = 0;
    const nodes = transpose.getCommandNodes(setup.graph);
    expect([certificateReads, destinationReads]).toEqual([1, 1]);
    setup.memory.write(unused, Uint32Array.of(17));
    executeCommandNodesOnCPU(nodes, setup.memory);
    expect(setup.memory.readUint32(destination)[0]).toBe(1);
    expect(setup.memory.readUint32(unused)[0]).toBe(17);

    certificateReads = destinationReads = 0;
    const countedWeights = {...weights, neighborCounts: destination};
    expect(() => new GPUChunkedSpatialWeightsTranspose({weights: countedWeights, output})).toThrow(
      /output.status.inputIncomplete.*conflicts/
    );
  } finally {
    setup.device.destroy();
  }
});
