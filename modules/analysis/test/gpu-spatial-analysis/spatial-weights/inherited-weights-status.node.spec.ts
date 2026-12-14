// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphVectorFormat,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {CPUSpatialWeightsAlgebraOperation} from '../../../src/gpu-spatial-analysis/spatial-weights/cpu-spatial-weights-algebra-operation';
import {GPUChunkedSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-algebra';
import {GPUChunkedSpatialWeightsTranspose} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-chunked-spatial-weights-transpose';
import {GPUIslandAttachment} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment';
import {GPUSpatialWeightsAlgebraOperation} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra-operation';
import {GPUSpatialWeightsAlgebra} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-spatial-weights-algebra';
import {
  describeGPUSpatialWeights,
  type GPUSpatialWeights
} from '../../../src/gpu-spatial-analysis/spatial-weights/spatial-weights';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {executeCommandNodesOnCPU} from '../segment-intersection/wgsl-graph-executor';
import {createReviewSetup} from './audit-weights-a-review.test-utils';

const INFORMATION = {rowCount: 2, transform: 'binary', symmetric: true} as const;

useCPUExecutorTestHooks();

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const weights = (name: string): GPUSpatialWeights => ({
    offsets: createTransientView(graph, `${name}-offsets`, 'uint32', 3),
    neighbors: createTransientView(graph, `${name}-neighbors`, 'uint32', 4),
    weights: createTransientView(graph, `${name}-weights`, 'float32', 4)
  });
  const status = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {device, graph, weights, status};
}

it.each([
  'complete',
  'overflow',
  'candidateOverflow',
  'iterationLimitReached',
  'converged'
] as const)('weights descriptions retain inherited %s and refuse a different view', field => {
  const {device, weights, status} = createFixture();
  try {
    const inheritedView = status('inherited');
    const input = {...weights('input'), status: {[field]: inheritedView}};
    for (const descriptionStatus of [
      undefined,
      {},
      {[field]: undefined},
      {[field]: inheritedView}
    ]) {
      expect(
        describeGPUSpatialWeights(input, {information: INFORMATION, status: descriptionStatus})
          .status?.[field]
      ).toBe(inheritedView);
    }
    expect(() =>
      describeGPUSpatialWeights(input, {
        information: INFORMATION,
        status: {[field]: status('replacement')}
      })
    ).toThrow(`description.status.${field} must use the inherited view`);
  } finally {
    device.destroy();
  }
});

it('weights descriptions require a completeness certificate to accompany its loss evidence', () => {
  const {device, weights, status} = createFixture();
  try {
    const input = weights('input');
    const complete = status('complete');
    const candidateOverflow = status('candidate-overflow');
    expect(() =>
      describeGPUSpatialWeights(
        {...input, status: {candidateOverflow}},
        {information: INFORMATION, status: {complete}}
      )
    ).toThrow(/status.complete must be supplied together/);
    const certified = {...input, status: {complete}};
    for (const descriptionStatus of [
      {candidateOverflow},
      {...certified.status, candidateOverflow}
    ]) {
      expect(() =>
        describeGPUSpatialWeights(certified, {
          information: INFORMATION,
          status: descriptionStatus
        })
      ).toThrow(/description.status.candidateOverflow is not covered by inherited status.complete/);
    }
    expect(
      describeGPUSpatialWeights(
        {...input, status: {candidateOverflow}},
        {information: INFORMATION, status: {candidateOverflow, complete}}
      ).status
    ).toStrictEqual({candidateOverflow, complete});
    expect(
      describeGPUSpatialWeights(
        {...input, status: {candidateOverflow, complete}},
        {information: INFORMATION, status: {complete}}
      ).status
    ).toStrictEqual({candidateOverflow, complete});
    expect(
      describeGPUSpatialWeights(
        {...input, status: {candidateOverflow, requiredCount: status('required-count')}},
        {information: INFORMATION, status: {requiredCount: undefined}}
      ).status
    ).toStrictEqual({candidateOverflow, requiredCount: undefined});
    expect(describeGPUSpatialWeights(input, {information: INFORMATION}).status).toBeUndefined();
  } finally {
    device.destroy();
  }
});

it.each([
  'enumerable',
  'prototype',
  'shared'
] as const)('a weights description reads a %s certificate getter once', kind => {
  const {device, weights, status} = createFixture();
  try {
    const complete = status('complete');
    const secondView = status('second-view');
    let reads = 0;
    const certificate = {
      get complete() {
        return ++reads === 1 ? complete : secondView;
      }
    };
    const input = {
      ...weights('input'),
      status: kind === 'prototype' ? Object.create(certificate) : certificate
    };
    const described = describeGPUSpatialWeights(input, {
      information: INFORMATION,
      ...(kind === 'shared' ? {status: certificate} : {})
    });
    expect(reads).toBe(1);
    expect(described.status?.complete).toBe(complete);
  } finally {
    device.destroy();
  }
});

it.each([
  'iterationLimitReached',
  'converged'
] as const)('weights producers that cannot interpret %s refuse it at construction', field => {
  const {device, graph, weights, status} = createFixture();
  try {
    const input = {...weights('input'), status: {[field]: status('stopping-evidence')}};
    const destination = {...weights('output'), status: {overflow: status('overflow')}};
    expect(
      () =>
        new GPUSpatialWeightsAlgebra({
          operation: 'union',
          left: weights('left'),
          right: input,
          output: destination
        })
    ).toThrow(`spatial-weights-algebra right.status.${field} is unsupported`);
    expect(
      () =>
        new GPUIslandAttachment({
          weights: input,
          positions: createTransientView(graph, 'positions', 'float32x2', 2),
          output: {
            ...destination,
            attachment: createTransientView(graph, 'attachment', 'uint32', 2),
            added: createTransientView(graph, 'added', 'uint32', 4)
          }
        })
    ).toThrow(`island-attachment weights.status.${field} is unsupported`);
  } finally {
    device.destroy();
  }
});

it('packed selfWeight checks its active operand when a binary configuration is spread in', () => {
  const {device, weights, status} = createFixture();
  try {
    const stopping = {iterationLimitReached: status('iteration-limit')};
    const binary = {left: weights('left'), right: weights('right')};
    const props = {
      ...binary,
      operation: 'selfWeight',
      weights: weights('source'),
      selfWeight: 1,
      output: {...weights('output'), status: {overflow: status('overflow')}}
    } as const;
    expect(
      () => new GPUSpatialWeightsAlgebra({...props, weights: {...props.weights, status: stopping}})
    ).toThrow('spatial-weights-algebra weights.status.iterationLimitReached is unsupported');
    const withUnusedStopping = {...props, left: {...binary.left, status: stopping}};
    expect(() => new GPUSpatialWeightsAlgebra(withUnusedStopping)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it.each([
  'complete',
  'converged',
  'iterationLimitReached'
] as const)('named weights algebra refuses operand %s before graph projection', field => {
  const status = {overflow: 'input-overflow', [field]: 'unsupported'};
  const props = {
    operation: 'selfWeight',
    weights: {
      offsets: 'input-offsets',
      neighbors: 'input-neighbors',
      weights: 'input-weights',
      status
    },
    selfWeight: 1,
    rowCount: 2,
    capacity: 4,
    output: {
      offsets: 'output-offsets',
      neighbors: 'output-neighbors',
      weights: 'output-weights',
      status: {overflow: 'overflow', candidateOverflow: 'candidate-overflow'}
    }
  } as const;
  for (const Operation of [GPUSpatialWeightsAlgebraOperation, CPUSpatialWeightsAlgebraOperation]) {
    expect(() => new Operation(props)).toThrow(
      `spatial-weights-algebra weights.status.${field} is unsupported`
    );
  }
});

it('named weights algebra selects selfWeight through validation, declarations and execution', async () => {
  const {device, weights, status} = createFixture();
  try {
    const graphNames = (name: string) => ({
      offsets: `${name}-offsets`,
      neighbors: `${name}-neighbors`,
      weights: `${name}-weights`
    });
    const binary = {
      left: graphNames('left'),
      right: graphNames('right'),
      weightRule: 'left'
    } as const;
    const props = {
      ...binary,
      operation: 'selfWeight',
      weights: graphNames('input'),
      selfWeight: 1,
      rowCount: 2,
      capacity: 4,
      output: {...graphNames('output'), status: {overflow: 'output-overflow'}}
    } as const;
    const activeCertificate = {
      ...props,
      weights: {...props.weights, status: {overflow: 'input-overflow', complete: 'active'}}
    };
    const inactiveCertificate = {...props, left: {...props.left, status: {complete: 'inactive'}}};
    for (const Operation of [
      GPUSpatialWeightsAlgebraOperation,
      CPUSpatialWeightsAlgebraOperation
    ]) {
      expect(() => new Operation(activeCertificate)).toThrow(
        'spatial-weights-algebra weights.status.complete is unsupported'
      );
      expect(() => new Operation(inactiveCertificate)).not.toThrow();
    }

    const gpu = new GPUSpatialWeightsAlgebraOperation(props);
    const cpu = new CPUSpatialWeightsAlgebraOperation(props);
    const source = weights('input');
    const destination = weights('output');
    const views: Record<string, GraphDataView> = {
      sourceOffsets: source.offsets,
      sourceNeighbors: source.neighbors,
      sourceWeights: source.weights,
      offsets: destination.offsets,
      neighbors: destination.neighbors,
      weights: destination.weights,
      overflow: status('output-overflow')
    };
    const getView = <Format extends GPUGraphVectorFormat>(port: string) => {
      expect(views[port]).toBeDefined();
      return views[port] as GraphDataView<Format>;
    };
    const inputPorts = {
      sourceOffsets: props.weights.offsets,
      sourceNeighbors: props.weights.neighbors,
      sourceWeights: props.weights.weights
    };
    expect(gpu.inputs).toEqual(inputPorts);
    expect(cpu.inputs).toEqual(inputPorts);
    expect(gpu.createContributor(getView)).toBeInstanceOf(GPUSpatialWeightsAlgebra);

    const vector = (format: 'uint32' | 'float32', values: Uint32Array | Float32Array) => ({
      format,
      length: values.length,
      chunks: [{values, length: values.length}],
      pack: () => values
    });
    const result = await cpu.execute({
      inputs: {
        sourceOffsets: vector('uint32', Uint32Array.of(0, 1, 2)),
        sourceNeighbors: vector('uint32', Uint32Array.of(1, 0)),
        sourceWeights: vector('float32', Float32Array.of(2, 4))
      }
    });
    expect(result[props.output.offsets]).toEqual(Uint32Array.of(0, 2, 4));
    expect(result[props.output.neighbors]).toEqual(Uint32Array.of(0, 1, 0, 1));
    expect(result[props.output.weights]).toEqual(Float32Array.of(1, 2, 4, 1));
  } finally {
    device.destroy();
  }
});

it('chunked weights algebra refuses stopping evidence on the matrix and on a child', () => {
  const {device, weights, status} = createFixture();
  try {
    const chunk = {rowStart: 0, rowCount: 2, weights: weights('input')};
    const props = {
      operation: 'selfWeight',
      selfWeight: 1,
      output: {
        chunks: [
          {...chunk, weights: {...weights('output'), status: {overflow: status('overflow')}}}
        ]
      }
    } as const;
    expect(
      () =>
        new GPUChunkedSpatialWeightsAlgebra({
          ...props,
          weights: {rowCount: 2, chunks: [chunk], status: {converged: status('converged')}}
        })
    ).toThrow('chunked-spatial-weights-algebra weights.status.converged is unsupported');
    expect(
      () =>
        new GPUChunkedSpatialWeightsAlgebra({
          ...props,
          weights: {
            rowCount: 2,
            chunks: [
              {
                ...chunk,
                weights: {...chunk.weights, status: {iterationLimitReached: status('limit')}}
              }
            ]
          }
        })
    ).toThrow(
      'chunked-spatial-weights-algebra weights.chunks[0].weights.status.iterationLimitReached is unsupported'
    );
  } finally {
    device.destroy();
  }
});

it('packed chunked-weights transpose forwards the matrix certificate only without child evidence', () => {
  const {device, weights, status} = createFixture();
  try {
    const complete = status('complete');
    const chunk = {rowStart: 0, rowCount: 2, weights: weights('input')};
    const input = {rowCount: 2, chunks: [chunk], status: {complete}};
    const forwarded = new GPUChunkedSpatialWeightsTranspose({
      weights: input,
      output: weights('forwarded')
    });
    expect(forwarded.outputWeights.status).toStrictEqual({complete});

    const aggregated = new GPUChunkedSpatialWeightsTranspose({
      weights: {
        ...input,
        chunks: [
          {...chunk, weights: {...chunk.weights, status: {overflow: status('child-overflow')}}}
        ]
      },
      output: weights('aggregated')
    });
    expect(aggregated.outputWeights.status).toStrictEqual({
      candidateOverflow: expect.anything(),
      complete: expect.anything()
    });
    expect(aggregated.outputWeights.status?.complete).not.toBe(complete);
  } finally {
    device.destroy();
  }
});

it.each([
  ['packed', 3, 1],
  ['packed', 4, 0],
  ['chunked', 3, 1],
  ['chunked', 4, 0]
] as const)('%s algebra preserves the certificate rule at capacity %i', (layout, capacity, overflow) => {
  const {device, graph, input, output, memory, view} = createReviewSetup();
  try {
    const complete = input(Uint32Array.of(1), 'uint32');
    const candidateOverflow = input(Uint32Array.of(0), 'uint32');
    const inputIncomplete = view('uint32', 1);
    const weights = {
      offsets: input(Uint32Array.of(0, 1, 2), 'uint32'),
      neighbors: input(Uint32Array.of(1, 0), 'uint32'),
      weights: input(Float32Array.of(2, 4), 'float32'),
      status: {complete, candidateOverflow}
    };
    const destination = output(2, capacity);
    const operation = {operation: 'selfWeight', selfWeight: 1} as const;
    const producer =
      layout === 'packed'
        ? new GPUSpatialWeightsAlgebra({
            ...operation,
            weights,
            output: {...destination, status: {...destination.status, inputIncomplete}}
          })
        : new GPUChunkedSpatialWeightsAlgebra({
            ...operation,
            weights: {rowCount: 2, chunks: [{rowStart: 0, rowCount: 2, weights}]},
            output: {
              status: {inputIncomplete},
              chunks: [{rowStart: 0, rowCount: 2, weights: destination}]
            }
          });
    const status = producer.outputWeights.status!;
    const nodes = producer.getCommandNodes(graph);
    // Maintainer decision of 2026-12-01 (item 6) reverses CPL-03: candidateOverflow is capacity only.
    for (const [certified, capacityLoss] of [
      [1, 0],
      [0, 0],
      [1, 1],
      [1, 0]
    ]) {
      memory.write(complete, Uint32Array.of(certified));
      memory.write(candidateOverflow, Uint32Array.of(capacityLoss));
      executeCommandNodesOnCPU(nodes, memory);
      expect(memory.readUint32(status.overflow!)[0]).toBe(overflow);
      expect(memory.readUint32(status.candidateOverflow!)[0]).toBe(capacityLoss);
      expect(memory.readUint32(inputIncomplete)[0]).toBe(1 - certified);
      expect(memory.readUint32(status.complete!)[0]).toBe(overflow || capacityLoss ? 0 : certified);
    }
  } finally {
    device.destroy();
  }
});
