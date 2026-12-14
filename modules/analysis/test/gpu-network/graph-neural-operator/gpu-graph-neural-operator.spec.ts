// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUGraphNeuralOperator,
  GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_OPERAND_MAGNITUDE
} from '../../../src/gpu-network/graph-signal-filter/graph-neural-operator/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  type DenseGraphNeuralFixture,
  evaluateDenseGraphNeuralOperator,
  makeDenseGraphNeuralFixture,
  packDenseGraphNeuralAdjacency
} from './graph-neural-operator-reference';

const PADDING_WORDS = 2;
const PREFIX = [999, 888];
const SUFFIX = [777, 666];
const ABSOLUTE_TOLERANCE = 2e-5;

type SparseGraphNeuralFixture = Omit<DenseGraphNeuralFixture, 'adjacency'> & {
  topology: ReturnType<typeof packDenseGraphNeuralAdjacency>;
};

function createInferenceGraph(
  device: Device,
  fixture: DenseGraphNeuralFixture | SparseGraphNeuralFixture,
  {withCertificate = true, captureSafeOffsets = false} = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const bind = <Format extends 'float32' | 'uint32'>(
    format: Format,
    length: number,
    data?: Float32Array | Uint32Array
  ) => {
    const buffer = createOutputBuffer(device, length + 2 * PADDING_WORDS);
    buffers.push(buffer);
    buffer.write(Uint32Array.from(PREFIX));
    buffer.write(Uint32Array.from(SUFFIX), (PADDING_WORDS + length) * 4);
    if (data?.length) buffer.write(data, PADDING_WORDS * 4);
    const handle = importGraphBuffer(graph, `port-${buffers.length}`, buffer, format).buffer;
    const view = graph.createDataView(handle, {format, length, byteOffset: PADDING_WORDS * 4});
    return {
      view,
      buffer,
      write(values: Float32Array | Uint32Array) {
        buffer.write(values, PADDING_WORDS * 4);
      }
    };
  };
  const destroyPorts = () => {
    for (const buffer of buffers) buffer.destroy();
  };
  try {
    const vertexCount = fixture.features.length;
    const inputChannelCount = fixture.features[0].length;
    const messageChannelCount = fixture.messageWeights[0].length;
    const outputChannelCount = fixture.updateBias.length;
    const outputLength = vertexCount * outputChannelCount;
    const topology =
      'topology' in fixture ? fixture.topology : packDenseGraphNeuralAdjacency(fixture.adjacency);
    const offsets = bind('uint32', topology.offsets.length, topology.offsets);
    const neighbors = bind('uint32', topology.neighbors.length, topology.neighbors);
    const edgeWeights = bind('float32', topology.weights.length, topology.weights);
    const features = bind(
      'float32',
      vertexCount * inputChannelCount,
      Float32Array.from(fixture.features.flat())
    );
    const messageWeights = bind(
      'float32',
      inputChannelCount * messageChannelCount,
      Float32Array.from(fixture.messageWeights.flat())
    );
    const updateWeights = bind(
      'float32',
      (inputChannelCount + messageChannelCount) * outputChannelCount,
      Float32Array.from(fixture.updateWeights.flat())
    );
    const updateBias = bind('float32', outputChannelCount, Float32Array.from(fixture.updateBias));
    const mask = fixture.mask && bind('uint32', vertexCount, Uint32Array.from(fixture.mask));
    const certificate = withCertificate ? bind('uint32', 1, Uint32Array.of(1)) : undefined;
    const values = bind('float32', outputLength);
    const validity = bind('uint32', vertexCount);
    const complete = bind('uint32', 1);
    const inputIncomplete = bind('uint32', 1);

    const producer = new GPUGraphNeuralOperator({
      topology: {
        offsets: offsets.view,
        neighbors: neighbors.view,
        weights: edgeWeights.view,
        status: certificate && {complete: certificate.view}
      },
      inputChannelCount,
      messageChannelCount,
      outputChannelCount,
      activation: fixture.activation,
      input: features.view,
      mask: mask?.view,
      weights: {
        message: messageWeights.view,
        update: updateWeights.view,
        updateBias: updateBias.view
      },
      output: {
        values: values.view,
        validity: validity.view,
        status: {complete: complete.view, inputIncomplete: inputIncomplete.view}
      }
    });
    if (captureSafeOffsets) recordWGSLKernelNodes(graph);
    const nodes = producer.getCommandNodes(graph);
    graph.add(nodes);
    const sparseNodes = nodes.filter(node => /-(scalar|workgroup)-row$/.test(node.id));
    const observedOffsets = captureSafeOffsets ? bind('uint32', vertexCount + 1) : undefined;
    if (observedOffsets) {
      const normalization = getWGSLKernelNodeRecord(graph, `${producer.id}-normalize-csr`);
      const safeOffsets = normalization?.bindings.find(
        binding => binding.name === 'safeOffsets'
      )?.view;
      if (!safeOffsets) throw new Error('Expected the normalized CSR offset view');
      expect(safeOffsets.length).toBe(vertexCount + 1);
      expect(sparseNodes).toHaveLength(inputChannelCount);
      for (const node of sparseNodes) {
        const offsetReads = (node.resources ?? []).flatMap(resource => {
          if (
            !('buffer' in resource) ||
            resource.usage !== 'storage-read' ||
            !(resource.buffer instanceof GraphDataView) ||
            resource.buffer.buffer !== safeOffsets.buffer
          ) {
            return [];
          }
          return [{byteOffset: resource.buffer.byteOffset, length: resource.buffer.length}];
        });
        expect(offsetReads).toEqual([
          {byteOffset: safeOffsets.byteOffset, length: vertexCount},
          {byteOffset: safeOffsets.byteOffset + 4, length: vertexCount}
        ]);
      }
      // Read the same graph-owned transient the multiply consumes, without adding a public port.
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'observe-safe-offsets',
          operation: 'GraphNeuralOperatorTest',
          invocationCount: vertexCount + 1,
          bindings: [
            getWGSLKernelBinding('safeOffsets', safeOffsets),
            getWGSLKernelBinding('observedOffsets', observedOffsets.view, 'read_write')
          ],
          body: 'observedOffsets[observedOffsetsOffset + index] = safeOffsets[safeOffsetsOffset + index];'
        })
      );
    }
    const compiled = graph.compile();
    return {
      offsets,
      neighbors,
      edgeWeights,
      features,
      messageWeights,
      updateWeights,
      updateBias,
      mask,
      certificate,
      values,
      sparseNodeIds: sparseNodes.map(node => node.id),
      async readSafeOffsets() {
        if (!observedOffsets) throw new Error('The graph has no offset observation');
        const words = await readUint32(observedOffsets.buffer);
        return words.slice(PADDING_WORDS, PADDING_WORDS + vertexCount + 1);
      },
      async run() {
        submitGraph(device, compiled);
        const [floats, flags, completeWords, incompleteWords] = await Promise.all([
          readFloat32(values.buffer),
          readUint32(validity.buffer),
          readUint32(complete.buffer),
          readUint32(inputIncomplete.buffer)
        ]);
        expect(flags.slice(0, PADDING_WORDS)).toEqual(PREFIX);
        expect(flags.slice(PADDING_WORDS + vertexCount)).toEqual(SUFFIX);
        expect(completeWords.slice(0, PADDING_WORDS)).toEqual(PREFIX);
        expect(completeWords.slice(PADDING_WORDS + 1)).toEqual(SUFFIX);
        return {
          values: floats.slice(PADDING_WORDS, PADDING_WORDS + outputLength),
          validity: flags.slice(PADDING_WORDS, PADDING_WORDS + vertexCount),
          complete: completeWords[PADDING_WORDS],
          inputIncomplete: incompleteWords[PADDING_WORDS]
        };
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyPorts();
        }
      }
    };
  } catch (error) {
    destroyPorts();
    throw error;
  }
}

type InferenceResult = Awaited<ReturnType<ReturnType<typeof createInferenceGraph>['run']>>;

function expectDenseResult(actual: InferenceResult, fixture: DenseGraphNeuralFixture): void {
  const expected = evaluateDenseGraphNeuralOperator(fixture);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.complete).toBe(1);
  expect(actual.inputIncomplete).toBe(0);
  expectGraphValues(actual.values, expected.values);
}

function expectGraphValues(actual: number[], expected: readonly number[]): void {
  expect(actual).toHaveLength(expected.length);
  expected.forEach((value, index) => {
    if (Number.isNaN(value)) {
      expect(actual[index]).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index])).toBe(true);
      expect(Math.abs(actual[index] - value)).toBeLessThanOrEqual(ABSOLUTE_TOLERANCE);
    }
  });
}

function expectSuppressed(actual: InferenceResult, inputIncomplete = 0): void {
  expect(actual.complete).toBe(0);
  expect(actual.inputIncomplete).toBe(inputIncomplete);
  expect(actual.validity.every(flag => flag === 0)).toBe(true);
  expect(actual.values.every(Number.isNaN)).toBe(true);
}

it('matches dense adjacency and replays masks, weights, and finite-data admission', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const initial = {...makeDenseGraphNeuralFixture(), mask: [1, 1, 1, 1]};
  const graph = createInferenceGraph(device, initial);
  try {
    expectDenseResult(await graph.run(), initial);
    const valueBits = await readUint32(graph.values.buffer);
    expect(valueBits.slice(0, PADDING_WORDS)).toEqual(PREFIX);
    expect(valueBits.slice(-PADDING_WORDS)).toEqual(SUFFIX);

    const masked = {
      ...initial,
      mask: [2, 0, 1, 1],
      features: [initial.features[0], [NaN, Infinity], ...initial.features.slice(2)]
    };
    graph.mask!.write(Uint32Array.from(masked.mask));
    graph.features.write(Float32Array.from(masked.features.flat()));
    expectDenseResult(await graph.run(), masked);

    graph.mask!.write(Uint32Array.from(initial.mask));
    expectSuppressed(await graph.run());
    graph.mask!.write(Uint32Array.from(masked.mask));

    const changed = {
      ...masked,
      messageWeights: [
        [-1, 2, 0],
        [3, 0, 4]
      ]
    };
    graph.messageWeights.write(Float32Array.from(changed.messageWeights.flat()));
    expectDenseResult(await graph.run(), changed);

    const badWeights = Float32Array.from(changed.updateWeights.flat());
    badWeights[badWeights.length - 1] = NaN;
    graph.updateWeights.write(badWeights);
    expectSuppressed(await graph.run());

    graph.updateWeights.write(Float32Array.from(changed.updateWeights.flat()));
    graph.updateBias.write(Float32Array.of(0.5, Infinity, 2, -0.5));
    expectSuppressed(await graph.run());
    graph.updateBias.write(Float32Array.from(changed.updateBias));
    expectDenseResult(await graph.run(), changed);

    const fullyMasked = {...changed, mask: [0, 0, 0, 0]};
    graph.mask!.write(Uint32Array.from(fullyMasked.mask));
    expectDenseResult(await graph.run(), fullyMasked);
  } finally {
    graph.destroy();
  }
});

it('suppresses malformed CSR and propagates an incomplete certificate on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeDenseGraphNeuralFixture();
  const topology = packDenseGraphNeuralAdjacency(fixture.adjacency);
  const graph = createInferenceGraph(device, fixture, {captureSafeOffsets: true});
  try {
    expectDenseResult(await graph.run(), fixture);
    expect(await graph.readSafeOffsets()).toEqual(Array.from(topology.offsets));

    // Rows 0 and 2 now overlap. Validation must finish before normalized slots can be written.
    graph.offsets.write(Uint32Array.of(0, 3, 1, 5, 5));
    expectSuppressed(await graph.run());
    expect(await graph.readSafeOffsets()).toEqual([0, 0, 0, 0, 0]);
    graph.offsets.write(Uint32Array.of(0, 3, 4, 5, 6));
    expectSuppressed(await graph.run());
    // The spans fit their buffers but violate the first offset or the terminal sentinel.
    graph.offsets.write(Uint32Array.of(1, 3, 4, 5, 5));
    expectSuppressed(await graph.run());
    graph.offsets.write(Uint32Array.of(0, 3, 4, 4, 4));
    expectSuppressed(await graph.run());
    graph.offsets.write(topology.offsets);

    graph.neighbors.write(Uint32Array.of(0, 0, 2, 0, 1));
    expectSuppressed(await graph.run());
    graph.neighbors.write(Uint32Array.of(0, 1, 4, 0, 1));
    expectSuppressed(await graph.run());
    graph.neighbors.write(topology.neighbors);

    for (const weight of [0, 2 ** -41, 2 ** 41, NaN]) {
      graph.edgeWeights.write(Float32Array.of(1, 3, weight, 2, 4));
      expectSuppressed(await graph.run());
    }
    graph.edgeWeights.write(Float32Array.of(2 ** -40, 2 ** 40, 4, 2, 4));
    expectDenseResult(await graph.run(), {
      ...fixture,
      adjacency: [[2 ** -40, 2 ** 40, 4, 0], ...fixture.adjacency.slice(1)]
    });
    graph.edgeWeights.write(topology.weights);

    graph.certificate!.write(Uint32Array.of(0));
    expectSuppressed(await graph.run(), 1);
    graph.certificate!.write(Uint32Array.of(2));
    expectSuppressed(await graph.run(), 1);
    graph.certificate!.write(Uint32Array.of(1));
    expectDenseResult(await graph.run(), fixture);
    expect(await graph.readSafeOffsets()).toEqual(Array.from(topology.offsets));
  } finally {
    graph.destroy();
  }
});

it('uses the self update on an edgeless graph and enforces operand limits before ReLU', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const limit = GPU_GRAPH_NEURAL_OPERATOR_MAXIMUM_OPERAND_MAGNITUDE;
  const fixture: DenseGraphNeuralFixture = {
    adjacency: [[0]],
    features: [[-limit, 0]],
    messageWeights: [
      [limit, 0, 0],
      [0, 0, 0]
    ],
    updateWeights: [
      [limit, -2, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0],
      [0, 0, 0, 0]
    ],
    updateBias: [0, 0, limit, -limit],
    activation: 'relu'
  };
  const graph = createInferenceGraph(device, fixture, {withCertificate: false});
  try {
    const accepted = await graph.run();
    expectDenseResult(accepted, fixture);
    expect(accepted.values).toEqual([0, 2 ** 33, 2 ** 32, 0]);

    // Even a finite update is outside the contract once a retained operand crosses the cap.
    graph.features.write(Float32Array.of(-2 * limit, 0));
    expectSuppressed(await graph.run());
    // Multiplying this finite float32 by the second channel's -2 would overflow.
    graph.features.write(Float32Array.of(2 ** 127, 0));
    expectSuppressed(await graph.run());
    graph.features.write(Float32Array.from(fixture.features.flat()));

    graph.messageWeights.write(Float32Array.of(2 * limit, 0, 0, 0, 0, 0));
    expectSuppressed(await graph.run());
    graph.messageWeights.write(Float32Array.from(fixture.messageWeights.flat()));

    const excessiveUpdate = Float32Array.from(fixture.updateWeights.flat());
    excessiveUpdate[0] = 2 * limit;
    graph.updateWeights.write(excessiveUpdate);
    expectSuppressed(await graph.run());
    graph.updateWeights.write(Float32Array.from(fixture.updateWeights.flat()));

    graph.updateBias.write(Float32Array.of(0, 0, limit, -2 * limit));
    expectSuppressed(await graph.run());
    graph.updateBias.write(Float32Array.from(fixture.updateBias));
    expectDenseResult(await graph.run(), fixture);
  } finally {
    graph.destroy();
  }
});

it('matches the dense oracle on weighted rows using the cooperative CSR route', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: DenseGraphNeuralFixture = {
    ...makeDenseGraphNeuralFixture(),
    adjacency: Array.from({length: 17}, (_, receiver) =>
      Array.from({length: 17}, (_, source) => 1 + ((receiver + 2 * source) % 4))
    ),
    features: Array.from({length: 17}, (_, vertex) => [vertex % 5, -(vertex % 3)])
  };
  const graph = createInferenceGraph(device, fixture, {withCertificate: false});
  try {
    expect(graph.sparseNodeIds).toHaveLength(2);
    expect(graph.sparseNodeIds.every(id => id.endsWith('-workgroup-row'))).toBe(true);
    expectDenseResult(await graph.run(), fixture);
  } finally {
    graph.destroy();
  }
});

it('passes messages in both directions across the 4,096-vertex sparse block boundary', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const firstReceiver = 4095;
  const secondReceiver = 4096;
  const vertexCount = 4097;
  const {messageWeights, updateWeights, updateBias} = makeDenseGraphNeuralFixture();
  const features = Array.from({length: vertexCount}, () => [0, 0]);
  features[firstReceiver] = [2, -1];
  features[secondReceiver] = [4, 3];
  const offsets = new Uint32Array(vertexCount + 1);
  offsets[secondReceiver] = 1;
  offsets[vertexCount] = 2;
  const graph = createInferenceGraph(
    device,
    {
      features,
      messageWeights,
      updateWeights,
      updateBias,
      topology: {
        offsets,
        neighbors: Uint32Array.of(secondReceiver, firstReceiver),
        weights: Float32Array.of(2, 5)
      }
    },
    {withCertificate: false}
  );
  try {
    expect(graph.sparseNodeIds).toHaveLength(4);
    const result = await graph.run();
    expect(result.complete).toBe(1);
    expect(result.inputIncomplete).toBe(0);
    expect(result.validity).toEqual(Array<number>(vertexCount).fill(1));
    const readRow = (vertex: number) =>
      result.values.slice(vertex * updateBias.length, (vertex + 1) * updateBias.length);
    expectGraphValues(readRow(firstReceiver - 1), [0.5, -1, 2, -0.5]);
    // A gathers B's [4, 3] and maps it to [11, 5, -2]. B maps A's [2, -1] to [3, -5, 4].
    expectGraphValues(readRow(firstReceiver), [23.5, 1, 6, -9.5]);
    expectGraphValues(readRow(secondReceiver), [11.5, -15, 0, 8.5]);
  } finally {
    graph.destroy();
  }
});

it('admits a 256-slot row and refuses one additional valid, unique source', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: DenseGraphNeuralFixture = {
    ...makeDenseGraphNeuralFixture(),
    adjacency: Array.from({length: 257}, (_, receiver) =>
      Array.from({length: 257}, (_, source) =>
        Number((receiver === 0 && source < 256) || (receiver === 1 && source === 256))
      )
    ),
    features: Array.from({length: 257}, (_, vertex) => [vertex % 4, -(vertex % 2)])
  };
  const {offsets} = packDenseGraphNeuralAdjacency(fixture.adjacency);
  const graph = createInferenceGraph(device, fixture, {withCertificate: false});
  try {
    expectDenseResult(await graph.run(), fixture);
    const excessive = offsets.slice();
    // Move vertex 1's sole edge into vertex 0. The CSR is still sorted and ends at the same slot.
    excessive[1] = 257;
    graph.offsets.write(excessive);
    expectSuppressed(await graph.run());
  } finally {
    graph.destroy();
  }
});
