// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  type GPUNetworkAdjacency,
  validateGPUNetworkTopology
} from '../../src/analysis-core/contracts/network-topology';
import {
  AnalysisValidationError,
  type AnalysisValidationDetails
} from '../../src/analysis-core/kernels/analysis-validation-error';
import {createNullWebGPUDevice} from '../../src/testing/gpu-contributor-test-utils';

it('reports all topology refusals with the original message and actionable details', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const topology = {
      offsets: createTransientView(graph, 'offsets', 'uint32', 3),
      neighbors: createTransientView(graph, 'neighbors', 'uint32', 4),
      weights: createTransientView(graph, 'weights', 'float32', 4),
      nodePositions: createTransientView(graph, 'positions', 'float32x2', 2)
    };
    const shortOffsets = createTransientView(graph, 'short-offsets', 'uint32', 1);
    const shortWeights = createTransientView(graph, 'short-weights', 'float32', 2);
    const extraPositions = createTransientView(graph, 'extra-positions', 'float32x2', 4);
    const requirements = {weights: true, nodePositions: true};
    const id = 'network west';
    expect(validateGPUNetworkTopology(id, topology, requirements)).toEqual({
      nodeCount: 2,
      edgeCount: 4
    });
    expect(
      validateGPUNetworkTopology(id, {offsets: topology.offsets, neighbors: topology.neighbors})
    ).toEqual({nodeCount: 2, edgeCount: 4});

    function expectRefusal(
      input: unknown,
      message: string,
      details: AnalysisValidationDetails
    ): void {
      let failure: unknown;
      try {
        validateGPUNetworkTopology(id, input as GPUNetworkAdjacency, requirements);
      } catch (error) {
        failure = error;
      }
      expect(failure, message).toBeInstanceOf(AnalysisValidationError);
      const error = failure as AnalysisValidationError;
      expect(error.message).toBe(`${id} ${message}`);
      expect({id: error.id, contributor: error.contributor}).toEqual({id, contributor: id});
      expect(error.code).toBe(details.code);
      expect(error.path).toBe(details.path);
      expect(error.received).toStrictEqual(details.received);
      expect(error.expected).toEqual(details.expected);
    }

    const offsetStorage = createTransientView(graph, 'strided-offset-storage', 'uint32', 8);
    const stridedOffsets = graph.createDataView(offsetStorage.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 4,
      byteStride: 8
    });
    expectRefusal(
      {...topology, offsets: stridedOffsets},
      'topology.offsets must be packed, uint32-aligned uint32 GPU data; received uint32',
      {
        code: 'VIEW_FORMAT',
        path: 'topology.offsets',
        received: {format: 'uint32', byteOffset: 4, byteStride: 8, rowByteLength: 4},
        expected: {formats: ['uint32'], packed: true, byteAlignment: 4}
      }
    );

    const missing = {
      code: 'MISSING_PROP',
      received: undefined,
      expected: {required: true}
    } as const;
    expectRefusal(undefined, 'topology is required', {...missing, path: 'topology'});

    for (const [field, format, wrongView] of [
      ['offsets', 'uint32', topology.weights],
      ['neighbors', 'uint32', topology.weights],
      ['weights', 'float32', topology.neighbors],
      ['nodePositions', 'float32x2', topology.weights]
    ] as const) {
      const path = `topology.${field}`;
      expectRefusal(
        {...topology, [field]: wrongView},
        `${path} must be packed, uint32-aligned ${format} GPU data; received ${wrongView.format}`,
        {
          code: 'VIEW_FORMAT',
          path,
          received: wrongView.format,
          expected: {formats: [format], packed: true, byteAlignment: 4}
        }
      );
    }

    expectRefusal(
      {...topology, offsets: shortOffsets},
      'topology.offsets must contain at least two rows',
      {
        code: 'VIEW_LENGTH',
        path: 'topology.offsets',
        received: 1,
        expected: {minimum: 2}
      }
    );
    expectRefusal(
      {...topology, weights: shortWeights},
      'topology.weights length must equal topology.neighbors length',
      {
        code: 'VIEW_LENGTH',
        path: 'topology.weights',
        received: 2,
        expected: {rows: 4, source: 'topology.neighbors.length'}
      }
    );
    expectRefusal({...topology, weights: undefined}, 'topology.weights is required', {
      ...missing,
      path: 'topology.weights'
    });
    expectRefusal(
      {...topology, nodePositions: extraPositions},
      'topology.nodePositions must contain one row per node',
      {
        code: 'VIEW_LENGTH',
        path: 'topology.nodePositions',
        received: 4,
        expected: {rows: 2, source: 'topology.offsets.length - 1'}
      }
    );
    expectRefusal({...topology, nodePositions: undefined}, 'topology.nodePositions is required', {
      ...missing,
      path: 'topology.nodePositions'
    });
  } finally {
    device.destroy();
  }
});
