// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPUIslandAttachment,
  type GPUIslandAttachmentProps
} from '../../../src/gpu-spatial-analysis/spatial-weights/gpu-island-attachment';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createIslandDistanceScene,
  getIslandCentralAngle,
  getIslandDistanceReference
} from './island-attachment-distance-oracle';

function createConfiguration(rows = 8, capacity = 12) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let serial = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${serial++}`, format, length);
  const props: GPUIslandAttachmentProps = {
    id: 'island-evidence',
    spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'},
    nearestSearch: 'grid',
    positions: view('float32x2', rows),
    weights: {
      offsets: view('uint32', rows + 1),
      neighbors: view('uint32', capacity),
      weights: view('float32', capacity)
    },
    output: {
      offsets: view('uint32', rows + 1),
      neighbors: view('uint32', capacity),
      weights: view('float32', capacity),
      attachment: view('uint32', rows),
      added: view('uint32', capacity),
      addedDistances: view('float32', capacity),
      status: {overflow: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

describe('GPUIslandAttachment distance provenance', () => {
  it('checks the oracle against the equator, an antipode and a clipped CSR merge', () => {
    const scene = createIslandDistanceScene();
    const expected = getIslandDistanceReference(scene, true, 5, 1);
    expect(expected.offsets).toEqual([0, 1, 3, 5, 5, 5, 5, 5, 5]);
    expect(expected.neighbors).toEqual([1, 0, 7, 3, 4]);
    expect(expected.weights).toEqual([1, 1, 1, 0.25, 1]);
    expect(expected.added).toEqual([1, 1, 1, 0, 1]);
    expect(expected.attachment.slice(0, 5)).toEqual([1, 0, 0xffffffff, 2, 2]);
    expect(expected.requiredCount).toBe(10);
    expect(expected.overflow).toBe(1);
    const twoDegrees = Math.PI / 90;
    expect(expected.distances[0]).toBeCloseTo(twoDegrees, 14);
    expect(expected.distances[1]).toBe(expected.distances[0]);
    expect(expected.distances[2]).toBeGreaterThan(Math.PI / 30);
    expect(expected.distances[3]).toBeNaN();
    // At 60° latitude the haversine for a 6° longitude separation is (sin(3°) / 2)^2.
    expect(expected.distances[4]).toBeCloseTo(2 * Math.asin(Math.sin(Math.PI / 60) / 2), 14);
    expect(getIslandCentralAngle(Float32Array.of(0, 0, 180, 0), 0, 1)).toBe(Math.PI);
    expect(getIslandCentralAngle(Float32Array.of(0, 90, 180, 90), 0, 1)).toBe(0);
    expect(getIslandCentralAngle(Float32Array.of(0, -90, 180, -90), 0, 1)).toBe(0);
  });

  it('requires a packed float32 distance column with the full edge capacity', () => {
    const {device, graph, props, view} = createConfiguration();
    const withDistances = (addedDistances: GraphDataView<'float32'>) => ({
      ...props,
      output: {...props.output, addedDistances}
    });
    try {
      const wrongLength = withDistances(view('float32', 11));
      expect(GPUIslandAttachment.getExecutionPlan(wrongLength).feasible).toBe(false);
      expect(() => new GPUIslandAttachment(wrongLength)).toThrow(
        /^island-evidence output\.addedDistances length must equal output\.neighbors length/
      );
      const wrongFormat = view('uint32', 12) as unknown as GraphDataView<'float32'>;
      const strided = graph.createDataView(view('float32', 24).buffer, {
        format: 'float32',
        length: 12,
        byteStride: 8
      });
      for (const malformed of [wrongFormat, strided]) {
        expect(() => new GPUIslandAttachment(withDistances(malformed))).toThrow(
          /^island-evidence output\.addedDistances must be packed, uint32-aligned float32 GPU data/
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('refuses a generic distance destination for an attachment result', () => {
    const {device, props} = createConfiguration(2, 2);
    try {
      const genericDestination = {
        ...props,
        output: {
          ...props.output,
          distances: props.output.addedDistances,
          addedDistances: undefined
        }
      };
      expect(GPUIslandAttachment.getExecutionPlan(genericDestination).feasible).toBe(false);
      expect(() => new GPUIslandAttachment(genericDestination)).toThrow(
        /^island-evidence output\.distances is unsupported; use output\.addedDistances/
      );
    } finally {
      device.destroy();
    }
  });

  it('refuses distances that alias input, another output or a read-only emit binding', () => {
    const {device, graph, props, view} = createConfiguration();
    try {
      expect(
        () =>
          new GPUIslandAttachment({
            ...props,
            output: {...props.output, addedDistances: props.weights.weights}
          })
      ).toThrow(
        /^island-evidence output\.addedDistances and weights\.weights logical byte ranges must not overlap/
      );
      expect(
        () =>
          new GPUIslandAttachment({
            ...props,
            output: {...props.output, addedDistances: props.output.weights}
          })
      ).toThrow(
        /^island-evidence output\.addedDistances and output\.weights logical byte ranges must not overlap/
      );
      for (const [port, field, length] of [
        ['weights', 'offsets', props.weights.offsets.length],
        ['weights', 'neighbors', props.weights.neighbors.length],
        ['output', 'offsets', props.output.offsets.length],
        ['output', 'attachment', props.output.attachment.length]
      ] as const) {
        const buffer = view('uint32', 76).buffer;
        const readView = graph.createDataView(buffer, {
          format: 'uint32',
          length
        });
        const addedDistances = graph.createDataView(buffer, {
          format: 'float32',
          length: 12,
          byteOffset: 256
        });
        const paired = {
          ...props,
          weights: {...props.weights, ...(port === 'weights' ? {[field]: readView} : {})},
          output: {
            ...props.output,
            ...(port === 'output' ? {[field]: readView} : {}),
            addedDistances
          }
        };
        expect(() => new GPUIslandAttachment(paired)).toThrow(
          `island-evidence output.addedDistances must not share a buffer with read-only ${port}.${field} in one dispatch`
        );
      }
    } finally {
      device.destroy();
    }
  });

  it.each([
    'count',
    'invalidCount',
    'approximation'
  ] as const)('protects an input status %s word from the distance writer', statusField => {
    const {device, graph, props, view} = createConfiguration(2, 1);
    try {
      const buffer = view('uint32', 2).buffer;
      const status = graph.createDataView(buffer, {format: 'uint32', length: 1});
      const addedDistances = graph.createDataView(buffer, {format: 'float32', length: 1});
      const weights = {
        ...props.weights,
        status: {
          get [statusField]() {
            return status;
          }
        }
      };
      expect(
        () =>
          new GPUIslandAttachment({
            ...props,
            weights,
            output: {...props.output, addedDistances}
          })
      ).toThrow(
        `island-evidence output.addedDistances and weights.status.${statusField} logical byte ranges must not overlap`
      );
      const disjoint = graph.createDataView(buffer, {
        format: 'float32',
        length: 1,
        byteOffset: 4
      });
      expect(
        () =>
          new GPUIslandAttachment({
            ...props,
            weights,
            output: {...props.output, addedDistances: disjoint}
          })
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it('preserves legacy packing of an unread status and output overflow without provenance', () => {
    const {device, graph, props} = createConfiguration(2, 2);
    const buffer = device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
    try {
      const handle = graph.importBuffer(
        {id: 'packed-island-status', byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const invalidCount = graph.createDataView(handle, {format: 'uint32', length: 1});
      const overflow = graph.createDataView(handle, {
        format: 'uint32',
        length: 1,
        byteOffset: 256
      });
      const topologyOnly = {
        ...props,
        weights: {...props.weights, status: {invalidCount}},
        output: {...props.output, addedDistances: undefined, status: {overflow}}
      };
      expect(() => new GPUIslandAttachment(topologyOnly)).not.toThrow();
      expect(
        () =>
          new GPUIslandAttachment({
            ...topologyOnly,
            output: {...topologyOnly.output, addedDistances: props.output.addedDistances}
          })
      ).not.toThrow();
    } finally {
      buffer.destroy();
      device.destroy();
    }
  });

  it('accepts disjoint weight and distance slots in one aligned storage window', () => {
    const {device, graph, props, view} = createConfiguration(2, 2);
    try {
      const weights = graph.createDataView(view('float32', 4).buffer, {
        format: 'float32',
        length: 2
      });
      const addedDistances = graph.createDataView(weights.buffer, {
        format: 'float32',
        byteOffset: 8,
        length: 2
      });
      expect(
        () =>
          new GPUIslandAttachment({...props, output: {...props.output, weights, addedDistances}})
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it.each([
    2 ** -130,
    2 ** 127,
    1e40
  ])('qualifies the radius for distance output (%s)', sphereRadius => {
    const {device, props} = createConfiguration();
    const invalid: GPUIslandAttachmentProps = {
      ...props,
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle', sphereRadius}
    };
    try {
      expect(GPUIslandAttachment.getExecutionPlan(invalid).feasible).toBe(false);
      expect(() => new GPUIslandAttachment(invalid)).toThrow(
        /^island-evidence output\.addedDistances requires spatialContext\.sphereRadius .* product with pi fits float32/
      );
      expect(
        () =>
          new GPUIslandAttachment({
            ...invalid,
            output: {...invalid.output, addedDistances: undefined}
          })
      ).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it('snapshots the distance destination and budgets a single emit command', () => {
    const {device, graph, props, view} = createConfiguration();
    try {
      recordWGSLKernelNodes(graph);
      const withoutDistances = new GPUIslandAttachment({
        ...props,
        id: 'island-topology',
        output: {...props.output, addedDistances: undefined}
      });
      const plan = GPUIslandAttachment.getExecutionPlan(props);
      const withDistances = new GPUIslandAttachment(props);
      const addedDistances = props.output.addedDistances;
      props.output.addedDistances = view('float32', 1);

      const baseNodes = withoutDistances.getCommandNodes(graph);
      const nodes = withDistances.getCommandNodes(graph);
      const emit = getWGSLKernelNodeRecord(graph, 'island-evidence-edges-emit-added-distances');
      const grid = getWGSLKernelNodeRecord(graph, 'island-evidence-geographic-seed');
      expect(withDistances.props.output.addedDistances).toBe(addedDistances);
      expect(withDistances.outputWeights.distances).toBeUndefined();
      expect(plan.bindings['winning distances']).toBe(8 * 4);
      expect(plan.estimatedCommandNodeCount).toBe(withoutDistances.estimatedCommandNodeCount + 1);
      expect(nodes).toHaveLength(baseNodes.length + 1);
      expect(nodes.length).toBeLessThanOrEqual(plan.estimatedCommandNodeCount);
      expect(emit?.bindings).toHaveLength(8);
      expect(emit?.bindings.find(binding => binding.name === 'outValues')?.view).toBe(
        addedDistances
      );
      expect(emit?.body).toContain('getIslandEdgeDistance(index, other, originalSlot)');
      expect(grid?.bindings).toHaveLength(8);
      expect(grid?.body).toContain('winningDistances[winningDistancesOffset + index] = bestAngle;');
      expect(
        getWGSLKernelNodeRecord(graph, 'island-topology-edges-emit-added-distances')
      ).toBeUndefined();
    } finally {
      device.destroy();
    }
  });
});
