// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUComputationRecorder,
  type GPUComputationEdge,
  type GPUComputationGraph
} from '@luma-contributors/analysis/computation-record';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {EMERGING_CAPTURE_ID} from '../../../../website/src/gpu/runs/workflow-intermediate-emerging-hot-spots';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {
  addWorkflowSnapshotCopy,
  captureWorkflowIntermediateRun,
  identifyWorkflowView,
  renderWorkflowStagePixels,
  submitWorkflowCapture,
  verifyWorkflowStagePixels,
  type WorkflowCaptureTemplate
} from '../../../../website/src/gpu/runs/workflow-intermediates';
import {computeEmergingCaptureReference} from './workflow-emerging-capture-reference';
import {
  declareEmergingRecipeNodes,
  expectEmergingRecipeProducers
} from './workflow-emerging-capture-provenance';

it('distinguishes month, cell, and range handling in the synthetic reference', () => {
  const expected = computeEmergingCaptureReference();
  expect(expected.year.slice(-2)).toEqual(Int32Array.of(2022, 2023));
  expect(expected.month.slice(-2)).toEqual(Uint32Array.of(12, 3));
  expect(expected.periods.slice(-2)).toEqual(Uint32Array.of(0xfffffffe, 2));
  expect(expected.binKeys.slice(-2)).toEqual(Uint32Array.of(0xffffffff, 0xffffffff));
  expect(expected.invalidCount).toBe(1);
  expect(expected.cube.reduce((sum, count) => sum + count, 0)).toBe(53);
  expect(expected.cube.slice(36, 42)).toEqual(Uint32Array.of(8, 8, 8, 8, 8, 8));
  expect(expected.cube.slice(114, 120)).toEqual(Uint32Array.of(0, 1, 0, 0, 3, 0));
  expect(expected.cube[23]).toBe(1);
  expect(expected.giZScores[36]).toBeGreaterThan(4.8);
  // Five unequal pairs against a five-zero tie group give S=5 and Var(S)=35/3.
  expect(expected.trendS[3]).toBe(5);
  expect(expected.trendZ[3]).toBeCloseTo(4 / Math.sqrt(35 / 3), 12);
  expect(expected.trendP[3]).toBeCloseTo(0.24157, 4);
  expect(expected.trendS[6]).toBe(0);
  expect(expected.trendP[6]).toBe(1);
  expect(expected.category[6]).toBe(4);
  expect(expected.colors[6]).toBe(0xff395dde);
  expect(expected.colors[3]).toBe(0xff998b80);
});

it('refuses invalid capture templates and incompatible snapshot views before declaring a copy', async () => {
  const device = createNullWebGPUDevice();
  try {
    await expect(
      captureWorkflowIntermediateRun(device, 'unknown' as WorkflowCaptureTemplate)
    ).rejects.toThrow(
      'workflow-intermediates templateId must be one of drainage-network, emerging-hot-spots'
    );
    const graph = new GPUCommandGraph<void>(device);
    const recorder = new GPUComputationRecorder();
    const bufferView = createTransientView(graph, 'source', 'uint32', 4);
    const source = graph.createDataView(bufferView.buffer, {format: 'uint32', length: 2});
    const empty = graph.createDataView(bufferView.buffer, {format: 'uint32', length: 0});
    const strided = graph.createDataView(bufferView.buffer, {
      format: 'uint32',
      length: 2,
      byteStride: 8
    });
    const snapshot = createTransientView(graph, 'output', 'uint32', 2);
    const wrongFormat = createTransientView(graph, 'wrong-format', 'float32', 2);
    await expect(addWorkflowSnapshotCopy(graph, strided, snapshot, recorder)).rejects.toThrow(
      'workflow-intermediates source must be packed, uint32-aligned uint32 GPU data'
    );
    await expect(addWorkflowSnapshotCopy(graph, source, strided, recorder)).rejects.toThrow(
      'workflow-intermediates snapshot must be packed, uint32-aligned uint32 GPU data'
    );
    await expect(addWorkflowSnapshotCopy(graph, empty, snapshot, recorder)).rejects.toThrow(
      'workflow-intermediates source must contain at least one row of whole 32-bit words'
    );
    await expect(addWorkflowSnapshotCopy(graph, source, wrongFormat, recorder)).rejects.toThrow(
      'workflow-intermediates snapshot must match source length and format'
    );
    await expect(addWorkflowSnapshotCopy(graph, bufferView, snapshot, recorder)).rejects.toThrow(
      'workflow-intermediates snapshot must match source length and format'
    );
    const aliasError =
      'workflow-intermediates outputs must not share buffers with inputs: snapshot conflicts with source';
    await expect(addWorkflowSnapshotCopy(graph, source, source, recorder)).rejects.toThrow(
      aliasError
    );
    const buffer = device.createBuffer({byteLength: 8, usage: Buffer.STORAGE});
    try {
      const importView = (id: string) => {
        const handle = graph.importBuffer({id, byteLength: 8, usage: Buffer.STORAGE}, buffer);
        return graph.createDataView(handle, {format: 'uint32', length: 2});
      };
      const importedSource = importView('physical-source');
      const importedSnapshot = importView('physical-snapshot');
      expect(importedSource.buffer).not.toBe(importedSnapshot.buffer);
      await expect(
        addWorkflowSnapshotCopy(graph, importedSource, importedSnapshot, recorder)
      ).rejects.toThrow(aliasError);
      expect(recorder.getNodeRecord('physical-snapshot-copy')).toBeUndefined();
    } finally {
      buffer.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('releases the unfinished encoder and preserves the recording error when cleanup also fails', () => {
  const device = createNullWebGPUDevice();
  const encoder = device.createCommandEncoder({id: 'workflow-intermediate-capture'});
  const create = vi.spyOn(device, 'createCommandEncoder').mockReturnValue(encoder);
  const submit = vi.spyOn(device, 'submit');
  const finish = vi.spyOn(encoder, 'finish');
  const destroy = vi.spyOn(encoder, 'destroy').mockImplementationOnce(() => {
    throw new Error('encoder cleanup failed');
  });
  const encodingError = new Error('recording failed');
  try {
    try {
      submitWorkflowCapture(device, {
        encode: () => {
          throw encodingError;
        }
      });
      throw new Error('Expected recording to fail');
    } catch (error) {
      expect(error).toBe(encodingError);
    }
    expect(create).toHaveBeenCalledWith({id: 'workflow-intermediate-capture'});
    expect(destroy).toHaveBeenCalledTimes(1);
    expect(finish).not.toHaveBeenCalled();
    expect(submit).not.toHaveBeenCalled();
  } finally {
    destroy.mockRestore();
    finish.mockRestore();
    submit.mockRestore();
    create.mockRestore();
    encoder.destroy();
    device.destroy();
  }
});

it('rejects renamed calendar writers and a color input rewired to a valid trend word', () => {
  const expected = declareEmergingRecipeNodes();
  const lastWriter = new Map<string, string>();
  const edges: GPUComputationEdge[] = [];
  const nodes = expected.map(node => {
    for (const resource of node.reads) {
      const writer = lastWriter.get(resource);
      if (writer) edges.push({from: writer, to: node.id, kind: 'raw', resource});
    }
    for (const resource of node.writes) lastWriter.set(resource, node.id);
    return {...node, label: node.id, namespace: '', attrs: {}};
  });
  const graph: GPUComputationGraph = {
    id: 'fixture',
    form: 'compiled',
    domain: 'gpu-core',
    nodes,
    edges
  };
  expect(() => expectEmergingRecipeProducers(graph, expected)).not.toThrow();

  const calendar = lastWriter.get(`${EMERGING_CAPTURE_ID}-calendar-year`)!;
  const forged = structuredClone(graph);
  const renamed = 'synthetic-producer';
  forged.nodes.find(node => node.id === calendar)!.id = renamed;
  for (const edge of forged.edges) {
    if (edge.from === calendar) edge.from = renamed;
    if (edge.to === calendar) edge.to = renamed;
  }
  expect(() => expectEmergingRecipeProducers(forged, expected)).toThrow(
    'real emerging recipe producer identities and ports'
  );

  const category = `${EMERGING_CAPTURE_ID}-category`;
  const trend = `${EMERGING_CAPTURE_ID}-trend-s`;
  const rewired = structuredClone(graph);
  const color = rewired.nodes.find(
    node =>
      node.id.startsWith(`${EMERGING_CAPTURE_ID}-color-scale`) && node.reads.includes(category)
  )!;
  color.reads = color.reads.map(resource => (resource === category ? trend : resource));
  const colorEdge = rewired.edges.find(edge => edge.to === color.id && edge.resource === category)!;
  colorEdge.from = lastWriter.get(trend)!;
  colorEdge.resource = trend;
  expect(() => expectEmergingRecipeProducers(rewired, expected)).toThrow(
    'real emerging recipe producer identities and ports'
  );

  const wrongEdge = structuredClone(graph);
  const categoryHandoff = wrongEdge.edges.find(
    edge => edge.to === color.id && edge.resource === category
  )!;
  categoryHandoff.from = lastWriter.get(trend)!;
  categoryHandoff.resource = trend;
  expect(() => expectEmergingRecipeProducers(wrongEdge, expected)).toThrow(
    'exact emerging recipe handoffs'
  );
});

it('replays the captured RGBA words in both themes and detects a substituted pixel', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph<void>(device);
    const source = identifyWorkflowView(createTransientView(graph, 'color-source', 'uint32', 25));
    const snapshot = identifyWorkflowView(
      createTransientView(graph, 'color-snapshot', 'uint32', 25)
    );
    const {colors} = computeEmergingCaptureReference();
    const stage = {
      id: 'emerging-hot-spots-color',
      stepIndex: 4,
      entryId: 'color-scale',
      snapshots: [
        {
          source,
          snapshot,
          copyNodeId: 'color-snapshot-copy',
          bytes: Array.from(new Uint8Array(colors.buffer)),
          sha256: ''
        }
      ]
    };
    for (const theme of ['dark', 'light'] as const) {
      const pixels = renderWorkflowStagePixels(stage, theme, 1);
      const hotPixel = 4 * (110 * pixels.width + 200);
      expect(pixels.data.slice(hotPixel, hotPixel + 4)).toEqual(
        Uint8ClampedArray.of(222, 93, 57, 255)
      );
      verifyWorkflowStagePixels(stage, theme, 1, pixels);
      pixels.data[hotPixel] = 0;
      expect(() => verifyWorkflowStagePixels(stage, theme, 1, pixels)).toThrow(
        `emerging-hot-spots-color ${theme} picture differs from snapshot replay at 200,110`
      );
    }
  } finally {
    device.destroy();
  }
});
