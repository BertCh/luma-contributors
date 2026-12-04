// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import type {
  GPUComputationGraph,
  GPUComputationNode
} from '@luma-contributors/analysis/computation-record';
import {
  addSpaceTimeHotSpotsRecipe,
  GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, vi} from 'vitest';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import type {WorkflowIntermediateRun} from '../../../../website/src/gpu/runs/workflow-intermediates';
import {
  EMERGING_CAPTURE_ID,
  EMERGING_CAPTURE_PARAMETERS
} from '../../../../website/src/gpu/runs/workflow-intermediate-emerging-hot-spots';

const EXPECTED_STAGES = [
  {
    id: 'space-time-calendar',
    entryId: 'calendar-buckets',
    outputs: ['calendar-year', 'calendar-month']
  },
  {id: 'space-time-period-index', entryId: undefined, outputs: ['periods']},
  {id: 'space-time-cube', entryId: undefined, outputs: ['cube']},
  {
    id: 'emerging-hot-spots',
    entryId: 'emerging-hot-spots',
    outputs: ['category', 'gi-z', 'trend-z', 'trend-p', 'trend-s', 'hot-slices', 'cold-slices']
  },
  {id: 'emerging-hot-spots-color', entryId: 'color-scale', outputs: ['colors']}
] as const;

type ProducerIdentity = Pick<GPUComputationNode, 'id' | 'kind' | 'reads' | 'writes'>;

const STAGE_RESOURCES = new Set(
  EXPECTED_STAGES.flatMap(stage => stage.outputs.map(output => `${EMERGING_CAPTURE_ID}-${output}`))
);

/** Declare the public recipe independently of the capture adapter and observe its real ports. */
export function declareEmergingRecipeNodes(): ProducerIdentity[] {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph<void>(device, {id: EMERGING_CAPTURE_ID});
  const compute = vi.spyOn(graph, 'addComputePass');
  const copy = vi.spyOn(graph, 'addCopyPass');
  const render = vi.spyOn(graph, 'addRenderPass');
  const parameters = new GPUParameterBuffer(device, {
    id: 'emerging-parameters',
    format: 'float32',
    length: GPU_EMERGING_HOT_SPOTS_PARAMETER_LENGTH
  });
  try {
    addSpaceTimeHotSpotsRecipe(graph, {
      id: EMERGING_CAPTURE_ID,
      timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 55),
      calendarParameters: createTransientView(graph, 'calendar-parameters', 'sint32', 2),
      cells: {
        kind: 'lattice',
        positions: createTransientView(graph, 'positions', 'float32x2', 55),
        width: 5,
        height: 5,
        bounds: [0, 0, 5, 5],
        maximumRadius: 0
      },
      slices: {step: 'month', origin: {year: 2023, month: 1}, count: 6},
      occupiedCellsOnly: false,
      multipleTesting: 'benjamini-hochberg',
      settings: {radius: 0, temporalWindow: 0, minimumTrendSliceCount: 3},
      parameters,
      color: {
        palette: createTransientView(graph, 'category-palette', 'uint32', 18),
        parameters: createTransientView(graph, 'color-parameters', 'float32', 9)
      }
    });
    return [
      ...compute.mock.calls.map(([node]) => ({...node, kind: 'compute' as const})),
      ...copy.mock.calls.map(([node]) => ({...node, kind: 'copy' as const})),
      ...render.mock.calls.map(([node]) => ({...node, kind: 'render' as const}))
    ].map(node => {
      const reads = new Set<string>();
      const writes = new Set<string>();
      for (const use of node.resources ?? []) {
        if (!('buffer' in use)) continue;
        const resourceId = ('buffer' in use.buffer ? use.buffer.buffer : use.buffer).id;
        if (
          [
            'storage-read',
            'storage-read-write',
            'uniform',
            'copy-source',
            'indirect',
            'vertex',
            'index'
          ].includes(use.usage)
        ) {
          reads.add(resourceId);
        }
        if (['storage-write', 'storage-read-write', 'copy-destination'].includes(use.usage)) {
          writes.add(resourceId);
        }
      }
      return {id: node.id, kind: node.kind, reads: [...reads], writes: [...writes]};
    });
  } finally {
    compute.mockRestore();
    copy.mockRestore();
    render.mockRestore();
    parameters.destroy();
    device.destroy();
  }
}

/** Check real writers and consumers, including the exact inter-stage resource edges. */
export function expectEmergingRecipeProducers(
  graph: GPUComputationGraph,
  expected = declareEmergingRecipeNodes()
): void {
  const touchesStage = (node: ProducerIdentity) =>
    [...node.reads, ...node.writes].some(resource => STAGE_RESOURCES.has(resource));
  const byIdentity = ({id, kind, reads, writes}: ProducerIdentity) => ({
    id,
    kind,
    reads: [...reads].sort(),
    writes: [...writes].sort()
  });
  const sortById = (first: ProducerIdentity, second: ProducerIdentity) =>
    first.id.localeCompare(second.id);
  const namedProducers = expected.filter(touchesStage);
  const expectedIds = new Set(namedProducers.map(node => node.id));
  expect(namedProducers.length).toBeGreaterThan(0);
  const actual = graph.nodes.filter(
    node => expectedIds.has(node.id) || node.writes.some(resource => STAGE_RESOURCES.has(resource))
  );
  expect(
    actual.map(byIdentity).sort(sortById),
    'real emerging recipe producer identities and ports'
  ).toEqual(namedProducers.map(byIdentity).sort(sortById));

  const lastWriter = new Map<string, string>();
  const handoffs: GPUComputationGraph['edges'][number][] = [];
  const raw = graph.edges.filter(
    edge =>
      edge.kind === 'raw' &&
      edge.resource !== undefined &&
      STAGE_RESOURCES.has(edge.resource) &&
      expectedIds.has(edge.to)
  );
  const declarations = new Map(namedProducers.map(node => [node.id, node]));
  for (const node of actual) {
    const declaration = declarations.get(node.id)!;
    for (const resource of declaration.reads) {
      const writer = lastWriter.get(resource);
      if (writer) handoffs.push({from: writer, to: node.id, kind: 'raw', resource});
    }
    for (const resource of declaration.writes) {
      if (STAGE_RESOURCES.has(resource)) lastWriter.set(resource, node.id);
    }
  }
  expect(handoffs.length).toBeGreaterThan(0);
  expect(raw, 'exact emerging recipe handoffs').toHaveLength(handoffs.length);
  expect(raw, 'exact emerging recipe handoffs').toEqual(expect.arrayContaining(handoffs));
}

/** Verify that recorded stage bytes refer to independently declared outputs of one chain. */
export function expectEmergingCaptureProvenance(run: WorkflowIntermediateRun) {
  expect(run.templateId).toBe('emerging-hot-spots');
  expect(run.captureId).toBe(EMERGING_CAPTURE_ID);
  expect(run.submissionCount).toBe(1);
  expect(run.inputRevision).toMatch(/^[a-f0-9]{64}$/);
  expect(run.inputRevision).toBe(run.input.sha256);
  expect(run.input).toMatchObject({columns: 5, rows: 5, cellSize: 1});
  expect(run.parameters).toEqual(EMERGING_CAPTURE_PARAMETERS);
  expect(run.graph.id).toBe(`${EMERGING_CAPTURE_ID}-compiled`);
  expect(run.stages).toHaveLength(EXPECTED_STAGES.length);
  expectEmergingRecipeProducers(run.graph);
  const nodeIndices = new Map(run.graph.nodes.map((node, index) => [node.id, index]));
  const raw = run.graph.edges.filter(edge => edge.kind === 'raw');
  for (const [stepIndex, expected] of EXPECTED_STAGES.entries()) {
    const stage = run.stages[stepIndex];
    expect(stage).toMatchObject({
      id: expected.id,
      stepIndex,
      graphId: run.graph.id,
      inputRevision: run.inputRevision
    });
    expect(stage.entryId).toBe(expected.entryId);
    expect(stage.snapshots).toHaveLength(expected.outputs.length);
    for (const [sourceIndex, snapshot] of stage.snapshots.entries()) {
      const resourceId = `${EMERGING_CAPTURE_ID}-${expected.outputs[sourceIndex]}`;
      expect(snapshot.source.resourceId).toBe(resourceId);
      expect(snapshot.snapshot).toEqual({
        ...snapshot.source,
        resourceId: `picture-${stage.id}-${sourceIndex}`,
        byteOffset: 0
      });
      expect(snapshot.bytes).toHaveLength(snapshot.source.length * snapshot.source.rowByteLength);
      expect(snapshot.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(snapshot.copyNodeId).toBe(`${snapshot.snapshot.resourceId}-copy`);
      const copyIndex = nodeIndices.get(snapshot.copyNodeId);
      if (copyIndex === undefined) throw new Error(`Missing copy node for ${resourceId}`);
      const copy = run.graph.nodes[copyIndex];
      expect(copy.kind).toBe('compute');
      expect(copy.reads).toEqual([resourceId]);
      expect(copy.writes).toEqual([snapshot.snapshot.resourceId]);
      const writer = run.graph.nodes
        .slice(0, copyIndex)
        .reverse()
        .find(node => node.writes.includes(resourceId));
      if (!writer) throw new Error(`Missing chain producer for ${resourceId}`);
      expect(raw).toContainEqual({
        from: writer.id,
        to: snapshot.copyNodeId,
        kind: 'raw',
        resource: resourceId
      });
    }
  }
}
