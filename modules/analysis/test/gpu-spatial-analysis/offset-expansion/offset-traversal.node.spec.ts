// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  computeOffsetCurveComponentsOnCPU,
  CPUOffsetCurveComponentsOperation
} from '../../../src/gpu-spatial-analysis/geometry-refinement/cpu-offset-curve-components-operation';
import {
  decodeGPUOffsetCurveComponentsStatus,
  GPUOffsetCurveComponents,
  type GPUOffsetCurveComponentsProps
} from '../../../src/gpu-spatial-analysis/geometry-refinement/gpu-offset-curve-components';
import {GPUOffsetCurveComponentsOperation} from '../../../src/gpu-spatial-analysis/geometry-refinement/gpu-offset-curve-components-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createOffsetSuccessorFixture,
  OFFSET_TRAVERSAL_EXPECTED,
  OFFSET_TRAVERSAL_INPUT,
  OFFSET_TRAVERSAL_OPERATION_PROPS,
  OFFSET_TRAVERSAL_OPTIONS,
  OFFSET_TRAVERSAL_STATUS,
  REDUCED_RIVER_VERTEX_COUNT,
  RIVER_OFFSET_OPTIONS
} from './offset-traversal-fixture';

function createContributorProps(
  graph: GPUCommandGraph,
  vertexCount: number,
  rawVertexCount: number,
  lineCount: number,
  options: typeof OFFSET_TRAVERSAL_OPTIONS
): GPUOffsetCurveComponentsProps {
  return {
    id: 'offset-traversal-test',
    distance: options.distance,
    tolerance: options.tolerance,
    segmentCapacity: options.segmentCapacity,
    intersectionCapacity: options.intersectionCapacity,
    original: {
      positions: createTransientView(graph, 'original', 'float32x2', vertexCount),
      lineOffsets: createTransientView(graph, 'original-offsets', 'uint32', lineCount + 1)
    },
    raw: {
      positions: createTransientView(graph, 'raw', 'float32x2', rawVertexCount),
      lineOffsets: createTransientView(graph, 'raw-offsets', 'uint32', lineCount + 1)
    },
    output: {
      positions: createTransientView(graph, 'positions', 'float32x2', options.vertexCapacity),
      components: createTransientView(graph, 'components', 'uint32x4', options.componentCapacity),
      sourceEdges: createTransientView(graph, 'sources', 'uint32', options.vertexCapacity),
      status: createTransientView(graph, 'status', 'uint32x4', 2)
    }
  };
}

it.each([
  -1,
  0.5,
  Infinity,
  NaN,
  4294967296
])('rejects traversal budget %s at construction in all forms', maximumIterations => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContributorProps(graph, 5, 5, 2, OFFSET_TRAVERSAL_OPTIONS);
    const operationProps = {...OFFSET_TRAVERSAL_OPERATION_PROPS, maximumIterations};
    const message =
      /offset-traversal-test.*maximumIterations must be an integer in \[0, 4294967295\]/;
    expect(() => new GPUOffsetCurveComponents({...props, maximumIterations})).toThrow(message);
    expect(() => new GPUOffsetCurveComponentsOperation(operationProps)).toThrow(message);
    expect(() => new CPUOffsetCurveComponentsOperation(operationProps)).toThrow(message);
  } finally {
    device.destroy();
  }
});

it.each([
  0, 1.5, 4294967296
])('rejects invalid GPU operation lineCount %s before lowering', lineCount => {
  expect(
    () => new GPUOffsetCurveComponentsOperation({...OFFSET_TRAVERSAL_OPERATION_PROPS, lineCount})
  ).toThrow(/offset-traversal-test.*lineCount must be an integer in \[1, 4294967295\]/);
});

it.each([
  {originalLength: 3, rawLength: 3, rejectedPort: 'original'},
  {originalLength: 2, rawLength: 3, rejectedPort: 'raw'}
])('rejects $rejectedPort offset rows inconsistent with lineCount when lowering', fixture => {
  const device = createNullWebGPUDevice();
  const operation = new GPUOffsetCurveComponentsOperation({
    ...OFFSET_TRAVERSAL_OPERATION_PROPS,
    lineCount: 1
  });
  try {
    const graph = new GPUCommandGraph(device);
    const views: Record<string, GraphDataView> = {
      originalOffsets: createTransientView(graph, 'original', 'uint32', fixture.originalLength),
      rawOffsets: createTransientView(graph, 'raw', 'uint32', fixture.rawLength)
    };
    const getView = ((port: string) => views[port]) as Parameters<
      typeof operation.createContributor
    >[0];
    expect(() => operation.createContributor(getView)).toThrow(
      `offset-traversal-test ${fixture.rejectedPort}.lineOffsets must have 2 rows`
    );
  } finally {
    operation.destroy();
    device.destroy();
  }
});

it.each([
  0, 1, 2, 3
])('CPU traversal budget %i matches the two-line hand oracle', maximumIterations => {
  const result = computeOffsetCurveComponentsOnCPU(OFFSET_TRAVERSAL_INPUT, {
    ...OFFSET_TRAVERSAL_OPTIONS,
    maximumIterations
  });
  expect(Array.from(result.status)).toEqual(OFFSET_TRAVERSAL_STATUS[maximumIterations]);
  expect(decodeGPUOffsetCurveComponentsStatus(result.status)).toMatchObject({
    complete: maximumIterations === 3,
    iterationLimitReached: maximumIterations < 3
  });
  if (maximumIterations === 3) {
    expect(Array.from(result.positions)).toEqual(OFFSET_TRAVERSAL_EXPECTED.positions);
    expect(Array.from(result.components)).toEqual(OFFSET_TRAVERSAL_EXPECTED.components);
    expect(Array.from(result.sourceEdges)).toEqual(OFFSET_TRAVERSAL_EXPECTED.sourceEdges);
  }
});

it.each([
  {vertexCount: REDUCED_RIVER_VERTEX_COUNT - 1, fragmentCapacity: 65024, dispatchCount: 6606},
  {vertexCount: REDUCED_RIVER_VERTEX_COUNT, fragmentCapacity: 68096, dispatchCount: 6918},
  {vertexCount: 24, fragmentCapacity: 74240, dispatchCount: 7542}
])('bounds the assembly schedule for $vertexCount river vertices', ({
  vertexCount,
  fragmentCapacity,
  dispatchCount
}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createContributorProps(
      graph,
      vertexCount,
      vertexCount * RIVER_OFFSET_OPTIONS.rowsPerVertex,
      1,
      RIVER_OFFSET_OPTIONS
    );
    const nodes = new GPUOffsetCurveComponents({
      ...props,
      rowsPerVertex: RIVER_OFFSET_OPTIONS.rowsPerVertex
    }).getCommandNodes(graph);
    expect(
      nodes.find(node => node.id.endsWith('-assembly-flags'))?.workload?.maximumInvocationCount
    ).toBe(fragmentCapacity);
    const firstBoundary = nodes.findIndex(node => node.id.includes('-assembly-pass-boundary-'));
    expect(firstBoundary).toBeGreaterThanOrEqual(0);
    const traversalBatches = nodes.filter(
      node =>
        node.id.startsWith('offset-traversal-test-assembly-traversal') &&
        node.workload?.variant === 'bounded-assembly'
    );
    expect(traversalBatches.length).toBeGreaterThan(0);
    for (const batch of traversalBatches) {
      expect(batch.resources?.some(resource => resource.usage === 'indirect')).toBe(true);
      expect(
        batch.resources?.some(
          resource =>
            resource.usage === 'storage-read-write' &&
            'buffer' in resource &&
            'format' in resource.buffer &&
            resource.buffer.buffer.id.endsWith('-traversal-dispatch')
        )
      ).toBe(true);
    }
    let total = 0;
    let dispatchesInPass = 0;
    for (const node of nodes.slice(firstBoundary)) {
      if (node.type !== 'compute') {
        dispatchesInPass = 0;
        continue;
      }
      const commands = node.workload?.commandCount ?? 1;
      dispatchesInPass += commands;
      expect(dispatchesInPass).toBeLessThanOrEqual(2048);
      if (node.workload?.variant === 'bounded-assembly') total += commands;
    }
    // Cancellation takes one dispatch per 32 rounds and traversal takes a gate update plus
    // an indirect dispatch. The count includes encoded dispatches whose gate may be zero.
    expect(total).toBe(dispatchCount);
  } finally {
    device.destroy();
  }
});

it('CPU noding skips duplicate slots before testing adjacency with a single pair reserved', () => {
  const result = computeOffsetCurveComponentsOnCPU(createOffsetSuccessorFixture(1025), {
    ...OFFSET_TRAVERSAL_OPTIONS,
    intersectionCapacity: 1
  });
  expect(Array.from(result.status)).toEqual([1, 4, 1, 4, 0, 0, 0, 0]);
  expect(Array.from(result.positions.subarray(0, 8))).toEqual([0, 1, 2, 1, 4, 1, 6, 1]);
  expect(Array.from(result.sourceEdges.subarray(0, 4))).toEqual([0, 0, 1025, 2050]);
});
