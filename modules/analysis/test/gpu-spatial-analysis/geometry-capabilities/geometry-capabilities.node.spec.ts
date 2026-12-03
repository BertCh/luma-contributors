// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {WgslReflect} from 'wgsl_reflect';
import {expect, it, vi} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUAntimeridianLineCut} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-antimeridian-line-cut';
import {GPUPolygonOverlayWithMembership} from '../../../src/gpu-spatial-analysis/geometry-capabilities/gpu-polygon-overlay-with-membership';
import {
  createNullWebGPUDevice,
  createInputBuffer,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  makeCutOutput,
  makeOverlayOutput,
  type AllocateView
} from './geometry-capabilities-fixtures';
import {
  CUT_LINES,
  LEFT_RECTANGLES,
  RIGHT_RECTANGLES,
  cutLinesOnCPU,
  rectangleMembershipOnCPU
} from './geometry-capabilities-oracle';

function makeGraph(bindingLimit?: number) {
  const device = createNullWebGPUDevice();
  if (bindingLimit !== undefined) {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: bindingLimit}
    });
  }
  const graph = new GPUCommandGraph(device);
  const allocate: AllocateView = (name, format, length) =>
    createTransientView(graph, name, format, length);
  return {graph, allocate};
}

function expectOrderedNodes(identifiers: readonly string[], ...expected: string[]) {
  let previous = -1;
  for (const id of expected) {
    expect(identifiers).toContain(id);
    const index = identifiers.indexOf(id);
    expect(index).toBeGreaterThan(previous);
    previous = index;
  }
}

it('derives asymmetric crossings, seam vertices and source order independently', () => {
  expect(cutLinesOnCPU(CUT_LINES)).toEqual([
    {
      source: 0,
      positions: [
        [170, 0],
        [180, 10]
      ]
    },
    {
      source: 0,
      positions: [
        [-180, 10],
        [-160, 30],
        [-180, 10]
      ]
    },
    {
      source: 0,
      positions: [
        [180, 10],
        [170, 0]
      ]
    },
    {
      source: 3,
      positions: [
        [-170, -10],
        [-180, 0],
        [-175, 10],
        [-180, 20]
      ]
    },
    {
      source: 3,
      positions: [
        [180, 20],
        [160, 30]
      ]
    },
    {
      source: 4,
      positions: [
        [180, 0],
        [180, 10]
      ]
    },
    {
      source: 4,
      positions: [
        [-180, 10],
        [-170, 20]
      ]
    },
    {
      source: 5,
      positions: [
        [-180, 0],
        [0, 10]
      ]
    }
  ]);
});

it('copies original endpoint latitudes without creating a break from cancellation', () => {
  const latitude = 2 ** -24 + 2 ** -47;
  const line = [
    [1, 90],
    [2, latitude],
    [3, 0]
  ] as const;
  expect(cutLinesOnCPU([line])).toEqual([{source: 0, positions: line}]);
});

it('validates cutter views, row capacities, provenance, status and longitude/latitude context', () => {
  const {allocate} = makeGraph();
  const output = makeCutOutput(allocate, 3, 10);
  const props = {
    positions: allocate('positions', 'float32x2', 6),
    lineOffsets: allocate('lineOffsets', 'uint32', 3),
    output
  };
  const wrongOffsets = props.positions as unknown as typeof props.lineOffsets;
  const malformedStatus = {...output.status, count: props.lineOffsets};
  const unsupportedStatus = {...output.status, approximation: output.status.complete};
  expect(() => new GPUAntimeridianLineCut({...props, lineOffsets: wrongOffsets})).toThrow(
    /^antimeridian-line-cut lineOffsets must be packed.*uint32/
  );
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow(/^antimeridian-line-cut does not support planar coordinates/);
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^antimeridian-line-cut does not support the great-circle metric/);
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        output: {...output, sourceFeatureRows: allocate('short-rows', 'uint32', 2)}
      })
  ).toThrow(
    /^antimeridian-line-cut output.sourceFeatureRows.length must be an integer in \[3, 3\]/
  );
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        output: {...output, status: malformedStatus}
      })
  ).toThrow(/^antimeridian-line-cut output.status.count.length must be an integer in \[1, 1\]/);
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        output: {...output, status: unsupportedStatus}
      })
  ).toThrow(/^antimeridian-line-cut output.status.approximation/);
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        output: {...output, geometry: {...output.geometry, positions: props.positions}}
      })
  ).toThrow(/^antimeridian-line-cut outputs must not share buffers with inputs/);
  expect(
    () =>
      new GPUAntimeridianLineCut({
        ...props,
        output: {...output, status: {...output.status, count: output.status.complete}}
      })
  ).toThrow(/^antimeridian-line-cut .*byte ranges must not overlap/);
});

it('captures cutter output views and separates the count, scan, allocation and emit passes', () => {
  const {graph, allocate} = makeGraph();
  const output = makeCutOutput(allocate, 3, 10);
  const cut = new GPUAntimeridianLineCut({
    positions: allocate('positions', 'float32x2', 6),
    lineOffsets: allocate('offsets', 'uint32', 3),
    output
  });
  const originalCount = output.status.count;
  output.status.count = allocate('replacement', 'uint32', 1);
  expect(cut.output.status.count).toBe(originalCount);
  const nodes = cut.getCommandNodes(graph);
  const identifiers = nodes.map(node => node.id);
  expectOrderedNodes(
    identifiers,
    'antimeridian-line-cut-count',
    'antimeridian-line-cut-piece-starts',
    'antimeridian-line-cut-summarize',
    'antimeridian-line-cut-emit-positions'
  );
  const shaders = getGPUCommandNodeKernelSources(nodes);
  const count = shaders.find(shader => shader.id === 'antimeridian-line-cut-count');
  expect(count).toBeDefined();
  expect(() => new WgslReflect(count!.source)).not.toThrow();
  expect(count!.source).toContain(
    'HAS_EDGE | (STARTS_PIECE * startExtra) | (CROSSES_SEAM * crossExtra)'
  );
  expect(shaders.find(shader => shader.id.endsWith('emit-positions'))?.source).toContain(
    'firstGap / (firstGap + secondGap)'
  );
  expect(shaders.find(shader => shader.id.endsWith('summarize'))?.source).toContain(
    'upperBoundPieceStarts'
  );
});

it.each([256, 257])('bounds both cutter scans at %i rows', positionCount => {
  const {graph, allocate} = makeGraph();
  const cut = new GPUAntimeridianLineCut({
    positions: allocate('positions', 'float32x2', positionCount),
    lineOffsets: allocate('offsets', 'uint32', 2),
    output: makeCutOutput(allocate, 3, 10)
  });
  const nodes = cut.getCommandNodes(graph);
  const scanNodes = nodes.filter(node => node.id.startsWith('antimeridian-line-cut-scan-'));
  expect(scanNodes).toHaveLength(positionCount === 256 ? 2 : 6);
  expect(nodes.length).toBeLessThanOrEqual(cut.estimatedCommandNodeCount);
});

function makeOverlay(bindingLimit?: number) {
  const {graph, allocate} = makeGraph(bindingLimit);
  const operand = (name: string) => ({
    kind: 'polygons' as const,
    positions: allocate(`${name}-positions`, 'float32x2', 8),
    featureOffsets: allocate(`${name}-features`, 'uint32', 3),
    polygonOffsets: allocate(`${name}-polygons`, 'uint32', 3),
    ringOffsets: allocate(`${name}-rings`, 'uint32', 3)
  });
  const output = makeOverlayOutput(allocate, 4);
  return {
    graph,
    allocate,
    props: {
      left: operand('left'),
      right: operand('right'),
      operation: 'difference' as const,
      vertexTolerance: 1 / 64,
      capacity: {intersections: 128, nodedSegments: 256},
      output
    }
  };
}

it('keeps wholly interior positive-area members and excludes hole and boundary-only members', () => {
  expect(rectangleMembershipOnCPU(LEFT_RECTANGLES[0], RIGHT_RECTANGLES, LEFT_RECTANGLES)).toEqual([
    [0, 0],
    [0, 1]
  ]);
  expect(
    rectangleMembershipOnCPU(LEFT_RECTANGLES[0], RIGHT_RECTANGLES, [
      ...RIGHT_RECTANGLES,
      [10, 0, 12, 10]
    ])
  ).toEqual([]);
});

it('refuses dissolve count publication over the first original feature offset', () => {
  const {graph, props, allocate} = makeOverlay();
  const buffer = createInputBuffer(graph.device, Uint32Array.of(0, 1));
  try {
    const featureOffsets = importGraphBuffer(
      graph,
      'original-feature-offsets',
      buffer,
      'uint32',
      2
    );
    const count = graph.createDataView(featureOffsets.buffer, {format: 'uint32', length: 1});
    expect(
      () =>
        new GPUPolygonOverlayWithMembership({
          ...props,
          operation: 'dissolve',
          left: {
            ...props.left,
            positions: allocate('single-polygon', 'float32x2', 4),
            featureOffsets,
            polygonOffsets: allocate('single-polygon-offsets', 'uint32', 2),
            ringOffsets: allocate('single-ring-offsets', 'uint32', 2)
          },
          right: undefined,
          output: {
            ...props.output,
            status: {...props.output.status, count},
            membership: {left: props.output.membership.left}
          }
        })
    ).toThrow(
      /^polygon-overlay-with-membership outputs must not share buffers with inputs: .*left.featureOffsets/
    );
  } finally {
    buffer.destroy();
    graph.device.destroy();
  }
});

it('requires a single uint32 row in overlay and boundary status destinations', () => {
  const {props, allocate} = makeOverlay();
  const overflow = allocate('two-row-overflow', 'uint32', 2);
  const {output} = props;
  expect(
    () =>
      new GPUPolygonOverlayWithMembership({
        ...props,
        output: {...output, status: {...output.status, overflow}}
      })
  ).toThrow(/^polygon-overlay-with-membership output.status.overflow.length.*\[1, 1\]/);
  expect(
    () =>
      new GPUPolygonOverlayWithMembership({
        ...props,
        output: {
          ...output,
          boundary: {...output.boundary, status: {...output.boundary.status, overflow}}
        }
      })
  ).toThrow(/^polygon-overlay-with-membership output.boundary.status.overflow.length.*\[1, 1\]/);
});

it('captures overlay capacity and every feature-source destination before deferring graph declaration', () => {
  const {graph, props, allocate} = makeOverlay();
  const capacity = {...props.capacity};
  const ringCapacity = props.output.geometry.ringOffsets.length - 1;
  const featureSources = {
    sourceRows: allocate('sources', 'uint32', ringCapacity),
    operandIds: allocate('operands', 'uint32', ringCapacity),
    mixed: allocate('mixed', 'uint32', ringCapacity)
  };
  const destinations = {...featureSources};
  const overlay = new GPUPolygonOverlayWithMembership({
    ...props,
    capacity,
    output: {...props.output, featureSources}
  });
  capacity.nodedSegments = 1;
  capacity.intersections = 0;
  featureSources.sourceRows = props.left.featureOffsets;
  featureSources.operandIds = props.left.polygonOffsets;
  featureSources.mixed = props.left.ringOffsets;
  expect(overlay.output.featureSources).toEqual(destinations);
  const nodes = overlay.getCommandNodes(graph);
  const heads = nodes.find(node => node.id === `${overlay.id}-group-heads`);
  expect(heads?.workload?.maximumInvocationCount).toBe(256);
});

it('can retry the same graph and ID after the second membership join rejects duplicate imports', () => {
  const {graph, props, allocate} = makeOverlay();
  const buffer = createInputBuffer(graph.device, Uint32Array.of(0, 1));
  const duplicate = (name: string) => importGraphBuffer(graph, name, buffer, 'uint32', 2);
  const right = {
    ...props.right,
    featureOffsets: duplicate('right-feature-import'),
    polygonOffsets: duplicate('right-polygon-import'),
    positions: allocate('single-right-polygon', 'float32x2', 4),
    ringOffsets: allocate('single-right-ring-offsets', 'uint32', 2)
  };
  const correctedOffsets = allocate('separate-right-polygon-offsets', 'uint32', 2);
  const declarations = vi.spyOn(graph, 'createTransientBuffer');
  try {
    const rejected = new GPUPolygonOverlayWithMembership({...props, right});
    expect(() => graph.add(rejected)).toThrow(
      /membership-right .*physical buffer must be imported once/
    );
    expect(declarations).not.toHaveBeenCalled();
    const corrected = new GPUPolygonOverlayWithMembership({
      ...props,
      right: {...right, polygonOffsets: correctedOffsets}
    });
    expect(() => graph.add(corrected)).not.toThrow();
  } finally {
    declarations.mockRestore();
    buffer.destroy();
    graph.device.destroy();
  }
});

it.each([
  4096, 4097
])('bounds the composed overlay across a %i-candidate page boundary', candidates => {
  const {graph, props} = makeOverlay(32 * 1024);
  const overlay = new GPUPolygonOverlayWithMembership({
    ...props,
    candidateCapacity: {left: candidates, right: candidates}
  });
  const nodes = overlay.getCommandNodes(graph);
  const pairScatterIds = nodes
    .filter(
      node =>
        node.workload?.operation === 'GPUSpatialPredicateJoin' &&
        node.workload.variant === 'scatter'
    )
    .map(node => node.id);
  const pageSuffixes = candidates === 4096 ? [''] : ['-tile-0', '-tile-1'];
  expect(pairScatterIds).toEqual(
    ['left', 'right'].flatMap(operand =>
      pageSuffixes.map(suffix => `${overlay.id}-membership-${operand}${suffix}-scatter`)
    )
  );
  expect(nodes.length).toBeLessThanOrEqual(overlay.estimatedCommandNodeCount);
});

it('enforces the aggregate budget when the two joins separately fit', () => {
  const {props} = makeOverlay(32 * 1024);
  expect(
    () =>
      new GPUPolygonOverlayWithMembership({
        ...props,
        candidateCapacity: {left: 900_000, right: 900_000}
      })
  ).toThrow(/^polygon-overlay-with-membership estimated command node count/);
});

it('validates membership presence, pair capacity, scalar formats and cross-stage aliasing', () => {
  const {props, allocate} = makeOverlay();
  const {output} = props;
  const {left, right} = output.membership;
  const withLeft = (change: Partial<typeof left>) => ({
    ...props,
    output: {...output, membership: {left: {...left, ...change}, right}}
  });
  expect(
    () =>
      new GPUPolygonOverlayWithMembership({
        ...props,
        output: {...output, membership: {left}}
      })
  ).toThrow(/^polygon-overlay-with-membership output.membership.right must be supplied/);
  expect(
    () =>
      new GPUPolygonOverlayWithMembership({
        ...props,
        right: undefined,
        operation: 'dissolve',
        candidateCapacity: {right: 1},
        output: {...output, membership: {left}}
      })
  ).toThrow(/^polygon-overlay-with-membership candidateCapacity.right requires/);
  expect(
    () => new GPUPolygonOverlayWithMembership({...props, candidateCapacity: {left: 0}})
  ).toThrow(
    /^polygon-overlay-with-membership-membership-left candidateCapacity must be an integer/
  );
  expect(
    () =>
      new GPUPolygonOverlayWithMembership(
        withLeft({
          rightRows: allocate('short-right', 'uint32', 3)
        })
      )
  ).toThrow(/^polygon-overlay-with-membership output.membership.left.rightRows.length must equal/);
  expect(
    () =>
      new GPUPolygonOverlayWithMembership(
        withLeft({
          status: {...left.status, complete: allocate('wide-complete', 'uint32', 2)}
        })
      )
  ).toThrow(/^polygon-overlay-with-membership output.membership.left.status.complete.length/);
  expect(
    () =>
      new GPUPolygonOverlayWithMembership(
        withLeft({
          status: {...left.status, complete: left.status.uncertainCount}
        })
      )
  ).toThrow(
    /^polygon-overlay-with-membership output.membership.left.status.complete must not share/
  );
  expect(
    () =>
      new GPUPolygonOverlayWithMembership(
        withLeft({
          status: {...left.status, count: output.status.count}
        })
      )
  ).toThrow(/^polygon-overlay-with-membership outputs must not share buffers with inputs/);
});

it('joins both operands after assembly and publishes each membership certificate', () => {
  const {graph, props} = makeOverlay();
  const overlay = new GPUPolygonOverlayWithMembership(props);
  const nodes = overlay.getCommandNodes(graph);
  const identifiers = nodes.map(node => node.id);
  for (const operand of ['left', 'right']) {
    const prefix = `${overlay.id}-membership-${operand}`;
    expectOrderedNodes(
      identifiers,
      `${overlay.id}-assembly-completeness`,
      `${prefix}-scatter`,
      `${prefix}-finalize`,
      `${prefix}-complete`
    );
  }
});
