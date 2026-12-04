// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH} from '../../../src/gpu-spatial-analysis/line-simplification/index';
import {MASK_POLYGON_STATUS_FIELDS} from '../../../src/raster-analysis/mask-polygons/mask-polygons-kernels';
import {
  GPURasterMaskPolygonSimplification,
  type GPURasterMaskPolygonSimplificationProps
} from '../../../src/gpu-spatial-analysis/index';
import {MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS} from '../../../src/gpu-spatial-analysis/raster-mask-polygon-simplification/mask-polygon-simplification-nodes';
import {getRingSignedArea} from './mask-polygons-oracle';
import {
  computeMaskSimplificationOnCPU,
  DIAGONAL_LOBE_CONTACT,
  DIAGONAL_LOBE_MASK,
  DONUT_MASK,
  DONUT_REMOVED_POINTS,
  getContactLobeSignedAreas,
  getSharedEdgeWords,
  hasUndirectedRingEdge,
  NODATA_HOLE_MASK,
  reconstructMaskRings,
  ringContainsCellCenter,
  SMALL_FEATURE_MASK,
  SMALL_FEATURE_REMOVED_POINTS,
  STAIRCASE_MASK,
  STAIRCASE_REMOVED_POINTS,
  THIN_CELL_HEIGHT,
  THIN_CELL_WIDTH
} from './mask-polygon-simplification-oracle';
import {
  createNullWebGPUDevice,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextId = 0;
  const view = <Format extends 'uint32' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextId++}`, format, length);
  const columns = () => ({
    positions: view('float32x2', 32),
    ringOffsets: view('uint32', 9),
    polygonOffsets: view('uint32', 5),
    polygonClassValue: view('uint32', 4),
    sourceFeatureRows: view('uint32', 4)
  });
  const props: GPURasterMaskPolygonSimplificationProps = {
    id: 'adapter-test',
    input: {
      ...columns(),
      polygonArea: view('float32', 4),
      status: Object.fromEntries(
        MASK_POLYGON_STATUS_FIELDS.map(name => [name, view('uint32', 1)])
      ) as GPURasterMaskPolygonSimplificationProps['input']['status']
    },
    parameters: view('float32', GPU_LINE_SIMPLIFICATION_PARAMETER_LENGTH),
    maximumIterations: 3,
    output: {
      ...columns(),
      sourcePolygonArea: view('float32', 4),
      status: Object.fromEntries(
        MASK_POLYGON_SIMPLIFICATION_STATUS_FIELDS.map(name => [name, view('uint32', 1)])
      ) as GPURasterMaskPolygonSimplificationProps['output']['status']
    }
  };
  return {graph, props, view};
}

it('refuses incompatible ports, shapes, budgets, options and aliases during construction', () => {
  const {props, view} = createFixture();
  const {input, output} = props;
  const refusals = [
    [
      {...props, spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /spatialContext does not support longitude-latitude coordinates/
    ],
    [{...props, input: undefined}, /input must be a mask polygon port/],
    [{...props, output: undefined}, /output must be a caller-owned polygon port/],
    [
      {...props, input: {...input, status: undefined}},
      /input.status must provide the mask polygon status views/
    ],
    [
      {...props, output: {...output, status: undefined}},
      /output.status must provide the simplification status views/
    ],
    [{...props, simplifyBoundary: 'yes'}, /simplifyBoundary must be a boolean/],
    [{...props, maximumIterations: 0}, /maximumIterations must be an integer in \[1, 1024\]/],
    [{...props, topologyPairCapacity: 0}, /topologyPairCapacity must be an integer in \[1,/],
    [{...props, parameters: view('uint32', 4)}, /parameters must be packed/],
    [{...props, parameters: view('float32', 3)}, /parameters must have at least 4 float32 rows/],
    [
      {...props, input: {...input, positions: view('float32', 32)}},
      /input.positions must be packed/
    ],
    [
      {...props, output: {...output, positions: view('float32x2', 1310721)}},
      /output.positions length must be at most 1310720/
    ],
    [
      {...props, input: {...input, ringOffsets: view('uint32', 0)}},
      /input.ringOffsets length must be an integer in \[1, 262145\]/
    ],
    [
      {...props, output: {...output, polygonOffsets: view('uint32', 262146)}},
      /output.polygonOffsets length must be an integer in \[1, 262145\]/
    ],
    [
      {...props, output: {...output, sourcePolygonArea: view('float32', 3)}},
      /output.sourcePolygonArea must have at least 4 rows/
    ],
    [
      {...props, input: {...input, status: {...input.status, complete: view('uint32', 2)}}},
      /input.status.complete must have 1 rows/
    ],
    [
      {...props, output: {...output, status: {...output.status, approximation: undefined}}},
      /output.status.approximation must be one packed view/
    ],
    [
      {
        ...props,
        output: {...output, status: {...output.status, iterationCount: view('uint32', 1)}}
      },
      /output.status.iterationCount has no writer/
    ],
    [
      {...props, output: {...output, positions: input.positions}},
      /output.positions.*input.positions/
    ],
    [
      {...props, output: {...output, sourceFeatureRows: output.polygonClassValue}},
      /output.polygonClassValue.*output.sourceFeatureRows/
    ]
  ] as const;
  for (const [invalid, message] of refusals) {
    expect(
      () =>
        new GPURasterMaskPolygonSimplification(invalid as GPURasterMaskPolygonSimplificationProps)
    ).toThrow(new RegExp(`^adapter-test .*?${message.source}`));
  }
});

it('snapshots nested ports and bounds declared nodes, with live padding and both closure mappings', () => {
  const {graph, props, view} = createFixture();
  const originalApproximation = props.output.status.approximation;
  const producer = new GPURasterMaskPolygonSimplification(props);
  props.input.positions = view('float32x2', 1);
  props.output.status.approximation = props.output.status.complete;
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  const approximationWriter = nodes.find(
    node => node.id === 'adapter-test-publish-status-approximation'
  );
  const destination = approximationWriter?.resources?.find(
    resource => resource.usage === 'storage-read-write'
  );
  expect(destination && 'buffer' in destination ? destination.buffer : undefined).toBe(
    originalApproximation
  );
  const sources = recordComputePipelines(nodes);
  const pipeline = (name: string) =>
    sources.find(candidate => candidate.id === `adapter-test-${name}`);
  const source = (name: string) => pipeline(name)?.source;
  expect(pipeline('implicit-positions')?.constants['INVOCATION_COUNT']).toBe(32);
  expect(source('implicit-ring-offsets')).toContain(
    'min(index, live[liveOffset + LIVE_RING_COUNT])'
  );
  expect(source('implicit-positions')).toContain('2u * (index + ring)');
  expect(source('coverage-feature-offsets')).toContain(
    'featureOffsets[featureOffsetsOffset + index] = polygon;'
  );
  expect(source('publish-closed-positions')).toContain(
    'select(vertex, openBegin, vertex == openEnd)'
  );
  expect(source('check-metric-range')).toContain('magnitude < MINIMUM_NONZERO_WORD');
  expect(source('read-live-counts')).toContain('metricUnsafe[metricUnsafeOffset] == 0u');
  expect(source('check-coincident-span-provenance')).toContain('pointAt(index) != pointAt(peer)');
  expect(source('check-point-contacts')).toContain('sibling >= ringBegin && sibling < ringEnd');
  expect(
    sources.some(pipeline => pipeline.id.startsWith('adapter-test-coverage-vertex-topology'))
  ).toBe(true);
});

it('includes the Morton-sorted coverage topology route in the node budget', () => {
  const {graph, props, view} = createFixture();
  const producer = new GPURasterMaskPolygonSimplification({
    ...props,
    input: {...props.input, positions: view('float32x2', 1024)}
  });
  const nodes = producer.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
  expect(
    recordComputePipelines(nodes).some(pipeline => pipeline.id.includes('-sweep-sort-keys'))
  ).toBe(true);
});

it('derives the staircase shortcut from the unsimplified two-sided relation', () => {
  const capacities = {polygons: 2, rings: 2, vertices: 16};
  const input = computeMaskSimplificationOnCPU(STAIRCASE_MASK, capacities);
  const simplified = computeMaskSimplificationOnCPU(
    STAIRCASE_MASK,
    capacities,
    STAIRCASE_REMOVED_POINTS
  );
  expect([...input.ringOffsets]).toEqual([0, 7, 14]);
  expect([...simplified.ringOffsets]).toEqual([0, 5, 10]);
  expect(
    getSharedEdgeWords(input.positions, input.ringOffsets, input.polygonOffsets).first
  ).toHaveLength(3);
  const edges = getSharedEdgeWords(
    simplified.positions,
    simplified.ringOffsets,
    simplified.polygonOffsets
  );
  const words = new Uint32Array(Float32Array.of(2, 0, 3, 4).buffer);
  expect(edges).toEqual({
    first: [`${words[0]},${words[1]}:${words[2]},${words[3]}`],
    second: [`${words[2]},${words[3]}:${words[0]},${words[1]}`]
  });
  const reconstructed = reconstructMaskRings(
    simplified.positions,
    simplified.ringOffsets,
    simplified.polygonOffsets,
    2
  );
  expect(reconstructed.map(([shell]) => getRingSignedArea(shell))).toEqual([10, 6]);
  expect([...new Float32Array(simplified.sourcePolygonArea.buffer)]).toEqual([11, 5]);
});

it('reconstructs a donut and truncates only at whole-polygon prefixes', () => {
  const capacities = {polygons: 2, rings: 3, vertices: 16};
  const donut = computeMaskSimplificationOnCPU(DONUT_MASK, capacities, DONUT_REMOVED_POINTS);
  expect([...donut.polygonOffsets]).toEqual([0, 2, 3]);
  const rings = reconstructMaskRings(donut.positions, donut.ringOffsets, donut.polygonOffsets, 2);
  expect(rings.map(polygon => polygon.map(getRingSignedArea))).toEqual([[16, -3], [3]]);
  const truncated = computeMaskSimplificationOnCPU(
    DONUT_MASK,
    {...capacities, rings: 1},
    DONUT_REMOVED_POINTS
  );
  expect([
    truncated.count,
    truncated.requiredCount,
    truncated.ringCount,
    truncated.requiredRingCount
  ]).toEqual([0, 2, 0, 3]);
  expect([...truncated.ringOffsets]).toEqual([0]);
  expect([...truncated.polygonOffsets]).toEqual([0]);
});

it('reconstructs the two minimum triangles without erasing their source features', () => {
  const capacities = {polygons: 2, rings: 2, vertices: 12};
  const expected = computeMaskSimplificationOnCPU(
    SMALL_FEATURE_MASK,
    capacities,
    SMALL_FEATURE_REMOVED_POINTS
  );
  const rings = reconstructMaskRings(
    expected.positions,
    expected.ringOffsets,
    expected.polygonOffsets,
    2
  );
  expect(rings.map(([ring]) => getRingSignedArea(ring))).toEqual([2, 0.5]);
  expect([...expected.sourceFeatureRows]).toEqual([0, 7]);
});

it('derives the no-data hole and the two signed contact lobes from the source mask', () => {
  const capacities = {polygons: 3, rings: 4, vertices: 32};
  const hole = computeMaskSimplificationOnCPU(NODATA_HOLE_MASK, capacities);
  const shells = reconstructMaskRings(
    hole.positions,
    hole.ringOffsets,
    hole.polygonOffsets,
    2
  ).flat();
  expect(shells.map(getRingSignedArea)).toEqual([5, 5]);
  expect(shells.some(shell => hasUndirectedRingEdge(shell, [2, 1], [2, 2]))).toBe(false);
  for (const center of [
    [1.5, 1.5],
    [2.5, 1.5]
  ] as const) {
    expect(shells.some(shell => ringContainsCellCenter(shell, center))).toBe(false);
  }
  const lobes = computeMaskSimplificationOnCPU(DIAGONAL_LOBE_MASK, capacities);
  const [[shell]] = reconstructMaskRings(
    lobes.positions,
    lobes.ringOffsets,
    lobes.polygonOffsets,
    2
  );
  expect(getContactLobeSignedAreas(shell, DIAGONAL_LOBE_CONTACT)).toEqual([1, 4]);
});

it('distinguishes a normal-area cell from the underflowing products of its distance metric', () => {
  expect(Math.fround(THIN_CELL_WIDTH * THIN_CELL_HEIGHT)).toBe(2 ** -120);
  expect(Math.fround(THIN_CELL_WIDTH * THIN_CELL_WIDTH)).toBe(0);
  const distanceToDiagonal =
    (THIN_CELL_WIDTH * THIN_CELL_HEIGHT) / Math.hypot(THIN_CELL_WIDTH, THIN_CELL_HEIGHT);
  expect(distanceToDiagonal).toBeGreaterThan(THIN_CELL_WIDTH / 4);
});
