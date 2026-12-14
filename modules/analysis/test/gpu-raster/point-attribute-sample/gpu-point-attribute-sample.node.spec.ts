// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUPointAttributeSample,
  GPUPointAttributeSampleOperation,
  type GPUPointAttributeSampleProps,
  type PointAttributeSampleOperationProps
} from '../../../src/raster-analysis/point-attribute-sample/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  createAffineSampleFixture,
  createBorderFixture,
  createPointAttributeFixture,
  createRoundedDistanceFixture,
  FLOAT32_MAXIMUM,
  pointAttributePredicateFixtures,
  samplePointAttributesOnCPU
} from './point-attribute-sample-oracle';

function withGraph(callback: (graph: GPUCommandGraph) => void) {
  const device = createNullWebGPUDevice();
  try {
    callback(new GPUCommandGraph(device));
  } finally {
    device.destroy();
  }
}

function makeProps(graph: GPUCommandGraph, pointCount = 4) {
  return {
    id: 'point-attributes-check',
    grid: {width: 3, height: 2},
    pixelOrigin: 'center',
    searchRadius: 1,
    points: createTransientView(graph, 'points', 'float32x2', pointCount),
    pointMap: createTransientView(graph, 'point-map', 'float32x3', 6),
    normals: createTransientView(graph, 'input-normals', 'float32x3', 6),
    validity: createTransientView(graph, 'input-validity', 'uint32', 6),
    inputComplete: createTransientView(graph, 'input-complete', 'uint32', 1),
    output: {
      positions: createTransientView(graph, 'positions', 'float32x3', pointCount),
      depth: createTransientView(graph, 'depth', 'float32', pointCount),
      normals: createTransientView(graph, 'normals', 'float32x3', pointCount),
      validity: createTransientView(graph, 'validity', 'uint32', pointCount)
    },
    pairs: {
      indices: createTransientView(graph, 'pair-indices', 'uint32x2', 2),
      distance: createTransientView(graph, 'distance', 'float32', 2),
      validity: createTransientView(graph, 'pair-validity', 'uint32', 2)
    }
  } satisfies GPUPointAttributeSampleProps;
}

it('matches hand-computed bilinear, normal, radius, and pair results in the float64 oracle', () => {
  const scene = createPointAttributeFixture();
  const result = samplePointAttributesOnCPU(scene);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 1]);
  expect(Array.from(result.positions.slice(0, 3))).toEqual([1.5, 3.5, 4.75]);
  expect(Array.from(result.normals.slice(0, 3))).toEqual([
    Math.fround(3 / Math.sqrt(10)),
    Math.fround(1 / Math.sqrt(10)),
    0
  ]);
  expect(Array.from(result.positions.slice(6, 12))).toEqual([3, 4, 12, -3, 5, 7]);
  expect(Array.from(result.normals.slice(18, 21))).toEqual([1, 0, 0]);
  expect(Array.from(result.depth)).toEqual([
    4.75,
    2,
    12,
    7,
    NaN,
    4,
    9,
    12,
    7,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    NaN,
    5
  ]);
  expect(Array.from(result.range)).toEqual(
    [
      Math.sqrt(593) / 4,
      2,
      13,
      Math.sqrt(83),
      NaN,
      Math.sqrt(32),
      15,
      13,
      Math.sqrt(83),
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      NaN,
      Math.sqrt(181) / 2
    ].map(Math.fround)
  );
  expect(Array.from(result.distance)).toEqual(
    [Math.sqrt(125), Math.sqrt(125), 0, NaN, NaN, 0, NaN, Math.sqrt(353) / 4].map(Math.fround)
  );
  expect(Array.from(result.pairValidity)).toEqual([1, 1, 1, 0, 0, 1, 0, 1]);
  expect(samplePointAttributesOnCPU({...scene, searchRadius: 0}).validity[2]).toBe(0);
  expect(samplePointAttributesOnCPU({...scene, searchRadius: 2}).depth[4]).toBe(7);
  expect(samplePointAttributesOnCPU(scene, 0).validity.every(value => value === 0)).toBe(true);
});

it.each(pointAttributePredicateFixtures)('$name in the CPU oracle', ({scene, expected}) => {
  const result = samplePointAttributesOnCPU(scene);
  expect(Array.from(result.positions)).toEqual(expected.positions);
  expect(Array.from(result.depth)).toEqual(expected.depth);
  expect(Array.from(result.normals)).toEqual(expected.normals);
  expect(Array.from(result.validity)).toEqual(expected.validity);
});

it('accepts a pair that rounds to the maximum and preserves depth when range overflows', () => {
  const result = samplePointAttributesOnCPU(createRoundedDistanceFixture());
  expect(Array.from(result.distance)).toEqual([
    FLOAT32_MAXIMUM,
    NaN,
    FLOAT32_MAXIMUM,
    FLOAT32_MAXIMUM - 2 ** 104
  ]);
  expect(new Uint32Array(result.distance.buffer)[2]).toBe(0x7f7fffff);
  const lowerMidpoint = (2n ** 25n - 3n) * 2n ** 103n;
  const exactSquared = (BigInt(FLOAT32_MAXIMUM) - 2n ** 103n) ** 2n + 1n;
  expect(exactSquared - lowerMidpoint ** 2n).toBe(1n);
  expect(Array.from(result.pairValidity)).toEqual([1, 0, 1, 1]);
  expect(Array.from(result.depth)).toEqual([1, 1, 1, 1, 1, 1]);
  expect(Array.from(result.range)).toEqual([
    FLOAT32_MAXIMUM,
    2 ** 102,
    NaN,
    2 ** 103,
    2 ** 103,
    2 ** 103
  ]);
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 1, 1]);
});

it('refuses incompatible coordinate contexts, invalid dimensions and radii, and excess row counts', () => {
  withGraph(graph => {
    const props = makeProps(graph);
    const check = (changes: Partial<GPUPointAttributeSampleProps>, message: string) => {
      expect(() => new GPUPointAttributeSample({...props, ...changes})).toThrow(
        `point-attributes-check ${message}`
      );
    };
    check({grid: undefined as never}, 'grid must supply width and height');
    check({grid: {width: 0, height: 2}}, 'grid.width must be an integer in [1, 4096]');
    check({grid: {width: 2, height: 4097}}, 'grid.height must be an integer in [1, 4096]');
    check({grid: {width: 4096, height: 4096}}, 'grid pixel count must be at most 8388608');
    for (const searchRadius of [-1, 1.5, 9, NaN]) {
      check({searchRadius}, 'searchRadius must be an integer in [0, 8]');
    }
    check({pixelOrigin: 'edge' as never}, 'pixelOrigin must be center (integer pixel centers)');
    check(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      'spatialContext does not support longitude-latitude coordinates'
    );
    check(
      {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
      'spatialContext does not support the native metric'
    );
    check(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none', units: 'meters'}},
      'spatialContext must describe camera pixels without a frame, datum or units'
    );
    check(
      {points: createTransientView(graph, 'many-points', 'float32x2', 65_537)},
      'points row count must be an integer in [0, 65536]'
    );
    check(
      {
        pairs: {
          ...props.pairs,
          indices: createTransientView(graph, 'many-pairs', 'uint32x2', 65_537)
        }
      },
      'pairs.indices row count must be an integer in [0, 65536]'
    );
  });
});

it('refuses missing, misformatted, mismatched and aliasing graph views at construction', () => {
  withGraph(graph => {
    const props = makeProps(graph);
    const check = (changes: Partial<GPUPointAttributeSampleProps>, message: string) => {
      expect(() => new GPUPointAttributeSample({...props, ...changes})).toThrow(
        `point-attributes-check ${message}`
      );
    };
    check(
      {output: undefined as never},
      'output must supply positions, depth, normals and validity'
    );
    check({pairs: null as never}, 'pairs must supply indices, distance and validity when present');
    const wrongPoints = createTransientView(graph, 'wrong-points', 'uint32x2', 4);
    check({points: wrongPoints as unknown as GraphDataView<'float32x2'>}, 'points must be packed');
    const fourWordPoints = createTransientView(graph, 'four-word-points', 'float32x4', 4);
    check(
      {points: fourWordPoints as unknown as GraphDataView<'float32x2'>},
      'points must be packed, uint32-aligned float32x2 GPU data; received float32x4'
    );
    check({pointMap: props.output.positions}, 'pointMap must have 6 rows');
    check({normals: props.output.normals}, 'normals must have 6 rows');
    check({validity: props.output.validity}, 'validity must have 6 rows');
    check({inputComplete: props.validity}, 'inputComplete must have 1 rows');
    check(
      {output: {...props.output, positions: props.pointMap}},
      'output.positions must have 4 rows'
    );
    check(
      {output: {...props.output, depth: props.pairs.distance}},
      'output.depth must have 4 rows'
    );
    check(
      {output: {...props.output, range: props.pairs.distance}},
      'output.range must have 4 rows'
    );
    check({output: {...props.output, normals: props.normals}}, 'output.normals must have 4 rows');
    check(
      {output: {...props.output, validity: props.validity}},
      'output.validity must have 4 rows'
    );
    check(
      {pairs: {...props.pairs, distance: props.output.depth}},
      'pairs.distance must have 2 rows'
    );
    check(
      {pairs: {...props.pairs, validity: props.output.validity}},
      'pairs.validity must have 2 rows'
    );
    check(
      {output: {...props.output, normals: props.output.positions}},
      'output.positions chunk 0 and output.normals chunk 0 logical byte ranges must not overlap'
    );
    const inputAliased = graph.createDataView(props.pointMap.buffer, {
      format: 'float32x3',
      length: 4
    });
    check(
      {output: {...props.output, positions: inputAliased}},
      'output.positions chunk 0 and pointMap chunk 0 logical byte ranges must not overlap'
    );
    const packedSample = createTransientView(graph, 'packed-sample', 'float32', 24);
    const packedPositions = graph.createDataView(packedSample.buffer, {
      format: 'float32x3',
      length: 4
    });
    const packedNormals = graph.createDataView(packedSample.buffer, {
      format: 'float32x3',
      length: 4,
      byteOffset: 48
    });
    check(
      {output: {...props.output, positions: packedPositions, normals: packedNormals}},
      'output.positions chunk 0 and output.normals chunk 0 aligned binding byte ranges must not overlap'
    );
    const shared = createTransientView(graph, 'shared', 'float32', 68);
    const positions = graph.createDataView(shared.buffer, {format: 'float32x3', length: 4});
    const depth = graph.createDataView(shared.buffer, {
      format: 'float32',
      length: 4,
      byteOffset: 256
    });
    check(
      {output: {...props.output, positions, depth}},
      'output.depth must not share a buffer with read-only output.positions in one dispatch'
    );
    check(
      {output: {...props.output, positions, range: depth}},
      'output.range must not share a buffer with read-only output.positions in one dispatch'
    );
  });
});

it('allows normals and depth to share a caller buffer across separate dispatches', () => {
  withGraph(graph => {
    const props = makeProps(graph, 1);
    const storage = createTransientView(graph, 'shared-normal-depth', 'float32', 4);
    const normals = graph.createDataView(storage.buffer, {format: 'float32x3', length: 1});
    const depth = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 12
    });
    const output = {...props.output, normals, depth};
    expect(new GPUPointAttributeSample({...props, output}).getCommandNodes(graph)).toHaveLength(3);
    const overlappingDepth = graph.createDataView(storage.buffer, {
      format: 'float32',
      length: 1,
      byteOffset: 8
    });
    expect(
      () => new GPUPointAttributeSample({...props, output: {...output, depth: overlappingDepth}})
    ).toThrow(
      'output.normals chunk 0 and output.depth chunk 0 logical byte ranges must not overlap'
    );
  });
});

it('retains validated shapes and output identities, stays within eight bindings, and guards pair reads', () => {
  withGraph(graph => {
    const props = makeProps(graph);
    const contributor = new GPUPointAttributeSample(props);
    props.grid.width = 100;
    props.searchRadius = 8;
    props.output.normals = props.normals;
    props.pairs.indices = createTransientView(graph, 'replacement-pairs', 'uint32x2', 10);
    const nodes = contributor.getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    const samplerId = 'point-attributes-check-sample';
    const sample = kernels.get(samplerId)!;
    expect(kernels.constantsById.get(samplerId)).toMatchObject({
      WIDTH: 3,
      HEIGHT: 2,
      SEARCH_RADIUS: 1
    });
    for (const {source} of kernels.getConfigurations(samplerId)) {
      expect(getStorageBindingCount(source)).toBe(8);
    }
    expect(sample).toContain('let upper = vec2i(ceil(pixel))');
    expect(sample).toContain('inputComplete[inputCompleteOffset] == 1u');
    expect(sample).toContain(
      'compareForestSquaredDistances(&candidateSquared, &comparisonSquared)'
    );
    expect(kernels.get('point-attributes-check-publish-depth')).toContain(
      'positionRowsOffset + index * 3u + 2u'
    );
    expect(kernels.has('point-attributes-check-publish-range')).toBe(false);
    const distance = kernels.get('point-attributes-check-distance')!;
    expect(distance).toContain('leftRow < POINT_COUNT && rightRow < POINT_COUNT');
    expect(distance).toContain('getPlanarDistanceDifference(first.z, second.z)');
    const referencesBuffer = (node: (typeof nodes)[number], bufferId: string) =>
      node.resources?.some(
        resource =>
          'buffer' in resource &&
          'buffer' in resource.buffer &&
          resource.buffer.buffer.id === bufferId
      );
    expect(referencesBuffer(nodes[0], 'normals')).toBe(true);
    expect(referencesBuffer(nodes[2], 'pair-indices')).toBe(true);
    expect(referencesBuffer(nodes[2], 'replacement-pairs')).toBe(false);
    expect(nodes).toHaveLength(3);
  });
});

it('writes requested invalid pairs even with zero point rows and emits no work for an empty batch', () => {
  withGraph(graph => {
    const props = makeProps(graph, 0);
    const nodes = new GPUPointAttributeSample(props).getCommandNodes(graph);
    const kernels = getParsedKernelSources(nodes);
    expect(nodes).toHaveLength(1);
    for (const {source} of kernels.getConfigurations('point-attributes-check-distance')) {
      expect(getStorageBindingCount(source)).toBe(2);
    }
    expect(
      new GPUPointAttributeSample({...props, pairs: undefined}).getCommandNodes(graph)
    ).toEqual([]);
  });
});

it('preflights operation port names and declared output lengths', () => {
  const props = {
    id: 'point-operation-check',
    grid: {width: 3, height: 2},
    pointCount: 2,
    points: 'points',
    pointMap: 'point-map',
    normals: 'input-normals',
    validity: 'input-validity',
    output: {positions: 'positions', depth: 'depth', normals: 'normals', validity: 'validity'},
    pairs: {pairCount: 1, indices: 'indices', distance: 'distance', validity: 'pair-validity'}
  } satisfies PointAttributeSampleOperationProps;
  expect(() => new GPUPointAttributeSampleOperation({...props, pointCount: -1})).toThrow(
    'point-operation-check pointCount must be an integer in [0, 65536]'
  );
  expect(
    () => new GPUPointAttributeSampleOperation({...props, pairs: {...props.pairs, pairCount: -1}})
  ).toThrow('point-operation-check pairs.pairCount must be an integer in [0, 65536]');
  expect(() => new GPUPointAttributeSampleOperation({...props, points: ''})).toThrow(
    'point-operation-check inputs.points must be a non-empty graph value name'
  );
  expect(new GPUPointAttributeSampleOperation(props).id).toBe(props.id);
});

it('samples the half-open footprint at either image axis', () => {
  const result = samplePointAttributesOnCPU(createBorderFixture());
  expect([...result.validity]).toEqual([1, 1, 1, 0, 1, 0]);
  expect([...result.depth]).toEqual([4, 4, 4, NaN, 4, NaN]);
  expect([...result.range]).toEqual([5, 5, 5, NaN, 5, NaN]);
});

it('agrees with a closed-form affine field on 24 seeded queries and pairs', () => {
  const {scene, expected} = createAffineSampleFixture();
  const actual = samplePointAttributesOnCPU(scene);
  expect([...actual.validity]).toEqual(expected.validity);
  expect([...actual.pairValidity]).toEqual(expected.pairValidity);
  for (const field of ['positions', 'normals', 'depth', 'range', 'distance'] as const) {
    expect([...actual[field]]).toEqual(expected[field].map(Math.fround));
  }
});

it('accepts the largest declared grid, point batch, pair batch and search radius', () => {
  withGraph(graph => {
    const capacity = 65_536;
    const grid = {width: 4096, height: 2048};
    const pixels = grid.width * grid.height;
    const props = makeProps(graph, capacity);
    expect(
      () =>
        new GPUPointAttributeSample({
          ...props,
          grid,
          searchRadius: 8,
          pointMap: createTransientView(graph, 'max-point-map', 'float32x3', pixels),
          normals: createTransientView(graph, 'max-normal-map', 'float32x3', pixels),
          validity: createTransientView(graph, 'max-validity-map', 'uint32', pixels),
          pairs: {
            indices: createTransientView(graph, 'max-pairs', 'uint32x2', capacity),
            distance: createTransientView(graph, 'max-pair-distance', 'float32', capacity),
            validity: createTransientView(graph, 'max-pair-validity', 'uint32', capacity)
          }
        })
    ).not.toThrow();
  });
});
