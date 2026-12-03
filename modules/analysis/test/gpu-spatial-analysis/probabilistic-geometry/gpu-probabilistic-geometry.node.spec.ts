// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {afterAll, expect, it} from 'vitest';
import {
  GPUProbabilisticGeometry,
  getGPUProbabilisticGeometryParameterValues,
  type GPUProbabilisticGeometryProps
} from '../../../src/gpu-spatial-analysis/probabilistic-geometry/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  containsPoint,
  distanceProbability,
  halfPlaneProbability,
  normalMass,
  rectangle,
  segmentBufferProbability
} from './probabilistic-geometry-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

function createFixture(pairCount: number = 3, fixtureDevice = device) {
  const graph = new GPUCommandGraph(fixtureDevice);
  let nextId = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${nextId++}`, format, length);
  const polygon = {
    geometryOffsets: view('uint32', pairCount + 1),
    polygonOffsets: view('uint32', 2),
    ringOffsets: view('uint32', 2),
    positions: view('float32x2', 4)
  };
  const distance = {
    kind: 'distance',
    otherPoints: view('float32x2', pairCount),
    otherStandardDeviation: view('float32', pairCount),
    radii: view('float32', pairCount)
  } as const;
  const line = {lineStarts: view('float32x2', pairCount), lineEnds: view('float32x2', pairCount)};
  const polygonPredicate = {
    kind: 'polygon' as const,
    sampleCount: 7,
    polygon,
    parameters: view('uint32', 2)
  };
  const props: GPUProbabilisticGeometryProps = {
    spatialContext: {coordinateSpace: 'planar', metric: 'native'},
    points: view('float32x2', pairCount),
    standardDeviation: view('float32', pairCount),
    predicate: distance,
    output: {
      probability: view('float32', pairCount + 1),
      probabilityInterval: view('float32x2', pairCount + 1),
      validity: view('uint32', pairCount + 1),
      status: {approximation: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  };
  return {graph, view, props, distance, line, polygonPredicate};
}

it('distinguishes radial, directional and capsule probability in the float64 reference', () => {
  const origin = [0, 0] as const;
  expect(distanceProbability(origin, origin, 3, 4, 5)).toBeCloseTo(1 - Math.exp(-0.5), 13);
  expect(distanceProbability(origin, [3, 4], 0, 0, 5)).toBe(1);
  expect(distanceProbability(origin, [3, 4], 1, 0, 0)).toBe(0);
  // A disk tangent at the mean is strictly contained in a half-plane of mass one half.
  const noncentral = distanceProbability(origin, [2, 0], 1, 0, 2);
  // The two Poisson means are both 2. P(K > N) = (1 - P(K = N)) / 2.
  // P(K = N) = sum_j (exp(-2) * 2^j / j!)^2.
  let mass = Math.exp(-2);
  let tieProbability = mass ** 2;
  for (let count = 1; count <= 24; count++) {
    mass *= 2 / count;
    tieProbability += mass ** 2;
  }
  expect(noncentral).toBeCloseTo((1 - tieProbability) / 2, 9);
  expect(distanceProbability(origin, [32, 0], 1, 0, 32)).toBeGreaterThan(0.49);
  expect(distanceProbability(origin, [32, 0], 1, 0, 32)).toBeLessThan(0.5);

  expect(halfPlaneProbability([2, 3], origin, [2, 0], 3)).toBeCloseTo(0.841344746068543, 9);
  expect(halfPlaneProbability([2, 3], [2, 0], origin, 3)).toBeCloseTo(0.158655253931457, 9);
  expect(halfPlaneProbability([2, 0], origin, [1, 0], 0)).toBe(1);
  expect(halfPlaneProbability([44, 33], origin, [88, 66], 0)).toBe(1);
  expect(
    Math.abs(halfPlaneProbability([0, -9], origin, [1, 0], 1) / 1.12858840595384e-19 - 1)
  ).toBeLessThan(1e-5);
  expect(halfPlaneProbability(origin, origin, origin, 1)).toBeNaN();

  const diameter = 2 * Math.sqrt(2 * Math.log(2));
  expect(segmentBufferProbability(origin, origin, origin, 1, diameter / 2)).toBeCloseTo(0.5, 13);
  // At a segment endpoint, the semicircle adds exactly half of a centered unit-disk mass.
  const rectangleMass = normalMass(0, 2) * normalMass(-1, 1);
  const capsule = segmentBufferProbability(origin, origin, [2, 0], 1, 1);
  expect(capsule).toBeGreaterThan(rectangleMass + 0.5 * (1 - Math.exp(-0.5)));
  expect(capsule).toBeLessThan(normalMass(-1, 3) * normalMass(-1, 1));
  expect(segmentBufferProbability([3, 0], origin, [2, 0], 0, 1)).toBe(1);
  expect(segmentBufferProbability([3, 1], origin, [2, 0], 0, 1)).toBe(0);
});

it('treats holes as even/odd and includes certified polygon boundaries', () => {
  const geometry = [[rectangle(-2, -2, 2, 2), rectangle(-1, -1, 1, 1)], [rectangle(3, 3, 4, 4)]];
  expect(containsPoint([0, 0], geometry)).toBe(false);
  expect(containsPoint([1, 0], geometry)).toBe(true);
  expect(containsPoint([1.5, 1.5], geometry)).toBe(true);
  expect(containsPoint([3.5, 3.5], geometry)).toBe(true);
  expect(containsPoint([2.5, 2.5], geometry)).toBe(false);
  expect(containsPoint([0, 0], [])).toBe(false);
  const bowTie = [
    [
      [
        [0, 0],
        [2, 2],
        [0, 2],
        [2, 0]
      ]
    ]
  ] as const;
  expect(containsPoint([1, 0.25], bowTie)).toBe(true);
  expect(containsPoint([0, 1], bowTie)).toBe(false);
});

it('refuses wrong packed formats, shapes, alignments, and predicate choices', () => {
  const {graph, view, props, distance, line, polygonPredicate} = createFixture();
  const reject = (changes: Partial<GPUProbabilisticGeometryProps>, message: string) =>
    expect(() => new GPUProbabilisticGeometry({...props, ...changes})).toThrow(
      `probabilistic-geometry ${message}`
    );
  reject(
    {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
    'does not support longitude-latitude coordinates'
  );
  reject(
    {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
    'does not support the none metric'
  );
  reject({points: view('float32', 3) as unknown as typeof props.points}, 'points must be packed');
  reject(
    {points: view('float32x2', 1_048_577)},
    'points.length must be an integer in [0, 1048576]'
  );
  reject({standardDeviation: view('float32', 2)}, 'standardDeviation must have 3 rows');
  reject(
    {predicate: undefined},
    'predicate must be a distance, half-plane, segment-buffer or polygon object'
  );
  reject(
    {predicate: {kind: 'unknown'} as unknown as typeof props.predicate},
    'predicate.kind must be distance, half-plane, segment-buffer or polygon'
  );
  reject(
    {predicate: {...distance, otherPoints: view('float32x2', 2)}},
    'predicate.otherPoints must have 3 rows'
  );
  reject(
    {predicate: {...distance, otherStandardDeviation: view('float32', 2)}},
    'predicate.otherStandardDeviation must have 3 rows'
  );
  reject({predicate: {...distance, radii: view('float32', 2)}}, 'predicate.radii must have 3 rows');
  reject(
    {predicate: {...line, kind: 'half-plane', lineStarts: view('float32x2', 2)}},
    'predicate.lineStarts must have 3 rows'
  );
  reject(
    {
      predicate: {
        ...line,
        kind: 'segment-buffer',
        radii: distance.radii,
        lineEnds: view('float32x2', 2)
      }
    },
    'predicate.lineEnds must have 3 rows'
  );
  const misaligned = graph.createDataView(view('float32x2', 4).buffer, {
    format: 'float32x2',
    length: 3,
    byteOffset: 4
  });
  reject({points: misaligned}, 'points.byteOffset must be a multiple of 8 bytes');
  reject(
    {predicate: {...distance, otherPoints: misaligned}},
    'predicate.otherPoints.byteOffset must be a multiple of 8 bytes'
  );

  reject(
    {predicate: {...polygonPredicate, sampleCount: 0}},
    'predicate.sampleCount must be an integer in [1, 4096]'
  );
  reject(
    {
      predicate: {
        ...polygonPredicate,
        polygon: {...polygonPredicate.polygon, geometryOffsets: view('uint32', 3)}
      }
    },
    'predicate.polygon.geometryOffsets must have 4 rows'
  );
  reject(
    {
      predicate: {
        ...polygonPredicate,
        polygon: {...polygonPredicate.polygon, polygonOffsets: view('uint32', 0)}
      }
    },
    'predicate.polygon.polygonOffsets.length must be an integer in [1, 4294967295]'
  );
  reject(
    {
      predicate: {
        ...polygonPredicate,
        intersection: {...polygonPredicate.polygon, ringOffsets: view('uint32', 0)}
      }
    },
    'predicate.intersection.ringOffsets.length must be an integer in [1, 4294967295]'
  );
  reject(
    {
      predicate: {
        ...polygonPredicate,
        intersection: {...polygonPredicate.polygon, positions: misaligned}
      }
    },
    'predicate.intersection.positions.byteOffset must be a multiple of 8 bytes'
  );
  reject(
    {predicate: {...polygonPredicate, parameters: view('uint32', 1)}},
    'predicate.parameters must have 2 rows'
  );

  const large = createFixture(257);
  expect(
    () =>
      new GPUProbabilisticGeometry({
        ...large.props,
        predicate: {...large.polygonPredicate, sampleCount: 4096}
      })
  ).toThrow('probabilistic-geometry points.length × predicate.sampleCount must be at most 1048576');
  reject(
    {
      predicate: {
        ...polygonPredicate,
        sampleCount: 4096,
        polygon: {...polygonPredicate.polygon, positions: view('float32x2', 257)}
      }
    },
    'predicate.polygon.positions replicated rows must be at most 1048576'
  );
});

it('names all invalid caller destinations and refuses shared storage', () => {
  const {graph, view, props} = createFixture();
  const output = props.output;
  const reject = (changes: Partial<typeof output>, message: string) =>
    expect(() => new GPUProbabilisticGeometry({...props, output: {...output, ...changes}})).toThrow(
      message
    );
  expect(
    () => new GPUProbabilisticGeometry({...props, output: undefined as unknown as typeof output})
  ).toThrow(
    'probabilistic-geometry output must provide probability, probabilityInterval, validity and status'
  );
  reject(
    {probability: view('float32', 2)},
    'probabilistic-geometry output.probability must have at least 3 rows'
  );
  reject(
    {probabilityInterval: view('float32x2', 2)},
    'probabilistic-geometry output.probabilityInterval must have at least 3 rows'
  );
  reject(
    {validity: view('uint32', 2)},
    'probabilistic-geometry output.validity must have at least 3 rows'
  );
  reject(
    {status: {...output.status, approximation: view('uint32', 2)}},
    'probabilistic-geometry output.status.approximation must have 1 rows'
  );
  reject(
    {status: {...output.status, unresolvedCount: view('uint32', 0)}},
    'probabilistic-geometry output.status.unresolvedCount must have 1 rows'
  );
  reject(
    {status: undefined as unknown as typeof output.status},
    'probabilistic-geometry output.status must provide approximation and unresolvedCount views'
  );
  const unsupportedStatus = {...output.status, overflow: view('uint32', 1)};
  reject(
    {status: unsupportedStatus},
    'probabilistic-geometry output.status.overflow has no writer'
  );
  reject(
    {probability: props.standardDeviation},
    'probabilistic-geometry outputs must not share buffers with inputs: output.probability conflicts with standardDeviation'
  );
  reject(
    {status: {...output.status, unresolvedCount: output.status.approximation}},
    'probabilistic-geometry output.status.approximation chunk 0 and output.status.unresolvedCount chunk 0 aligned binding byte ranges must not overlap'
  );
  const buffer = graph.createTransientBuffer({
    id: 'no-storage',
    byteLength: 16,
    usage: Buffer.COPY_DST
  });
  reject(
    {probability: graph.createDataView(buffer, {format: 'float32', length: 4})},
    'probabilistic-geometry output.probability buffer usage must include Buffer.STORAGE'
  );
});

it('packs two unsigned counter key words and preserves the maximum seed', () => {
  expect(Array.from(getGPUProbabilisticGeometryParameterValues())).toEqual([0, 0]);
  expect(Array.from(getGPUProbabilisticGeometryParameterValues(0xffffffff, 17))).toEqual([
    0xffffffff, 17
  ]);
  expect(() => getGPUProbabilisticGeometryParameterValues(-1)).toThrow(
    'probabilistic-geometry seed must be an integer in [0, 4294967295]'
  );
  expect(() => getGPUProbabilisticGeometryParameterValues(0, 2 ** 32)).toThrow(
    'probabilistic-geometry scenario must be an integer in [0, 4294967295]'
  );
});

it('declares bounded kernels and snapshots both operands of an intersection', () => {
  const {graph, view, props, polygonPredicate} = createFixture();
  const intersection = {...polygonPredicate.polygon, geometryOffsets: view('uint32', 4)};
  const originalIntersectionOffsets = intersection.geometryOffsets;
  const originalRingOffsets = polygonPredicate.polygon.ringOffsets;
  const predicate = {...polygonPredicate, intersection};
  const contributor = new GPUProbabilisticGeometry({...props, predicate});
  predicate.sampleCount = 99;
  polygonPredicate.polygon.ringOffsets = view('uint32', 0);
  intersection.geometryOffsets = view('uint32', 0);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = [...getParsedKernelSources(nodes).values()].join('\n');
  expect(sources).toContain('let row = (index % 7u) * 3u + index / 7u;');
  expect(sources).toContain('offset = copy * 1u + geometryOffsets');
  expect(sources).toContain('first == 3u || second == 3u');
  expect(sources).toContain('secondClassification');
  const boundViews = (operand: string) =>
    nodes
      .find(node => node.id === `probabilistic-geometry-${operand}-bounded-ranges`)
      ?.resources?.flatMap(resource => ('buffer' in resource ? [resource.buffer] : []));
  expect(boundViews('intersection')).toContain(originalIntersectionOffsets);
  expect(boundViews('intersection')).not.toContain(intersection.geometryOffsets);
  expect(boundViews('polygon')).toContain(originalRingOffsets);
  expect(boundViews('polygon')).not.toContain(polygonPredicate.polygon.ringOffsets);
});

it('declares one clear command for an empty batch', () => {
  const {graph, props} = createFixture(0);
  const contributor = new GPUProbabilisticGeometry(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(1);
  expect(contributor.estimatedCommandNodeCount).toBe(1);
  const sources = [...getParsedKernelSources(nodes).values()].join('\n');
  expect(sources).toContain('unresolvedCount[unresolvedCountOffset] = 0u;');
});

it('refuses an undersized device storage binding before declaring polygon scratch', () => {
  const limitedDevice = createNullWebGPUDevice();
  Object.assign(limitedDevice.limits, {maxStorageBufferBindingSize: 128});
  try {
    const {graph, props, polygonPredicate} = createFixture(3, limitedDevice);
    const contributor = new GPUProbabilisticGeometry({...props, predicate: polygonPredicate});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'probabilistic-geometry polygon draw scratch needs 224 bytes in one binding (limit 128)'
    );
  } finally {
    limitedDevice.destroy();
  }
});
