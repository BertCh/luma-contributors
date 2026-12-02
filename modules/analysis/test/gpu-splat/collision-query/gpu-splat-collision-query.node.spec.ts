// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat
} from '../../../src/analysis-core/kernels/philox-random';
import {
  GPUSplatCollisionQuery,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS,
  GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE,
  GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  getGPUSplatCollisionQueryParameterValues,
  type GPUSplatCollisionQueryProps
} from '../../../src/splat-analysis/collision-query';
import {
  SPLAT_COLLISION_CONTACT_WGSL,
  SPLAT_COLLISION_NUMERIC_WGSL,
  SPLAT_COLLISION_SHAPE_LAYOUT_WGSL
} from '../../../src/splat-analysis/collision-query/splat-collision-query-kernels';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  addScaled,
  axisRotation,
  collisionPrecisionCases,
  ellipsoid,
  getPairMargin,
  normalizedSquaredDistance,
  referenceBatch,
  separatedThinCollisionPair,
  supportOffset,
  type Vector3
} from './splat-collision-reference';

const IDENTIFIER = 'collision-test';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `collision-test-${viewCount++}`, format, length);
  }
  function props(sceneCount: number, queryCount: number): GPUSplatCollisionQueryProps {
    return {
      id: IDENTIFIER,
      search: 'exhaustive',
      scene: {
        positions: view('float32x3', sceneCount),
        scales: view('float32x3', sceneCount),
        rotations: view('float32x4', sceneCount),
        opacities: view('float32', sceneCount),
        mask: view('uint32', sceneCount)
      },
      queries: {
        positions: view('float32x3', queryCount),
        radii: view('float32x3', queryCount),
        rotations: view('float32x4', queryCount)
      },
      parameters: view('float32', GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH),
      output: {
        collides: view('uint32', queryCount),
        collisionCount: view('uint32', queryCount),
        nearestMargin: view('float32', queryCount),
        validity: view('uint32', queryCount),
        status: {
          invalidCount: view('uint32', 1),
          unresolvedCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    };
  }
  return {graph, view, props, destroy: () => device.destroy()};
}

it('checks the exhaustive opt-in, coordinate model, dimensions, pair budget and per-query cap', () => {
  const fixture = makeFixture();
  try {
    const {view, props} = fixture;
    const base = props(4, 3);
    expect(() => new GPUSplatCollisionQuery({...base, search: 'grid' as 'exhaustive'})).toThrow(
      /^collision-test search must be 'exhaustive'/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^collision-test does not support longitude-latitude coordinates/);
    expect(() => new GPUSplatCollisionQuery({...base, scene: undefined!})).toThrow(
      /^collision-test scene must be given/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          scene: {...base.scene, scales: view('float32x3', 5)}
        })
    ).toThrow(/^collision-test scene\.scales must have 4 rows/);
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          scene: {...base.scene, mask: view('uint32', 3)}
        })
    ).toThrow(/^collision-test scene\.mask must have 4 rows/);
    expect(() => new GPUSplatCollisionQuery({...base, queries: undefined!})).toThrow(
      /^collision-test queries must be given/
    );
    const wrongQueries = [
      [
        {positions: view('float32x4', 3)},
        /^collision-test queries\.positions must be packed.*float32x3/
      ],
      [{radii: view('float32x3', 4)}, /^collision-test queries\.radii must have 3 rows/],
      [{radii: view('float32', 3)}, /^collision-test queries\.radii must be packed.*float32x3/],
      [{rotations: view('float32x4', 4)}, /^collision-test queries\.rotations must have 3 rows/],
      [
        {rotations: view('float32x3', 3)},
        /^collision-test queries\.rotations must be packed.*float32x4/
      ]
    ] as const;
    for (const [patch, refusal] of wrongQueries) {
      const queries = {...base.queries, ...patch} as typeof base.queries;
      expect(() => new GPUSplatCollisionQuery({...base, queries})).toThrow(refusal);
    }
    expect(
      () => new GPUSplatCollisionQuery(props(GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS + 1, 0))
    ).toThrow(/^collision-test scene\.positions\.length must be an integer in \[0, 262144\]/);
    expect(
      () => new GPUSplatCollisionQuery(props(0, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS + 1))
    ).toThrow(/^collision-test queries\.positions\.length must be an integer in \[0, 262144\]/);
    expect(() => new GPUSplatCollisionQuery(props(1024, 1025))).toThrow(
      /^collision-test queries\.positions\.length \* scene\.positions\.length must be an integer in \[0, 1048576\]/
    );
    expect(() => new GPUSplatCollisionQuery(props(1024, 1024))).not.toThrow();
    for (const maximumCollisionCount of [-1, 1.5, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS + 1]) {
      expect(() => new GPUSplatCollisionQuery({...base, maximumCollisionCount})).toThrow(
        /^collision-test maximumCollisionCount must be an integer in \[0, 262144\]/
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('checks sigma encoding, caller-owned output layouts, exact status fields and aliasing', () => {
  const fixture = makeFixture();
  try {
    const {view, props, graph} = fixture;
    const base = props(1, 1);
    expect(getGPUSplatCollisionQueryParameterValues()).toEqual(
      new Float32Array([3, GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ROWS])
    );
    expect(
      getGPUSplatCollisionQueryParameterValues({sigmaLevel: 1.25, maximumCollisionCount: 2})
    ).toEqual(new Float32Array([1.25, 2]));
    for (const sigmaLevel of [-1, 0, 2 ** -140, Infinity, NaN, 1e39]) {
      expect(() => getGPUSplatCollisionQueryParameterValues({sigmaLevel})).toThrow(
        /^gpu-splat-collision-query sigmaLevel must be a finite number in /
      );
      expect(() => new GPUSplatCollisionQuery({...base, sigmaLevel})).toThrow(
        /^collision-test sigmaLevel must be a finite number in /
      );
    }
    expect(() => new GPUSplatCollisionQuery({...base, parameters: view('float32', 1)})).toThrow(
      /^collision-test parameters must have 2 rows/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          parameters: view('uint32', 2) as unknown as typeof base.parameters
        })
    ).toThrow(/^collision-test parameters must be packed.*float32/);
    expect(() => new GPUSplatCollisionQuery({...base, output: undefined!})).toThrow(
      /^collision-test output must be given/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, status: undefined!}
        })
    ).toThrow(/^collision-test output\.status must be given as an object/);
    for (const [field, format] of [
      ['collides', 'uint32'],
      ['collisionCount', 'uint32'],
      ['nearestMargin', 'float32'],
      ['validity', 'uint32']
    ] as const) {
      expect(
        () =>
          new GPUSplatCollisionQuery({
            ...base,
            output: {...base.output, [field]: view(format, 2)}
          })
      ).toThrow(new RegExp(`^collision-test output\\.${field} must have 1 rows`));
      const wrongFormat = format === 'uint32' ? 'float32' : 'uint32';
      expect(
        () =>
          new GPUSplatCollisionQuery({
            ...base,
            output: {...base.output, [field]: view(wrongFormat, 1)}
          })
      ).toThrow(new RegExp(`^collision-test output\\.${field} must be packed.*${format}`));
    }
    for (const field of ['invalidCount', 'unresolvedCount', 'overflow'] as const) {
      expect(
        () =>
          new GPUSplatCollisionQuery({
            ...base,
            output: {...base.output, status: {...base.output.status, [field]: view('uint32', 2)}}
          })
      ).toThrow(new RegExp(`^collision-test output\\.status\\.${field} must have 1 rows`));
      expect(
        () =>
          new GPUSplatCollisionQuery({
            ...base,
            output: {...base.output, status: {...base.output.status, [field]: view('float32', 1)}}
          })
      ).toThrow(new RegExp(`^collision-test output\\.status\\.${field} must be packed.*uint32`));
      expect(
        () =>
          new GPUSplatCollisionQuery({
            ...base,
            output: {...base.output, status: {...base.output.status, [field]: undefined}}
          })
      ).toThrow(new RegExp(`^collision-test output\\.status\\.${field} must be one packed view`));
    }
    const unsupported = Object.defineProperty({...base.output.status}, 'candidateOverflow', {
      value: undefined
    });
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, status: unsupported}
        })
    ).toThrow(
      /^collision-test output\.status\.candidateOverflow is unsupported; accepted fields are invalidCount, unresolvedCount, overflow/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {
            ...base.output,
            nearestMargin: graph.createDataView(base.parameters!.buffer, {
              format: 'float32',
              length: 1
            })
          }
        })
    ).toThrow(
      /^collision-test outputs must not share buffers with inputs: output\.nearestMargin conflicts with parameters/
    );
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, collisionCount: base.output.collides}
        })
    ).toThrow(
      /^collision-test output\.collides.*output\.collisionCount.*byte ranges must not overlap/
    );
  } finally {
    fixture.destroy();
  }
});

it('snapshots nested ports and declares bounded pair work plus published reductions', () => {
  for (const [sceneCount, queryCount] of [
    [0, 0],
    [0, 3],
    [5, 0],
    [257, 3],
    [256, 4096]
  ]) {
    const fixture = makeFixture();
    try {
      const {graph, view, props} = fixture;
      const base = props(sceneCount, queryCount);
      const originalInvalidCount = base.output.status.invalidCount;
      const originalRadii = base.queries.radii;
      base.parameters = undefined;
      const contributor = new GPUSplatCollisionQuery(base);
      base.scene.positions = view('float32x3', 1);
      base.queries.radii = view('float32x3', 1);
      base.output.status.invalidCount = view('uint32', 2);
      const nodes = contributor.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
      expect(
        nodes.some(node =>
          node.resources?.some(
            use =>
              'buffer' in use && use.buffer === originalInvalidCount && use.usage !== 'storage-read'
          )
        )
      ).toBe(true);
      const kernels = getParsedKernelSources(nodes);
      if (queryCount > 0) {
        expect(
          nodes.some(node =>
            node.resources?.some(use => 'buffer' in use && use.buffer === originalRadii)
          )
        ).toBe(true);
        const publication = kernels.get(`${IDENTIFIER}-publish-counts`);
        expect(publication).toContain('parameters[parametersOffset + 1u]');
        expect(publication).not.toContain('override MAXIMUM_COLLISION_COUNT');
      }
      const pairKernel = kernels.get(`${IDENTIFIER}-test-pairs`);
      if (sceneCount * queryCount > 0) {
        expect(pairKernel).toContain('index / SCENE_COUNT');
        expect(pairKernel).toContain('index % SCENE_COUNT');
        expect(pairKernel).toContain(
          `MAXIMUM_ITERATIONS: u32 = ${GPU_SPLAT_COLLISION_QUERY_MAXIMUM_ITERATIONS}u`
        );
        expect(kernels.constantsById.get(`${IDENTIFIER}-test-pairs`)?.['SCENE_COUNT']).toBe(
          sceneCount
        );
        expect(
          nodes.filter(node => node.workload?.operation === 'GPUSegmentedReduction')
        ).toHaveLength(3);
      } else {
        expect(pairKernel).toBeUndefined();
      }
      for (const {id, source, constants} of kernels.configurations) {
        expect(auditWGSLModule(source, constants), id).toEqual([]);
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('checks foreign bindings and derived storage limits before declaring nodes', () => {
  const fixture = makeFixture();
  const other = makeFixture();
  try {
    const base = fixture.props(100, 100);
    expect(() =>
      new GPUSplatCollisionQuery({
        ...base,
        parameters: other.view('float32', GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH)
      }).getCommandNodes(fixture.graph)
    ).toThrow(/^collision-test views must belong to the target graph/);
    Object.defineProperty(fixture.graph.device, 'limits', {
      value: {...fixture.graph.device.limits, maxStorageBufferBindingSize: 12_000}
    });
    expect(() => new GPUSplatCollisionQuery(base).getCommandNodes(fixture.graph)).toThrow(
      /^collision-test.*pair reduction columns.*12000/
    );
  } finally {
    fixture.destroy();
    other.destroy();
  }
});

it('anchors the float64 optimization to sphere, axis-aligned and homothetic ellipsoid solutions', () => {
  const sphere = ellipsoid([0, 0, 0], [1, 1, 1]);
  for (const separation of [0, 2, 3, 4]) {
    const other = ellipsoid([0, separation, 0], [2, 2, 2]);
    expect(getPairMargin(sphere, other)).toBeCloseTo((separation / 3) ** 2 - 1, 12);
    expect(getPairMargin(other, sphere)).toBeCloseTo((separation / 3) ** 2 - 1, 12);
  }
  const elongated = ellipsoid([0, 0, 0], [4, 1, 0.5]);
  const crossing = ellipsoid([0, 0, 1.51], [0.5, 5, 1]);
  expect(getPairMargin(elongated, crossing)).toBeCloseTo((1.51 / 1.5) ** 2 - 1, 12);
  const homothetic = ellipsoid([5, 2, 0.4], [2, 0.5, 0.25]);
  expect(getPairMargin(elongated, homothetic)).toBeCloseTo(
    (5 / 6) ** 2 + (2 / 1.5) ** 2 + (0.4 / 0.75) ** 2 - 1,
    12
  );
  const tolerance = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
  const batch = referenceBatch(
    [ellipsoid([2.00005, 0, 0], [1, 1, 1]), ellipsoid([2.001, 0, 0], [1, 1, 1])],
    [sphere],
    1,
    0,
    tolerance
  );
  expect(batch.rows.map(row => [row.collides, row.collisionCount])).toEqual([
    [1, 0],
    [0, 0]
  ]);
  expect(batch.overflow).toBe(1);
});

it('cross-checks near tangency of differently rotated ellipsoids with sampled containment and a support plane', () => {
  const first = ellipsoid([0, 0, 0], [2.1, 1.2, 0.64], axisRotation([2, -3, 1], 1.02));
  const template = ellipsoid([0, 0, 0], [1.52, 0.7, 1.12], axisRotation([1, 1, -2], 0.63));
  const direction: Vector3 = [0.6, 0, 0.8];
  const knot = supportOffset(first, direction);
  const tangent = addScaled(knot, supportOffset(template, direction), 1);
  expect(getPairMargin(first, {...template, position: tangent})).toBeCloseTo(0, 12);
  const offset = 0.002;
  const overlap = {...template, position: addScaled(tangent, direction, -offset)};
  const separated = {...template, position: addScaled(tangent, direction, offset)};
  const tolerance = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
  expect(getPairMargin(first, overlap)).toBeLessThan(-tolerance);
  expect(getPairMargin(first, separated)).toBeGreaterThan(tolerance);
  // The lower support of the separated ellipsoid is on the far side of the known tangent plane.
  expect(supportOffset(first, direction)[0]).toBeCloseTo(knot[0], 12);
  const lowerSupport = addScaled(separated.position, supportOffset(template, direction), -1);
  const gap =
    (lowerSupport[0] - knot[0]) * direction[0] + (lowerSupport[2] - knot[2]) * direction[2];
  expect(gap).toBeCloseTo(offset, 12);
  let sharedSamples = 0;
  let separatedSamples = 0;
  for (let sample = 0; sample < 1024; sample++) {
    // Fixed Philox test stream. Sample a cube straddling the analytic tangent point.
    const words = getPhilox4x32([sample, 0, 0, 0], [20261201, 0]);
    const [firstOffset, secondOffset, thirdOffset] = words.map(
      word => (2 * getPhiloxOpenUnitFloat(word) - 1) * offset
    );
    const point = addScaled(knot, [firstOffset, secondOffset, thirdOffset], 1);
    if (normalizedSquaredDistance(first, point) < 1 - 1e-9) {
      sharedSamples += Number(normalizedSquaredDistance(overlap, point) < 1 - 1e-9);
      separatedSamples += Number(normalizedSquaredDistance(separated, point) < 1 - 1e-9);
    }
  }
  expect(sharedSamples).toBeGreaterThan(0);
  expect(separatedSamples).toBe(0);
});

it('interprets the scalar WGSL search for an asymmetric analytic sphere pair', () => {
  // Radii 0.5 and 1, unit displacement. The blended variance is 0.25(1-s)+s.
  // The numerator coefficients are its square and denominator coefficients its cube.
  const source =
    SPLAT_COLLISION_CONTACT_WGSL +
    /* wgsl */ `
    @group(0) @binding(0) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(1) fn main() {
      let polynomial = CollisionContactPolynomial(
        vec3f(0.0625, 0.5, 1.0), vec4f(0.015625, 0.1875, 0.75, 1.0));
      let scales = getCollisionEvaluationScales(polynomial, vec3f(0.5), vec3f(1.0), vec3f(1.0, 0.0, 0.0));
      let scores = maximizeCollisionContact(polynomial, scales);
      output[0] = scores.x;
      output[1] = scores.y;
      output[2] = scores.z;
    }
  `;
  const output = new Float32Array(3);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 1, {0: {0: output}});
  expect(Number.isFinite(output[0])).toBe(true);
  expect(output[0]).toBeCloseTo(4 / 9, 6);
  expect(output[1]).toBeLessThan(4 / 9);
  expect(output[2]).toBeGreaterThan(4 / 9);
  expect(output[2] - output[1]).toBeLessThan(0.001);
});

it('does not publish a collision for a separated pair of thin rotated ellipsoids', () => {
  const {query, splat} = separatedThinCollisionPair();
  const tolerance = GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE;
  // For identical ellipsoids the maximum is at weight 1/2.
  expect(normalizedSquaredDistance(query, splat.position) / 4 - 1).toBeGreaterThan(tolerance);
  expect(getPairMargin(query, splat)).toBeGreaterThan(tolerance);
  // Coefficients captured with round-to-nearest float32 operations in the shader
  // polynomial construction. The scalar interpreter does not support the matrix path.
  const source =
    SPLAT_COLLISION_CONTACT_WGSL +
    /* wgsl */ `
    @group(0) @binding(0) var<storage, read_write> output: array<f32>;
    @compute @workgroup_size(1) fn main() {
      let polynomial = CollisionContactPolynomial(
        vec3f(0.06250934302806854, 0.1250186413526535, 0.06250934302806854),
        vec4f(3.637978807091713e-12, 1.0916857695608684e-11, 1.0916857695608684e-11, 3.637978807091713e-12));
      let radii = vec3f(${query.radii.map(radius => radius / 131072).join(', ')});
      let direction = vec3f(${splat.position.map(value => value / 2).join(', ')});
      let scores = maximizeCollisionContact(polynomial, vec2f(1.0));
      let scales = getCollisionEvaluationScales(polynomial, radii, radii, direction);
      output[0] = scores.x;
      output[1] = 1.0 + scales.x;
    }
  `;
  const output = new Float32Array(2);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 1, {0: {0: output}});
  const score = output[0] * 2 ** -32;
  expect(score - 1).toBeCloseTo(-0.0000515, 6);
  const contactDistance = Math.sqrt(score);
  const oldGuard = 2 ** -22 * Math.hypot(...splat.position) + 2 ** -20 * contactDistance;
  expect(Math.sqrt(1 + tolerance) - contactDistance).toBeGreaterThan(oldGuard);
  expect(output[1]).toBe(1);
});

it('accepts packed status scalars but rejects aliased aligned ranges of co-bound outputs', () => {
  const fixture = makeFixture();
  try {
    const {graph, view, props} = fixture;
    const base = props(1, 1);
    const statusBuffer = view('uint32', 3).buffer;
    const statusWord = (byteOffset: number) =>
      graph.createDataView(statusBuffer, {format: 'uint32', length: 1, byteOffset});
    const status = {
      invalidCount: statusWord(0),
      unresolvedCount: statusWord(4),
      overflow: statusWord(8)
    };
    expect(() =>
      new GPUSplatCollisionQuery({
        ...base,
        output: {...base.output, status}
      }).getCommandNodes(graph)
    ).not.toThrow();
    const countBuffer = view('uint32', 2).buffer;
    const collides = graph.createDataView(countBuffer, {format: 'uint32', length: 1});
    const collisionCount = graph.createDataView(countBuffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, collides, collisionCount}
        })
    ).toThrow(
      /^collision-test output\.collides.*output\.collisionCount.*aligned binding byte ranges must not overlap/
    );
    const nearestMargin = graph.createDataView(countBuffer, {format: 'float32', length: 1});
    const validity = collisionCount;
    expect(
      () =>
        new GPUSplatCollisionQuery({
          ...base,
          output: {...base.output, nearestMargin, validity}
        })
    ).toThrow(
      /^collision-test output\.nearestMargin.*output\.validity.*aligned binding byte ranges must not overlap/
    );
  } finally {
    fixture.destroy();
  }
});

it('distinguishes the two geometric answers and checks the public precision policy', () => {
  const cases = collisionPrecisionCases();
  const [thin] = cases;
  const splat = thin.splats[0];
  const margins = thin.queries.map(query => {
    const [east, north] = addScaled(splat.position, query.position, -1);
    const alongLong = (-0.28 * east + 0.96 * north) / 125;
    const alongShort = (-0.96 * east - 0.28 * north) / (125 / 65536);
    return (alongLong ** 2 + alongShort ** 2) / 4 - 1;
  });
  expect(margins[0]).toBeCloseTo(0.000448, 6);
  expect(margins[1]).toBeCloseTo(-0.000448, 6);
  expect(
    margins.map(margin => Number(margin <= GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE))
  ).toEqual([0, 1]);
  expect(
    thin.queries.map(query => addScaled(splat.position, query.position, -1).map(Math.fround))[0]
  ).toEqual(addScaled(splat.position, thin.queries[1].position, -1).map(Math.fround));
  for (const testCase of cases) {
    const result = referenceBatch(
      testCase.queries,
      testCase.splats,
      testCase.sigmaLevel,
      2,
      GPU_SPLAT_COLLISION_QUERY_CONTACT_TOLERANCE
    );
    expect(
      result.rows.map(row => row.collides),
      testCase.id
    ).toEqual(testCase.flags);
    expect(
      result.rows.map(row => row.validity),
      testCase.id
    ).toEqual(testCase.validity);
    expect(result.unresolvedCount, testCase.id).toBe(testCase.unresolvedCount);
    expect(result.invalidCount, testCase.id).toBe(0);
    result.rows.forEach((row, index) => {
      const expected = testCase.margins[index];
      if (Number.isNaN(expected)) expect(row.nearestMargin, testCase.id).toBeNaN();
      else expect(row.nearestMargin, testCase.id).toBeCloseTo(expected, 12);
    });
  }
});

it('interprets the scaled WGSL integer paths for centre, radius and score range checks', () => {
  const source =
    SPLAT_COLLISION_SHAPE_LAYOUT_WGSL +
    SPLAT_COLLISION_NUMERIC_WGSL +
    /* wgsl */ `
    @group(0) @binding(0) var<storage, read_write> output: array<u32>;
    @compute @workgroup_size(1) fn main() {
      let tiny = getCollisionDifference(0x01200000u, 0x00600000u);
      let wide = getCollisionDifference(0x7f000000u, 0xff000000u);
      output[0] = tiny.words.x;
      output[1] = bitcast<u32>(tiny.exponent + 121);
      output[2] = wide.words.x;
      output[3] = bitcast<u32>(wide.exponent + 121);
      let postSigma = getCollisionRadiusProduct(0x00400000u, getCollisionWordParts(0x40000000u));
      output[4] = select(0u, 1u, isCollisionRadiusSupported(postSigma));
      let overflowRadius = getCollisionRadiusProduct(0x7f000000u, getCollisionWordParts(0x40800000u));
      output[5] = select(0u, 1u, isCollisionRadiusSupported(overflowRadius));
      output[6] = getCollisionScaledScoreWord(0.25, 1);
      output[7] = getCollisionScaledScoreWord(0.25, 65);

    }
  `;
  const output = new Uint32Array(8);
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups('main', 1, {0: {0: output}});
  const floatWords = new Float32Array(output.buffer);
  const integerWords = new Int32Array(output.buffer);
  expect(output[0]).toBe(0x01c00000);
  expect(integerWords[1]).toBe(-125);
  expect(output[2]).toBe(0x01000000);
  expect(integerWords[3]).toBe(129);
  expect(Array.from(output.subarray(4, 6))).toEqual([1, 0]);
  expect(floatWords[6]).toBe(1);
  expect(output[7]).toBe(0xffffffff);
});
