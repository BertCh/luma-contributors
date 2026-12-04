// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUSplatFromTriplet,
  GPUSplatToTriplet,
  GPU_SPLAT_TRIPLET_MAXIMUM_ROWS,
  type GPUSplatFromTripletProps,
  type GPUSplatToTripletProps
} from '../../../src/splat-analysis/operations/splat-triplet/index';
import {
  auditSplatTransformNodeSources,
  makeSplatTransformNodeFixture
} from '../gpu-splat-transform-test-utils';
import {
  ALMOST_COLLINEAR_POINTS,
  COLLAPSED_POINTS,
  INDEFINITE_TILTED_POINTS,
  INDEFINITE_XY_POINTS,
  NONFINITE_POINTS,
  ORTHOGONAL_CASES,
  OUT_OF_RANGE_POINTS,
  ROUNDED_MAXIMUM_EDGE_POINTS,
  ROUNDED_RANK_ONE_POINTS,
  ROUNDING_LIMIT_ROW,
  SCENE_ROWS,
  SHEARED_POINTS,
  SMALL_ORTHOGONAL_POINTS,
  SOURCE_COVARIANCE,
  TILTED_SHEARED_POINTS
} from './splat-triplet-fixtures';
import {
  deformTriplet,
  encodeTripletOnCPU,
  reconstructTripletOnCPU,
  transformOrthogonalCovarianceOnCPU,
  type Triplet
} from './splat-triplet-reference';

function makeEncoderProps(
  fixture: ReturnType<typeof makeSplatTransformNodeFixture>,
  rows = 2
): GPUSplatToTripletProps {
  const {view} = fixture;
  return {
    id: 'triplet-encode',
    scene: {
      positions: view('float32x3', rows),
      scales: view('float32x3', rows),
      rotations: view('float32x4', rows),
      sourceIds: view('uint32', rows),
      materialIds: view('uint32', rows),
      mask: view('uint32', rows)
    },
    output: {
      positions: view('float32x3', 3 * rows),
      validity: view('uint32', rows),
      sourceIds: view('uint32', rows),
      materialIds: view('uint32', rows),
      status: {invalidCount: view('uint32', 1)}
    }
  };
}

function makeDecoderProps(
  fixture: ReturnType<typeof makeSplatTransformNodeFixture>,
  rows = 2
): GPUSplatFromTripletProps {
  const {view} = fixture;
  return {
    id: 'triplet-decode',
    triplets: {
      positions: view('float32x3', 3 * rows),
      sourceIds: view('uint32', rows),
      materialIds: view('uint32', rows),
      mask: view('uint32', rows)
    },
    output: {
      positions: view('float32x3', rows),
      covariance: view('float32x3', 2 * rows),
      normals: view('float32x3', rows),
      validity: view('uint32', rows),
      degenerate: view('uint32', rows),
      sourceIds: view('uint32', rows),
      materialIds: view('uint32', rows),
      status: {invalidCount: view('uint32', 1), unresolvedCount: view('uint32', 1)}
    }
  };
}

function expectClose(actual: readonly number[], expected: readonly number[]) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(1e-5);
  }
}

it('uses the source centre and ordered sigma endpoints for every shortest axis and a tie', () => {
  const encoded = SCENE_ROWS.map(({centre, scales, rotation, mask}) =>
    encodeTripletOnCPU(centre, scales, rotation, mask !== 0)
  );
  expectClose(encoded[0].points.flat(), [3, -2, 5, 4.2, -0.4, 5, 2.2, -1.4, 5]);
  expect(encoded[1].points).toEqual([
    [0, 1, 2],
    [0, 1, 5],
    [2, 1, 2]
  ]);
  expect(encoded[2].points).toEqual([
    [1, 2, 3],
    [1, 2, 7],
    [3, 2, 3]
  ]);
  expect(encoded[3].points).toEqual([
    [-1, 0, 2],
    [-1, 1, 2],
    [-1, 0, 4]
  ]);
  expect(encoded.map(row => row.validity)).toEqual([1, 1, 1, 1, 0, 0, 0, 1]);
  expect(encoded.map(row => row.invalid)).toEqual([0, 0, 0, 0, 0, 1, 1, 0]);
  const restored = reconstructTripletOnCPU(encoded[0].points);
  expect(restored.centre).toEqual([3, -2, 5]);
  expectClose(restored.covariance, [2.08, 1.44, 0, 2.92, 0, 0]);
  expectClose(restored.normal, [0, 0, 1]);
});

it('transforms covariance and winding under rigid motion and reflection', () => {
  const source = SCENE_ROWS[0];
  const {points} = encodeTripletOnCPU(source.centre, source.scales, source.rotation);
  const expectedCovariance = [
    [0, 0, 0, 2.08, 1.44, 2.92],
    [2.08, -1.44, 0, 2.92, 0, 0]
  ];
  const expectedCentres = [
    [1, 9, 0],
    [-1, -2, 5]
  ];
  for (const [index, {linear, translation, expectedNormal}] of ORTHOGONAL_CASES.entries()) {
    const result = reconstructTripletOnCPU(deformTriplet(points, linear, translation));
    expect(result.validity).toBe(1);
    expectClose(result.covariance, expectedCovariance[index]);
    expectClose(result.covariance, transformOrthogonalCovarianceOnCPU(SOURCE_COVARIANCE, linear));
    expectClose(result.normal, expectedNormal);
    expect(result.centre).toEqual(expectedCentres[index]);
  }
});

it('uses the perpendicular part of the second edge under GASP shear', () => {
  const sheared = reconstructTripletOnCPU(SHEARED_POINTS);
  // (1, 1, 0) projects to (0, 1, 0) perpendicular to (1, 0, 0).
  expect(sheared).toMatchObject({
    centre: [0, 0, 0],
    covariance: [1, 0, 0, 1, 0, 0],
    normal: [0, 0, 1],
    validity: 1
  });
  // The tilted case projects (2, 3, -2) to (1, 2, -3), exercising all covariance lanes.
  const tilted = reconstructTripletOnCPU(TILTED_SHEARED_POINTS);
  expect(tilted.covariance).toEqual([2, 3, -2, 5, -5, 10]);
  expectClose(
    tilted.normal,
    [-5, 4, 1].map(component => component / Math.sqrt(42))
  );
});

it('withholds packed covariances with negative or lost variances', () => {
  const offset = 2 ** -13;
  // The perpendicular contribution vanishes from all three XY words in the reported case.
  expect(1 + 2 * offset - (1 + offset) ** 2).toBe(-(2 ** -26));
  // The tilted case has positive 2x2 minors but a negative full determinant.
  const tiltedDiagonal = 65 / 64;
  const tiltedCross = 63 / 64;
  expect(tiltedDiagonal * (1 + 2 * offset) - (1 + offset) ** 2).toBeGreaterThan(0);
  expect(tiltedDiagonal ** 2 - tiltedCross ** 2).toBeGreaterThan(0);
  expect(
    (tiltedDiagonal - tiltedCross) *
      ((tiltedDiagonal + tiltedCross) * (1 + 2 * offset) - 2 * (1 + offset) ** 2)
  ).toBe(-(2 ** -30));
  for (const points of [INDEFINITE_XY_POINTS, INDEFINITE_TILTED_POINTS, ROUNDED_RANK_ONE_POINTS]) {
    expect(reconstructTripletOnCPU(points)).toMatchObject({
      covariance: [0, 0, 0, 0, 0, 0],
      validity: 0,
      invalid: 1,
      degenerate: 0
    });
  }
});

it('accepts a usable triangle even when endpoint quantization changes source variance', () => {
  const {centre, scales, rotation} = ROUNDING_LIMIT_ROW;
  const encoded = encodeTripletOnCPU(centre, scales, rotation);
  expect(encoded.validity).toBe(1);
  expect(encoded.invalid).toBe(0);
  // One spacing at 8192 is 2^-10. A 1.5-spacing step rounds to two spacings.
  expect(encoded.points).toEqual([centre, [8192 + 2 ** -9, 8192, 0], [8192, 8192 + 2 ** -9, 0]]);
  const {covariance} = reconstructTripletOnCPU(encoded.points);
  expect(covariance).toEqual([2 ** -18, 0, 0, 2 ** -18, 0, 0]);
  expect(covariance[0] / scales[0] ** 2).toBe(16 / 9);
  expect(covariance[3] / scales[1] ** 2).toBe(16 / 9);
});

it('applies the inclusive upper edge limit to the rounded float32 difference', () => {
  // Exact difference 2^63 + 2^30 rounds to 2^63 before the inclusive limit check.
  const rounded = reconstructTripletOnCPU(ROUNDED_MAXIMUM_EDGE_POINTS);
  expect(rounded).toMatchObject({
    validity: 1,
    invalid: 0,
    degenerate: 0,
    covariance: [2 ** 126, 0, 0, 1, 0, 0]
  });
  const aboveLimit: Triplet = [
    [0, 0, 0],
    [2 ** 63 + 2 ** 40, 0, 0],
    [0, 1, 0]
  ];
  expect(reconstructTripletOnCPU(aboveLimit)).toMatchObject({
    validity: 0,
    invalid: 1,
    degenerate: 0
  });
});

it('distinguishes collapse and near-collinearity from invalid or skipped rows at different scales', () => {
  const coincident: Triplet = [
    [2, 3, 4],
    [2, 3, 4],
    [2, 4, 4]
  ];
  const rows = [
    reconstructTripletOnCPU(COLLAPSED_POINTS),
    reconstructTripletOnCPU(coincident),
    reconstructTripletOnCPU(ALMOST_COLLINEAR_POINTS),
    reconstructTripletOnCPU(NONFINITE_POINTS),
    reconstructTripletOnCPU(OUT_OF_RANGE_POINTS),
    reconstructTripletOnCPU(NONFINITE_POINTS, false),
    reconstructTripletOnCPU(SMALL_ORTHOGONAL_POINTS)
  ];
  expect(rows.map(row => row.degenerate)).toEqual([1, 1, 1, 0, 0, 0, 0]);
  expect(rows.map(row => row.invalid)).toEqual([0, 0, 0, 1, 1, 0, 0]);
  expect(rows.map(row => row.validity)).toEqual([0, 0, 0, 0, 0, 0, 1]);
  expect(rows[0].centre).toEqual([3, -1, 7]);
  expect(rows[1].centre).toEqual([2, 3, 4]);
  expect(rows[3].centre).toEqual([0, 0, 0]);
  expect(rows[0].covariance).toEqual([0, 0, 0, 0, 0, 0]);
  expect(rows[6].covariance).toEqual([2 ** -120, 0, 0, 2 ** -118, 0, 0]);
});

it('refuses malformed encoder ports, counts, context, status and overlapping buffers', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeEncoderProps(fixture);
    const {view} = fixture;
    const {scene, output} = props;
    expect(() => new GPUSplatToTriplet({...props, scene: undefined as never})).toThrow(
      /^triplet-encode scene must be given/
    );
    expect(() => new GPUSplatToTriplet({...props, output: undefined as never})).toThrow(
      /^triplet-encode output must be given/
    );
    const wrongPositionFormat = view('uint32', 2) as unknown as typeof scene.positions;
    expect(
      () => new GPUSplatToTriplet({...props, scene: {...scene, positions: wrongPositionFormat}})
    ).toThrow(
      expect.objectContaining({
        message: expect.stringMatching(
          /^triplet-encode scene\.positions must be packed.*float32x3/
        ),
        id: 'triplet-encode',
        contributor: 'GPUSplatToTriplet',
        path: 'scene.positions',
        code: 'VIEW_FORMAT'
      })
    );
    expect(
      () => new GPUSplatToTriplet(makeEncoderProps(fixture, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS + 1))
    ).toThrow(/^triplet-encode scene\.positions\.length must be an integer in \[0, 3728270\]/);
    for (const [field, replacement] of Object.entries({
      scales: view('float32x3', 1),
      rotations: view('float32x4', 1),
      materialIds: view('uint32', 1),
      sourceIds: view('uint32', 1),
      mask: view('uint32', 1)
    })) {
      expect(
        () => new GPUSplatToTriplet({...props, scene: {...scene, [field]: replacement}})
      ).toThrow(new RegExp(`^triplet-encode scene\\.${field} must have 2 rows`));
    }
    for (const [field, replacement, rows] of [
      ['positions', view('float32x3', 5), 6],
      ['materialIds', view('uint32', 1), 2],
      ['sourceIds', view('uint32', 1), 2],
      ['validity', view('uint32', 1), 2]
    ] as const) {
      expect(
        () => new GPUSplatToTriplet({...props, output: {...output, [field]: replacement}})
      ).toThrow(new RegExp(`^triplet-encode output\\.${field} must have ${rows} rows`));
    }
    expect(
      () => new GPUSplatToTriplet({...props, output: {...output, status: undefined as never}})
    ).toThrow(/^triplet-encode output\.status must be given as an object/);
    expect(
      () =>
        new GPUSplatToTriplet({
          ...props,
          output: {...output, status: {invalidCount: view('uint32', 2)}}
        })
    ).toThrow(/^triplet-encode output\.status\.invalidCount must have 1 rows/);
    const unsupported = Object.defineProperty({...output.status}, 'complete', {
      value: view('uint32', 1)
    });
    expect(
      () => new GPUSplatToTriplet({...props, output: {...output, status: unsupported}})
    ).toThrow(
      /^triplet-encode output\.status\.complete is unsupported; accepted fields are invalidCount/
    );
    expect(
      () => new GPUSplatToTriplet({...props, output: {...output, sourceIds: scene.sourceIds}})
    ).toThrow(/^triplet-encode .*output\.sourceIds conflicts with scene\.sourceIds/);
    expect(
      () => new GPUSplatToTriplet({...props, output: {...output, sourceIds: output.materialIds}})
    ).toThrow(/^triplet-encode .*output\.sourceIds conflicts with output\.materialIds/);
    expect(
      () =>
        new GPUSplatToTriplet({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^triplet-encode does not support longitude-latitude coordinates/);
  } finally {
    fixture.destroy();
  }
});

it('refuses malformed decoder ports, counts, context, status and overlapping buffers', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const props = makeDecoderProps(fixture);
    const {view} = fixture;
    const {triplets, output} = props;
    expect(() => new GPUSplatFromTriplet({...props, triplets: undefined as never})).toThrow(
      /^triplet-decode triplets must be given/
    );
    expect(() => new GPUSplatFromTriplet({...props, output: undefined as never})).toThrow(
      /^triplet-decode output must be given/
    );
    const wrongSourceFormat = view('float32', 2) as unknown as typeof triplets.sourceIds;
    expect(
      () =>
        new GPUSplatFromTriplet({...props, triplets: {...triplets, sourceIds: wrongSourceFormat}})
    ).toThrow(
      expect.objectContaining({
        message: expect.stringMatching(
          /^triplet-decode triplets\.sourceIds must be packed.*uint32/
        ),
        id: 'triplet-decode',
        contributor: 'GPUSplatFromTriplet',
        path: 'triplets.sourceIds',
        code: 'VIEW_FORMAT'
      })
    );
    expect(
      () => new GPUSplatFromTriplet(makeDecoderProps(fixture, GPU_SPLAT_TRIPLET_MAXIMUM_ROWS + 1))
    ).toThrow(/^triplet-decode triplets\.sourceIds\.length must be an integer in \[0, 3728270\]/);
    for (const [field, replacement, rows] of [
      ['positions', view('float32x3', 5), 6],
      ['materialIds', view('uint32', 1), 2],
      ['mask', view('uint32', 1), 2]
    ] as const) {
      expect(
        () => new GPUSplatFromTriplet({...props, triplets: {...triplets, [field]: replacement}})
      ).toThrow(new RegExp(`^triplet-decode triplets\\.${field} must have ${rows} rows`));
    }
    for (const [field, replacement, rows] of [
      ['positions', view('float32x3', 1), 2],
      ['covariance', view('float32x3', 3), 4],
      ['normals', view('float32x3', 1), 2],
      ['materialIds', view('uint32', 1), 2],
      ['sourceIds', view('uint32', 1), 2],
      ['validity', view('uint32', 1), 2],
      ['degenerate', view('uint32', 1), 2]
    ] as const) {
      expect(
        () => new GPUSplatFromTriplet({...props, output: {...output, [field]: replacement}})
      ).toThrow(new RegExp(`^triplet-decode output\\.${field} must have ${rows} rows`));
    }
    expect(
      () => new GPUSplatFromTriplet({...props, output: {...output, status: undefined as never}})
    ).toThrow(/^triplet-decode output\.status must be given as an object/);
    for (const field of ['invalidCount', 'unresolvedCount'] as const) {
      const status = {...output.status, [field]: view('uint32', 2)};
      expect(() => new GPUSplatFromTriplet({...props, output: {...output, status}})).toThrow(
        new RegExp(`^triplet-decode output\\.status\\.${field} must have 1 rows`)
      );
    }
    const unsupported = {...output.status};
    Object.setPrototypeOf(unsupported, {complete: view('uint32', 1)});
    expect(
      () => new GPUSplatFromTriplet({...props, output: {...output, status: unsupported}})
    ).toThrow(/^triplet-decode output\.status\.complete is unsupported/);
    expect(
      () =>
        new GPUSplatFromTriplet({...props, output: {...output, materialIds: triplets.materialIds}})
    ).toThrow(/^triplet-decode .*output\.materialIds conflicts with triplets\.materialIds/);
    expect(
      () => new GPUSplatFromTriplet({...props, output: {...output, degenerate: output.validity}})
    ).toThrow(/^triplet-decode .*output\.degenerate conflicts with output\.validity/);
    expect(
      () =>
        new GPUSplatFromTriplet({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^triplet-decode does not support longitude-latitude coordinates/);
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 2, 257
])('snapshots nested ports and audits the declared kernels for %i rows', rowCount => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    const encodeProps = makeEncoderProps(fixture, rowCount);
    const decodeProps = makeDecoderProps(fixture, rowCount);
    const encode = new GPUSplatToTriplet(encodeProps);
    const decode = new GPUSplatFromTriplet(decodeProps);
    const sourcePositions = encodeProps.scene.positions;
    const sourceMask = decodeProps.triplets.mask;
    const unresolvedCount = decodeProps.output.status.unresolvedCount;
    encodeProps.scene.positions = fixture.view('float32x3', 1);
    decodeProps.triplets.mask = undefined;
    decodeProps.output.status.unresolvedCount = fixture.view('uint32', 2);
    expect(encode.props.scene.positions).toBe(sourcePositions);
    expect(decode.props.triplets.mask).toBe(sourceMask);
    expect(decode.props.output.status.unresolvedCount).toBe(unresolvedCount);
    const encodeNodes = encode.getCommandNodes(fixture.graph);
    const decodeNodes = decode.getCommandNodes(fixture.graph);
    expect(encodeNodes.length).toBeLessThanOrEqual(encode.estimatedCommandNodeCount);
    expect(decodeNodes.length).toBeLessThanOrEqual(decode.estimatedCommandNodeCount);
    const sources = auditSplatTransformNodeSources([...encodeNodes, ...decodeNodes]);
    if (rowCount) {
      expect(sources.get('triplet-encode-encode')).toContain('9u * index');
      expect(sources.get('triplet-decode-reconstruct')).toContain('6u * index');
      expect(sources.get('triplet-decode-reconstruct')).toContain('tripletMask[');
    } else {
      expect(encodeNodes.map(node => node.id)).toEqual(['triplet-encode-clear-invalid']);
      expect(decodeNodes.map(node => node.id)).toEqual([
        'triplet-decode-clear-invalidCount',
        'triplet-decode-clear-unresolvedCount'
      ]);
    }
  } finally {
    fixture.destroy();
  }
});

it('checks ownership even for unbound empty columns', () => {
  const fixture = makeSplatTransformNodeFixture();
  const foreign = makeSplatTransformNodeFixture();
  try {
    const encode = makeEncoderProps(fixture, 0);
    encode.scene.materialIds = foreign.view('uint32', 0);
    const decode = makeDecoderProps(fixture, 0);
    decode.output.covariance = foreign.view('float32x3', 0);
    expect(() => new GPUSplatToTriplet(encode).getCommandNodes(fixture.graph)).toThrow(
      /^triplet-encode views must belong to the target graph/
    );
    expect(() => new GPUSplatFromTriplet(decode).getCommandNodes(fixture.graph)).toThrow(
      /^triplet-decode views must belong to the target graph/
    );
  } finally {
    fixture.destroy();
    foreign.destroy();
  }
});

it('preflights the masked decoder binding count and declares the unmasked specialization', () => {
  const fixture = makeSplatTransformNodeFixture();
  try {
    Object.defineProperty(fixture.graph.device.limits, 'maxStorageBuffersPerShaderStage', {
      value: 7
    });
    const props = makeDecoderProps(fixture);
    expect(() => new GPUSplatFromTriplet(props).getCommandNodes(fixture.graph)).toThrow(
      /^triplet-decode storage bindings per triplet kernel must be at most 7/
    );
    props.triplets.mask = undefined;
    const decoder = new GPUSplatFromTriplet(props);
    const sources = auditSplatTransformNodeSources(decoder.getCommandNodes(fixture.graph));
    expect(sources.get('triplet-decode-reconstruct')).toContain('let included = true;');
  } finally {
    fixture.destroy();
  }
});
