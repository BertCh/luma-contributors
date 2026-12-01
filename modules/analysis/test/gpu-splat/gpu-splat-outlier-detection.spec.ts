// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUPointCloudNeighborhoods,
  type GPUPointCloudNeighborhoodsProps
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatDensity,
  GPUSplatOutlierDetection,
  GPUSplatOverlap,
  GPUSplatSelection,
  GPUSplatShapeStatistics,
  GPUSplatToVoxelGrid,
  GPU_SPLAT_DENSITY_FLAGS,
  GPU_SPLAT_OUTLIER_REASON_FAINT,
  GPU_SPLAT_OUTLIER_REASON_ISOLATED,
  GPU_SPLAT_OUTLIER_REASON_NEEDLE,
  GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP,
  GPU_SPLAT_OUTLIER_REASON_OVERSIZED,
  GPU_SPLAT_OUTLIER_REASON_SPARSE,
  GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED,
  GPU_SPLAT_OUTLIER_STATUS_FIELD_UNAVAILABLE,
  GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD,
  GPU_SPLAT_OUTLIER_STATUS_TRUNCATED,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT,
  getGPUSplatDensityParameterValues,
  getGPUSplatOutlierDetectionParameterValues,
  getGPUSplatOutlierOverlapParameterValues,
  getGPUSplatSelectionParameterValues,
  type GPUSplatNeighborsPort,
  type GPUSplatOutlierDetectionProps
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-outlier-detection-oracle.json';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Inputs = Omit<GPUSplatOutlierDetectionProps, 'output'>;

const IDENTITY = [1, 0, 0, 0];
const ALL_CRITERIA = {
  isolated: true,
  sparse: true,
  unsupported: true,
  oversized: true,
  faint: true,
  needle: true
};
const MISSING_ROW = 0xffffffff;

function makeScene(
  fixture: Fixture,
  {
    positions,
    scales,
    opacities,
    rotations,
    mask
  }: {
    positions: number[];
    scales: number[];
    opacities: number[];
    rotations?: number[];
    mask?: number[];
  }
) {
  const rows = positions.length / 3;
  const rotationsUpload = fixture.view(
    'float32',
    new Float32Array(rotations ?? Array.from({length: rows}).flatMap(() => IDENTITY)),
    12
  );
  const maskUpload = mask && fixture.view('uint32', new Uint32Array(mask));
  const positionsUpload = fixture.view('float32x3', new Float32Array(positions), 4);
  const scalesUpload = fixture.view('float32x3', new Float32Array(scales), 8);
  return {
    scene: {
      positions: positionsUpload.view,
      scales: scalesUpload.view,
      rotations: fixture.graph.createDataView(rotationsUpload.view.buffer, {
        format: 'float32x4',
        byteOffset: 12,
        length: rows
      }),
      opacities: fixture.view('float32', new Float32Array(opacities)).view,
      mask: maskUpload?.view
    },
    maskUpload,
    positionsUpload,
    scalesUpload
  };
}

function makeUnitScene(fixture: Fixture, positions: number[], scales?: number[], mask?: number[]) {
  return makeScene(fixture, {
    positions,
    scales: scales ?? Array(positions.length).fill(1),
    opacities: Array(positions.length / 3).fill(1),
    mask
  });
}

function addNeighborhoods(
  fixture: Fixture,
  props: Omit<GPUPointCloudNeighborhoodsProps, 'output' | 'queryRows'> & {capacity: number}
) {
  const rows = props.positions.length;
  const status = fixture.view('uint32', new Uint32Array(rows).fill(MISSING_ROW));
  const counts = fixture.view('uint32', new Uint32Array(rows));
  const indices = fixture.view('uint32', new Uint32Array(rows * props.capacity));
  const squaredDistances = fixture.view('float32', new Float32Array(rows * props.capacity));
  const output = {
    capacity: props.capacity,
    counts: counts.view,
    indices: indices.view,
    squaredDistances: squaredDistances.view,
    status: status.view
  } satisfies GPUSplatNeighborsPort;
  fixture.graph.add(new GPUPointCloudNeighborhoods({...props, output}));
  return {
    neighbors: output,
    readProducerStatus: () => readIntegers(status.buffer),
    readIndices: () => readIntegers(indices.buffer),
    readSquaredDistances: () => readFloats(squaredDistances.buffer)
  };
}

function expectScores(actual: number[], expected: number[], tolerance: number) {
  expect(actual.length).toBe(expected.length);
  actual.forEach((score, row) => {
    expect(Number.isFinite(score), `score[${row}] = ${score}`).toBe(true);
    expect(
      Math.abs(score - expected[row]),
      `score[${row}]: got ${score}, expected ${expected[row]}, absolute tolerance ${tolerance}`
    ).toBeLessThanOrEqual(tolerance);
  });
}

function addOutlier(fixture: Fixture, props: Inputs) {
  const rows = props.scene.positions.length;
  const reasons = fixture.view('uint32', new Uint32Array(rows).fill(MISSING_ROW), 4);
  const mask = fixture.view('uint32', new Uint32Array(rows).fill(MISSING_ROW), 8);
  const scores = fixture.view('float32', new Float32Array(rows).fill(NaN), 12);
  const rowStatus = fixture.view('uint32', new Uint32Array(rows).fill(MISSING_ROW));
  const flaggedCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]), 4);
  const invalidCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]), 8);
  const candidateOverflow = fixture.view('uint32', new Uint32Array([MISSING_ROW]), 12);
  fixture.graph.add(
    new GPUSplatOutlierDetection({
      ...props,
      output: {
        reasons: reasons.view,
        mask: mask.view,
        scores: scores.view,
        rowStatus: rowStatus.view,
        status: {
          flaggedCount: flaggedCount.view,
          invalidCount: invalidCount.view,
          candidateOverflow: candidateOverflow.view
        }
      }
    })
  );
  return {
    maskView: mask.view,
    async expectResult(expected: {
      reasons: number[];
      mask?: number[];
      rowStatus?: number[];
      invalidCount?: number;
    }) {
      const [actualReasons, actualMask, actualStatus, actualCount, actualInvalid, actualOverflow] =
        await Promise.all([
          readIntegers(reasons.buffer, 4),
          readIntegers(mask.buffer, 8),
          readIntegers(rowStatus.buffer),
          readIntegers(flaggedCount.buffer, 4),
          readIntegers(invalidCount.buffer, 8),
          readIntegers(candidateOverflow.buffer, 12)
        ]);
      const expectedMask = expected.mask ?? expected.reasons.map(reason => Number(reason === 0));
      const expectedStatus = expected.rowStatus ?? expected.reasons.map(() => 0);
      const expectedCount = expected.reasons.filter(reason => reason !== 0).length;
      const label = props.id ?? 'outlier';
      expect(
        actualReasons,
        `${label} reasons: got ${actualReasons}; expected ${expected.reasons}`
      ).toEqual(expected.reasons);
      expect(actualMask, `${label} mask: got ${actualMask}; expected ${expectedMask}`).toEqual(
        expectedMask
      );
      expect(
        actualStatus,
        `${label} rowStatus: got ${actualStatus}; expected ${expectedStatus}`
      ).toEqual(expectedStatus);
      expect(
        actualCount,
        `${label} flaggedCount: got ${actualCount}; expected ${expectedCount}`
      ).toEqual([expectedCount]);
      expect(
        actualInvalid,
        `${label} invalidCount: got ${actualInvalid}; expected ${expected.invalidCount ?? 0}`
      ).toEqual([expected.invalidCount ?? 0]);
      expect(
        actualOverflow,
        `${label} candidateOverflow: got ${actualOverflow}; rowStatus ${expectedStatus}`
      ).toEqual([Number(expectedStatus.some(value => value !== 0))]);
    },
    readScores: () => readFloats(scores.buffer, 12),
    readScoreBits: () => readIntegers(scores.buffer, 12)
  };
}

it('finds three planted floaters with the real indexed 3D neighborhoods and feeds a selection mask', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {side} = oracle;
    const latticeRows = side * side;
    const positions = Array.from({length: latticeRows}, (_, row) => [
      row % side,
      Math.floor(row / side),
      0
    ]).flat();
    positions.push(3, 3, 8, 3, 3, 2, 3, 3, 0);
    const rows = latticeRows + 3;
    const scales = Array.from({length: rows - 1}, () => [0.65, 0.65, 0.18]).flat();
    scales.push(5, 5, 0.55);
    const opacities = Array(rows).fill(0.8);
    opacities[rows - 1] = 0.6;
    const {scene} = makeScene(fixture, {positions, scales, opacities});
    const capacity = 32;
    const neighbors = {
      capacity,
      counts: fixture.view('uint32', new Uint32Array(rows)).view,
      indices: fixture.view('uint32', new Uint32Array(rows * capacity)).view,
      squaredDistances: fixture.view('float32', new Float32Array(rows * capacity)).view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        capacity,
        radius: 2.35,
        grid: {origin: [-1, -1, -1], cellSize: 1, dimensions: [9, 9, 11]},
        output: neighbors
      })
    );
    const settings = {
      minimumNeighbors: 1,
      neighborCount: 4,
      multiplier: 3,
      minimumFieldDensity: 1e-4,
      maximumScale: 4,
      scaleMultiplier: 100,
      minimumOpacity: 0.1,
      minimumAxisRatio: 0.2
    };
    const parameters = fixture.view(
      'float32',
      getGPUSplatOutlierDetectionParameterValues(settings),
      8
    );
    const outlier = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: ALL_CRITERIA,
      parameters: parameters.view
    });
    const noSparse = addOutlier(fixture, {
      id: 'outlier-no-sparse',
      scene,
      neighbors,
      criteria: {...ALL_CRITERIA, sparse: false},
      parameters: parameters.view
    });

    const selected = fixture.view('uint32', new Uint32Array(rows).fill(MISSING_ROW));
    const selectionCount = fixture.view('uint32', new Uint32Array([MISSING_ROW]));
    fixture.graph.add(
      new GPUSplatSelection({
        scene: {...scene, mask: outlier.maskView},
        criteria: {},
        parameters: fixture.view('uint32', getGPUSplatSelectionParameterValues({}, {})).view,
        output: {
          mask: selected.view,
          status: {
            keptCount: selectionCount.view,
            invalidCount: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );

    // Among the first four distances, a noncorner border row has 1, 1, 1, sqrt(2)
    // and a corner has 1, 1, sqrt(2), 2. The coincident center rows each average 0, 1, 1, 1.
    // There are 24 remaining interior rows at 1, and the z=2 floater has 2, 2, sqrt(5), sqrt(5).
    // The isolated z=8 row has no mean. These 51 means put the corners below three deviations
    // and the z=2 floater above three. Averaging squared distances would change those z scores.
    const expectedMeans = [
      ...Array(24).fill(1),
      ...Array(2).fill(0.75),
      ...Array(20).fill((3 + Math.SQRT2) / 4),
      ...Array(4).fill((4 + Math.SQRT2) / 4),
      (2 + Math.sqrt(5)) / 2
    ];
    const mean = expectedMeans.reduce((sum, value) => sum + value, 0) / expectedMeans.length;
    const deviation = Math.sqrt(
      expectedMeans.reduce((sum, value) => sum + (value - mean) ** 2, 0) / expectedMeans.length
    );
    expect(
      Math.abs(mean - oracle.mean),
      `closed-form mean ${mean} vs NumPy ${oracle.mean}`
    ).toBeLessThan(1e-14);
    expect(
      Math.abs(deviation - oracle.standardDeviation),
      `closed-form deviation ${deviation} vs NumPy ${oracle.standardDeviation}`
    ).toBeLessThan(1e-14);
    expect(oracle.reasons.slice(-3)).toEqual([
      GPU_SPLAT_OUTLIER_REASON_ISOLATED | GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED,
      GPU_SPLAT_OUTLIER_REASON_SPARSE,
      GPU_SPLAT_OUTLIER_REASON_OVERSIZED
    ]);

    async function expectSelection(reasons: number[]) {
      const [mask, count] = await Promise.all([
        readIntegers(selected.buffer),
        readIntegers(selectionCount.buffer)
      ]);
      const expected = reasons.map(reason => Number(reason === 0));
      expect(mask, `downstream selection mask ${mask}; expected ${expected}`).toEqual(expected);
      expect(count, `downstream selection count ${count}; mask ${expected}`).toEqual([
        expected.reduce((sum, value) => sum + value, 0)
      ]);
    }

    await fixture.run();
    await outlier.expectResult({reasons: oracle.reasons});
    await noSparse.expectResult({reasons: oracle.replayReasons});
    await expectSelection(oracle.reasons);
    // A nearest-four sum has at most four rounded roots and three adds. The normalized
    // moments reduce in a 256-lane tree, with at most eight adds per term. At this scene's
    // spread (0.1857 scene units), 3e-5 allows for propagated Float32 root, moment and z rounding.
    expectScores(await outlier.readScores(), oracle.scores, 3e-5);
    const disabledScores = await noSparse.readScoreBits();
    expect(disabledScores, `disabled scores ${disabledScores}`).toEqual(Array(rows).fill(0));

    const initialBits = await outlier.readScoreBits();
    await fixture.run();
    expect(
      await outlier.readScoreBits(),
      'identical scene must yield bit-identical scores'
    ).toEqual(initialBits);
    parameters.buffer.write(
      getGPUSplatOutlierDetectionParameterValues({...settings, multiplier: 10}),
      8
    );
    await fixture.run();
    await outlier.expectResult({reasons: oracle.replayReasons});
    await expectSelection(oracle.replayReasons);
    expect(
      await outlier.readScoreBits(),
      'changing the threshold only changes classification'
    ).toEqual(initialBits);
  } finally {
    fixture.destroy();
  }
});

it('uses the source covariance for hand-written lists and rewrites invalid and overflow status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, maskUpload} = makeScene(fixture, {
      positions: [0, 0, 0, 0, 1, 0, 0.5, 0, 0, 0, 1.5, 0, 0, 2, 0, 0.125, 0, 0],
      scales: [1, 1, 0.25, 2, 0.25, 0.25, 0.5, 0.5, 0.2, 1, 1, 1, -1, 1, 1, 1, 1, 0.5],
      opacities: [0.8, 0.8, 0.05, 1, 1, 0.8],
      rotations: [
        ...IDENTITY,
        Math.SQRT1_2,
        0,
        0,
        Math.SQRT1_2,
        ...IDENTITY,
        ...IDENTITY,
        ...IDENTITY,
        ...IDENTITY
      ],
      mask: [1, 1, 1, 0, 1, 1]
    });
    const counts = fixture.view('uint32', new Uint32Array([3, 2, 1, 99, 99, 1]), 4);
    const neighbors = {
      capacity: 2,
      counts: counts.view,
      indices: fixture.view(
        'uint32',
        new Uint32Array([
          1,
          3,
          0,
          4,
          0,
          MISSING_ROW,
          MISSING_ROW,
          MISSING_ROW,
          MISSING_ROW,
          MISSING_ROW,
          0,
          MISSING_ROW
        ]),
        8
      ).view,
      squaredDistances: fixture.view(
        'float32',
        new Float32Array([1, 2.25, 1, 1, 0.25, NaN, NaN, NaN, NaN, NaN, 0.015625, NaN]),
        12
      ).view
    };
    const settings = {
      neighborCount: 2,
      minimumNeighbors: 1,
      minimumFieldDensity: 0.6,
      minimumOpacity: 0.1,
      minimumAxisRatio: 0.2,
      maximumScale: 10,
      scaleMultiplier: 4
    };
    const parameters = fixture.view(
      'float32',
      getGPUSplatOutlierDetectionParameterValues(settings),
      4
    );
    const inputs = {
      scene,
      neighbors,
      criteria: {...ALL_CRITERIA, sparse: false},
      parameters: parameters.view
    };
    // A 90-degree rotation points neighbor 1's scale-2 axis along +y. Its field at 0 is
    // 0.8 exp(-1/8) ≈ 0.706. Using the query covariance gives 0.485; ignoring rotation gives
    // 0.000268; including the masked neighbor or the query's own opacity pushes it over 0.75.
    const densities = fixture.view(
      'float32',
      new Float32Array([
        0.8 * Math.exp(-1 / 8),
        0.8 * Math.exp(-1 / 2),
        0.8 * Math.exp(-1 / 8),
        0,
        0,
        0.8 * Math.exp(-1 / 128)
      ]),
      8
    );
    const inline = addOutlier(fixture, {...inputs, id: 'inline-outlier-field'});
    const external = addOutlier(fixture, {
      ...inputs,
      id: 'external-outlier-field',
      fieldDensities: densities.view
    });
    const first = [
      0,
      GPU_SPLAT_OUTLIER_REASON_NEEDLE | GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED,
      GPU_SPLAT_OUTLIER_REASON_FAINT,
      0,
      0,
      GPU_SPLAT_OUTLIER_REASON_OVERSIZED
    ];
    const second = [...first];
    second[0] |= GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED;
    second[2] |= GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED;

    await fixture.run();
    for (const result of [inline, external]) {
      await result.expectResult({
        reasons: first,
        mask: [1, 0, 0, 0, 0, 0],
        rowStatus: [
          GPU_SPLAT_OUTLIER_STATUS_TRUNCATED,
          0,
          0,
          GPU_SPLAT_OUTLIER_STATUS_TRUNCATED,
          GPU_SPLAT_OUTLIER_STATUS_TRUNCATED,
          0
        ],
        invalidCount: 1
      });
      expect(await result.readScoreBits(), 'disabled SPARSE writes float32 zeros').toEqual(
        Array(6).fill(0)
      );
    }
    counts.buffer.write(new Uint32Array([2, 2, 1, 0, 0, 1]), 4);
    maskUpload?.buffer.write(new Uint32Array([1, 1, 1, 0, 0, 1]));
    parameters.buffer.write(
      getGPUSplatOutlierDetectionParameterValues({...settings, minimumFieldDensity: 0.75}),
      4
    );
    await fixture.run();
    for (const result of [inline, external]) {
      await result.expectResult({reasons: second, mask: [0, 0, 0, 0, 0, 0]});
    }
  } finally {
    fixture.destroy();
  }
});

it('propagates outside-grid queries and uncertified search extents from point-cloud neighborhoods', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeUnitScene(fixture, [0.75, 0.5, 0.5, 1.25, 0.5, 0.5]);
    const producer = {
      positions: scene.positions,
      radius: 0.75,
      capacity: 1,
      grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]}
    } as const;
    const indexed = addNeighborhoods(fixture, {...producer, id: 'outside-grid-query'});
    const certified = addNeighborhoods(fixture, {
      ...producer,
      id: 'uncertified-search-extent',
      supportBounds: {minimum: [-1, -1, -1], maximum: [1, 2, 2]}
    });
    const indexedOutlier = addOutlier(fixture, {
      scene,
      neighbors: indexed.neighbors,
      criteria: {isolated: true},
      minimumNeighbors: 1
    });
    const certifiedOutlier = addOutlier(fixture, {
      id: 'outlier-with-certified-extent',
      scene,
      neighbors: certified.neighbors,
      criteria: {isolated: true},
      minimumNeighbors: 1
    });
    await fixture.run();
    const incomplete = GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD;
    const producerFlags = await indexed.readProducerStatus();
    expect(producerFlags, `one-cell grid producer flags: ${producerFlags}`).toEqual([0, 1]);
    await indexedOutlier.expectResult({
      reasons: [GPU_SPLAT_OUTLIER_REASON_ISOLATED, 0],
      rowStatus: [0, incomplete]
    });
    const certifiedFlags = await certified.readProducerStatus();
    expect(certifiedFlags[0], `radius crosses certified x boundary: ${certifiedFlags}`).toBe(4);
    await certifiedOutlier.expectResult({reasons: [0, 0], rowStatus: [incomplete, incomplete]});
  } finally {
    fixture.destroy();
  }
});

it('checks isolation against eligible Gaussians after invalid and masked sources', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, scalesUpload, maskUpload} = makeUnitScene(
      fixture,
      [0, 0, 0, 0.5, 0, 0],
      [1, 1, 1, -1, 1, 1],
      [1, 1]
    );
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {isolated: true},
      minimumNeighbors: 1
    });
    await fixture.run();
    await result.expectResult({
      reasons: [GPU_SPLAT_OUTLIER_REASON_ISOLATED, 0],
      mask: [0, 0],
      invalidCount: 1
    });

    scalesUpload.buffer.write(new Float32Array(6).fill(1), 8);
    maskUpload!.buffer.write(new Uint32Array([1, 0]));
    await fixture.run();
    await result.expectResult({
      reasons: [GPU_SPLAT_OUTLIER_REASON_ISOLATED, 0],
      mask: [0, 0]
    });

    maskUpload!.buffer.write(new Uint32Array([1, 1]));
    await fixture.run();
    await result.expectResult({reasons: [0, 0]});
  } finally {
    fixture.destroy();
  }
});

it('counts only unmasked invalid rows and preserves truncation through a mask-only replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, maskUpload} = makeUnitScene(
      fixture,
      [0, 0, 0, 1, 0, 0, 2, 0, 0],
      [1, 1, 1, 0, 1, 1, 1, 1, 1],
      [1, 0, 1]
    );
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1.1,
      capacity: 1
    });
    const result = addOutlier(fixture, {scene, neighbors, criteria: {}});
    const expected = {
      reasons: [0, 0, 0],
      mask: [1, 0, 1],
      rowStatus: [0, GPU_SPLAT_OUTLIER_STATUS_TRUNCATED, 0],
      invalidCount: 1
    };
    await fixture.run();
    await result.expectResult({...expected, invalidCount: 0});
    maskUpload!.buffer.write(new Uint32Array([1, 1, 1]));
    await fixture.run();
    await result.expectResult(expected);
  } finally {
    fixture.destroy();
  }
});

it('preserves a half-ulp nearest-distance mean and excludes incomplete queries from the population', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeUnitScene(fixture, [-1, 0, 0, 0, 0, 0, 1 + 2 ** -23, 0, 0]);
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1.5,
      capacity: 2
    });
    const sourceStatus = fixture.view('uint32', new Uint32Array(3));
    const parameters = fixture.view(
      'float32',
      getGPUSplatOutlierDetectionParameterValues({neighborCount: 2, multiplier: 1.3})
    );
    const result = addOutlier(fixture, {
      scene,
      neighbors: {...neighbors, status: sourceStatus.view},
      criteria: {sparse: true},
      parameters: parameters.view
    });
    await fixture.run();
    // In units of the edge-length difference, the means are [0, 1/2, 1]. Rounding the
    // middle absolute mean to the shorter edge instead gives [-1/sqrt(2), -1/sqrt(2), sqrt(2)].
    await result.expectResult({reasons: [0, 0, 0]});
    expectScores(await result.readScores(), [-Math.sqrt(1.5), 0, Math.sqrt(1.5)], 2e-6);

    sourceStatus.buffer.write(new Uint32Array([0, 0, 4]));
    parameters.buffer.write(
      getGPUSplatOutlierDetectionParameterValues({neighborCount: 2, multiplier: 0.5})
    );
    await fixture.run();
    await result.expectResult({
      reasons: [0, 0, 0],
      rowStatus: [0, 0, GPU_SPLAT_OUTLIER_STATUS_INCOMPLETE_NEIGHBORHOOD]
    });
    expectScores(await result.readScores(), [-1, 1, 0], 2e-6);
  } finally {
    fixture.destroy();
  }
});

it('keeps the millimeter-axis displacement through source translation in both field routes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const shift = 0.0000286102294921875;
    const queryY = 800.00164794921875;
    const {scene, positionsUpload} = makeScene(fixture, {
      positions: [600, queryY, 0, -shift, 0, 0],
      scales: [1, 1, 1, 500, 0.001, 1],
      opacities: [1, 1],
      rotations: [...IDENTITY, 2, 0, 0, 1]
    });
    const neighbors = {
      capacity: 1,
      counts: fixture.view('uint32', new Uint32Array([1, 0])).view,
      indices: fixture.view('uint32', new Uint32Array([1, MISSING_ROW])).view
    };
    const field = fixture.view('float32', new Float32Array(2));
    fixture.graph.add(
      new GPUSplatDensity({
        scene,
        neighbors,
        radius: 2000,
        output: {
          fieldDensities: field.view,
          neighborDensities: fixture.view('float32', new Float32Array(2)).view,
          supportCounts: fixture.view('uint32', new Uint32Array(2)).view,
          rowStatus: fixture.view('uint32', new Uint32Array(2)).view,
          status: {
            candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view,
            invalidCount: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    const inputs = {scene, neighbors, criteria: {unsupported: true}, minimumFieldDensity: 0.083};
    const inline = addOutlier(fixture, inputs);
    const supplied = addOutlier(fixture, {
      ...inputs,
      id: 'thin-field-supplied',
      fieldDensities: field.view
    });

    for (const [center, firstReason] of [
      [-shift, 0],
      [shift, GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED]
    ]) {
      // This quaternion has cos = 3/5 and sin = 4/5. The approximate field is 0.08488408
      // before replay and 0.08112770 after. A rounded scene-space dx is 600 in both frames.
      const difference = 600 - center;
      const wideAxis = (3 * difference + 4 * queryY) / 5;
      const thinAxis = (-4 * difference + 3 * queryY) / 5;
      const expected = Math.exp(
        -0.5 * ((wideAxis / 500) ** 2 + (thinAxis / Math.fround(0.001)) ** 2)
      );
      positionsUpload.buffer.write(new Float32Array([600, queryY, 0, center, 0, 0]), 4);
      await fixture.run();
      expectScores(await readFloats(field.buffer), [expected, 0], 2e-6);
      for (const result of [inline, supplied]) {
        await result.expectResult({reasons: [firstReason, GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED]});
      }
    }
  } finally {
    fixture.destroy();
  }
});

it('retains eight weak Gaussian field terms past a one-ulp cutoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 10;
    const positions = [0, 0, 0, 0, 0, 0, ...Array.from({length: 8}).flatMap(() => [6, 0, 0])];
    const {scene} = makeScene(fixture, {
      positions,
      scales: Array(rows * 3).fill(1),
      opacities: [1, 1 - 2 ** -24, ...Array(8).fill(1)]
    });
    const capacity = 9;
    const counts = new Uint32Array(rows);
    counts[0] = capacity;
    const indices = new Uint32Array(rows * capacity).fill(MISSING_ROW);
    indices.set([1, 2, 3, 4, 5, 6, 7, 8, 9]);
    const neighbors = {
      capacity,
      counts: fixture.view('uint32', counts).view,
      indices: fixture.view('uint32', indices).view
    };
    // A single f32 addition of exp(-18) is rounded away by the first contribution.
    // Their collective contribution crosses 1 and the full field rounds to 1 + 2^-23.
    const total = 1 - 2 ** -24 + 8 * Math.exp(-18);
    expect(Math.fround(total), `float64 field ${total}`).toBe(1 + 2 ** -23);
    const field = new Float32Array(rows);
    field[0] = total;
    const inputs = {scene, neighbors, criteria: {unsupported: true}, minimumFieldDensity: 1};
    const inline = addOutlier(fixture, inputs);
    const supplied = addOutlier(fixture, {
      ...inputs,
      id: 'weak-field-supplied',
      fieldDensities: fixture.view('float32', field).view
    });
    await fixture.run();
    const reasons = [0, ...Array(9).fill(GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED)];
    for (const result of [inline, supplied]) await result.expectResult({reasons});
  } finally {
    fixture.destroy();
  }
});

it('accepts an independent overlap criterion from GPUSplatOverlap and replays the threshold', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, positionsUpload} = makeUnitScene(fixture, [0, 0, 0, 100, 0, 0]);
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 100,
      capacity: 1
    });
    const maximumOverlaps = fixture.view('float32', new Float32Array(2));
    fixture.graph.add(
      new GPUSplatOverlap({
        scene,
        neighbors,
        output: {
          overlaps: fixture.view('float32', new Float32Array(2)).view,
          maximumOverlaps: maximumOverlaps.view,
          maximumOverlapRows: fixture.view('uint32', new Uint32Array(2)).view,
          overlapSums: fixture.view('float32', new Float32Array(2)).view,
          overlapCounts: fixture.view('uint32', new Uint32Array(2)).view,
          rowStatus: fixture.view('uint32', new Uint32Array(2)).view,
          status: {
            candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view,
            invalidCount: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    const threshold = fixture.view('float32', getGPUSplatOutlierOverlapParameterValues());
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {noOverlap: true},
      maximumOverlaps: maximumOverlaps.view,
      overlapParameters: threshold.view
    });
    const literal = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {noOverlap: true},
      maximumOverlaps: maximumOverlaps.view,
      id: 'literal-no-overlap'
    });
    await fixture.run();
    // Equal unit covariances give exp(-100^2/8) for these retained neighbors.
    expectScores(await readFloats(maximumOverlaps.buffer), [0, 0], 0);
    await result.expectResult({reasons: Array(2).fill(GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP)});
    await literal.expectResult({reasons: Array(2).fill(GPU_SPLAT_OUTLIER_REASON_NO_OVERLAP)});
    for (const [distance, coefficient] of [
      [4, Math.exp(-2)],
      [Math.sqrt(8 * Math.log(10)), 0.1]
    ]) {
      positionsUpload.buffer.write(new Float32Array([0, 0, 0, distance, 0, 0]), 4);
      await fixture.run();
      // Both coefficients lie between Outlier's 0.01 and the general overlap cutoff 0.5.
      expectScores(await readFloats(maximumOverlaps.buffer), [coefficient, coefficient], 2e-6);
      for (const outlier of [literal, result]) await outlier.expectResult({reasons: [0, 0]});
    }
    positionsUpload.buffer.write(new Float32Array([0, 0, 0, 100, 0, 0]), 4);
    threshold.buffer.write(getGPUSplatOutlierOverlapParameterValues({minimumOverlap: 0}));
    await fixture.run();
    await result.expectResult({reasons: [0, 0]});

    positionsUpload.buffer.write(new Float32Array([0, 0, 0, 0, 0, 0]), 4);
    threshold.buffer.write(getGPUSplatOutlierOverlapParameterValues());
    await fixture.run();
    expectScores(await readFloats(maximumOverlaps.buffer), [1, 1], 1e-6);
    await result.expectResult({reasons: [0, 0]});
  } finally {
    fixture.destroy();
  }
});

it('uses the complete population across the first 256 rows and clears its moments on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = Array.from({length: 129}, (_, pair) => [
      4 * pair,
      0,
      0,
      4 * pair + (pair === 128 ? 2 : 1),
      0,
      0
    ]).flat();
    const {scene, positionsUpload} = makeUnitScene(fixture, positions);
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 2,
      capacity: 1,
      grid: {origin: [-1, -1, -1], cellSize: 2, dimensions: [260, 2, 2]}
    });
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {sparse: true},
      neighborCount: 1,
      multiplier: 2
    });
    await fixture.run();
    const sparse = GPU_SPLAT_OUTLIER_REASON_SPARSE;
    await result.expectResult({reasons: [...Array(256).fill(0), sparse, sparse]});
    // The normalized population has 256 zeros and two ones. The scores are -1/sqrt(128)
    // and sqrt(128). Two 256-way levels have at most 16 serial additions along any path.
    // Allow 32 relative float32 roundoffs including normalization and square root (~2.2e-5
    // absolute on sqrt(128)), with 4e-5 total absolute tolerance for both moment reductions.
    expectScores(
      await result.readScores(),
      [...Array(256).fill(-1 / Math.sqrt(128)), Math.sqrt(128), Math.sqrt(128)],
      4e-5
    );
    positions[positions.length - 3] = 513;
    positionsUpload.buffer.write(new Float32Array(positions), 4);
    await fixture.run();
    await result.expectResult({reasons: Array(258).fill(0)});
    expect(
      await result.readScoreBits(),
      'all corrected pairs have equal means and positive zero scores'
    ).toEqual(Array(258).fill(0));
  } finally {
    fixture.destroy();
  }
});

it('uses an upper bound for isolation when a masked neighbor occupies the last retained slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeUnitScene(fixture, [0, 0, 0, 0.25, 0, 0, 0.5, 0, 0], undefined, [1, 0, 1]);
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const parameters = fixture.view(
      'float32',
      getGPUSplatOutlierDetectionParameterValues({minimumNeighbors: 1})
    );
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {isolated: true},
      parameters: parameters.view
    });
    const rowStatus = Array(3).fill(GPU_SPLAT_OUTLIER_STATUS_TRUNCATED);
    await fixture.run();
    // Both endpoints retain only the masked middle row. Their omitted row can satisfy a
    // threshold of one, while even the upper bound of one cannot satisfy a threshold of two.
    await result.expectResult({reasons: [0, 0, 0], mask: [1, 0, 1], rowStatus});
    parameters.buffer.write(getGPUSplatOutlierDetectionParameterValues({minimumNeighbors: 2}));
    await fixture.run();
    const isolated = GPU_SPLAT_OUTLIER_REASON_ISOLATED;
    await result.expectResult({reasons: [isolated, 0, isolated], mask: [0, 0, 0], rowStatus});
  } finally {
    fixture.destroy();
  }
});

it('averages published distances when their stored squares reverse the refined order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeUnitScene(fixture, [
      1,
      1,
      0,
      -(2 ** -24) - 2 ** -47,
      1,
      0,
      1,
      -(2 ** -24),
      2 ** -13
    ]);
    const {neighbors, readIndices, readSquaredDistances} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1.1,
      capacity: 2
    });
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {sparse: true},
      neighborCount: 2,
      multiplier: 1
    });
    await fixture.run();
    expect((await readIndices()).slice(0, 2), 'refined Q ordering').toEqual([1, 2]);
    expect((await readSquaredDistances()).slice(0, 2), 'rounded Q squares').toEqual([
      1 + 2 ** -22,
      1
    ]);
    expectScores(await result.readScores(), [0, Math.sqrt(1.5), -Math.sqrt(1.5)], 2e-6);
    await result.expectResult({reasons: [0, GPU_SPLAT_OUTLIER_REASON_SPARSE, 0]});
  } finally {
    fixture.destroy();
  }
});

it('matches ShapeStatistics for strict needle thresholds on the same uploaded scale words', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeUnitScene(
      fixture,
      [0, 0, 0, 2, 0, 0, 4, 0, 0, 6, 0, 0, 8, 0, 0],
      [1.1, 0.825, 0.25, 4, 3, 1, 1.1, 0.825 + 2 ** -24, 0.25, 1.1, 0.825, 2 ** -30, 4, 3.5, 0.5]
    );
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const shapeStatus = fixture.view('uint32', new Uint32Array(5));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        needleThreshold: 0.75,
        output: {rowStatus: shapeStatus.view}
      })
    );
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {needle: true},
      minimumAxisRatio: 0.75
    });
    await fixture.run();
    const shapeNeedle = GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE;
    const outlierNeedle = GPU_SPLAT_OUTLIER_REASON_NEEDLE;
    expect((await readIntegers(shapeStatus.buffer)).map(status => status & shapeNeedle)).toEqual([
      shapeNeedle,
      0,
      0,
      shapeNeedle,
      0
    ]);
    await result.expectResult({reasons: [outlierNeedle, 0, 0, outlierNeedle, 0]});
  } finally {
    fixture.destroy();
  }
});

it('matches ShapeStatistics for subnormal opacity, equality, and signed zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const opacities = Array.from(
      new Float32Array(new Uint32Array([0x00000001, 0x00000002, 0x80000000]).buffer)
    );
    const threshold = opacities[1];
    const {scene} = makeScene(fixture, {
      positions: [0, 0, 0, 2, 0, 0, 4, 0, 0],
      scales: Array(9).fill(1),
      opacities
    });
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const shapeStatus = fixture.view('uint32', new Uint32Array(3));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene,
        nearTransparentThreshold: threshold,
        output: {rowStatus: shapeStatus.view}
      })
    );
    const outlier = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {faint: true},
      minimumOpacity: threshold
    });
    await fixture.run();
    const nearTransparent = GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEAR_TRANSPARENT;
    expect(
      (await readIntegers(shapeStatus.buffer)).map(status => status & nearTransparent)
    ).toEqual([nearTransparent, 0, nearTransparent]);
    const faint = GPU_SPLAT_OUTLIER_REASON_FAINT;
    await outlier.expectResult({reasons: [faint, 0, faint], mask: [0, 1, 0]});
    expect(await outlier.readScoreBits()).toEqual([0, 0, 0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {opacity: 1, threshold: 0.5, invalidWords: [1, 0, 0, 0]},
  {opacity: 0.5, threshold: 0.01, invalidWords: [0, 1, 0, 0]}
])('keeps supported splats through unusable density replay (opacity $opacity)', async ({
  opacity,
  threshold,
  invalidWords
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, {
      positions: [0, 0, 0, 0, 0, 0],
      scales: Array(6).fill(1),
      opacities: [opacity, opacity]
    });
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const validWords = getGPUSplatDensityParameterValues(
      {radius: 1, minimumAlpha: 0, includeSelf: false},
      1
    );
    const parameters = fixture.view('float32', validWords);
    const fieldDensities = fixture.view('float32', new Float32Array(2));
    const densityRowStatus = fixture.view('uint32', new Uint32Array(2));
    const density = {fieldDensities: fieldDensities.view, rowStatus: densityRowStatus.view};
    fixture.graph.add(
      new GPUSplatDensity({
        scene,
        neighbors,
        parameters: parameters.view,
        output: {
          ...density,
          neighborDensities: fixture.view('float32', new Float32Array(2)).view,
          supportCounts: fixture.view('uint32', new Uint32Array(2)).view,
          // Coincidence makes this kth product unavailable even while the field is usable.
          kthDensities: fixture.view('float32', new Float32Array(2)).view,
          status: {
            candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view,
            invalidCount: fixture.view('uint32', new Uint32Array(1)).view
          }
        }
      })
    );
    const input = {scene, neighbors, criteria: {unsupported: true}, minimumFieldDensity: threshold};
    const supplied = addOutlier(fixture, {...input, id: 'density-status-outlier', density});
    const inline = addOutlier(fixture, input);
    for (const words of [validWords, new Float32Array(invalidWords), validWords]) {
      parameters.buffer.write(words);
      await fixture.run();
      const usable = words === validWords;
      expect(await readFloats(fieldDensities.buffer)).toEqual(Array(2).fill(usable ? opacity : 0));
      expect(await readIntegers(densityRowStatus.buffer)).toEqual(
        Array(2).fill(
          usable
            ? GPU_SPLAT_DENSITY_FLAGS.KTH_ZERO_DISTANCE
            : GPU_SPLAT_DENSITY_FLAGS.INVALID_PARAMETERS
        )
      );
      await inline.expectResult({reasons: [0, 0]});
      await supplied.expectResult({
        reasons: [0, 0],
        rowStatus: Array(2).fill(usable ? 0 : GPU_SPLAT_OUTLIER_STATUS_FIELD_UNAVAILABLE)
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('preserves outlier uncertainty beside a complete voxel result across the mask seam', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, {
      positions: Array(9).fill(0),
      scales: Array(9).fill(1),
      opacities: Array(3).fill(0.125)
    });
    function addRoute(capacity: number) {
      const {neighbors} = addNeighborhoods(fixture, {
        id: `outlier-mask-neighbors-${capacity}`,
        positions: scene.positions,
        radius: 1,
        capacity
      });
      const outlier = addOutlier(fixture, {
        id: `outlier-mask-${capacity}`,
        scene,
        neighbors,
        criteria: {unsupported: true},
        minimumFieldDensity: 1
      });
      const count = fixture.view('uint32', new Uint32Array(1).fill(MISSING_ROW));
      const complete = fixture.view('uint32', new Uint32Array(1).fill(MISSING_ROW));
      const statusWord = () => fixture.view('uint32', new Uint32Array(1)).view;
      fixture.graph.add(
        new GPUSplatToVoxelGrid({
          id: `outlier-mask-voxel-${capacity}`,
          scene: {...scene, mask: outlier.maskView},
          grid: {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]},
          minimumAlpha: 0.01,
          output: {
            count: count.view,
            status: {
              complete: complete.view,
              candidateOverflow: statusWord(),
              invalidCount: statusWord(),
              approximation: statusWord(),
              unresolvedCount: statusWord()
            }
          }
        })
      );
      return {outlier, count, complete};
    }
    const truncated = addRoute(1);
    const full = addRoute(2);
    await fixture.run();
    await truncated.outlier.expectResult({
      reasons: [0, 0, 0],
      rowStatus: Array(3).fill(GPU_SPLAT_OUTLIER_STATUS_TRUNCATED)
    });
    await full.outlier.expectResult({reasons: Array(3).fill(GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED)});
    expect(await readIntegers(truncated.count.buffer)).toEqual([3]);
    expect(await readIntegers(full.count.buffer)).toEqual([0]);
    for (const route of [truncated, full]) {
      expect(await readIntegers(route.complete.buffer), 'voxel certificate is stage-local').toEqual(
        [1]
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('distinguishes two centers at distance 2^-76 from true coincidence when their stored square is zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, positionsUpload} = makeUnitScene(
      fixture,
      [0, 0, 0, 2 ** -76, 0, 0],
      Array(6).fill(2 ** -77)
    );
    const {neighbors, readIndices, readSquaredDistances} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1,
      capacity: 1
    });
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {oversized: true},
      neighborCount: 1,
      scaleMultiplier: 1
    });
    await fixture.run();
    expect(await readIndices()).toEqual([1, 0]);
    expect(await readSquaredDistances()).toEqual([0, 0]);
    await result.expectResult({reasons: [0, 0]});
    positionsUpload.buffer.write(new Float32Array(6), 4);
    await fixture.run();
    expect(await readSquaredDistances()).toEqual([0, 0]);
    await result.expectResult({reasons: Array(2).fill(GPU_SPLAT_OUTLIER_REASON_OVERSIZED)});
  } finally {
    fixture.destroy();
  }
});

it('uses the shared rotation for both unequal-square quaternions with thin scales', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thin = 2 ** -30;
    const {scene} = makeScene(fixture, {
      positions: [0, 0, 1, 0, 0, 0, 11, 0, 0, 10, 0, 0],
      scales: [1, 1, 1, 2, 2, thin, 1, 1, 1, thin, 2, 2],
      rotations: [...IDENTITY, 1, 5, 5, 7, ...IDENTITY, 1, 7, 5, 5],
      opacities: [0, 1, 0, 1]
    });
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 1.1,
      capacity: 1
    });
    const result = addOutlier(fixture, {
      scene,
      neighbors,
      criteria: {unsupported: true},
      minimumFieldDensity: 0.8
    });
    await fixture.run();
    // Each thin axis has zero projection on its query displacement. The remaining two
    // equal scales give exp(-1/8) on both query rows and zero in the reverse direction.
    const unsupported = GPU_SPLAT_OUTLIER_REASON_UNSUPPORTED;
    await result.expectResult({reasons: [0, unsupported, 0, unsupported]});
  } finally {
    fixture.destroy();
  }
});

it('publishes flaggedCount as a tally and mask in scene row order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = makeScene(fixture, {
      positions: Array.from({length: 8}, (_, row) => [row, 0, 0]).flat(),
      scales: Array(24).fill(1),
      opacities: [...Array(7).fill(1), 0.025]
    });
    const {neighbors} = addNeighborhoods(fixture, {
      positions: scene.positions,
      radius: 0.5,
      capacity: 1
    });
    const outlier = addOutlier(fixture, {scene, neighbors, criteria: {faint: true}});
    await fixture.run();
    await outlier.expectResult({reasons: [...Array(7).fill(0), GPU_SPLAT_OUTLIER_REASON_FAINT]});
  } finally {
    fixture.destroy();
  }
});
