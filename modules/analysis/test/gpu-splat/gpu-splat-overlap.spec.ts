// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatClustering,
  GPUSplatOverlap,
  GPUSplatOutlierDetection,
  GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE,
  GPU_SPLAT_OVERLAP_PARAMETER_LENGTH,
  getGPUSplatOverlapParameterValues,
  type GPUSplatNeighborsPort
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-overlap-oracle.json';

const NO_ROW = 0xffffffff;
const IDENTITY = [1, 0, 0, 0];
type Fixture = ReturnType<typeof makeSpatialFixture>;

function uploadScene(
  fixture: Fixture,
  columns: {
    positions: Float32Array;
    scales: Float32Array;
    rotations: Float32Array;
    opacities: Float32Array;
  },
  maskValues?: Uint32Array
) {
  const rowCount = columns.opacities.length;
  const scales = fixture.view('float32x3', columns.scales);
  const rotations = fixture.view('float32', columns.rotations, 16);
  const opacities = fixture.view('float32', columns.opacities);
  const mask = maskValues && fixture.view('uint32', maskValues);
  return {
    scales: scales.buffer,
    opacities: opacities.buffer,
    mask: mask?.buffer,
    scene: {
      positions: fixture.view('float32x3', columns.positions).view,
      scales: scales.view,
      rotations: fixture.graph.createDataView(rotations.view.buffer, {
        format: 'float32x4',
        length: rowCount,
        byteOffset: 16
      }),
      opacities: opacities.view,
      mask: mask?.view
    }
  };
}

function uploadOutputs(
  fixture: Fixture,
  rowCount: number,
  capacity: number,
  packedSummary = false
) {
  const overlaps = fixture.view('float32', new Float32Array(rowCount * capacity).fill(NaN), 16);
  const maximumOverlaps = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const maximumOverlapRows = fixture.view('uint32', new Uint32Array(rowCount).fill(0xcafebabe));
  const overlapSums = fixture.view('float32', new Float32Array(rowCount).fill(NaN));
  const overlapCounts = fixture.view('uint32', new Uint32Array(rowCount).fill(NO_ROW));
  const status = fixture.view('uint32', new Uint32Array(rowCount).fill(NO_ROW));
  const summaryWords = fixture.view(
    'uint32',
    new Uint32Array(packedSummary ? [0x12345678, 0xabcdef01] : [NO_ROW])
  );
  const invalidCount = packedSummary
    ? {
        buffer: summaryWords.buffer,
        view: fixture.graph.createDataView(summaryWords.view.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset: 4
        })
      }
    : fixture.view('uint32', new Uint32Array([NO_ROW]));
  const candidateOverflow = packedSummary
    ? fixture.graph.createDataView(summaryWords.view.buffer, {format: 'uint32', length: 1})
    : summaryWords.view;
  const readSummary = async () => {
    const [overflow, adjacent] = await readIntegers(summaryWords.buffer);
    return {
      candidateOverflow: overflow,
      invalidCount: packedSummary ? adjacent : (await readIntegers(invalidCount.buffer))[0]
    };
  };
  return {
    output: {
      overlaps: overlaps.view,
      maximumOverlaps: maximumOverlaps.view,
      maximumOverlapRows: maximumOverlapRows.view,
      overlapSums: overlapSums.view,
      overlapCounts: overlapCounts.view,
      rowStatus: status.view,
      status: {candidateOverflow, invalidCount: invalidCount.view}
    },
    readSummary,
    async read() {
      return {
        overlaps: await readFloats(overlaps.buffer, 16),
        maximumOverlaps: await readFloats(maximumOverlaps.buffer),
        maximumOverlapRows: await readIntegers(maximumOverlapRows.buffer),
        overlapSums: await readFloats(overlapSums.buffer),
        overlapCounts: await readIntegers(overlapCounts.buffer),
        rowStatus: await readIntegers(status.buffer),
        ...(await readSummary())
      };
    }
  };
}

function expectFloat(
  actual: number,
  expected: number,
  label: string,
  absoluteTolerance: number,
  relativeTolerance = 0
) {
  const message = `${label}: actual ${actual}, expected ${expected}`;
  expect(Number.isFinite(actual), message).toBe(true);
  expect(Math.abs(actual - expected), message).toBeLessThanOrEqual(
    absoluteTolerance + Math.abs(expected) * relativeTolerance
  );
}

it('matches closed forms, including rotated thin discs and scaled geometry', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions: number[] = [];
    const scales: number[] = [];
    const rotations: number[] = [];
    const targets: {label: string; expected: number; tolerance: number; relative: number}[] = [];
    function pair(
      label: string,
      expected: number,
      firstScale: number[],
      secondScale: number[],
      delta: number[],
      firstRotation = IDENTITY,
      secondRotation = IDENTITY,
      tolerance = 2e-6,
      relative = 0
    ) {
      positions.push(0, 0, 0, ...delta);
      scales.push(...firstScale, ...secondScale);
      rotations.push(...firstRotation, ...secondRotation);
      targets.push({label, expected, tolerance, relative});
    }
    pair('identical', 1, [1, 1, 1], [1, 1, 1], [0, 0, 0], IDENTITY, IDENTITY, 0);
    // Σ = s²I. Missing the 1/8 exponent factor fails at distance 3 and s = 2.
    pair('isotropic separation', Math.exp(-9 / 32), [2, 2, 2], [2, 2, 2], [3, 0, 0]);
    // Σ = 2.5s²I; det Σ = (2.5s²)^3 and sqrt(det Σ_i det Σ_j) = (2s²)^3.
    // The outer square root gives 0.8^(3/2), rather than the 1D value sqrt(0.8).
    pair('unequal isotropic scales', 0.8 ** 1.5, [1, 1, 1], [2, 2, 2], [0, 0, 0]);

    const disc = [2, 2, 0.01];
    // Rotating in the plane leaves the covariance unchanged, so the ratio of determinants is 1.
    pair('coplanar discs', 1, disc, disc, [0, 0, 0], IDENTITY, [
      Math.cos(0.4),
      0,
      0,
      Math.sin(0.4)
    ]);
    // With one disc turned 90 degrees about x, mean variances are [a², m, m],
    // m = (a² + b²)/2; the determinant factor is a²b/(a*m) = 2ab/(a² + b²).
    // A scale-only calculation would give 1 for both disc configurations.
    pair('perpendicular discs', 0.04 / 4.0001, disc, disc, [0, 0, 0], IDENTITY, [
      Math.SQRT1_2,
      Math.SQRT1_2,
      0,
      0
    ]);

    const scaleInvariant = Math.exp(-5 / 8);
    for (const scale of [0.001, 300, 1e-8, 1e8]) {
      const isotropic = [scale, scale, scale];
      // The extra extreme cases make the naive product det(Σ_i) * det(Σ_j) underflow or overflow.
      pair(
        `scale invariance at ${scale}`,
        scaleInvariant,
        isotropic,
        isotropic,
        [2 * scale, -scale, 0],
        IDENTITY,
        IDENTITY,
        1e-4
      );
    }
    const smallest = 0.001;
    const largest = 300;
    const ratio = (2 * smallest * largest) / (smallest ** 2 + largest ** 2);
    pair(
      'mixed scale endpoints',
      ratio ** 1.5,
      [smallest, smallest, smallest],
      [largest, largest, largest],
      [0, 0, 0],
      IDENTITY,
      IDENTITY,
      0,
      2e-5
    );
    // Rotation about y puts the thin axis at (0.6, 0, 0.8). Move two thin-axis sigmas.
    // Forming and inverting the dense float32 covariance can round away the small eigenvalue.
    const rotation = [Math.sqrt(0.9), 0, Math.sqrt(0.1), 0];
    pair(
      'rotated disc at both scale endpoints',
      Math.exp(-0.5),
      [largest, largest, smallest],
      [largest, largest, smallest],
      [0.0012, 0, 0.0016],
      rotation,
      rotation,
      1e-4
    );
    // [1,0,1,0] exchanges x and z. The displacement moves two sigmas in each direction,
    // so 2² + 2² = 8 and the overlap is exp(-1). A rounded near-zero diagonal can leak
    // the 600-unit in-plane movement into the millimetre normal and miss the count.
    const exchangeRow = targets.length * 2;
    const exchange = [1, 0, 1, 0];
    pair(
      'exact axis exchange with long and short displacements',
      Math.exp(-1),
      [300, 300, 0.001],
      [300, 300, 0.001],
      [0.002, 0, 600],
      exchange,
      exchange,
      1e-4
    );
    const tiny = 2 ** -121;
    pair(
      'normal float32 scale below the old rescaling cutoff',
      Math.exp(-1 / 8),
      [tiny, tiny, tiny],
      [tiny, tiny, tiny],
      [tiny, 0, 0]
    );
    // 1² + 7² = 5² + 5². The zero diagonal puts the unit displacement wholly in
    // the disc plane and gives the same exponent as a scale-2 isotropic Gaussian.
    const thin = 2 ** -14;
    for (const {quaternion, scale, displacement} of [
      {quaternion: [1, 5, 5, 7], scale: [2, 2, thin], displacement: [0, 0, 1]},
      {quaternion: [1, 7, 5, 5], scale: [thin, 2, 2], displacement: [1, 0, 0]}
    ]) {
      pair(
        `shared rotation for [${quaternion}]`,
        Math.exp(-1 / 32),
        scale,
        scale,
        displacement,
        quaternion,
        quaternion
      );
    }

    const rowCount = targets.length * 2;
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array(positions),
      scales: new Float32Array(scales),
      rotations: new Float32Array(rotations),
      opacities: new Float32Array(rowCount).fill(1)
    });
    const neighborRows = Uint32Array.from({length: rowCount}, (_, row) => row ^ 1);
    const neighbors = {
      indices: fixture.view('uint32', neighborRows).view,
      counts: fixture.view('uint32', new Uint32Array(rowCount).fill(1)).view,
      capacity: 1
    };
    const {output, read} = uploadOutputs(fixture, rowCount, 1);
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output, minimumOverlap: 0.365}));
    await fixture.run();
    const result = await read();
    for (const [index, {label, expected, tolerance, relative}] of targets.entries()) {
      const first = result.overlaps[index * 2];
      const second = result.overlaps[index * 2 + 1];
      expectFloat(first, expected, label, tolerance, relative);
      expectFloat(second, expected, `${label} reversed`, tolerance, relative);
      expectFloat(first, second, `${label} symmetry`, tolerance, relative);
    }
    expect(result.overlaps[6], 'coplanar vs perpendicular overlap').toBeGreaterThan(
      result.overlaps[8]
    );
    expectFloat(result.overlaps[10], result.overlaps[12], '0.001 vs 300 scene units', 1e-4);
    expect(
      result.overlapCounts.slice(exchangeRow, exchangeRow + 2),
      `threshold 0.365 for exchanged axes, overlaps ${result.overlaps.slice(exchangeRow, exchangeRow + 2)}`
    ).toEqual([1, 1]);
    expect(result.maximumOverlapRows, 'maximum neighbors').toEqual(Array.from(neighborRows));
    expect(result.maximumOverlaps, 'single-entry maxima').toEqual(result.overlaps);
    expect(result.overlapSums, 'single-entry sums').toEqual(result.overlaps);
    expect(result.rowStatus, 'valid scene rows').toEqual(new Array(rowCount).fill(0));
    expect(result.candidateOverflow, 'closed form candidate overflow').toBe(0);
    expect(result.invalidCount, 'closed form invalid count').toBe(0);
  } finally {
    fixture.destroy();
  }
});

it('counts exact covariance equivalents at one and keeps opacity out of the geometric handoff', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const pairs = [
      {
        label: 'isotropic rotation',
        scales: [3, 3, 3, 3, 3, 3],
        rotations: [...IDENTITY, 0, 1, 0, 0]
      },
      {
        label: 'permuted unequal axes',
        scales: [2, 3, 1, 3, 2, 1],
        rotations: [...IDENTITY, 1, 0, 0, 1]
      },
      {
        label: 'negated axes in a rotated frame',
        scales: [2, 3, 1, 2, 3, 1],
        rotations: [1, 2, 3, 4, -2, 1, 4, -3]
      },
      {
        label: 'same unique axis in a degenerate plane',
        scales: [3, 3, 1, 3, 3, 1],
        rotations: [...IDENTITY, 4, 0, 0, 1]
      },
      {
        label: 'distinct displaced covariance match',
        scales: [3, 3, 3, 3, 3, 3],
        rotations: [...IDENTITY, ...IDENTITY],
        distance: 0.02
      },
      {
        label: 'half-opacity duplicates',
        scales: [3, 3, 3, 3, 3, 3],
        rotations: [...IDENTITY, ...IDENTITY],
        opacity: 0.5
      }
    ];
    const rowCount = pairs.length * 2;
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array(pairs.flatMap(({distance = 0}) => [0, 0, 0, distance, 0, 0])),
      scales: new Float32Array(pairs.flatMap(pair => pair.scales)),
      rotations: new Float32Array(pairs.flatMap(pair => pair.rotations)),
      opacities: new Float32Array(pairs.flatMap(({opacity = 1}) => [opacity, opacity]))
    });
    const neighbors = {
      indices: fixture.view(
        'uint32',
        Uint32Array.from({length: rowCount}, (_, row) => row ^ 1)
      ).view,
      counts: fixture.view('uint32', new Uint32Array(rowCount).fill(1)).view,
      capacity: 1
    };
    const geometric = uploadOutputs(fixture, rowCount, 1);
    const visible = uploadOutputs(fixture, rowCount, 1);
    fixture.graph.add(
      new GPUSplatOverlap({
        scene,
        neighbors,
        output: geometric.output,
        weightedBy: 'none',
        minimumOverlap: 1
      })
    );
    fixture.graph.add(
      new GPUSplatOverlap({
        id: 'overlap-visible-redundancy',
        scene,
        neighbors,
        output: visible.output,
        weightedBy: 'opacity',
        minimumOverlap: 0.5
      })
    );
    await fixture.run();
    const {overlaps, overlapCounts} = await geometric.read();
    for (const [pairIndex, {label, distance = 0}] of pairs.entries()) {
      const expected = Math.exp(-(distance ** 2) / 72);
      for (const row of [2 * pairIndex, 2 * pairIndex + 1]) {
        expectFloat(overlaps[row], expected, `${label} at row ${row}`, distance ? 2e-6 : 0);
        expect(
          overlapCounts[row],
          `${label}, row ${row}, threshold 1, overlap ${overlaps[row]}`
        ).toBe(distance ? 0 : 1);
      }
    }
    const weighted = await visible.read();
    // Both opacities are 0.5. Clustering's geometric threshold 0.5 retains BC=1,
    // while the visible-redundancy coefficient 0.5 * 0.5 * 1 would incorrectly drop the edge.
    expect(overlaps.slice(-2), 'unweighted GPUSplatClustering handoff').toEqual([1, 1]);
    expect(weighted.overlaps.slice(-2), 'half-opacity visible-redundancy coefficients').toEqual([
      0.25, 0.25
    ]);
    expect(weighted.overlapCounts.slice(-2), 'visible coefficients at threshold 0.5').toEqual([
      0, 0
    ]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {label: 'unsupported search extent', center: 0.5, grid: undefined, producerFlag: 4},
  {
    label: 'outside-grid query',
    center: 2,
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]} as const,
    producerFlag: 1
  }
])('propagates $label from real neighborhood status with an empty list', async ({
  center,
  grid,
  producerFlag
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array([center, 0.5, 0.5]),
      scales: new Float32Array([1, 1, 1]),
      rotations: new Float32Array(IDENTITY),
      opacities: new Float32Array([1])
    });
    const count = fixture.view('uint32', new Uint32Array([NO_ROW]));
    const status = fixture.view('uint32', new Uint32Array([NO_ROW]));
    const neighborOutput = {
      indices: fixture.view('uint32', new Uint32Array([NO_ROW])).view,
      counts: count.view,
      squaredDistances: fixture.view('float32', new Float32Array([NaN])).view,
      status: status.view
    };
    const capacity = 1;
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1,
        capacity,
        grid,
        supportBounds: grid ? undefined : {minimum: [0, 0, 0], maximum: [1, 1, 1]},
        output: neighborOutput
      })
    );
    const {output, read} = uploadOutputs(fixture, 1, capacity);
    const neighbors: GPUSplatNeighborsPort = {
      indices: neighborOutput.indices,
      counts: neighborOutput.counts,
      squaredDistances: neighborOutput.squaredDistances,
      status: neighborOutput.status,
      capacity
    };
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output}));
    await fixture.run();
    expect(await readIntegers(count.buffer), 'producer finds no neighbors').toEqual([0]);
    expect(await readIntegers(status.buffer), 'producer flags incomplete support').toEqual([
      producerFlag
    ]);
    expect(await read(), 'zero candidates with incomplete spatial support').toEqual({
      overlaps: [0],
      maximumOverlaps: [0],
      maximumOverlapRows: [NO_ROW],
      overlapSums: [0],
      overlapCounts: [0],
      rowStatus: [8],
      candidateOverflow: 1,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('clusters a signed axis permutation identically with inline and precomputed overlap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // The relative quaternion [1, 1, 1, 1] cycles the second row's axes to the first
    // row's Y, Z, X axes. The scales follow that order, so the covariances are equal.
    // The centers coincide, giving an exact coefficient of one and one cluster.
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array(6),
      scales: new Float32Array([300, 0.001, 0.002, 0.001, 0.002, 300]),
      rotations: new Float32Array([0, 1, 2, 2, -5, 1, 3, 1]),
      opacities: new Float32Array([1, 1])
    });
    const capacity = 1;
    const neighborOutput = {
      indices: fixture.view('uint32', new Uint32Array(2)).view,
      counts: fixture.view('uint32', new Uint32Array(2)).view,
      squaredDistances: fixture.view('float32', new Float32Array(2)).view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1,
        capacity,
        output: neighborOutput
      })
    );
    const neighbors = {...neighborOutput, capacity};
    const {output, read} = uploadOutputs(fixture, 2, capacity);
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output, minimumOverlap: 1}));
    const scalar = () => fixture.view('uint32', new Uint32Array([NO_ROW])).view;
    function cluster(id: string, precomputed: boolean) {
      const labels = fixture.view('uint32', new Uint32Array(2).fill(NO_ROW));
      fixture.graph.add(
        new GPUSplatClustering({
          id,
          scene,
          neighbors,
          useOverlap: true,
          minimumOverlap: 0.99999,
          overlaps: precomputed ? output.overlaps : undefined,
          output: {
            labels: labels.view,
            clusterSizes: fixture.view('uint32', new Uint32Array(2)).view,
            rowStatus: fixture.view('uint32', new Uint32Array(2)).view,
            status: {
              clusterCount: scalar(),
              iterationCount: scalar(),
              converged: scalar(),
              iterationLimitReached: scalar(),
              candidateOverflow: scalar(),
              invalidCount: scalar()
            }
          }
        })
      );
      return labels.buffer;
    }
    const inline = cluster('overlap-cluster-inline', false);
    const precomputed = cluster('overlap-cluster-precomputed', true);
    await fixture.run();
    expect(await read()).toMatchObject({overlaps: [1, 1], overlapCounts: [1, 1]});
    expect({
      inline: await readIntegers(inline),
      precomputed: await readIntegers(precomputed)
    }).toEqual({inline: [0, 0], precomputed: [0, 0]});
  } finally {
    fixture.destroy();
  }
});

it('rejects a real neighborhood result with a supplied reordered query map', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array(6),
      scales: new Float32Array(6).fill(1),
      rotations: new Float32Array([...IDENTITY, ...IDENTITY]),
      opacities: new Float32Array([1, 1])
    });
    const queryRows = fixture.view('uint32', new Uint32Array([1, 0])).view;
    const indices = fixture.view('uint32', new Uint32Array(2).fill(NO_ROW));
    const capacity = 1;
    const neighborOutput = {
      indices: indices.view,
      counts: fixture.view('uint32', new Uint32Array(2)).view,
      squaredDistances: fixture.view('float32', new Float32Array(2)).view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1,
        capacity,
        queryRows,
        output: neighborOutput
      })
    );
    const neighbors = {...neighborOutput, capacity, queryRows};
    const {output} = uploadOutputs(fixture, 2, capacity);
    expect(() => new GPUSplatOverlap({scene, neighbors, output})).toThrow(
      /^gpu-splat-overlap neighbors\.queryRows is unsupported/
    );
    await fixture.run();
    expect(
      await readIntegers(indices.buffer),
      'query-major slots look like scene self-pairs'
    ).toEqual([0, 1]);
  } finally {
    fixture.destroy();
  }
});

it('reports unresolved determinants while preserving exact zero opacity weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene, scales, opacities} = uploadScene(fixture, {
      positions: Float32Array.of(0, 0, 0, 32768, 0, 0),
      scales: Float32Array.of(65536, 2 ** -16, 2 ** -16, 65536, 2 ** -16, 2 ** -16),
      rotations: Float32Array.of(...IDENTITY, ...IDENTITY),
      opacities: Float32Array.of(1, 1)
    });
    const counts = fixture.view('uint32', new Uint32Array(2));
    const producerStatus = fixture.view('uint32', new Uint32Array(2));
    const neighborOutput = {
      indices: fixture.view('uint32', new Uint32Array(2)).view,
      counts: counts.view,
      squaredDistances: fixture.view('float32', new Float32Array(2)).view,
      status: producerStatus.view
    };
    const capacity = 1;
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 65536,
        capacity,
        output: neighborOutput
      })
    );
    const neighbors = {...neighborOutput, capacity};
    const {output, read} = uploadOutputs(fixture, 2, capacity);
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output, minimumOverlap: 0}));
    const weighted = uploadOutputs(fixture, 2, capacity);
    fixture.graph.add(
      new GPUSplatOverlap({
        id: 'opacity-weighted-overlap',
        scene,
        neighbors,
        output: weighted.output,
        weightedBy: 'opacity',
        minimumOverlap: 0
      })
    );

    const integers = (length: number) =>
      fixture.view('uint32', new Uint32Array(length).fill(NO_ROW));
    const mask = integers(2);
    const reasons = integers(2);
    const rowStatus = integers(2);
    const flaggedCount = integers(1);
    const invalidCount = integers(1);
    const candidateOverflow = integers(1);
    fixture.graph.add(
      new GPUSplatOutlierDetection({
        scene,
        neighbors,
        criteria: {noOverlap: true},
        maximumOverlaps: output.maximumOverlaps,
        output: {
          scores: fixture.view('float32', new Float32Array(2)).view,
          mask: mask.view,
          reasons: reasons.view,
          rowStatus: rowStatus.view,
          status: {
            flaggedCount: flaggedCount.view,
            candidateOverflow: candidateOverflow.view,
            invalidCount: invalidCount.view
          }
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(counts.buffer)).toEqual([1, 1]);
    expect(await readIntegers(producerStatus.buffer)).toEqual([0, 0]);
    // Each center is half a major-axis sigma from the other, giving exp(-1/32).
    // The scaled determinant of the covariance sum is 2^-131, below the normal guard.
    expect(await read()).toMatchObject({
      overlaps: [NaN, NaN],
      maximumOverlaps: [NaN, NaN],
      maximumOverlapRows: [NO_ROW, NO_ROW],
      overlapSums: [0, 0],
      overlapCounts: [0, 0],
      candidateOverflow: 1,
      invalidCount: 0
    });
    expect(await readIntegers(mask.buffer)).toEqual([1, 1]);
    expect(await readIntegers(reasons.buffer)).toEqual([0, 0]);
    expect(await readIntegers(rowStatus.buffer)).toEqual([
      GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE,
      GPU_SPLAT_OUTLIER_STATUS_OVERLAP_UNAVAILABLE
    ]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([1]);

    for (const zeroOpacity of [0, -0]) {
      opacities.write(Float32Array.of(zeroOpacity, 1));
      await fixture.run();
      expect(await weighted.read()).toEqual({
        overlaps: [0, 0],
        maximumOverlaps: [0, 0],
        maximumOverlapRows: [1, 0],
        overlapSums: [0, 0],
        overlapCounts: [1, 1],
        rowStatus: [0, 0],
        candidateOverflow: 0,
        invalidCount: 0
      });
      expect((await read()).candidateOverflow).toBe(1);
    }
    // The positive operands are normal float32 values, but their product underflows to zero.
    const tinyOpacity = 2 ** -80;
    opacities.write(Float32Array.of(tinyOpacity, tinyOpacity));
    await fixture.run();
    expect(await weighted.read()).toMatchObject({
      overlaps: [NaN, NaN],
      maximumOverlaps: [NaN, NaN],
      maximumOverlapRows: [NO_ROW, NO_ROW],
      overlapCounts: [0, 0],
      candidateOverflow: 1
    });

    // Widen the other axes on replay. The exact quadratic remains 1/4.
    scales.write(new Float32Array(6).fill(65536));
    opacities.write(Float32Array.of(1, 1));
    await fixture.run();
    const resolved = await read();
    for (const coefficient of resolved.overlaps) {
      expectFloat(coefficient, Math.exp(-1 / 32), 'resolved half-sigma overlap', 2e-6);
    }
    expect(resolved).toMatchObject({
      maximumOverlaps: resolved.overlaps,
      maximumOverlapRows: [1, 0],
      overlapCounts: [1, 1],
      candidateOverflow: 0
    });
    expect(await readIntegers(mask.buffer)).toEqual([1, 1]);
    expect(await readIntegers(rowStatus.buffer)).toEqual([0, 0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('compact NaN tail centers cannot take a real neighborhood slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const positions = fixture.view('float32x3', Float32Array.of(0, 0, 0, 1, 0, 0, 0.5, 0, 0));
    const indices = fixture.view('uint32', new Uint32Array(3));
    const counts = fixture.view('uint32', new Uint32Array(3));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: positions.view,
        radius: 1.1,
        capacity: 1,
        output: {
          indices: indices.view,
          counts: counts.view,
          squaredDistances: fixture.view('float32', new Float32Array(3)).view
        }
      })
    );
    await fixture.run();
    expect((await readIntegers(indices.buffer)).slice(0, 2)).toEqual([2, 2]);

    positions.buffer.write(Float32Array.of(NaN, NaN, NaN), 6 * Float32Array.BYTES_PER_ELEMENT);
    await fixture.run();
    expect((await readIntegers(indices.buffer)).slice(0, 2)).toEqual([1, 0]);
    expect((await readIntegers(counts.buffer)).slice(0, 2)).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('counts invalid scene rows after masking and accepts a scene scale with an overflowing square', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(
      fixture,
      {
        positions: new Float32Array(6),
        scales: new Float32Array([0, 1, 1, 2 ** 64, 2, 1]),
        rotations: new Float32Array([...IDENTITY, ...IDENTITY]),
        opacities: new Float32Array([1, 1])
      },
      new Uint32Array([0, 1])
    );
    const capacity = 1;
    const neighbors = {
      indices: fixture.view('uint32', new Uint32Array([1, 0])).view,
      counts: fixture.view('uint32', new Uint32Array([1, 1])).view,
      capacity
    };
    const {output, read} = uploadOutputs(fixture, 2, capacity);
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output}));
    await fixture.run();
    expect(await read()).toMatchObject({rowStatus: [2, 0], invalidCount: 0});
  } finally {
    fixture.destroy();
  }
});

it('keeps the overlap packer default and literal default equivalent at a 0.1 coefficient', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array([0, 0, 0, Math.sqrt(8 * Math.log(10)), 0, 0]),
      scales: new Float32Array(6).fill(1),
      rotations: new Float32Array([...IDENTITY, ...IDENTITY]),
      opacities: new Float32Array([1, 1])
    });
    const neighbors = {
      indices: fixture.view('uint32', new Uint32Array([1, 0])).view,
      counts: fixture.view('uint32', new Uint32Array([1, 1])).view,
      capacity: 1
    };
    const defaults = uploadOutputs(fixture, 2, 1);
    const packed = uploadOutputs(fixture, 2, 1);
    const low = uploadOutputs(fixture, 2, 1);
    fixture.graph.add(
      new GPUSplatOverlap({id: 'overlap-default', scene, neighbors, output: defaults.output})
    );
    fixture.graph.add(
      new GPUSplatOverlap({
        id: 'overlap-packed-default',
        scene,
        neighbors,
        output: packed.output,
        parameters: fixture.view('float32', getGPUSplatOverlapParameterValues()).view
      })
    );
    fixture.graph.add(
      new GPUSplatOverlap({
        id: 'overlap-low-cutoff',
        scene,
        neighbors,
        output: low.output,
        minimumOverlap: 0.01
      })
    );
    await fixture.run();
    const defaultResult = await defaults.read();
    expect(await packed.read()).toEqual(defaultResult);
    for (const coefficient of defaultResult.overlaps) {
      expectFloat(coefficient, 0.1, 'unit Gaussians at sqrt(8 ln 10)', 2e-6);
    }
    expect(defaultResult.overlapCounts).toEqual([0, 0]);
    expect((await low.read()).overlapCounts).toEqual([1, 1]);
  } finally {
    fixture.destroy();
  }
});

it('rewrites outputs and flags on replay and excludes invalid candidates even at threshold zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'overlap-replay-parameters',
    format: 'float32',
    length: GPU_SPLAT_OVERLAP_PARAMETER_LENGTH,
    values: getGPUSplatOverlapParameterValues({minimumOverlap: 1})
  });
  try {
    const rowCount = 6;
    const capacity = 6;
    const scales = new Float32Array(rowCount * 3).fill(1);
    scales[3 * 3] = NaN;
    scales[4 * 3] = 0;
    const positions = new Float32Array(rowCount * 3);
    positions[4 * 3] = 64;
    const sceneUpload = uploadScene(
      fixture,
      {
        positions,
        scales,
        rotations: new Float32Array(Array.from({length: rowCount}, () => IDENTITY).flat()),
        opacities: new Float32Array(rowCount).fill(1)
      },
      new Uint32Array([1, 1, 1, 1, 0, 1])
    );
    const counts = fixture.view('uint32', new Uint32Array([7, 1, 1, 7, 7, 0]));
    const producerFlags = fixture.view('uint32', new Uint32Array([0, 2, 1, 0, 0, 0]));
    const lists = new Uint32Array(rowCount * capacity).fill(NO_ROW);
    lists.set([2, 1, 999, 3, 4, 0]);
    lists[6] = 4;
    lists[12] = 0;
    lists[30] = 0; // Row 5 is isolated: a garbage entry after count zero must be ignored.
    const neighbors = {
      indices: fixture.view('uint32', lists).view,
      counts: counts.view,
      status: producerFlags.view,
      capacity
    };
    const {output, read} = uploadOutputs(fixture, rowCount, capacity);
    fixture.graph.add(
      new GPUSplatOverlap({
        scene: sceneUpload.scene,
        neighbors,
        output,
        parameters: parameters.importToGraph(fixture.graph)
      })
    );

    await fixture.run();
    const first = await read();
    const pairValues = new Array(rowCount * capacity).fill(0);
    pairValues[0] = 1;
    pairValues[1] = 1;
    pairValues[12] = 1;
    expect(first, 'truncated, invalid and masked input with exact threshold equality').toEqual({
      overlaps: pairValues,
      maximumOverlaps: [1, 0, 1, 0, 0, 0],
      maximumOverlapRows: [1, NO_ROW, 0, NO_ROW, NO_ROW, NO_ROW],
      overlapSums: [2, 0, 1, 0, 0, 0],
      overlapCounts: [2, 0, 1, 0, 0, 0],
      rowStatus: [4, 4, 8, 5, 6, 0],
      candidateOverflow: 1,
      invalidCount: 1
    });

    counts.buffer.write(new Uint32Array([5, 1, 0, 0, 0, 0]));
    producerFlags.buffer.write(new Uint32Array(rowCount));
    sceneUpload.mask!.write(new Uint32Array([1, 1, 1, 0, 1, 1]));
    scales[4 * 3] = 1;
    sceneUpload.scales.write(scales);
    parameters.write(getGPUSplatOverlapParameterValues({minimumOverlap: 0}));
    await fixture.run();
    pairValues[12] = 0;
    expect(
      await read(),
      'replayed graph clears rows and status, and counts actual zero weights only'
    ).toEqual({
      overlaps: pairValues,
      maximumOverlaps: [1, 0, 0, 0, 0, 0],
      maximumOverlapRows: [1, 4, NO_ROW, NO_ROW, NO_ROW, NO_ROW],
      overlapSums: [2, 0, 0, 0, 0, 0],
      overlapCounts: [3, 1, 0, 0, 0, 0],
      rowStatus: [0, 0, 0, 2, 0, 0],
      candidateOverflow: 0,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('rewrites packed status scalars when only row 256 contributes to the reductions', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rowCount = 257;
    const last = rowCount - 1;
    const scales = new Float32Array(rowCount * 3).fill(1);
    scales[last * 3] = NaN;
    const sceneUpload = uploadScene(fixture, {
      positions: new Float32Array(rowCount * 3),
      scales,
      rotations: new Float32Array(Array.from({length: rowCount}, () => IDENTITY).flat()),
      opacities: new Float32Array(rowCount).fill(1)
    });
    const countValues = new Uint32Array(rowCount);
    countValues[last] = 2;
    const counts = fixture.view('uint32', countValues);
    const neighbors = {
      indices: fixture.view('uint32', new Uint32Array(rowCount).fill(NO_ROW)).view,
      counts: counts.view,
      capacity: 1
    };
    const {output, read} = uploadOutputs(fixture, rowCount, 1, true);
    fixture.graph.add(new GPUSplatOverlap({scene: sceneUpload.scene, neighbors, output}));
    await fixture.run();
    const flags = new Array(rowCount).fill(0);
    flags[last] = 5;
    expect(await read(), 'flags and packed reductions include the second workgroup').toMatchObject({
      rowStatus: flags,
      candidateOverflow: 1,
      invalidCount: 1
    });
    scales[last * 3] = 1;
    sceneUpload.scales.write(scales);
    countValues[last] = 0;
    counts.buffer.write(countValues);
    await fixture.run();
    flags[last] = 0;
    expect(await read(), 'replay clears the flags and both packed scalars').toMatchObject({
      rowStatus: flags,
      candidateOverflow: 0,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('clears both adjacent status words for an empty scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {scene} = uploadScene(fixture, {
      positions: new Float32Array(),
      scales: new Float32Array(),
      rotations: new Float32Array(),
      opacities: new Float32Array()
    });
    const neighbors = {
      indices: fixture.view('uint32', new Uint32Array()).view,
      counts: fixture.view('uint32', new Uint32Array()).view,
      capacity: 1
    };
    const {output, readSummary} = uploadOutputs(fixture, 0, 1, true);
    fixture.graph.add(new GPUSplatOverlap({scene, neighbors, output}));
    expect(await readSummary(), 'distinct packed status words before the clear').toEqual({
      candidateOverflow: 0x12345678,
      invalidCount: 0xabcdef01
    });
    await fixture.run();
    expect(await readSummary(), 'independent empty-route scalar clears').toEqual({
      candidateOverflow: 0,
      invalidCount: 0
    });
  } finally {
    fixture.destroy();
  }
});

function makeSeededScene() {
  let state = 0x51a72e19;
  function column(length: number, base: number, span: number) {
    return Float32Array.from({length}, () => {
      state = (Math.imul(1664525, state) + 1013904223) >>> 0;
      return base + span * (state / 2 ** 32);
    });
  }
  return {
    positions: column(300, -3, 6),
    scales: column(300, 0.15, 1.1),
    rotations: column(400, -1, 2),
    opacities: column(100, 0.2, 0.8)
  };
}

// Independent float64 route: form the covariance entries and factor the mean directly.
function getReferenceCovariance(scales: Float32Array, rotations: Float32Array, row: number) {
  const [rawScalar, rawHorizontal, rawVertical, rawDepth] = rotations.slice(4 * row, 4 * row + 4);
  const norm = Math.hypot(rawScalar, rawHorizontal, rawVertical, rawDepth);
  const [scalar, horizontal, vertical, depth] = [
    rawScalar,
    rawHorizontal,
    rawVertical,
    rawDepth
  ].map(value => value / norm);
  const [scalarSquared, horizontalSquared, verticalSquared, depthSquared] = [
    scalar,
    horizontal,
    vertical,
    depth
  ].map(value => value ** 2);
  const axes = [
    [
      scalarSquared + horizontalSquared - verticalSquared - depthSquared,
      2 * (horizontal * vertical - scalar * depth),
      2 * (horizontal * depth + scalar * vertical)
    ],
    [
      2 * (horizontal * vertical + scalar * depth),
      scalarSquared - horizontalSquared + verticalSquared - depthSquared,
      2 * (vertical * depth - scalar * horizontal)
    ],
    [
      2 * (horizontal * depth - scalar * vertical),
      2 * (vertical * depth + scalar * horizontal),
      scalarSquared - horizontalSquared - verticalSquared + depthSquared
    ]
  ];
  const lengths = Array.from(scales.slice(3 * row, 3 * row + 3));
  const covariance = axes.map(first =>
    axes.map(second =>
      lengths.reduce((sum, length, axis) => sum + first[axis] * second[axis] * length ** 2, 0)
    )
  );
  return {covariance, volume: lengths.reduce((product, length) => product * length, 1)};
}

function getReferenceWeightedOverlap(
  columns: ReturnType<typeof makeSeededScene>,
  covariances: ReturnType<typeof getReferenceCovariance>[],
  first: number,
  second: number
): number {
  const firstShape = covariances[first];
  const secondShape = covariances[second];
  const mean = firstShape.covariance.map((entries, row) =>
    entries.map((entry, column) => (entry + secondShape.covariance[row][column]) / 2)
  );
  const horizontalPivot = Math.sqrt(mean[0][0]);
  const verticalHorizontal = mean[1][0] / horizontalPivot;
  const depthHorizontal = mean[2][0] / horizontalPivot;
  const verticalPivot = Math.sqrt(mean[1][1] - verticalHorizontal ** 2);
  const depthVertical = (mean[2][1] - depthHorizontal * verticalHorizontal) / verticalPivot;
  const depthPivot = Math.sqrt(mean[2][2] - depthHorizontal ** 2 - depthVertical ** 2);
  const difference = [0, 1, 2].map(
    axis => columns.positions[first * 3 + axis] - columns.positions[second * 3 + axis]
  );
  const horizontal = difference[0] / horizontalPivot;
  const vertical = (difference[1] - verticalHorizontal * horizontal) / verticalPivot;
  const depth =
    (difference[2] - depthHorizontal * horizontal - depthVertical * vertical) / depthPivot;
  const volume = horizontalPivot * verticalPivot * depthPivot;
  return (
    ((Math.exp(-(horizontal ** 2 + vertical ** 2 + depth ** 2) / 8) *
      Math.sqrt(firstShape.volume * secondShape.volume)) /
      volume) *
    columns.opacities[first] *
    columns.opacities[second]
  );
}

it('consumes real 3D neighborhoods and matches 100 seeded float64 Gaussian rows with opacity weighting', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const columns = makeSeededScene();
    const rowCount = columns.opacities.length;
    const capacity = 8;
    const radius = 2.2;
    const minimumOverlap = 0.2;
    const {scene} = uploadScene(fixture, columns);
    const indices = fixture.view('uint32', new Uint32Array(rowCount * capacity));
    const counts = fixture.view('uint32', new Uint32Array(rowCount));
    const squaredDistances = fixture.view('float32', new Float32Array(rowCount * capacity));
    const neighborViews = {
      indices: indices.view,
      counts: counts.view,
      squaredDistances: squaredDistances.view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius,
        capacity,
        output: neighborViews,
        grid: {origin: [-4, -4, -4], cellSize: 1.1, dimensions: [8, 8, 8]}
      })
    );
    const {output, read} = uploadOutputs(fixture, rowCount, capacity);
    fixture.graph.add(
      new GPUSplatOverlap({
        scene,
        neighbors: {...neighborViews, capacity},
        output,
        weightedBy: 'opacity',
        minimumOverlap
      })
    );
    await fixture.run();

    const result = await read();
    const actualIndices = await readIntegers(indices.buffer);
    const actualCounts = await readIntegers(counts.buffer);
    const covariances = Array.from({length: rowCount}, (_, row) =>
      getReferenceCovariance(columns.scales, columns.rotations, row)
    );
    let anyTruncated = false;
    for (let row = 0; row < rowCount; row++) {
      const candidates = Array.from({length: rowCount}, (_, neighbor) => ({
        neighbor,
        squaredDistance: [0, 1, 2].reduce(
          (sum, axis) =>
            sum + (columns.positions[row * 3 + axis] - columns.positions[neighbor * 3 + axis]) ** 2,
          0
        )
      }))
        .filter(item => item.neighbor !== row && item.squaredDistance <= radius ** 2)
        .sort(
          (first, second) =>
            first.squaredDistance - second.squaredDistance || first.neighbor - second.neighbor
        );
      anyTruncated ||= candidates.length > capacity;
      expect(actualCounts[row], `neighborhood count at row ${row}`).toBe(candidates.length);
      expect(result.rowStatus[row], `overlap flags at row ${row}`).toBe(
        candidates.length > capacity ? 4 : 0
      );
      let maximum = 0;
      let maximumRow = NO_ROW;
      let sum = 0;
      let count = 0;
      for (let slot = 0; slot < capacity; slot++) {
        const pairIndex = row * capacity + slot;
        const neighbor = candidates[slot]?.neighbor ?? NO_ROW;
        expect(actualIndices[pairIndex], `neighborhood row ${row}, slot ${slot}`).toBe(neighbor);
        const expected =
          neighbor === NO_ROW
            ? 0
            : getReferenceWeightedOverlap(columns, covariances, row, neighbor);
        expectFloat(
          result.overlaps[pairIndex],
          expected,
          `overlap row ${row}, slot ${slot}, neighbor ${neighbor}`,
          neighbor === NO_ROW ? 0 : 3e-6
        );
        if (neighbor === NO_ROW) continue;
        if (expected > maximum || (expected === maximum && neighbor < maximumRow)) {
          maximum = expected;
          maximumRow = neighbor;
        }
        sum += expected;
        count += Number(expected >= minimumOverlap);
      }
      expectFloat(result.maximumOverlaps[row], maximum, `maximum at row ${row}`, 3e-6);
      expect(result.maximumOverlapRows[row], `maximizing scene row at row ${row}`).toBe(maximumRow);
      expectFloat(result.overlapSums[row], sum, `sum at row ${row}`, capacity * 3e-6);
      expect(result.overlapCounts[row], `threshold count at row ${row}`).toBe(count);
    }
    expect(anyTruncated, 'seeded case exercises neighborhood truncation').toBe(true);
    expect(result.candidateOverflow, 'GPU neighborhood candidate overflow').toBe(1);
    expect(result.invalidCount, 'seeded scene invalid count').toBe(0);
    for (const {first, second, weightedOverlap} of oracle) {
      const reference = getReferenceWeightedOverlap(columns, covariances, first, second);
      expectFloat(reference, weightedOverlap, `SciPy reference pair ${first}, ${second}`, 1e-12);
      const slot = actualIndices.slice(first * capacity, (first + 1) * capacity).indexOf(second);
      expect(slot, `SciPy pair ${first}, ${second} is listed`).toBeGreaterThanOrEqual(0);
      expectFloat(
        result.overlaps[first * capacity + slot],
        weightedOverlap,
        `SciPy GPU pair ${first}, ${second}`,
        3e-6
      );
    }
  } finally {
    fixture.destroy();
  }
});
