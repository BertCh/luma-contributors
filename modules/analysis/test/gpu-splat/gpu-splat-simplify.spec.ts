// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatClustering,
  GPUSplatCoverage,
  GPUSplatFrame,
  GPUSplatShapeStatistics,
  GPUSplatSimplify,
  GPUSplatToPointCloud,
  GPUSplatVoxelMerge,
  GPU_SPLAT_SIMPLIFY_FLAGS,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED,
  GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE,
  getGPUSplatCameraParameterValues,
  getGPUSplatSimplifyParameterValues,
  getSplatCovarianceValues,
  type GPUSplatClusteringStatus,
  type GPUSplatSimplifyKey
} from '@luma-contributors/analysis/splat-analysis';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {allocateCoverageFrame, makeCoverageViews} from './gpu-splat-coverage-test-utils';
import oracle from './gpu-splat-simplify-oracle.json';
import {makeSampleStatus} from './gpu-splat-to-point-cloud-test-utils';

const MISSING = 0xffffffff;
const IDENTITY = [1, 0, 0, 0];
const GRID = {origin: [-4, -2, -1], dimensions: [4, 2, 1], cellSize: 2} as const;

type Columns = {
  positions: number[];
  scales: number[];
  rotations: number[];
  opacities: number[];
  colors?: number[];
  packedColors?: number[];
  semanticIds?: number[];
  mask?: number[];
};

type Options = {
  key?: GPUSplatSimplifyKey;
  groupIds?: number[];
  neighborhoods?: 'grid' | 'explicit';
  neighborCapacity?: number;
  linkDistance?: number;
  maximumIterations?: number;
  minimumClusterSize?: number;
  withGroupCertificate?: boolean;
  minimumScale?: number;
  outputCapacity?: number;
  maximumRowsPerGroup?: number;
};

async function makeFixture(columns: Columns, options: Options) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const floats = (data: number[]) => fixture.view('float32', new Float32Array(data));
  const vectors = (data: number[]) => fixture.view('float32x3', new Float32Array(data));
  const integers = (data: number[]) => fixture.view('uint32', new Uint32Array(data));
  const quaternions = (data: number[]) => {
    const {buffer, view} = fixture.view(
      'float32',
      new Float32Array(data.length ? data : [0, 0, 0, 0]),
      4
    );
    return {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {
        format: 'float32x4',
        length: data.length / 4,
        byteOffset: 4
      })
    };
  };
  const packed = (data: number[]) => {
    const {buffer, view} = fixture.view('uint32', new Uint32Array(data), 4);
    return {
      buffer,
      view: fixture.graph.createDataView(view.buffer, {
        format: 'unorm8x4',
        length: data.length,
        byteOffset: 4
      })
    };
  };
  const statusWord = () => integers([MISSING]);
  const rowCount = columns.opacities.length;
  const capacity = options.outputCapacity ?? rowCount;
  const inputColors = columns.colors
    ? quaternions(columns.colors)
    : columns.packedColors
      ? packed(columns.packedColors)
      : undefined;
  const inputMask = columns.mask ? integers(columns.mask) : undefined;
  const inputOpacity = floats(columns.opacities);
  const scene = {
    positions: vectors(columns.positions).view,
    scales: vectors(columns.scales).view,
    rotations: quaternions(columns.rotations).view,
    opacities: inputOpacity.view,
    colors: inputColors?.view,
    semanticIds: columns.semanticIds ? integers(columns.semanticIds).view : undefined,
    mask: inputMask?.view
  };
  const parameters = fixture.view(
    'float32',
    getGPUSplatSimplifyParameterValues({}, options.key?.voxel)
  );
  const labels = options.groupIds
    ? integers(options.groupIds)
    : options.neighborhoods
      ? integers(Array<number>(rowCount).fill(MISSING))
      : undefined;
  let clusterStatus:
    | Record<
        'candidateOverflow' | 'converged' | 'iterationLimitReached',
        ReturnType<typeof statusWord>
      >
    | undefined;
  let producedGroupStatus: GPUSplatClusteringStatus | undefined;
  const groupComplete = options.withGroupCertificate ? integers([1]) : undefined;
  if (options.neighborhoods && labels) {
    const neighborCapacity = options.neighborCapacity ?? 2;
    const linkDistance = options.linkDistance ?? 0.375;
    const indices = integers(
      options.neighborhoods === 'explicit'
        ? [1, MISSING, 0, MISSING, 3, MISSING, 2, MISSING, MISSING, MISSING]
        : Array<number>(rowCount * neighborCapacity).fill(MISSING)
    );
    const counts = integers(
      options.neighborhoods === 'explicit' ? [1, 1, 1, 1, 0] : Array<number>(rowCount).fill(MISSING)
    );
    const squaredDistances = floats(Array<number>(rowCount * neighborCapacity).fill(NaN));
    const neighborhoodStatus = integers(
      Array<number>(rowCount).fill(options.neighborhoods === 'grid' ? MISSING : 0)
    );
    if (options.neighborhoods === 'grid') {
      fixture.graph.add(
        new GPUPointCloudNeighborhoods({
          positions: scene.positions,
          radius: linkDistance,
          capacity: neighborCapacity,
          grid: {origin: [-1, -1, -1], dimensions: [8, 2, 2], cellSize: 1},
          output: {
            indices: indices.view,
            counts: counts.view,
            squaredDistances: squaredDistances.view,
            status: neighborhoodStatus.view
          }
        })
      );
    }
    clusterStatus = {
      candidateOverflow: statusWord(),
      converged: statusWord(),
      iterationLimitReached: statusWord()
    };
    producedGroupStatus = {
      clusterCount: statusWord().view,
      candidateOverflow: clusterStatus.candidateOverflow.view,
      converged: clusterStatus.converged.view,
      invalidCount: statusWord().view,
      iterationCount: statusWord().view,
      iterationLimitReached: clusterStatus.iterationLimitReached.view
    };
    fixture.graph.add(
      new GPUSplatClustering({
        scene,
        neighbors: {
          indices: indices.view,
          counts: counts.view,
          capacity: neighborCapacity,
          status: neighborhoodStatus.view
        },
        maximumIterations: options.maximumIterations ?? 8,
        linkDistance,
        minimumClusterSize: options.minimumClusterSize ?? 2,
        output: {
          labels: labels.view,
          rowStatus: integers(Array<number>(rowCount).fill(MISSING)).view,
          clusterSizes: integers(Array<number>(rowCount).fill(MISSING)).view,
          status: producedGroupStatus
        }
      })
    );
  }
  const blank = (stride = 1) => Array<number>(capacity * stride).fill(NaN);
  const center = vectors(Array<number>(capacity * 3).fill(17));
  const scale = vectors(blank(3));
  const rotation = quaternions(blank(4));
  const opacity = floats(blank());
  const color = columns.colors
    ? quaternions(blank(4))
    : columns.packedColors
      ? packed(Array<number>(capacity).fill(MISSING))
      : undefined;
  const semantic = columns.semanticIds
    ? integers(Array<number>(capacity).fill(MISSING))
    : undefined;
  const sourceCounts = integers(Array<number>(capacity).fill(MISSING));
  const rowFlags = integers(Array<number>(capacity).fill(MISSING));
  const liveMask = integers(Array<number>(capacity).fill(MISSING));
  const outputRows = integers(Array<number>(rowCount).fill(111));
  const status = {
    count: statusWord(),
    requiredCount: statusWord(),
    overflow: statusWord(),
    invalidCount: statusWord(),
    candidateOverflow: statusWord(),
    approximation: statusWord(),
    complete: statusWord(),
    maskedCount: statusWord()
  };
  const output = {
    positions: center.view,
    scales: scale.view,
    rotations: rotation.view,
    opacities: opacity.view,
    colors: color?.view,
    semanticIds: semantic?.view,
    sourceCounts: sourceCounts.view,
    outputRows: outputRows.view,
    rowStatus: rowFlags.view,
    mask: liveMask.view,
    status: {
      count: status.count.view,
      requiredCount: status.requiredCount.view,
      overflow: status.overflow.view,
      invalidCount: status.invalidCount.view,
      candidateOverflow: status.candidateOverflow.view,
      approximation: status.approximation.view,
      complete: status.complete.view,
      maskedCount: status.maskedCount.view
    }
  };
  const groupStatus =
    producedGroupStatus &&
    (groupComplete ? {...producedGroupStatus, complete: groupComplete.view} : producedGroupStatus);
  fixture.graph.add(
    new GPUSplatSimplify({
      scene,
      output,
      parameters: options.minimumScale === undefined ? parameters.view : undefined,
      minimumScale: options.minimumScale,
      outputCapacity: capacity,
      maximumRowsPerGroup: options.maximumRowsPerGroup,
      ...(labels
        ? {
            groupIds: labels.view,
            groupStatus
          }
        : {key: options.key!})
    })
  );
  return {
    graph: fixture.graph,
    view: fixture.view,
    scene,
    output,
    inputMask,
    inputOpacity,
    groupComplete,
    parameters,
    destroy: fixture.destroy,
    async run() {
      const pending: Promise<GPUError | null>[] = [];
      const gpu = device.handle;
      const popErrorScope = gpu.popErrorScope.bind(gpu);
      const scopeSpy = vi.spyOn(gpu, 'popErrorScope').mockImplementation(() => {
        const promise = popErrorScope();
        pending.push(promise);
        return promise;
      });
      gpu.pushErrorScope('internal');
      gpu.pushErrorScope('validation');
      try {
        await fixture.run();
      } finally {
        void gpu.popErrorScope();
        void gpu.popErrorScope();
        scopeSpy.mockRestore();
      }
      const errors = (await Promise.all(pending)).flatMap(error => (error ? [error.message] : []));
      expect(errors, errors.join('\n')).toEqual([]);
    },
    async read() {
      const statusValues = Object.fromEntries(
        await Promise.all(
          Object.entries(status).map(async ([name, {buffer}]) => [
            name,
            (await readIntegers(buffer))[0]
          ])
        )
      );
      const count = statusValues.count;
      const [
        positions,
        scales,
        rotations,
        opacities,
        colorValues,
        semantics,
        counts,
        rowStatus,
        map,
        mask,
        positionBits,
        rotationBits,
        colorBits
      ] = await Promise.all([
        readFloats(center.buffer),
        readFloats(scale.buffer),
        readFloats(rotation.buffer, 4),
        readFloats(opacity.buffer),
        color
          ? columns.packedColors
            ? readIntegers(color.buffer, 4)
            : readFloats(color.buffer, 4)
          : undefined,
        semantic ? readIntegers(semantic.buffer) : undefined,
        readIntegers(sourceCounts.buffer),
        readIntegers(rowFlags.buffer),
        readIntegers(outputRows.buffer),
        readIntegers(liveMask.buffer),
        readIntegers(center.buffer),
        readIntegers(rotation.buffer, 4),
        color ? readIntegers(color.buffer, 4) : undefined
      ]);
      return {
        status: statusValues,
        positions: positions.slice(0, 3 * count),
        positionTail: positions.slice(3 * count, 3 * capacity),
        scales: scales.slice(0, 3 * count),
        rotations: rotations.slice(0, 4 * count),
        opacities: opacities.slice(0, count),
        colors: colorValues?.slice(0, (columns.packedColors ? 1 : 4) * count),
        semantics: semantics?.slice(0, count),
        sourceCounts: counts.slice(0, count),
        rowStatus: rowStatus.slice(0, count),
        outputRows: map.slice(0, rowCount),
        mask: mask.slice(0, capacity),
        positionBits: positionBits.slice(0, 3 * count),
        rotationBits: rotationBits.slice(0, 4 * count),
        colorBits: colorBits?.slice(0, (columns.packedColors ? 1 : 4) * count),
        clusterStatus: clusterStatus && {
          converged: (await readIntegers(clusterStatus.converged.buffer))[0],
          candidateOverflow: (await readIntegers(clusterStatus.candidateOverflow.buffer))[0],
          iterationLimitReached: (await readIntegers(clusterStatus.iterationLimitReached.buffer))[0]
        },
        labels: labels && (await readIntegers(labels.buffer)).slice(0, rowCount)
      };
    }
  };
}

function idealStatus(count: number, maskedCount = 0) {
  return {
    count,
    requiredCount: count,
    overflow: 0,
    candidateOverflow: 0,
    invalidCount: 0,
    approximation: 0,
    complete: 1,
    maskedCount
  };
}

function checkNumbers(
  actual: readonly number[],
  expected: readonly number[],
  tolerance: number,
  label: string
) {
  expect(actual.length, label).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    const message = `${label}[${index}] actual ${actual[index]}, expected ${value}, absolute tolerance ${tolerance}`;
    expect(Number.isFinite(actual[index]), message).toBe(true);
    expect(Math.abs(actual[index] - value), message).toBeLessThanOrEqual(tolerance);
  }
}

type Result = Awaited<ReturnType<Awaited<ReturnType<typeof makeFixture>>['read']>>;

function getCovariance(result: Result, row: number) {
  const scales = result.scales.slice(3 * row, 3 * row + 3) as [number, number, number];
  const rotation = result.rotations.slice(4 * row, 4 * row + 4) as [number, number, number, number];
  expect(
    scales.every(value => Number.isFinite(value) && value > 0),
    `row ${row} scales: ${scales}`
  ).toBe(true);
  checkNumbers([Math.hypot(...rotation)], [1], 2e-6, `row ${row} quaternion norm: ${rotation}`);
  return getSplatCovarianceValues(scales, rotation);
}

function floatBits(values: readonly number[]) {
  return Array.from(new Uint32Array(new Float32Array(values).buffer));
}

it.each([
  3, 1
])('computes shape statistics over retained representatives at capacity %i', async capacity => {
  const groupIds = [10, 10, 20, 20, 20, 10];
  const fixture = await makeFixture(
    {
      positions: [0, 0, 0, 0, 0, 0, 3, 0, 0, 3, 0, 0, 3, 0, 0, 30, 0, 0],
      scales: [3, 2, 1, 3, 2, 1, 4, 2, 1, 4, 2, 1, 4, 2, 1, 9, 1, 1],
      rotations: groupIds.flatMap(() => IDENTITY),
      opacities: groupIds.map(() => 0.125),
      mask: [1, 1, 1, 1, 1, 0]
    },
    {groupIds, outputCapacity: capacity}
  );
  try {
    const shapes = fixture.view('float32x3', new Float32Array(3 * capacity).fill(NaN));
    const measures = fixture.view('float32x3', new Float32Array(3 * capacity).fill(NaN));
    const rowStatus = fixture.view('uint32', new Uint32Array(capacity).fill(MISSING));
    const flaggedCount = fixture.view('uint32', Uint32Array.of(MISSING));
    const invalidCount = fixture.view('uint32', Uint32Array.of(MISSING));
    fixture.graph.add(
      new GPUSplatShapeStatistics({
        scene: fixture.output,
        needleThreshold: 0.6,
        output: {
          shapes: shapes.view,
          measures: measures.view,
          rowStatus: rowStatus.view,
          status: {flaggedCount: flaggedCount.view, invalidCount: invalidCount.view}
        }
      })
    );
    await fixture.run();

    // Each group consists of coincident identical Gaussians, so the fitted scales are
    // the original scales and opacity is the sum of the source opacities.
    const retained = [
      {scales: [3, 2, 1], sourceCount: 2},
      {scales: [4, 2, 1], sourceCount: 3}
    ].slice(0, capacity);
    const tailCount = capacity - retained.length;
    const truncated = Number(capacity < 2);
    const simplified = await fixture.read();
    expect(simplified.status).toEqual({
      ...idealStatus(retained.length, 1),
      requiredCount: 2,
      overflow: truncated,
      complete: 1 - truncated
    });
    expect(simplified.sourceCounts).toEqual(retained.map(group => group.sourceCount));
    expect(simplified.outputRows).toEqual(
      truncated ? [0, 0, MISSING, MISSING, MISSING, MISSING] : [0, 0, 1, 1, 1, MISSING]
    );
    expect(simplified.mask).toEqual([
      ...retained.map(() => 1),
      ...new Array<number>(tailCount).fill(0)
    ]);

    const expectedShapes = retained.flatMap(({scales: [major, middle, minor]}) => [
      (major - middle) / major,
      (middle - minor) / major,
      minor / major
    ]);
    const expectedMeasures = retained.flatMap(({scales: [major, middle, minor], sourceCount}) => {
      const scaleProduct = major * middle * minor;
      return [
        (4 * Math.PI * scaleProduct) / 3,
        Math.PI * major * middle,
        sourceCount * 0.125 * (2 * Math.PI) ** 1.5 * scaleProduct
      ];
    });
    const emptyTriplets = new Array<number>(3 * tailCount).fill(0);
    const actualShapes = await readFloats(shapes.buffer);
    checkNumbers(actualShapes, [...expectedShapes, ...emptyTriplets], 1e-6, 'shape rows');
    checkNumbers(
      await readFloats(measures.buffer),
      [...expectedMeasures, ...emptyTriplets],
      1e-4,
      'measure rows'
    );
    expect(await readIntegers(rowStatus.buffer)).toEqual(
      truncated
        ? [0]
        : [0, GPU_SPLAT_SHAPE_STATISTICS_STATUS_NEEDLE, GPU_SPLAT_SHAPE_STATISTICS_STATUS_MASKED]
    );
    expect(await readIntegers(flaggedCount.buffer)).toEqual([truncated ? 0 : 2]);
    expect(await readIntegers(invalidCount.buffer)).toEqual([0]);

    const meanLinearity =
      retained.reduce((sum, _, row) => sum + actualShapes[3 * row], 0) / retained.length;
    expect(meanLinearity).toBeCloseTo(truncated ? 1 / 3 : (1 / 3 + 1 / 2) / 2, 6);
    if (!truncated) {
      const sourceWeighted =
        simplified.sourceCounts.reduce(
          (sum, count, row) => sum + count * actualShapes[3 * row],
          0
        ) / 5;
      expect(sourceWeighted).toBeCloseTo((2 / 3 + 3 / 2) / 5, 6);
      expect(Math.abs(sourceWeighted - meanLinearity)).toBeGreaterThan(0.01);
    }
  } finally {
    fixture.destroy();
  }
});

it('triples the mass of two labelled groups and publishes an unlabelled row bit-for-bit', async () => {
  const columns: Columns = {
    positions: [2, 0, 0, 1, 0, 0, -0, 4, -0, 2, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0],
    scales: Array<number>(21).fill(0.5),
    rotations: [
      ...IDENTITY,
      ...IDENTITY,
      2,
      0,
      -0,
      0,
      ...Array.from({length: 4}, () => IDENTITY).flat()
    ],
    opacities: Array<number>(7).fill(0.125),
    packedColors: [
      0xff0000ff, 0xff00ff00, 0x78563412, 0xff0000ff, 0xff00ff00, 0xff0000ff, 0xff00ff00
    ],
    semanticIds: [32, 4, 99, 8, 19, 13, 23]
  };
  const fixture = await makeFixture(columns, {
    groupIds: [0xfffffffe, 7, MISSING, 0xfffffffe, 7, 0xfffffffe, 7]
  });
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(3));
    expect(result.sourceCounts).toEqual([3, 3, 1]);
    expect(result.rowStatus).toEqual([0, 0, 0]);
    expect(result.outputRows).toEqual([1, 0, 2, 1, 0, 1, 0]);
    expect(result.semantics).toEqual([4, 32, 99]);
    expect(result.colorBits).toEqual([0xff00ff00, 0xff0000ff, 0x78563412]);
    expect(result.positionBits.slice(6)).toEqual(floatBits([-0, 4, -0]));
    expect(result.rotationBits.slice(8)).toEqual(floatBits([2, 0, -0, 0]));
    expect(floatBits(result.scales.slice(6))).toEqual(floatBits([0.5, 0.5, 0.5]));
    // An implementation averaging opacity instead of conserving Gaussian mass returns 0.125.
    checkNumbers(result.opacities, [0.375, 0.375, 0.125], 1e-6, 'same-volume mass');
  } finally {
    fixture.destroy();
  }
});

it('keeps colour and perpendicular surface edges within one voxel', async () => {
  const voxel = {origin: [-1, -1, -1], dimensions: [1, 1, 1], cellSize: 2} as const;
  const perpendicular = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
  const base = {
    positions: [0, 0, 0, 0, 0, 0],
    scales: [0.2, 0.45, 0.6, 0.2, 0.45, 0.6],
    rotations: [...IDENTITY, ...IDENTITY],
    opacities: [0.125, 0.125],
    colors: [1, 0, 0, 1, 0, 1, 0, 1]
  };
  const cases: {
    columns: Columns;
    key: GPUSplatSimplifyKey;
    sourceCounts: number[];
    map: number[];
  }[] = [
    {columns: base, key: {voxel}, sourceCounts: [2], map: [0, 0]},
    {columns: base, key: {voxel, colorLevels: 2}, sourceCounts: [1, 1], map: [1, 0]},
    {
      columns: {...base, rotations: [...IDENTITY, ...perpendicular]},
      key: {voxel, normalLevels: 3},
      sourceCounts: [1, 1],
      map: [0, 1]
    },
    {
      columns: {...base, rotations: [...IDENTITY, ...IDENTITY.map(value => -value)]},
      key: {voxel, normalLevels: 3},
      sourceCounts: [2],
      map: [0, 0]
    },
    {
      columns: {...base, rotations: [...IDENTITY, 0, 0, 0, 1]},
      key: {voxel, normalLevels: 3},
      sourceCounts: [2],
      map: [0, 0]
    }
  ];
  for (const {columns, key, sourceCounts, map} of cases) {
    const fixture = await makeFixture(columns, {key});
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.status, JSON.stringify(key)).toEqual(idealStatus(sourceCounts.length));
      expect(result.sourceCounts, JSON.stringify(key)).toEqual(sourceCounts);
      expect(result.outputRows, JSON.stringify(key)).toEqual(map);
    } finally {
      fixture.destroy();
    }
  }
});

it('includes the spread of the means and updates scale refusal and overflow on replay', async () => {
  const columns: Columns = {
    positions: [-0.5, 0, 0, 0.5, 0, 0],
    scales: Array<number>(6).fill(0.25),
    rotations: [...IDENTITY, ...IDENTITY],
    opacities: [0.25, 0.25]
  };
  const fixture = await makeFixture(columns, {groupIds: [2, 2], outputCapacity: 1});
  try {
    await fixture.run();
    const merged = await fixture.read();
    expect(merged.status).toEqual(idealStatus(1));
    expect(merged.sourceCounts).toEqual([2]);
    expect(merged.outputRows).toEqual([0, 0]);
    expect(merged.rowStatus).toEqual([0]);
    checkNumbers(merged.positions, [0, 0, 0], 1e-7, 'equal-mass centre');
    // Omitting between-centre variance would return 0.0625 on all three axes.
    checkNumbers(
      getCovariance(merged, 0),
      [0.3125, 0, 0, 0, 0.0625, 0, 0, 0, 0.0625],
      2e-6,
      'closed-form covariance'
    );
    checkNumbers(merged.opacities, [0.125 / Math.sqrt(0.3125)], 1e-6, 'mass after shape fit');
    fixture.parameters.buffer.write(getGPUSplatSimplifyParameterValues({maximumMergedScale: 0.5}));
    await fixture.run();
    const split = await fixture.read();
    expect(split.status).toEqual({...idealStatus(1), requiredCount: 2, overflow: 1, complete: 0});
    expect(split.sourceCounts).toEqual([1]);
    expect(split.outputRows).toEqual([0, MISSING]);
    expect(split.rowStatus).toEqual([0]);
    expect(split.positions).toEqual([-0.5, 0, 0]);
    fixture.parameters.buffer.write(getGPUSplatSimplifyParameterValues());
    await fixture.run();
    expect(await fixture.read()).toEqual(merged);
  } finally {
    fixture.destroy();
  }
});

it('keeps every row of an oversized group, excludes invalid and masked rows, and supports counts-only output', async () => {
  const columns: Columns = {
    positions: [3, 0, 0, 2, 0, 0, NaN, 0, 0, NaN, 0, 0],
    scales: Array<number>(12).fill(0.25),
    rotations: Array.from({length: 4}, () => IDENTITY).flat(),
    opacities: [0.125, 0.125, 0.125, 0.125],
    mask: [1, 1, 0, 1]
  };
  for (const capacity of [4, 0]) {
    const fixture = await makeFixture(columns, {
      groupIds: [9, 9, 9, 9],
      maximumRowsPerGroup: 1,
      outputCapacity: capacity
    });
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.status).toEqual({
        count: capacity ? 2 : 0,
        requiredCount: 2,
        overflow: capacity ? 0 : 1,
        candidateOverflow: 1,
        invalidCount: 1,
        approximation: 1,
        complete: 0,
        maskedCount: 1
      });
      expect(result.sourceCounts).toEqual(capacity ? [1, 1] : []);
      expect(result.rowStatus).toEqual(capacity ? [0, 0] : []);
      expect(result.outputRows).toEqual(
        capacity ? [0, 1, MISSING, MISSING] : Array<number>(4).fill(MISSING)
      );
      expect(result.positions).toEqual(capacity ? [3, 0, 0, 2, 0, 0] : []);
    } finally {
      fixture.destroy();
    }
  }
});

function getSeededColumns(): Columns {
  let state = 0x83f10a9d;
  const random = () => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    return state / 2 ** 32;
  };
  const columns = {
    positions: [] as number[],
    scales: [] as number[],
    rotations: [] as number[],
    opacities: [] as number[],
    colors: [] as number[],
    semanticIds: [] as number[]
  };
  for (let row = 0; row < 500; row++) {
    const group = (row * 17) % 26;
    const pattern = Math.floor(group / 2);
    columns.positions.push(
      -3 + 2 * (pattern % 4) + 0.3 * (random() - 0.5),
      -1 + 2 * (Math.floor(pattern / 4) % 2) + 0.3 * (random() - 0.5),
      0.3 * (random() - 0.5)
    );
    for (let axis = 0; axis < 3; axis++) {
      columns.scales.push((axis === pattern % 3 ? 0.09 : 0.21 + 0.035 * axis) + 0.03 * random());
    }
    const angle = 0.18 * (random() - 0.5);
    const sine = Math.sin(angle / 2) / Math.sqrt(14);
    const sign = row % 2 === 0 ? 1 : -1;
    columns.rotations.push(
      ...[Math.cos(angle / 2), sine, 2 * sine, 3 * sine].map(value => sign * value)
    );
    columns.opacities.push(0.006 + 0.01 * random());
    for (const binIndex of [pattern % 4, Math.floor(pattern / 4) % 4, Math.floor(pattern / 8), 3]) {
      columns.colors.push(0.125 + 0.25 * binIndex + 0.12 * (random() - 0.5));
    }
    columns.semanticIds.push(group % 2 === 0 ? 0x80000001 : MISSING);
  }
  return columns;
}

it('matches 500 seeded rows against independent float64 grouping and moments in stable order', async () => {
  const fixture = await makeFixture(getSeededColumns(), {
    key: {voxel: GRID, colorLevels: 4, normalLevels: 3, semanticClass: true}
  });
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(26));
    expect(result.outputRows).toEqual(oracle.outputRows);
    expect(result.rowStatus).toEqual(Array<number>(26).fill(0));
    expect(result.sourceCounts).toEqual(oracle.groups.map(group => group.count));
    expect(result.semantics).toEqual(oracle.groups.map(group => group.semanticId));
    for (const [row, group] of oracle.groups.entries()) {
      checkNumbers(
        result.positions.slice(3 * row, 3 * row + 3),
        group.center,
        2e-6,
        `seeded centre ${row}`
      );
      checkNumbers(getCovariance(result, row), group.covariance, 1e-6, `seeded covariance ${row}`);
      checkNumbers([result.opacities[row]], [group.opacity], 4e-6, `seeded opacity ${row}`);
      checkNumbers(
        result.colors!.slice(4 * row, 4 * row + 4),
        group.color,
        2e-6,
        `seeded RGBA ${row}`
      );
    }
    await fixture.run();
    expect(await fixture.read()).toEqual(result);
  } finally {
    fixture.destroy();
  }
});

it('consumes clustering labels in the same graph with indexed or hand-authored neighborhoods', async () => {
  const columns: Columns = {
    positions: [0, 0, 0, 0.25, 0, 0, 2, 0, 0, 2.25, 0, 0, 4, 0, 0],
    scales: Array<number>(15).fill(0.25),
    rotations: Array.from({length: 5}, () => IDENTITY).flat(),
    opacities: Array<number>(5).fill(0.125)
  };
  for (const neighborhoods of ['grid', 'explicit'] as const) {
    const fixture = await makeFixture(columns, {neighborhoods});
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.clusterStatus, neighborhoods).toEqual({
        converged: 1,
        candidateOverflow: 0,
        iterationLimitReached: 0
      });
      expect(result.status, neighborhoods).toEqual(idealStatus(3));
      expect(result.sourceCounts, neighborhoods).toEqual([2, 2, 1]);
      expect(result.outputRows, neighborhoods).toEqual([0, 0, 1, 1, 2]);
      checkNumbers(
        result.positions,
        [0.125, 0, 0, 2.125, 0, 0, 4, 0, 0],
        1e-6,
        `${neighborhoods} centres`
      );
    } finally {
      fixture.destroy();
    }
  }
});

it('resolves minor-axis coupling beside a large principal variance', async () => {
  const columns: Columns = {
    positions: [0, 0, 0, 0, 0, 0],
    scales: [64, 1 / 64, 1 / 512, 64, 1 / 64, 1 / 512],
    rotations: [2, 1, 0, 0, 2, 1, 0, 0],
    opacities: [1 / 8, 1 / 8]
  };
  const fixture = await makeFixture(columns, {groupIds: [7, 7]});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(1));
    expect(result.sourceCounts).toEqual([2]);
    expect(result.rowStatus).toEqual([0]);
    // A stopping threshold based solely on the 64^2 variance treats this coupling as zero.
    const covariance = getCovariance(result, 0);
    checkNumbers(
      [covariance[5], covariance[7]],
      [0.0001153564453125, 0.0001153564453125],
      1e-9,
      'yz coupling'
    );
    checkNumbers(result.opacities, [0.25], 2e-6, 'mass after minor-axis fit');
  } finally {
    fixture.destroy();
  }
});

it('preserves both minor scales beside oblique centre spread', async () => {
  const sourceScale = 1 / 512;
  const fixture = await makeFixture(
    {
      positions: [-16, -16, 0, 16, 16, 0],
      scales: Array<number>(6).fill(sourceScale),
      rotations: [...IDENTITY, ...IDENTITY],
      opacities: [1 / 8, 1 / 8]
    },
    {groupIds: [7, 7]}
  );
  try {
    await fixture.run();
    const result = await fixture.read();
    // Forming a float32 covariance first assigns both xx and xy the value 256 and
    // erases the variance along (1,-1,0), although its scale is exactly representable.
    const majorScale = Math.hypot(Math.sqrt(512), sourceScale);
    expect(result.status).toEqual(idealStatus(1));
    expect(result.sourceCounts).toEqual([2]);
    expect(result.outputRows).toEqual([0, 0]);
    expect(result.rowStatus).toEqual([0]);
    checkNumbers(result.positions, [0, 0, 0], 1e-6, 'oblique group centre');
    checkNumbers(
      result.scales.slice(0, 2),
      [sourceScale, sourceScale],
      5e-8,
      'oblique minor scales'
    );
    checkNumbers(result.scales.slice(2), [majorScale], 2e-5, 'oblique major scale');
    checkNumbers(
      result.opacities,
      [(0.25 * sourceScale) / majorScale],
      2e-9,
      'oblique fitted opacity'
    );
  } finally {
    fixture.destroy();
  }
});

it('anchors the scale decision to positive-mass sources when the first row is transparent', async () => {
  const scale = 2 ** -10;
  const separation = 2 ** -12;
  const columns: Columns = {
    positions: [10000, 0, 0, -separation, 0, 0, separation, 0, 0],
    scales: Array<number>(9).fill(scale),
    rotations: [...IDENTITY, ...IDENTITY, ...IDENTITY],
    opacities: [0, 1 / 8, 1 / 8]
  };
  const fixture = await makeFixture(columns, {groupIds: [7, 7, 7], outputCapacity: 3});
  try {
    fixture.parameters.buffer.write(
      getGPUSplatSimplifyParameterValues({maximumMergedScale: 0.001})
    );
    await fixture.run();
    const split = await fixture.read();
    expect(split.status).toEqual(idealStatus(3));
    expect(split.sourceCounts).toEqual([1, 1, 1]);
    expect(split.outputRows).toEqual([0, 1, 2]);
    expect(split.positions).toEqual(columns.positions);

    fixture.parameters.buffer.write(getGPUSplatSimplifyParameterValues());
    await fixture.run();
    const merged = await fixture.read();
    expect(merged.status).toEqual(idealStatus(1));
    expect(merged.sourceCounts).toEqual([3]);
    expect(merged.outputRows).toEqual([0, 0, 0]);
    checkNumbers(
      merged.scales,
      [scale, scale, Math.hypot(scale, separation)],
      2e-9,
      'positive-source fitted scales'
    );
  } finally {
    fixture.destroy();
  }
});

it('puts antipodal normals on an even bin boundary together and separates distinct bins on one face', async () => {
  const base = {
    positions: [0, 0, 0, 0, 0, 0],
    scales: [0.25, 0.5, 1, 0.25, 0.5, 1],
    opacities: [1 / 8, 1 / 8]
  };
  const cases = [
    {rotations: [1, 0, 0, 1, 1, 0, 0, -1], counts: [2], map: [0, 0]},
    {rotations: [1, 0, 0, 0.75, 1, 0, 0, 1.25], counts: [1, 1], map: [1, 0]}
  ];
  for (const {rotations, counts, map} of cases) {
    // The second pair uses the +y face on both rows, with opposite signs in projected x.
    const fixture = await makeFixture({...base, rotations}, {key: {normalLevels: 2}});
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.status, `quaternions ${rotations}`).toEqual(idealStatus(counts.length));
      expect(result.sourceCounts, `quaternions ${rotations}`).toEqual(counts);
      expect(result.outputRows, `quaternions ${rotations}`).toEqual(map);
    } finally {
      fixture.destroy();
    }
  }
});

it('checks original float32 positions against internal and exclusive upper voxel faces', async () => {
  const voxel = {origin: [-10000, 0, 0], cellSize: 10, dimensions: [1001, 1, 1]} as const;
  const offset = 2 ** -12;
  const cases = [
    {positions: [-offset, 1, 1, offset, 1, 1], counts: [1, 1], map: [0, 1]},
    {
      positions: [10 + offset, 1, 1, 10 - offset, 1, 1, 10 - offset, 1, 1, 10, 1, 1],
      counts: [2, 1, 1],
      map: [1, 0, 0, 2]
    }
  ];
  for (const {positions, counts, map} of cases) {
    const rows = positions.length / 3;
    const fixture = await makeFixture(
      {
        positions,
        scales: Array<number>(3 * rows).fill(1),
        rotations: Array.from({length: rows}, () => IDENTITY).flat(),
        opacities: Array<number>(rows).fill(1 / 8)
      },
      {key: {voxel}}
    );
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.status, `positions ${positions}`).toEqual(idealStatus(counts.length));
      expect(result.sourceCounts, `positions ${positions}`).toEqual(counts);
      expect(result.outputRows, `positions ${positions}`).toEqual(map);
    } finally {
      fixture.destroy();
    }
  }
});

it('quantizes the uploaded float32 colour before rounding can cross a material boundary', async () => {
  const fixture = await makeFixture(
    {
      positions: [0, 0, 0, 0, 0, 0],
      scales: Array<number>(6).fill(1),
      rotations: [...IDENTITY, ...IDENTITY],
      opacities: [1 / 8, 1 / 8],
      colors: [0.7, 0, 0, 1, 0.75, 0, 0, 1]
    },
    {key: {colorLevels: 10}}
  );
  try {
    // The stored red is just below 7/10. An f32 multiply rounds its product with 10 to 7.
    expect(floatBits([0.7])).toEqual([0x3f333333]);
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(2));
    expect(result.sourceCounts).toEqual([1, 1]);
    expect(result.outputRows).toEqual([0, 1]);
    expect(result.colorBits).toEqual(floatBits([0.7, 0, 0, 1, 0.75, 0, 0, 1]));
  } finally {
    fixture.destroy();
  }
});

it('chooses the heaviest semantic source when rounded mass fractions compare equal', async () => {
  const fixture = await makeFixture(
    {
      positions: [0, 0, 0, 0, 0, 0],
      scales: [1, 1, 1, 1 - 2 ** -24, 1, 1 + 2 ** -23],
      rotations: [...IDENTITY, ...IDENTITY],
      opacities: [1 / 8, 1 / 8],
      semanticIds: [11, 22]
    },
    {groupIds: [7, 7]}
  );
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(1));
    expect(result.sourceCounts).toEqual([2]);
    expect(result.semantics, 'the second mass exceeds 0.125 despite the float32 tie').toEqual([22]);
  } finally {
    fixture.destroy();
  }
});

it('blends distinct packed colour words with unequal mass', async () => {
  const fixture = await makeFixture(
    {
      positions: [0, 0, 0, 0, 0, 0],
      scales: Array<number>(6).fill(1),
      rotations: [...IDENTITY, ...IDENTITY],
      opacities: [0.125, 0.375],
      packedColors: [0xff000000, 0xff0000ff]
    },
    {groupIds: [7, 7]}
  );
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(1));
    expect(result.sourceCounts).toEqual([2]);
    expect(result.colorBits, 'red rounds from 191.25 to 191 with full alpha').toEqual([0xff0000bf]);
  } finally {
    fixture.destroy();
  }
});

function addVoxelMerge(fixture: Awaited<ReturnType<typeof makeFixture>>, scene = fixture.scene) {
  const grid = {origin: [-2, -2, -2], cellSize: 4, dimensions: [1, 1, 1]} as const;
  const floats = (length: number) => fixture.view('float32', new Float32Array(length).fill(NaN));
  const integers = () => fixture.view('uint32', new Uint32Array([MISSING]));
  const center = fixture.view('float32x3', new Float32Array(3).fill(NaN));
  const scale = fixture.view('float32x3', new Float32Array(3).fill(NaN));
  const rotation = floats(4);
  const opacity = floats(1);
  const rowStatus = integers();
  const color = scene.colors ? integers() : undefined;
  const status = {
    count: integers(),
    requiredCount: integers(),
    overflow: integers(),
    invalidCount: integers(),
    candidateOverflow: integers(),
    approximation: integers(),
    complete: integers(),
    maskedCount: integers()
  };
  fixture.graph.add(
    new GPUSplatVoxelMerge({
      scene,
      grid,
      outputCapacity: 1,
      output: {
        positions: center.view,
        scales: scale.view,
        rotations: fixture.graph.createDataView(rotation.view.buffer, {
          format: 'float32x4',
          length: 1
        }),
        opacities: opacity.view,
        colors:
          color && fixture.graph.createDataView(color.view.buffer, {format: 'unorm8x4', length: 1}),
        sourceCounts: integers().view,
        rowStatus: rowStatus.view,
        mask: integers().view,
        status: {
          count: status.count.view,
          requiredCount: status.requiredCount.view,
          overflow: status.overflow.view,
          invalidCount: status.invalidCount.view,
          candidateOverflow: status.candidateOverflow.view,
          approximation: status.approximation.view,
          complete: status.complete.view,
          maskedCount: status.maskedCount.view
        }
      }
    })
  );
  return async () => ({
    positions: await readFloats(center.buffer),
    scales: await readFloats(scale.buffer),
    rotations: await readFloats(rotation.buffer),
    opacities: await readFloats(opacity.buffer),
    rowStatus: await readIntegers(rowStatus.buffer),
    colorBits: color && (await readIntegers(color.buffer)),
    status: Object.fromEntries(
      await Promise.all(
        Object.entries(status).map(async ([name, {buffer}]) => [
          name,
          (await readIntegers(buffer))[0]
        ])
      )
    )
  });
}

function unitColumns(x: number[], opacities: number[]): Columns {
  return {
    positions: x.flatMap(value => [value, 0, 0]),
    scales: Array<number>(3 * x.length).fill(1),
    rotations: x.flatMap(() => IDENTITY),
    opacities
  };
}

it('agrees with VoxelMerge on exact saturation across an opacity replay', async () => {
  const fixture = await makeFixture(unitColumns([0, 0], [0.75, 0.25 + 2 ** -25]), {
    groupIds: [7, 7]
  });
  try {
    const readVoxel = addVoxelMerge(fixture);
    for (const excess of [true, false, true]) {
      fixture.inputOpacity.buffer.write(new Float32Array([0.75, 0.25 + (excess ? 2 ** -25 : 0)]));
      await fixture.run();
      const simplified = await fixture.read();
      const merged = await readVoxel();
      const status = {...idealStatus(1), approximation: Number(excess), complete: Number(!excess)};
      expect(simplified.status).toEqual(status);
      expect(simplified.status).toEqual(merged.status);
      expect(simplified.rowStatus).toEqual([
        excess ? GPU_SPLAT_SIMPLIFY_FLAGS.OPACITY_SATURATED : 0
      ]);
      expect(simplified.rowStatus).toEqual(merged.rowStatus);
      expect(simplified.opacities).toEqual([1]);
      expect(simplified.opacities).toEqual(merged.opacities);
      expect(simplified.positions).toEqual(merged.positions);
      expect(simplified.scales).toEqual(merged.scales);
      expect(simplified.rotations).toEqual(merged.rotations);
    }
  } finally {
    fixture.destroy();
  }
});

it('agrees with VoxelMerge on the mean of cancelling offsets', async () => {
  const fixture = await makeFixture(
    unitColumns([0, 1, 2 ** -25, -1], [1 / 8, 1 / 8, 1 / 8, 1 / 8]),
    {
      groupIds: [7, 7, 7, 7]
    }
  );
  try {
    const readVoxel = addVoxelMerge(fixture);
    await fixture.run();
    const simplified = await fixture.read();
    const merged = await readVoxel();
    expect(simplified.positions).toEqual([2 ** -27, 0, 0]);
    expect(simplified.positions).toEqual(merged.positions);
    expect(simplified.status).toEqual(idealStatus(1));
    expect(simplified.status).toEqual(merged.status);
    expect(simplified.rowStatus).toEqual(merged.rowStatus);
    checkNumbers(simplified.scales, merged.scales, 1e-6, 'voxel seam fitted scales');
    checkNumbers(simplified.opacities, merged.opacities, 1e-6, 'voxel seam fitted opacity');
  } finally {
    fixture.destroy();
  }
});

it('propagates real clustering loss when nearest-neighbour capacity drops a bridge', async () => {
  for (const neighborCapacity of [1, 2]) {
    const truncated = neighborCapacity === 1;
    const fixture = await makeFixture(
      unitColumns([0, 1 / 8, 3 / 8, 1 / 2], [1 / 8, 1 / 8, 1 / 8, 1 / 8]),
      {
        neighborhoods: 'grid',
        neighborCapacity,
        linkDistance: 5 / 16
      }
    );
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.labels).toEqual(truncated ? [0, 0, 2, 2] : [0, 0, 0, 0]);
      expect(result.clusterStatus).toEqual({
        converged: 1,
        iterationLimitReached: 0,
        candidateOverflow: Number(truncated)
      });
      expect(result.sourceCounts).toEqual(truncated ? [2, 2] : [4]);
      expect(result.status).toEqual({
        ...idealStatus(truncated ? 2 : 1),
        candidateOverflow: Number(truncated),
        approximation: Number(truncated),
        complete: Number(!truncated)
      });
    } finally {
      fixture.destroy();
    }
  }
});

it('preserves provisional real clustering labels and discloses iteration exhaustion', async () => {
  for (const maximumIterations of [0, 8]) {
    const unfinished = maximumIterations === 0;
    const fixture = await makeFixture(unitColumns([0, 0], [0.25, 0.25]), {
      neighborhoods: 'grid',
      maximumIterations,
      minimumClusterSize: 1,
      outputCapacity: 2
    });
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.labels).toEqual(unfinished ? [0, 1] : [0, 0]);
      expect(result.clusterStatus).toEqual({
        converged: Number(!unfinished),
        iterationLimitReached: Number(unfinished),
        candidateOverflow: 0
      });
      expect(result.opacities).toEqual(unfinished ? [0.25, 0.25] : [0.5]);
      expect(result.status).toEqual({
        ...idealStatus(unfinished ? 2 : 1),
        candidateOverflow: Number(unfinished),
        approximation: Number(unfinished),
        complete: Number(!unfinished)
      });
    } finally {
      fixture.destroy();
    }
  }
});

it('propagates a replayed completeness certificate alongside real clustering labels', async () => {
  const fixture = await makeFixture(unitColumns([0], [1 / 8]), {
    neighborhoods: 'grid',
    minimumClusterSize: 1,
    withGroupCertificate: true
  });
  try {
    for (const complete of [1, 0, 1]) {
      fixture.groupComplete!.buffer.write(Uint32Array.of(complete));
      await fixture.run();
      const result = await fixture.read();
      expect(result.clusterStatus).toEqual({
        converged: 1,
        iterationLimitReached: 0,
        candidateOverflow: 0
      });
      expect(result.labels).toEqual([0]);
      expect(result.outputRows).toEqual([0]);
      expect(result.status).toEqual({
        ...idealStatus(1),
        candidateOverflow: 1 - complete,
        approximation: 1 - complete,
        complete
      });
    }
  } finally {
    fixture.destroy();
  }
});

it('replays the live scene through Frame, Coverage and centre sampling to an empty prefix', async () => {
  const columns = unitColumns([0.5, 1.5], [0.25, 0.25]);
  columns.positions = [0.5, 0.5, 1, 1.5, 0.5, 1];
  columns.scales.fill(0.125);
  columns.mask = [1, 1];
  const fixture = await makeFixture(columns, {groupIds: [0, 1], outputCapacity: 2});
  try {
    const scene = fixture.output;
    const camera = {
      kind: 'orthographic',
      viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
      pixelSize: [1, 1],
      principalPoint: [0, 0],
      near: 0,
      far: 2
    } as const;
    const frame = new GPUSplatFrame({
      scene,
      width: 2,
      height: 1,
      tileSize: 1,
      cameraKind: camera.kind,
      cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
      lowPassVariance: 0,
      output: allocateCoverageFrame(fixture, 2, 1, 1, 2, 4)
    });
    fixture.graph.add(frame);
    const coverage = makeCoverageViews(fixture, 2);
    fixture.graph.add(new GPUSplatCoverage({frame: frame.port, output: coverage.output}));

    const integers = (length: number) =>
      fixture.view('uint32', new Uint32Array(length).fill(MISSING));
    const sampleValidity = integers(2);
    const sampleCount = integers(1);
    fixture.graph.add(
      new GPUSplatToPointCloud({
        scene,
        includeCenters: true,
        samplesPerSplat: 1,
        output: {
          positions: fixture.view('float32x3', new Float32Array(6)).view,
          validity: sampleValidity.view,
          sourceRows: integers(2).view,
          status: {...makeSampleStatus(() => integers(1).view), count: sampleCount.view}
        }
      })
    );

    for (const mask of [
      [1, 1],
      [1, 0],
      [0, 0]
    ]) {
      fixture.inputMask!.buffer.write(new Uint32Array(mask));
      await fixture.run();
      const result = await fixture.read();
      const count = mask[0] + mask[1];
      expect(result.status).toEqual(idealStatus(count, 2 - count));
      expect(result.mask).toEqual(mask);
      expect(await readIntegers(sampleValidity.buffer)).toEqual(mask);
      expect(await readIntegers(sampleCount.buffer)).toEqual([count]);
      expect(await readIntegers(coverage.validity.buffer)).toEqual(mask);
      checkNumbers(
        await readFloats(coverage.opacity.buffer, 12),
        mask.map(value => value / 4),
        2e-6,
        'coverage of live scene'
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('initializes the entire output mask when the input has no rows', async () => {
  const fixture = await makeFixture(unitColumns([], []), {groupIds: [], outputCapacity: 2});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(0));
    expect(result.mask).toEqual([0, 0]);
    expect(result.positionTail).toEqual(Array<number>(6).fill(NaN));
  } finally {
    fixture.destroy();
  }
});

it('rewrites stale centres as NaN before a real neighborhood search', async () => {
  const columns = unitColumns([0, 1, 0.5], [1 / 8, 1 / 8, 1 / 8]);
  columns.mask = [1, 1, 1];
  const fixture = await makeFixture(columns, {groupIds: [0, 1, 2]});
  try {
    const indices = fixture.view('uint32', new Uint32Array(3).fill(MISSING));
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: fixture.output.positions,
        radius: 1.1,
        capacity: 1,
        grid: {origin: [-1, -1, -1], dimensions: [4, 2, 2], cellSize: 1},
        output: {
          indices: indices.view,
          counts: fixture.view('uint32', new Uint32Array(3)).view,
          squaredDistances: fixture.view('float32', new Float32Array(3)).view
        }
      })
    );
    await fixture.run();
    expect((await readIntegers(indices.buffer)).slice(0, 2)).toEqual([2, 2]);
    fixture.inputMask!.buffer.write(Uint32Array.of(1, 1, 0));
    await fixture.run();
    const result = await fixture.read();
    expect(result.positions).toEqual([0, 0, 0, 1, 0, 0]);
    expect(result.mask).toEqual([1, 1, 0]);
    expect(result.positionTail).toEqual([NaN, NaN, NaN]);
    expect(await readIntegers(indices.buffer)).toEqual([1, 0, MISSING]);
  } finally {
    fixture.destroy();
  }
});

it('separates opposite signed plane coordinates on the same cube face', async () => {
  const columns = unitColumns([0, 0], [1 / 8, 1 / 8]);
  columns.scales = [1, 2, 3, 1, 2, 3];
  columns.rotations = [1, 0, 0, 2 ** -28, 1, 0, 0, -(2 ** -28)];
  const fixture = await makeFixture(columns, {key: {normalLevels: 2}});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(2));
    expect(result.sourceCounts).toEqual([1, 1]);
    expect(result.outputRows).toEqual([1, 0]);
    expect(result.rotationBits).toEqual(
      floatBits([...columns.rotations.slice(4), ...columns.rotations.slice(0, 4)])
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  {scales: [1, 2, 2], rotations: [3, 0, 0, 1, 3, 15, 5, 1], axis: '[0.8,0.6,0]'},
  {scales: [2, 1, 2], rotations: [1, 3, 5, 15, 1, 3, -5, -15], axis: '[0,-0.8,0.6]'},
  {scales: [1, 2, 2], rotations: [10, 8, 12, 15, 14, 4, 6, 21], axis: '[-5/13,12/13,0]'},
  {scales: [1, 2, 2], rotations: [12, 15, 10, 8, 6, 21, 14, 4], axis: '[5/13,12/13,0]'}
])('keeps identical shortest axes $axis together at the central bin', async ({
  scales,
  rotations
}) => {
  const columns = unitColumns([0, 0], [1 / 8, 1 / 8]);
  columns.scales = [...scales, ...scales];
  columns.rotations = rotations;
  const fixture = await makeFixture(columns, {key: {normalLevels: 2}, outputCapacity: 2});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(1));
    expect(result.sourceCounts).toEqual([2]);
    expect(result.outputRows).toEqual([0, 0]);
  } finally {
    fixture.destroy();
  }
});

it('uses original rotation words to separate nearly tied normal cube faces', async () => {
  const columns = unitColumns([0, 0], [0.25, 0.25]);
  columns.scales = [2, 1, 3, 2, 1, 3];
  columns.rotations = [2 ** -31, 2, 1, 1, -(2 ** -31), 2, 1, 1];
  const fixture = await makeFixture(columns, {key: {normalLevels: 1}});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(2));
    expect(result.sourceCounts).toEqual([1, 1]);
    expect(result.outputRows).toEqual([1, 0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {quaternion: [1, 5, 5, 7], axis: 2, normal: [0.8, 0.6, 0]},
  {quaternion: [1, 7, 5, 5], axis: 0, normal: [0, 0.8, 0.6]}
])('keeps an exact-zero normal component on the same face for $quaternion and its antipode', async ({
  quaternion,
  axis,
  normal
}) => {
  const [scalar, first, second, third] = quaternion;
  const scales = [2, 2, 2];
  const thin = 2 ** -14;
  scales[axis] = thin;
  const columns = unitColumns([0, 0], [0.125, 0.125]);
  columns.scales = [...scales, ...scales];
  // A local half-turn about Y reverses the shortest axis and preserves the covariance.
  columns.rotations = [...quaternion, -second, -third, scalar, first];
  const fixture = await makeFixture(columns, {key: {normalLevels: 2}});
  try {
    await fixture.run();
    const result = await fixture.read();
    expect(result.status).toEqual(idealStatus(1));
    expect(result.outputRows).toEqual([0, 0]);
    const expected = normal.flatMap((value, row) =>
      normal.map(
        (component, column) => (row === column ? 4 : 0) + (thin * thin - 4) * value * component
      )
    );
    // The published quaternion and singular vectors accumulate a few dozen float32 operations.
    checkNumbers(getCovariance(result, 0), expected, 2e-5, 'covariance for exact-zero diagonal');
    checkNumbers(result.scales.slice(0, 1), [thin], 2e-7, 'minor scale');
  } finally {
    fixture.destroy();
  }
});

it('counts invalid scene rows after masking and accepts finite scales whose squares overflow', async () => {
  const columns = unitColumns([0, 0, 1], [1, 1 / 8, 1 / 8]);
  columns.scales = [0, 1, 1, 2 ** 64, 2, 1, 2 ** 64, 2, 1];
  columns.mask = [0, 1, 1];
  const fixture = await makeFixture(columns, {groupIds: [3, MISSING, MISSING]});
  try {
    await fixture.run();
    expect((await fixture.read()).status).toEqual(idealStatus(2, 1));
    fixture.inputMask!.buffer.write(new Uint32Array([1, 1, 1]));
    await fixture.run();
    expect((await fixture.read()).status).toEqual({...idealStatus(2), invalidCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('uploads literal minimum scales as data and fits the requested floor', async () => {
  for (const minimumScale of [0.125, 0.25]) {
    const columns = unitColumns([0, 0], [1 / 8, 1 / 8]);
    columns.scales.fill(1 / 16);
    const fixture = await makeFixture(columns, {groupIds: [1, 1], minimumScale});
    try {
      await fixture.run();
      const result = await fixture.read();
      expect(result.scales).toEqual(Array<number>(3).fill(minimumScale));
      expect(result.rowStatus).toEqual([GPU_SPLAT_SIMPLIFY_FLAGS.SCALE_FLOORED]);
      expect(result.status).toEqual({...idealStatus(1), approximation: 1, complete: 0});
    } finally {
      fixture.destroy();
    }
  }
});

it('passes the packed red scene directly to VoxelMerge', async () => {
  const columns = unitColumns([0], [1 / 8]);
  columns.packedColors = [0xff0000ff];
  const fixture = await makeFixture(columns, {groupIds: [MISSING], outputCapacity: 2});
  try {
    const readVoxel = addVoxelMerge(fixture, fixture.output);
    await fixture.run();
    const simplified = await fixture.read();
    const merged = await readVoxel();
    expect(simplified.colorBits).toEqual([0xff0000ff]);
    expect(merged.colorBits).toEqual(simplified.colorBits);
    expect(merged.status).toEqual(idealStatus(1, 1));
  } finally {
    fixture.destroy();
  }
});
