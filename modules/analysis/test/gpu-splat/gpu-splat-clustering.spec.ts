// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {GPUPointCloudNeighborhoods} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  GPUSplatClustering,
  GPUSplatOverlap,
  GPU_SPLAT_CLUSTERING_NOISE_LABEL,
  GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH,
  getGPUSplatClusteringParameterValues,
  type GPUSplatNeighborsPort,
  type GPUSplatClusteringProps,
  type GPUSplatClusteringStatus,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import overlapFixture from './gpu-splat-clustering-overlap-fixture.json';
import {makeClusteringStatus} from './gpu-splat-clustering-test-utils';
import type {SplatReferenceScene} from './reference/splat-reference';

const NOISE = GPU_SPLAT_CLUSTERING_NOISE_LABEL;
const POISON = 0xcafebabe;
type Fixture = ReturnType<typeof makeSpatialFixture>;
type Position = readonly [number, number, number];
type RunSettings = Omit<GPUSplatClusteringProps, 'scene' | 'neighbors' | 'output'>;

async function getDevice(): Promise<Device> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  return device;
}

function uploadScene(
  fixture: Fixture,
  positions: readonly Position[],
  columns: Partial<Omit<SplatReferenceScene, 'positions'>> & {packedColors?: Uint32Array} = {}
) {
  const rowCount = positions.length;
  const scaleUpload = fixture.view(
    'float32x3',
    new Float32Array(columns.scales ?? new Float32Array(3 * rowCount).fill(1))
  );
  const rotationWords = fixture.view(
    'float32',
    rowCount === 0
      ? new Float32Array(4)
      : new Float32Array(
          columns.rotations ?? Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat()
        ),
    16
  );
  const rotations = fixture.graph.createDataView(rotationWords.view.buffer, {
    format: 'float32x4',
    length: rowCount,
    byteOffset: 16
  });
  const mask = columns.mask && fixture.view('uint32', new Uint32Array(columns.mask));
  const semanticIds =
    columns.semanticIds && fixture.view('uint32', new Uint32Array(columns.semanticIds));
  const packedColors = columns.packedColors && fixture.view('uint32', columns.packedColors, 4);
  const floatColors =
    columns.colors &&
    fixture.view(
      'float32',
      rowCount === 0 ? new Float32Array(4) : new Float32Array(columns.colors),
      16
    );
  const colors = packedColors
    ? fixture.graph.createDataView(packedColors.view.buffer, {
        format: 'unorm8x4',
        length: rowCount,
        byteOffset: 4
      })
    : floatColors &&
      fixture.graph.createDataView(floatColors.view.buffer, {
        format: 'float32x4',
        length: rowCount,
        byteOffset: 16
      });
  const positionUpload = fixture.view('float32x3', new Float32Array(positions.flat()));
  const scene: GPUSplatScene = {
    positions: positionUpload.view,
    scales: scaleUpload.view,
    rotations,
    opacities: fixture.view(
      'float32',
      new Float32Array(columns.opacities ?? new Float32Array(rowCount).fill(1))
    ).view,
    colors,
    semanticIds: semanticIds?.view,
    mask: mask?.view
  };
  return {
    scene,
    positionBuffer: positionUpload.buffer,
    scaleBuffer: scaleUpload.buffer,
    maskBuffer: mask?.buffer
  };
}

function declareClustering(
  fixture: Fixture,
  scene: GPUSplatScene,
  neighbors: GPUSplatNeighborsPort,
  settings: RunSettings = {}
) {
  const rowCount = scene.positions.length;
  const labels = fixture.view('uint32', new Uint32Array(rowCount).fill(POISON), 16);
  const clusterSizes = fixture.view('uint32', new Uint32Array(rowCount).fill(POISON));
  const compactLabels = fixture.view('uint32', new Uint32Array(rowCount).fill(POISON));
  const rowStatus = fixture.view('uint32', new Uint32Array(rowCount).fill(POISON));
  const scalarUploads: ReturnType<Fixture['view']>[] = [];
  const status = makeClusteringStatus(() => {
    const upload = fixture.view('uint32', new Uint32Array([POISON]));
    scalarUploads.push(upload);
    return upload.view;
  });
  fixture.graph.add(
    new GPUSplatClustering({
      scene,
      neighbors,
      ...settings,
      output: {
        labels: labels.view,
        clusterSizes: clusterSizes.view,
        compactLabels: compactLabels.view,
        rowStatus: rowStatus.view,
        status
      }
    })
  );
  return async () => {
    const scalarNames = Object.keys(status) as (keyof GPUSplatClusteringStatus)[];
    const words = await Promise.all(
      scalarUploads.map(async upload => (await readIntegers(upload.buffer))[0])
    );
    return {
      labels: (await readIntegers(labels.buffer, 16)).slice(0, rowCount),
      clusterSizes: (await readIntegers(clusterSizes.buffer)).slice(0, rowCount),
      compactLabels: (await readIntegers(compactLabels.buffer)).slice(0, rowCount),
      rowStatus: (await readIntegers(rowStatus.buffer)).slice(0, rowCount),
      status: Object.fromEntries(scalarNames.map((name, index) => [name, words[index]]))
    };
  };
}

function addGridNeighbors(
  fixture: Fixture,
  scene: GPUSplatScene,
  radius: number,
  capacity: number
) {
  const rowCount = scene.positions.length;
  const indices = fixture.view('uint32', new Uint32Array(rowCount * capacity));
  const counts = fixture.view('uint32', new Uint32Array(rowCount));
  const squaredDistances = fixture.view('float32', new Float32Array(rowCount * capacity));
  fixture.graph.add(
    new GPUPointCloudNeighborhoods({
      id: `clustering-neighbors-radius-${radius}`,
      positions: scene.positions,
      radius,
      capacity,
      grid: {origin: [-2, -2, -2], cellSize: 1, dimensions: [24, 6, 6]},
      output: {indices: indices.view, counts: counts.view, squaredDistances: squaredDistances.view}
    })
  );
  return {
    port: {
      indices: indices.view,
      counts: counts.view,
      squaredDistances: squaredDistances.view,
      capacity
    },
    async read() {
      return {
        indices: await readIntegers(indices.buffer),
        counts: await readIntegers(counts.buffer)
      };
    }
  };
}

function uploadLists(fixture: Fixture, indices: number[], counts: number[], capacity = 1) {
  const countUpload = fixture.view('uint32', new Uint32Array(counts));
  return {
    port: {
      indices: fixture.view('uint32', new Uint32Array(indices), 16).view,
      counts: countUpload.view,
      capacity
    },
    counts: countUpload.buffer
  };
}

function expectFinished(
  words: Awaited<ReturnType<ReturnType<typeof declareClustering>>>['status'],
  clusterCount: number,
  label: string
) {
  expect(words, `${label}: ${JSON.stringify(words)}`).toMatchObject({
    clusterCount,
    converged: 1,
    iterationLimitReached: 0,
    invalidCount: 0,
    candidateOverflow: 0
  });
}

it('connects two 3D lattices only through the bridge, and ignores alpha in the RGB rule', async () => {
  const device = await getDevice();
  for (const withBridge of [false, true]) {
    const fixture = makeSpatialFixture(device);
    try {
      const positions: Position[] = [];
      for (const start of [0, 5]) {
        for (const horizontal of [0, 1]) {
          for (const vertical of [0, 1]) {
            for (const depth of [0, 1]) positions.push([start + horizontal, vertical, depth]);
          }
        }
      }
      if (withBridge) positions.push([2, 0, 0], [3, 0, 0], [4, 0, 0]);
      const {scene} = uploadScene(fixture, positions, {
        packedColors: Uint32Array.from(positions, (_, row) =>
          row >= 8 && row < 16 ? 0xffff0000 : row < 8 ? 0xff0000ff : 0x000000ff
        )
      });
      const neighbors = addGridNeighbors(fixture, scene, 1.01, 8);
      const unfiltered = declareClustering(fixture, scene, neighbors.port, {
        id: 'lattice-distance',
        linkDistance: 1
      });
      const filtered =
        withBridge &&
        declareClustering(fixture, scene, neighbors.port, {
          id: 'lattice-color',
          linkDistance: 1,
          useColor: true,
          maximumColorDistance: 0
        });
      await fixture.run();
      const result = await unfiltered();
      const splitLabels = [...new Array(8).fill(0), ...new Array(8).fill(8)];
      // Unit axis edges join each cube internally. The three unit-spaced bridge vertices
      // touch each cube. An edge-wise labeler without transitive components fails this case.
      expect(result.labels, `lattice with bridge=${withBridge}`).toEqual(
        withBridge ? new Array(19).fill(0) : splitLabels
      );
      expect(result.clusterSizes, 'distance-only lattice sizes').toEqual(
        new Array(positions.length).fill(withBridge ? 19 : 8)
      );
      expectFinished(result.status, withBridge ? 1 : 2, 'distance-only lattice');
      if (filtered) {
        const color = await filtered();
        // RGB equality keeps the red bridge with the first cube despite its different alpha.
        expect(
          color.labels,
          'red bridge retains label zero and blue cube retains label eight'
        ).toEqual([...splitLabels, 0, 0, 0]);
        expect(color.clusterSizes, 'first cube plus three red bridge rows').toEqual([
          ...new Array(8).fill(11),
          ...new Array(8).fill(8),
          11,
          11,
          11
        ]);
        expect(
          color.compactLabels,
          'canonical labels zero and eight compact to zero and one'
        ).toEqual([...new Array(8).fill(0), ...new Array(8).fill(1), 0, 0, 0]);
        expectFinished(color.status, 2, 'color-filtered lattice');
      }
    } finally {
      fixture.destroy();
    }
  }
});

it('jumps across a one-sided chain, publishes partial groups, and rewrites on parameter replay', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  const parameters = new GPUParameterBuffer(fixture.graph.device, {
    id: 'chain-parameters',
    format: 'float32',
    length: GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH,
    values: getGPUSplatClusteringParameterValues({linkDistance: 1})
  });
  try {
    const rowCount = 65;
    const positions: Position[] = Array.from({length: rowCount}, (_, row) => [row, 0, 0]);
    const {scene} = uploadScene(fixture, positions);
    // Edges are present only from lower to higher row. A directed pull cannot move label zero.
    const {port, counts} = uploadLists(
      fixture,
      positions.map((_, row) => row + 1),
      positions.map((_, row) => (row === 0 ? 2 : row === rowCount - 1 ? 0 : 1))
    );
    const parameterView = parameters.importToGraph(fixture.graph);
    const short = declareClustering(fixture, scene, port, {
      id: 'chain-short',
      parameters: parameterView,
      maximumIterations: 2
    });
    const full = declareClustering(fixture, scene, port, {
      id: 'chain-full',
      parameters: parameterView,
      maximumIterations: 12
    });
    const zero = declareClustering(fixture, scene, port, {
      id: 'chain-zero',
      parameters: parameterView,
      maximumIterations: 0
    });
    await fixture.run();
    const bounded = await short();
    expect(bounded.status, `two chain rounds: ${JSON.stringify(bounded.status)}`).toEqual({
      clusterCount: 63,
      iterationCount: 2,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 0,
      candidateOverflow: 1
    });
    expect(bounded.labels, 'after two rounds the label can travel back two rows').toEqual(
      positions.map((_, row) => Math.max(0, row - 2))
    );
    expect(
      bounded.clusterSizes,
      'partial population uses current label rather than root membership'
    ).toEqual([3, 3, 3, ...new Array(62).fill(1)]);
    const initial = await zero();
    expect(initial.labels, 'zero rounds publish initial labels').toEqual(
      positions.map((_, row) => row)
    );
    expect(initial.status).toMatchObject({
      clusterCount: 65,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1
    });

    const complete = await full();
    expect(complete.labels, 'every chain row reaches smallest index zero').toEqual(
      new Array(rowCount).fill(0)
    );
    expect(complete.clusterSizes, 'one 65-row component').toEqual(
      new Array(rowCount).fill(rowCount)
    );
    expect(complete.status, `chain fixed point: ${JSON.stringify(complete.status)}`).toEqual({
      clusterCount: 1,
      iterationCount: 8,
      converged: 1,
      iterationLimitReached: 0,
      invalidCount: 0,
      candidateOverflow: 1
    });
    expect(complete.rowStatus, 'row zero has a truncated list').toEqual([
      4,
      ...new Array(64).fill(0)
    ]);

    counts.write(Uint32Array.from(positions, (_, row) => Number(row < rowCount - 1)));
    parameters.write(
      getGPUSplatClusteringParameterValues({linkDistance: 0.5, minimumClusterSize: 2})
    );
    await fixture.run();
    for (const [name, result] of [
      ['short', await short()],
      ['full', await full()]
    ] as const) {
      expect(result.labels, `${name} replay: every singleton becomes noise`).toEqual(
        new Array(rowCount).fill(NOISE)
      );
      expect(result.compactLabels, `${name} replay replaces compact IDs`).toEqual(result.labels);
      expect(result.clusterSizes, `${name} replay zeroes all sizes`).toEqual(
        new Array(rowCount).fill(0)
      );
      expect(result.rowStatus, `${name} replay clears truncation flag`).toEqual(
        new Array(rowCount).fill(0)
      );
      expect(result.status, `${name} replay: ${JSON.stringify(result.status)}`).toEqual({
        clusterCount: 0,
        iterationCount: 1,
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: 0,
        candidateOverflow: 0
      });
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('converges in logarithmic rounds on both numberings of the same one-sided chain', async () => {
  const device = await getDevice();
  const rowCount = 66;
  const ascending = Array.from({length: rowCount}, (_, row) => row);
  const reversedTail = [0, ...ascending.slice(1).reverse()];
  for (const order of [ascending, reversedTail]) {
    const fixture = makeSpatialFixture(device);
    try {
      const positions: Position[] = new Array(rowCount);
      const indices = new Array<number>(rowCount).fill(NOISE);
      const counts = new Array<number>(rowCount).fill(0);
      for (const [position, row] of order.entries()) {
        positions[row] = [position, 0, 0];
        if (position + 1 < rowCount) {
          indices[row] = order[position + 1];
          counts[row] = 1;
        }
      }
      const {scene} = uploadScene(fixture, positions);
      const {port} = uploadLists(fixture, indices, counts);
      const read = declareClustering(fixture, scene, port, {
        linkDistance: 1,
        maximumIterations: 64
      });
      await fixture.run();
      const result = await read();
      // Updating only edge endpoints stalls at the local minimum in the reversed tail.
      const message = `chain starting [${order.slice(0, 4)}], status ${JSON.stringify(result.status)}`;
      expect(result.labels, message).toEqual(new Array(rowCount).fill(0));
      expectFinished(result.status, 1, message);
      expect(result.status['iterationCount'], message).toBeLessThanOrEqual(
        Math.ceil(Math.log2(rowCount)) + 2
      );
    } finally {
      fixture.destroy();
    }
  }
});

it('propagates outside-grid query status and clears it when positions move inside on replay', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene, positionBuffer} = uploadScene(fixture, [
      [10, 0.5, 0.5],
      [10.5, 0.5, 0.5]
    ]);
    const indices = fixture.view('uint32', new Uint32Array(2));
    const counts = fixture.view('uint32', new Uint32Array(2));
    const squaredDistances = fixture.view('float32', new Float32Array(2));
    const status = fixture.view('uint32', new Uint32Array(2));
    const neighborhoodOutput = {
      indices: indices.view,
      counts: counts.view,
      squaredDistances: squaredDistances.view,
      status: status.view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 1,
        capacity: 1,
        grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]},
        output: neighborhoodOutput
      })
    );
    const read = declareClustering(fixture, scene, {...neighborhoodOutput, capacity: 1});
    await fixture.run();
    expect(await readIntegers(counts.buffer), 'outside-grid candidate counts').toEqual([0, 0]);
    expect(await readIntegers(status.buffer), 'outside-grid producer status').toEqual([1, 1]);
    const outside = await read();
    expect(outside.labels, 'outside-grid rows have no retained links').toEqual([0, 1]);
    expect(outside.rowStatus, 'incomplete lists do not invalidate either splat').toEqual([8, 8]);
    expect(
      outside.status,
      `outside-grid diagnostics ${JSON.stringify(outside.status)}`
    ).toMatchObject({
      clusterCount: 2,
      converged: 1,
      invalidCount: 0,
      candidateOverflow: 1
    });

    positionBuffer.write(new Float32Array([0.25, 0.5, 0.5, 0.75, 0.5, 0.5]));
    await fixture.run();
    expect(await readIntegers(counts.buffer), 'inside-grid candidate counts').toEqual([1, 1]);
    expect(await readIntegers(status.buffer), 'inside-grid producer status').toEqual([0, 0]);
    const inside = await read();
    expect(inside.labels, 'inside-grid rows receive their mutual link').toEqual([0, 0]);
    expect(inside.rowStatus, 'producer loss clears on replay').toEqual([0, 0]);
    expectFinished(inside.status, 1, 'inside-grid replay');
  } finally {
    fixture.destroy();
  }
});

it('preserves certified-support loss at zero candidates through the shared neighborhood port', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene} = uploadScene(fixture, [[0.25, 0.5, 0.5]]);
    const counts = fixture.view('uint32', new Uint32Array([POISON]));
    const status = fixture.view('uint32', new Uint32Array([POISON]));
    const capacity = 1;
    const output = {
      indices: fixture.view('uint32', new Uint32Array([POISON])).view,
      squaredDistances: fixture.view('float32', new Float32Array([NaN])).view,
      counts: counts.view,
      status: status.view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 0.5,
        capacity,
        supportBounds: {minimum: [0, 0, 0], maximum: [1, 1, 1]},
        output
      })
    );
    const neighbors: GPUSplatNeighborsPort = {...output, capacity, status: output.status};
    const read = declareClustering(fixture, scene, neighbors);
    await fixture.run();
    expect(await readIntegers(counts.buffer), 'producer found no other supplied rows').toEqual([0]);
    expect(await readIntegers(status.buffer), 'search reaches past the certified extent').toEqual([
      4
    ]);
    const result = await read();
    expect(result.labels).toEqual([0]);
    expect(result.rowStatus, 'unsupported support is incomplete without truncation').toEqual([8]);
    expect(result.status).toMatchObject({clusterCount: 1, invalidCount: 0, candidateOverflow: 1});
  } finally {
    fixture.destroy();
  }
});

it('keeps the same partition when only the producer radius crosses a rounded link cutoff', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene, positionBuffer} = uploadScene(
      fixture,
      [
        [0, 0, 0],
        [Math.fround(0.6), Math.fround(0.8), 0]
      ],
      {scales: new Float32Array(6).fill(0.5)}
    );
    const narrow = addGridNeighbors(fixture, scene, 1, 1);
    const wide = addGridNeighbors(fixture, scene, 2, 1);
    const partitions = (['absolute', 'scale-aware'] as const).flatMap(distanceMode =>
      Object.entries({narrow, wide}).map(([search, {port}]) => ({
        label: `${distanceMode} ${search} search`,
        read: declareClustering(fixture, scene, port, {
          id: `${distanceMode}-${search}-link-cutoff`,
          distanceMode,
          linkDistance: 1,
          linkSigma: 1
        })
      }))
    );
    await fixture.run();
    expect((await narrow.read()).counts, 'the exact distance is 1.000000023841858').toEqual([0, 0]);
    expect((await wide.read()).counts, 'widening the search offers the pair to clustering').toEqual(
      [1, 1]
    );
    for (const {label, read} of partitions) {
      const result = await read();
      expect(result.labels, `${label}: a rounded length of one must not admit this link`).toEqual([
        0, 1
      ]);
      expectFinished(result.status, 2, `${label}: above the inclusive cutoff`);
    }

    positionBuffer.write(new Float32Array([0, 0, 0, 1, 0, 0]));
    await fixture.run();
    for (const {label, read} of partitions) {
      const result = await read();
      expect(result.labels, `${label}: exactly equal distances are included after replay`).toEqual([
        0, 0
      ]);
      expectFinished(result.status, 1, `${label}: at the inclusive cutoff`);
    }
  } finally {
    fixture.destroy();
  }
});

it('counts only unmasked invalid scene rows and keeps a valid large scale', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene, maskBuffer} = uploadScene(
      fixture,
      [
        [0, 0, 0],
        [1, 0, 0]
      ],
      {
        scales: [0, 1, 1, 2 ** 64, 2, 1],
        mask: [0, 1]
      }
    );
    const {port} = addGridNeighbors(fixture, scene, 1, 1);
    const read = declareClustering(fixture, scene, port);
    await fixture.run();
    const initial = await read();
    expect(initial.rowStatus).toEqual([2, 0]);
    expect(initial.labels).toEqual([NOISE, 1]);
    expectFinished(initial.status, 1, 'masked zero scale and valid unsquared large scale');

    maskBuffer!.write(new Uint32Array([1, 1]));
    await fixture.run();
    const unmasked = await read();
    expect(unmasked.rowStatus).toEqual([1, 0]);
    expect(unmasked.labels).toEqual([NOISE, 1]);
    expect(unmasked.status).toMatchObject({clusterCount: 1, invalidCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('publishes tentative singleton groups and convergence evidence at zero iterations', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene} = uploadScene(fixture, [
      [0, 0, 0],
      [0.5, 0, 0]
    ]);
    const neighbors = addGridNeighbors(fixture, scene, 1, 1);
    const read = declareClustering(fixture, scene, neighbors.port, {maximumIterations: 0});
    await fixture.run();
    expect((await neighbors.read()).counts).toEqual([1, 1]);
    const result = await read();
    expect(result.labels).toEqual([0, 1]);
    expect(result.status).toEqual({
      clusterCount: 2,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      invalidCount: 0,
      candidateOverflow: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('filters three-row debris, ignores malformed neighbors, and clears invalid and masked flags on replay', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const positions: Position[] = [0, 1, 2, 3, 20, 21, 22, 40, 41].map(horizontal => [
      horizontal,
      0,
      0
    ]);
    const scales = new Float32Array(positions.length * 3).fill(1);
    scales[7 * 3] = NaN;
    scales[8 * 3] = 0;
    const {scene, scaleBuffer, maskBuffer} = uploadScene(fixture, positions, {
      scales,
      mask: [1, 1, 1, 1, 1, 1, 1, 1, 0]
    });
    const {port, counts} = uploadLists(
      fixture,
      [1, 0, 2, 400, 3, NOISE, 2, 0, 5, 4, 6, 7, 8, 0, 8, 0, 7, 0],
      [2, 2, 2, 1, 2, 2, 1, 3, 3],
      2
    );
    const read = declareClustering(fixture, scene, port, {minimumClusterSize: 4});
    await fixture.run();
    const first = await read();
    expect(first.labels, 'three-row debris and both excluded rows are noise').toEqual([
      0,
      0,
      0,
      0,
      NOISE,
      NOISE,
      NOISE,
      NOISE,
      NOISE
    ]);
    expect(first.clusterSizes, 'noise size is always zero').toEqual([4, 4, 4, 4, 0, 0, 0, 0, 0]);
    expect(first.rowStatus, 'truncation combines with invalid or masked').toEqual([
      0, 0, 0, 0, 0, 0, 0, 5, 6
    ]);
    expect(first.status).toMatchObject({
      clusterCount: 1,
      converged: 1,
      invalidCount: 1,
      candidateOverflow: 1
    });
    scaleBuffer.write(new Float32Array(scales.length).fill(1));
    maskBuffer!.write(new Uint32Array(positions.length).fill(1));
    counts.write(new Uint32Array([2, 2, 2, 1, 2, 2, 1, 2, 2]));
    await fixture.run();
    const replay = await read();
    expect(replay.rowStatus, 'repaired and unmasked rows clear status').toEqual(
      new Array(9).fill(0)
    );
    expectFinished(replay.status, 1, 'repaired rows are still below minimum cluster size');
  } finally {
    fixture.destroy();
  }
});

function addOverlapOutput(
  fixture: Fixture,
  scene: GPUSplatScene,
  neighbors: GPUSplatNeighborsPort
) {
  const rowCount = scene.positions.length;
  const coefficients = fixture.view(
    'float32',
    new Float32Array(rowCount * neighbors.capacity).fill(NaN),
    16
  );
  const floats = () => fixture.view('float32', new Float32Array(rowCount)).view;
  const integers = (length = rowCount) => fixture.view('uint32', new Uint32Array(length)).view;
  fixture.graph.add(
    new GPUSplatOverlap({
      scene,
      neighbors,
      output: {
        overlaps: coefficients.view,
        maximumOverlaps: floats(),
        maximumOverlapRows: integers(),
        overlapSums: floats(),
        overlapCounts: integers(),
        rowStatus: integers(),
        status: {candidateOverflow: integers(1), invalidCount: integers(1)}
      }
    })
  );
  return coefficients;
}

it('keeps unresolved overlap links at cutoff zero and reports loss on both routes', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  const parameters = new GPUParameterBuffer(fixture.graph.device, {
    id: 'unresolved-overlap-cutoff',
    format: 'float32',
    length: GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH
  });
  const writeCutoff = (minimumOverlap: number) =>
    parameters.write(getGPUSplatClusteringParameterValues({linkDistance: 65536, minimumOverlap}));
  try {
    const {scene, scaleBuffer} = uploadScene(
      fixture,
      [
        [0, 0, 0],
        [32768, 0, 0]
      ],
      {
        scales: [65536, 2 ** -16, 2 ** -16, 65536, 2 ** -16, 2 ** -16]
      }
    );
    const counts = fixture.view('uint32', new Uint32Array(2));
    const producerStatus = fixture.view('uint32', new Uint32Array(2));
    const capacity = 1;
    const output = {
      indices: fixture.view('uint32', new Uint32Array(2)).view,
      counts: counts.view,
      status: producerStatus.view,
      squaredDistances: fixture.view('float32', new Float32Array(2)).view
    };
    fixture.graph.add(
      new GPUPointCloudNeighborhoods({
        positions: scene.positions,
        radius: 65536,
        capacity,
        output
      })
    );
    const port: GPUSplatNeighborsPort = {...output, capacity};
    const coefficients = addOverlapOutput(fixture, scene, port);
    const settings: RunSettings = {
      useOverlap: true,
      parameters: parameters.importToGraph(fixture.graph)
    };
    const inline = declareClustering(fixture, scene, port, {...settings, id: 'unresolved-inline'});
    const supplied = declareClustering(fixture, scene, port, {
      ...settings,
      id: 'unresolved-supplied',
      overlaps: coefficients.view
    });

    writeCutoff(0);
    await fixture.run();
    expect(await readIntegers(counts.buffer)).toEqual([1, 1]);
    expect(await readIntegers(producerStatus.buffer)).toEqual([0, 0]);
    // The scaled determinant is below the minimum normal float32. The coefficient is
    // exp(-1/32), so its nonnegativity already settles the decision at cutoff zero.
    expect(await readFloats(coefficients.buffer, 16)).toEqual([NaN, NaN]);
    for (const read of [inline, supplied]) {
      const result = await read();
      expect(result.labels).toEqual([0, 0]);
      expect(result.rowStatus).toEqual([0, 0]);
      expect(result.status).toMatchObject({clusterCount: 1, candidateOverflow: 1, invalidCount: 0});
    }

    writeCutoff(0.5);
    await fixture.run();
    for (const read of [inline, supplied]) {
      const result = await read();
      expect(result.labels).toEqual([0, 1]);
      expect(result.rowStatus).toEqual([0, 0]);
      expect(result.status).toMatchObject({clusterCount: 2, candidateOverflow: 1, invalidCount: 0});
    }

    scaleBuffer.write(Float32Array.of(65536, 1, 1, 65536, 1, 1));
    await fixture.run();
    for (const read of [inline, supplied]) {
      const result = await read();
      expect(result.labels).toEqual([0, 0]);
      expectFinished(result.status, 1, 'resolvable overlap on replay');
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('applies scale-aware distance, overlap, class equality and unoriented normals to one-sided pairs', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const positions: Position[] = overlapFixture.flatMap(({separation}, pair) => [
      [pair * 4, 0, 0] as const,
      [pair * 4 + separation, 0, 0] as const
    ]);
    const {scene} = uploadScene(fixture, positions, {
      scales: overlapFixture.flatMap(({scale}) => [...scale, ...scale]),
      rotations: overlapFixture.flatMap(({rotation}) => [1, 0, 0, 0, ...rotation]),
      semanticIds: overlapFixture.flatMap(({classes}) => classes)
    });
    const {port} = uploadLists(
      fixture,
      positions.map((_, row) => row ^ 1),
      positions.map((_, row) => Number(row % 2 === 0))
    );
    const coefficients = addOverlapOutput(fixture, scene, port);
    const settings: RunSettings = {
      distanceMode: 'scale-aware',
      linkSigma: 0.26,
      useOverlap: true,
      minimumOverlap: 0.5,
      useNormals: true,
      maximumNormalAngleDegrees: 30,
      useSemanticIds: true
    };
    const inline = declareClustering(fixture, scene, port, {...settings, id: 'inline-overlap'});
    const supplied = declareClustering(fixture, scene, port, {
      ...settings,
      id: 'supplied-overlap',
      overlaps: coefficients.view
    });
    await fixture.run();
    const gpuCoefficients = await readFloats(coefficients.buffer, 16);
    for (const [pair, expected] of overlapFixture.entries()) {
      const actual = gpuCoefficients[pair * 2];
      const message = `${expected.label}: float32 coefficient ${actual}, NumPy float64 ${expected.coefficient}`;
      expect(Number.isFinite(actual), message).toBe(true);
      // Allow about 25 FP32 ulps at one for the accumulated products, sums and exponential.
      // The smallest coefficient-to-cutoff separation in these pairs is greater than 0.1.
      expect(Math.abs(actual - expected.coefficient), message).toBeLessThanOrEqual(3e-6);
    }
    const expectedLabels = overlapFixture.flatMap(({retained}, pair) => [
      2 * pair,
      2 * pair + Number(!retained)
    ]);
    const retainedLabels = [...new Set(expectedLabels)];
    for (const [route, result] of [
      ['inline', await inline()],
      ['supplied', await supplied()]
    ] as const) {
      expect(
        result.labels,
        `${route}: ${overlapFixture.map(pair => pair.label).join('; ')}`
      ).toEqual(expectedLabels);
      expect(result.clusterSizes, `${route} pair populations`).toEqual(
        overlapFixture.flatMap(({retained}) => (retained ? [2, 2] : [1, 1]))
      );
      expect(result.compactLabels, `${route} dense labels`).toEqual(
        expectedLabels.map(label => retainedLabels.indexOf(label))
      );
      expect(result.rowStatus, `${route} row status`).toEqual(new Array(positions.length).fill(0));
      expectFinished(result.status, 9, `${route} pair rule`);
      expect(result.status['iterationCount'], `${route} iteration count`).toBe(2);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses the same covariance equivalence and thin-splat overlap on both routes', async () => {
  const device = await getDevice();
  const thinRotation = [1, 0, 0, Math.SQRT2 - 1];
  const thin = 2 ** -14;
  const origin = [0, 0, 0] as const;
  const sharedRotationCases = [
    {rotation: [1, 5, 5, 7], scale: [2, 2, thin], position: [0, 0, 1] as const},
    {rotation: [1, 7, 5, 5], scale: [thin, 2, 2], position: [1, 0, 0] as const}
  ];
  const cases = [
    {
      name: 'coincident equivalent covariances with permuted scales and axes',
      scales: [300, 0.001, 0.002, 0.001, 0.002, 300],
      rotations: [0, 1, 2, 2, -5, 1, 3, 1],
      position: origin,
      coefficient: 1,
      cutoffs: [0.99999, 1]
    },
    {
      name: 'rotated thin pair',
      scales: [100, 0.001, 1, 100, 0.002, 1],
      rotations: [...thinRotation, ...thinRotation],
      position: origin,
      // Only the thin axis differs. Forming the rotated covariance in float32
      // first cancels its variance and gives zero instead of this coefficient.
      coefficient: Math.sqrt((2 * 1 * 2) / (1 ** 2 + 2 ** 2)),
      cutoffs: [0.7, 0.89, 0.9]
    },
    {
      name: 'unequal isotropic pair',
      scales: [1, 1, 1, 4, 4, 4],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      position: origin,
      // Co-centred splats have no displacement penalty. Omitting the shape factor
      // would return one and pass both cutoffs instead of straddling the coefficient.
      coefficient: (8 / 17) ** 1.5,
      cutoffs: [0.5, 0.32, 0.33]
    },
    ...sharedRotationCases.map(({rotation, scale, position}) => ({
      name: `zero diagonal of the [${rotation}] rotation`,
      scales: [...scale, ...scale],
      rotations: [...rotation, ...rotation],
      position,
      // An exact zero diagonal puts the displacement wholly in the scale-2 disc plane.
      coefficient: Math.exp(-1 / 32),
      cutoffs: [0.96923, 0.96924]
    }))
  ];
  for (const {name, scales, rotations, position, coefficient, cutoffs} of cases) {
    const fixture = makeSpatialFixture(device);
    const parameters = new GPUParameterBuffer(device, {
      id: 'overlap-cutoff',
      format: 'float32',
      length: GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH
    });
    try {
      const {scene} = uploadScene(fixture, [origin, position], {scales, rotations});
      const {port} = addGridNeighbors(fixture, scene, 1, 1);
      const suppliedCoefficients = addOverlapOutput(fixture, scene, port);
      const settings = {useOverlap: true, parameters: parameters.importToGraph(fixture.graph)};
      const inline = declareClustering(fixture, scene, port, {...settings, id: 'shape-inline'});
      const supplied = declareClustering(fixture, scene, port, {
        ...settings,
        id: 'shape-supplied',
        overlaps: suppliedCoefficients.view
      });
      for (const minimumOverlap of cutoffs) {
        parameters.write(getGPUSplatClusteringParameterValues({minimumOverlap}));
        await fixture.run();
        if (coefficient === 1) {
          expect(await readFloats(suppliedCoefficients.buffer, 16), name).toEqual([1, 1]);
        }
        const expected = coefficient >= minimumOverlap ? [0, 0] : [0, 1];
        for (const [route, result] of [
          ['inline', await inline()],
          ['supplied', await supplied()]
        ] as const) {
          const message = `${name} ${route}, coefficient ${coefficient}, cutoff ${minimumOverlap}, status ${JSON.stringify(result.status)}`;
          expect(result.labels, message).toEqual(expected);
          expectFinished(result.status, new Set(expected).size, message);
        }
      }
    } finally {
      fixture.destroy();
      parameters.destroy();
    }
  }
});

it('distinguishes near-parallel normals at sub-degree cutoffs on parameter replay', async () => {
  const device = await getDevice();
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'normal-cutoff',
    format: 'float32',
    length: GPU_SPLAT_CLUSTERING_PARAMETER_LENGTH
  });
  try {
    const {scene} = uploadScene(
      fixture,
      [
        [0, 0, 0],
        [0, 0, 0]
      ],
      {
        scales: [1, 2, 3, 1, 2, 3],
        rotations: [1, 0, 0, 0, 1, 0, 0, 2 ** -14]
      }
    );
    const {port} = uploadLists(fixture, [1, 0], [1, 0]);
    const read = declareClustering(fixture, scene, port, {
      useNormals: true,
      parameters: parameters.importToGraph(fixture.graph)
    });
    // The dot product and cos(0.001°) both round to one. The transverse component
    // gives a resolvable rotation of 2 atan(2^-14), approximately 0.006994114°.
    const angle = (2 * Math.atan(2 ** -14) * 180) / Math.PI;
    for (const maximumNormalAngleDegrees of [0.001, 0.01, 0]) {
      parameters.write(getGPUSplatClusteringParameterValues({maximumNormalAngleDegrees}));
      await fixture.run();
      const result = await read();
      const expected = angle <= maximumNormalAngleDegrees ? [0, 0] : [0, 1];
      const message = `angle ${angle}°, cutoff ${maximumNormalAngleDegrees}°, status ${JSON.stringify(result.status)}`;
      expect(result.labels, message).toEqual(expected);
      expectFinished(result.status, new Set(expected).size, message);
    }
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

function referenceUnionFind(
  positions: readonly Position[],
  lists: {indices: number[]; counts: number[]},
  capacity: number,
  classes: readonly number[],
  color: readonly number[]
) {
  const roots = positions.map((_, row) => row);
  function root(row: number): number {
    while (roots[row] !== row) row = roots[row];
    return row;
  }
  for (const [row, position] of positions.entries()) {
    for (let slot = 0; slot < Math.min(lists.counts[row], capacity); slot++) {
      const other = lists.indices[row * capacity + slot];
      const candidate = positions[other];
      const distance = Math.hypot(...position.map((value, axis) => value - candidate[axis]));
      // The float64 isotropic specialization is exp(-d²/(8*s²)), with fixed s = 0.25.
      const overlap = Math.exp(-(distance ** 2) / (8 * 0.25 ** 2));
      if (
        distance > 0.7 ||
        overlap < 0.55 ||
        classes[row] !== classes[other] ||
        Math.abs(color[row] - color[other]) > 0.24
      )
        continue;
      const first = root(row);
      const second = root(other);
      roots[Math.max(first, second)] = Math.min(first, second);
    }
  }
  return positions.map((_, row) => root(row));
}

function getPartition(labels: number[], rowOrder: number[]): number[][] {
  const groups = new Map<number, number[]>();
  for (const [row, label] of labels.entries()) {
    const group = groups.get(label) ?? [];
    group.push(rowOrder[row]);
    groups.set(label, group);
  }
  return Array.from(groups.values(), group => group.sort((first, second) => first - second)).sort(
    (first, second) => first[0] - second[0]
  );
}

it('matches a float64 union-find on 300 seeded splats and preserves the partition when rows are shuffled', async () => {
  const device = await getDevice();
  let state = 231427;
  function nextRandom() {
    state = (Math.imul(1664525, state) + 1013904223) >>> 0;
    return state / 0x100000000;
  }
  const records = Array.from({length: 300}, (_, row) => ({
    row,
    position: [
      Math.fround(Math.floor(row / 60) * 4 + 1.4 * nextRandom()),
      Math.fround(1.4 * nextRandom()),
      Math.fround(1.4 * nextRandom())
    ] as Position,
    semantic: Number(nextRandom() > 0.65),
    color: Math.fround(nextRandom())
  }));
  const permutations = [
    records,
    records.map((_, row) => records[(row * 131 + 17) % records.length])
  ];
  const partitions: number[][][] = [];
  for (const [permutation, rows] of permutations.entries()) {
    const fixture = makeSpatialFixture(device);
    try {
      const positions = rows.map(row => row.position);
      const classes = rows.map(row => row.semantic);
      const colors = rows.map(row => row.color);
      const {scene} = uploadScene(fixture, positions, {
        scales: new Float32Array(rows.length * 3).fill(0.25),
        semanticIds: classes,
        colors: colors.flatMap(color => [color, 0, 0, 1])
      });
      const capacity = 64;
      const neighbors = addGridNeighbors(fixture, scene, 0.83, capacity);
      const read = declareClustering(fixture, scene, neighbors.port, {
        linkDistance: 0.7,
        useOverlap: true,
        minimumOverlap: 0.55,
        useColor: true,
        maximumColorDistance: 0.24,
        useSemanticIds: true
      });
      await fixture.run();
      const result = await read();
      const expectedLabels = referenceUnionFind(
        positions,
        await neighbors.read(),
        capacity,
        classes,
        colors
      );
      const expectedPopulation = new Map<number, number>();
      for (const label of expectedLabels)
        expectedPopulation.set(label, (expectedPopulation.get(label) ?? 0) + 1);
      const label = `seed 231427, row order ${permutation}, status ${JSON.stringify(result.status)}`;
      expect(result.labels, label).toEqual(expectedLabels);
      expect(result.clusterSizes, label).toEqual(
        expectedLabels.map(value => expectedPopulation.get(value))
      );
      expectFinished(result.status, expectedPopulation.size, label);
      expect(
        expectedPopulation.size,
        'seed yields both links and more than one cluster'
      ).toBeGreaterThan(5);
      expect(
        expectedPopulation.size,
        'seed yields both links and more than one cluster'
      ).toBeLessThan(rows.length);
      partitions.push(
        getPartition(
          result.labels,
          rows.map(row => row.row)
        )
      );
    } finally {
      fixture.destroy();
    }
  }
  expect(partitions[0], 'partitions in original row IDs after permutation').toEqual(partitions[1]);
});

it('publishes an empty converged partition with every scalar rewritten', async () => {
  const fixture = makeSpatialFixture(await getDevice());
  try {
    const {scene} = uploadScene(fixture, []);
    const {port} = uploadLists(fixture, [], []);
    const read = declareClustering(fixture, scene, port);
    await fixture.run();
    const result = await read();
    expect(result).toEqual({
      labels: [],
      clusterSizes: [],
      compactLabels: [],
      rowStatus: [],
      status: {
        clusterCount: 0,
        iterationCount: 0,
        converged: 1,
        iterationLimitReached: 0,
        invalidCount: 0,
        candidateOverflow: 0
      }
    });
  } finally {
    fixture.destroy();
  }
});
