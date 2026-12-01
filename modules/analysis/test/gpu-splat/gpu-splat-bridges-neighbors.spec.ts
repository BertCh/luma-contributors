// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUPointCloudNeighborhoodsParameterValues,
  GPUPointCloudNeighborhoods,
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY,
  GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED
} from '@luma-contributors/analysis/pointcloud-analysis';
import {
  getGPUSplatDensityParameterValues,
  GPUSplatClustering,
  GPUSplatDensity,
  GPUSplatOutlierDetection,
  GPUSplatOverlap,
  GPUSplatSimplify,
  GPU_SPLAT_CLUSTERING_NOISE_LABEL,
  GPU_SPLAT_CLUSTERING_STATUS_INCOMPLETE_NEIGHBORHOOD,
  GPU_SPLAT_CLUSTERING_STATUS_MASKED,
  GPU_SPLAT_DENSITY_FLAGS,
  GPU_SPLAT_OUTLIER_REASON_OVERSIZED,
  GPU_SPLAT_OVERLAP_STATUS_INCOMPLETE_NEIGHBORHOOD
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  bridgeFloat,
  bridgeUint,
  expectBridgeNear,
  makeBridgeScene
} from './gpu-splat-bridges-fixture';

it('links the same compact prefix after near and far centres leave the scene', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const capacity = 3;
    const neighborCapacity = 1;
    const radius = 1.1;
    const {scene, mask, positions} = makeBridgeScene(fixture, {
      positions: [0, 0, 0, 1, 0, 0, 0.5, 0, 0],
      scales: Array(3 * capacity).fill(1),
      rotations: Array.from({length: capacity}, () => [1, 0, 0, 0]).flat(),
      opacities: Array(capacity).fill(0.125)
    });
    const centres = fixture.view('float32x3', new Float32Array(3 * capacity));
    const compactMask = bridgeUint(fixture, capacity);
    const compactCount = bridgeUint(fixture);
    const compactScene = {
      positions: centres.view,
      scales: fixture.view('float32x3', new Float32Array(3 * capacity)).view,
      rotations: fixture.graph.createDataView(bridgeFloat(fixture, 4 * capacity).view.buffer, {
        format: 'float32x4',
        length: capacity
      }),
      opacities: bridgeFloat(fixture, capacity).view,
      mask: compactMask.view,
      sourceCounts: bridgeUint(fixture, capacity).view,
      rowStatus: bridgeUint(fixture, capacity).view,
      status: {
        count: compactCount.view,
        requiredCount: bridgeUint(fixture).view,
        overflow: bridgeUint(fixture).view,
        candidateOverflow: bridgeUint(fixture).view,
        invalidCount: bridgeUint(fixture).view,
        approximation: bridgeUint(fixture).view
      }
    };
    fixture.graph.add(
      new GPUSplatSimplify({
        scene,
        outputCapacity: capacity,
        groupIds: fixture.view('uint32', Uint32Array.of(0, 1, 2)).view,
        output: compactScene
      })
    );
    const indices = bridgeUint(fixture, capacity);
    const counts = bridgeUint(fixture, capacity);
    const distances = bridgeFloat(fixture, capacity);
    const queryStatus = bridgeUint(fixture, capacity);
    const neighborhood = new GPUPointCloudNeighborhoods({
      positions: compactScene.positions,
      radius,
      capacity: neighborCapacity,
      output: {
        indices: indices.view,
        counts: counts.view,
        squaredDistances: distances.view,
        status: queryStatus.view
      }
    });
    fixture.graph.add(neighborhood);
    const labels = bridgeUint(fixture, capacity);
    const clusterSizes = bridgeUint(fixture, capacity);
    const rowStatus = bridgeUint(fixture, capacity);
    const clusterCount = bridgeUint(fixture);
    const converged = bridgeUint(fixture);
    const clusterLoss = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatClustering({
        scene: compactScene,
        neighbors: neighborhood.outputNeighbors,
        linkDistance: radius,
        maximumIterations: 4,
        output: {
          labels: labels.view,
          clusterSizes: clusterSizes.view,
          rowStatus: rowStatus.view,
          status: {
            clusterCount: clusterCount.view,
            converged: converged.view,
            iterationCount: bridgeUint(fixture).view,
            iterationLimitReached: bridgeUint(fixture).view,
            candidateOverflow: clusterLoss.view,
            invalidCount: bridgeUint(fixture).view
          }
        }
      })
    );

    const prefix = [0, 0, 0, 1, 0, 0];
    const missing = 0xffffffff;
    for (const {thirdEast, earlierNeighbors} of [
      {thirdEast: 0.5, earlierNeighbors: [2, 2, 0]},
      {thirdEast: 10, earlierNeighbors: [1, 0, missing]}
    ]) {
      positions.buffer.write(Float32Array.of(...prefix, thirdEast, 0, 0));
      mask.buffer.write(Uint32Array.of(1, 1, 1));
      await fixture.run();
      expect(await readFloats(centres.buffer), 'earlier frame wrote all three centres').toEqual([
        ...prefix,
        thirdEast,
        0,
        0
      ]);
      expect(await readIntegers(indices.buffer), 'earlier frame really changes the links').toEqual(
        earlierNeighbors
      );

      mask.buffer.write(Uint32Array.of(1, 1, 0));
      await fixture.run();
      const history = `after third centre at x=${thirdEast}`;
      expect(await readIntegers(compactCount.buffer), history).toEqual([2]);
      expect(await readIntegers(compactMask.buffer), history).toEqual([1, 1, 0]);
      expect(await readFloats(centres.buffer), history).toEqual([...prefix, NaN, NaN, NaN]);
      expect(await readIntegers(indices.buffer), history).toEqual([1, 0, missing]);
      expect(await readIntegers(counts.buffer), history).toEqual([1, 1, 0]);
      expect((await readFloats(distances.buffer)).slice(0, 2), history).toEqual([1, 1]);
      expect(await readIntegers(labels.buffer), history).toEqual([
        0,
        0,
        GPU_SPLAT_CLUSTERING_NOISE_LABEL
      ]);
      expect(await readIntegers(clusterSizes.buffer), history).toEqual([2, 2, 0]);
      expect(await readIntegers(clusterCount.buffer), history).toEqual([1]);
      expect(await readIntegers(converged.buffer), history).toEqual([1]);
      // The full-capacity search also queries the NaN tail. Only that row reports loss.
      expect(await readIntegers(queryStatus.buffer), history).toEqual([
        0,
        0,
        GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY
      ]);
      expect(await readIntegers(rowStatus.buffer), history).toEqual([
        0,
        0,
        GPU_SPLAT_CLUSTERING_STATUS_MASKED | GPU_SPLAT_CLUSTERING_STATUS_INCOMPLETE_NEIGHBORHOOD
      ]);
      expect(await readIntegers(clusterLoss.buffer), history).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('uses point-cloud neighbour lists directly for lattice density and Gaussian overlap', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 9;
    const capacity = 4;
    const radius = 1;
    const opacities = [0.5, 0.25, 0.5, 0.75, 0.5, 0.5, 0.5, 0.5, 0.5];
    const {scene} = makeBridgeScene(fixture, {
      positions: Array.from({length: rows}, (_, row) => [row % 3, Math.floor(row / 3), 0]).flat(),
      scales: Array(rows * 3).fill(1),
      rotations: Array.from({length: rows}, () => [1, 0, 0, 0]).flat(),
      opacities
    });
    const counts = bridgeUint(fixture, rows);
    const indices = bridgeUint(fixture, rows * capacity);
    const squaredDistances = bridgeFloat(fixture, rows * capacity);
    const producerFlags = bridgeUint(fixture, rows);
    const output = {
      indices: indices.view,
      counts: counts.view,
      squaredDistances: squaredDistances.view,
      status: producerFlags.view
    };
    const neighborhoodParameters = fixture.view(
      'float32',
      getGPUPointCloudNeighborhoodsParameterValues({radius})
    );
    const neighborhood = new GPUPointCloudNeighborhoods({
      positions: scene.positions,
      radius,
      capacity,
      parameters: neighborhoodParameters.view,
      output
    });
    fixture.graph.add(neighborhood);
    const neighbors = neighborhood.outputNeighbors;
    expect(neighbors.radius).toBe(neighborhoodParameters.view);
    const densityParameters = fixture.view(
      'float32',
      getGPUSplatDensityParameterValues({radius: 2}, capacity)
    );
    const field = bridgeFloat(fixture, rows);
    const geometric = bridgeFloat(fixture, rows);
    const support = bridgeUint(fixture, rows);
    const kthDistances = bridgeFloat(fixture, rows);
    const densityFlags = bridgeUint(fixture, rows);
    const densityOverflow = bridgeUint(fixture);
    const densityInvalid = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatDensity({
        scene,
        neighbors,
        parameters: densityParameters.view,
        output: {
          fieldDensities: field.view,
          neighborDensities: geometric.view,
          supportCounts: support.view,
          kthDistances: kthDistances.view,
          rowStatus: densityFlags.view,
          status: {candidateOverflow: densityOverflow.view, invalidCount: densityInvalid.view}
        }
      })
    );
    const overlapSums = bridgeFloat(fixture, rows);
    const overlapCounts = bridgeUint(fixture, rows);
    const overlapFlags = bridgeUint(fixture, rows);
    const overlapOverflow = bridgeUint(fixture);
    const overlapInvalid = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatOverlap({
        scene,
        neighbors,
        minimumOverlap: 0.85,
        output: {
          overlaps: bridgeFloat(fixture, rows * capacity).view,
          maximumOverlaps: bridgeFloat(fixture, rows).view,
          maximumOverlapRows: bridgeUint(fixture, rows).view,
          overlapSums: overlapSums.view,
          overlapCounts: overlapCounts.view,
          rowStatus: overlapFlags.view,
          status: {candidateOverflow: overlapOverflow.view, invalidCount: overlapInvalid.view}
        }
      })
    );
    const axialNeighbors = [
      [1, 3],
      [0, 2, 4],
      [1, 5],
      [0, 4, 6],
      [1, 3, 5, 7],
      [2, 4, 8],
      [3, 7],
      [4, 6, 8],
      [5, 7]
    ];
    async function check(
      expectedNeighbors: number[][],
      searchRadius: number,
      incompleteEdges = false,
      includeSelf = false
    ) {
      const expectedCounts = expectedNeighbors.map(list => list.length);
      const [
        actualCounts,
        supportCounts,
        coefficients,
        fields,
        geometricDensities,
        sums,
        densityStatus,
        overlapStatus,
        ids,
        distances,
        kth,
        neighborhoodStatus
      ] = await Promise.all([
        readIntegers(counts.buffer),
        readIntegers(support.buffer),
        readIntegers(overlapCounts.buffer),
        readFloats(field.buffer),
        readFloats(geometric.buffer),
        readFloats(overlapSums.buffer),
        readIntegers(densityFlags.buffer),
        readIntegers(overlapFlags.buffer),
        readIntegers(indices.buffer),
        readFloats(squaredDistances.buffer),
        readFloats(kthDistances.buffer),
        readIntegers(producerFlags.buffer)
      ]);
      expect(actualCounts, `geometric support at radius ${searchRadius}`).toEqual(expectedCounts);
      expect(supportCounts, `Gaussian field support at radius ${searchRadius}`).toEqual(
        expectedCounts
      );
      expect(coefficients, `overlap support at radius ${searchRadius}`).toEqual(expectedCounts);
      const incomplete = (row: number) => incompleteEdges && row !== 4;
      expect(neighborhoodStatus, 'neighbour producer support flags').toEqual(
        expectedCounts.map((_, row) =>
          incomplete(row) ? GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_UNSUPPORTED : 0
        )
      );
      expect(
        densityStatus,
        'density receives support loss and reports missing kth neighbours'
      ).toEqual(
        expectedCounts.map(
          (count, row) =>
            (incomplete(row) ? GPU_SPLAT_DENSITY_FLAGS.NEIGHBORHOOD_INCOMPLETE : 0) |
            (count === 0 ? GPU_SPLAT_DENSITY_FLAGS.KTH_MISSING : 0)
        )
      );
      expect(overlapStatus, 'overlap receives support loss').toEqual(
        expectedCounts.map((_, row) =>
          incomplete(row) ? GPU_SPLAT_OVERLAP_STATUS_INCOMPLETE_NEIGHBORHOOD : 0
        )
      );
      for (const summary of [densityOverflow, overlapOverflow]) {
        expect(
          await readIntegers(summary.buffer),
          'incomplete support without list truncation'
        ).toEqual([Number(incompleteEdges)]);
      }
      for (const summary of [densityInvalid, overlapInvalid]) {
        expect(await readIntegers(summary.buffer), 'all Gaussians valid').toEqual([0]);
      }
      const largestFloat = 3.4028234663852886e38;
      for (const [row, count] of expectedCounts.entries()) {
        // Only unit-distance axial neighbours are within radius 1. Counting the query
        // itself or treating diagonals as unit-distance changes every expected count.
        // Unit covariance gives Gaussian exp(-1/2) and Bhattacharyya exp(-1/8).
        const list = expectedNeighbors[row];
        const tail = capacity - list.length;
        const start = row * capacity;
        expect(
          ids.slice(start, start + capacity),
          `row ${row} ordered IDs and sentinel tail`
        ).toEqual([...list, ...Array(tail).fill(0xffffffff)]);
        expect(
          distances.slice(start, start + capacity),
          `row ${row} squared distances and sentinel tail`
        ).toEqual([...Array(count).fill(1), ...Array(tail).fill(largestFloat)]);
        expectBridgeNear(kth[row], Number(count > 0), 0, `row ${row} first-neighbour distance`);
        const opacitySum = list.reduce((sum, neighbor) => sum + opacities[neighbor], 0);
        const expectedField = opacitySum * Math.exp(-0.5) + (includeSelf ? opacities[row] : 0);
        expectBridgeNear(fields[row], expectedField, 3e-6, `row ${row} field`);
        expectBridgeNear(
          geometricDensities[row],
          count / ((4 * Math.PI * searchRadius ** 3) / 3),
          2e-6,
          `row ${row} count per volume`
        );
        expectBridgeNear(sums[row], count * Math.exp(-0.125), 4e-6, `row ${row} overlap sum`);
      }
      return fields;
    }
    await fixture.run();
    await check(axialNeighbors, radius);
    neighborhoodParameters.buffer.write(
      getGPUPointCloudNeighborhoodsParameterValues({
        radius,
        supportBounds: {minimum: [-0.5, -0.5, -2], maximum: [2.5, 2.5, 2]}
      })
    );
    await fixture.run();
    await check(axialNeighbors, radius, true);
    const widerRadius = 1.25;
    neighborhoodParameters.buffer.write(
      getGPUPointCloudNeighborhoodsParameterValues({radius: widerRadius})
    );
    await fixture.run();
    const fieldsWithoutSelf = await check(axialNeighbors, widerRadius);
    densityParameters.buffer.write(
      getGPUSplatDensityParameterValues({radius: 2, includeSelf: true}, capacity)
    );
    await fixture.run();
    const fieldsWithSelf = await check(axialNeighbors, widerRadius, false, true);
    for (const [row, opacity] of opacities.entries()) {
      expectBridgeNear(
        fieldsWithSelf[row] - fieldsWithoutSelf[row],
        opacity,
        3e-6,
        `row ${row} self opacity on replay`
      );
    }
    densityParameters.buffer.write(getGPUSplatDensityParameterValues({radius: 2}, capacity));
    const replayRadius = 0.75;
    neighborhoodParameters.buffer.write(
      getGPUPointCloudNeighborhoodsParameterValues({radius: replayRadius})
    );
    await fixture.run();
    await check(
      Array.from({length: rows}, () => []),
      replayRadius
    );
  } finally {
    fixture.destroy();
  }
});

it('rejects explicit reversed query order and preserves outside-grid query status', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 2;
    const capacity = 1;
    const radius = 1;
    const {scene} = makeBridgeScene(fixture, {
      positions: [0, 0, 0, 0, 0, 0],
      scales: [1, 1, 1, 1, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 1]
    });
    const queryRows = fixture.view('uint32', Uint32Array.of(1, 0)).view;
    function addNeighborhood(
      id: string,
      options: Pick<
        ConstructorParameters<typeof GPUPointCloudNeighborhoods>[0],
        'queryRows' | 'grid'
      > = {}
    ) {
      const indices = bridgeUint(fixture, rows);
      const counts = bridgeUint(fixture, rows);
      const status = bridgeUint(fixture, rows);
      const output = {
        indices: indices.view,
        counts: counts.view,
        squaredDistances: bridgeFloat(fixture, rows).view,
        status: status.view
      };
      const neighborhood = new GPUPointCloudNeighborhoods({
        id,
        positions: scene.positions,
        capacity,
        radius,
        output,
        ...options
      });
      fixture.graph.add(neighborhood);
      return {port: neighborhood.outputNeighbors, output, indices, counts, status};
    }
    const reversed = addNeighborhood('bridge-reversed-queries', {queryRows});
    const identity = addNeighborhood('bridge-identity-queries');
    const explicitIdentity = addNeighborhood('bridge-explicit-identity-queries', {
      queryRows: fixture.view('uint32', Uint32Array.of(0, 1)).view
    });
    const outside = addNeighborhood('bridge-outside-queries', {
      grid: {origin: [1, 0, 0], cellSize: 1, dimensions: [1, 1, 1]}
    });
    const field = bridgeFloat(fixture, rows);
    const geometric = bridgeFloat(fixture, rows);
    const densityOutput = {
      fieldDensities: field.view,
      neighborDensities: geometric.view,
      supportCounts: bridgeUint(fixture, rows).view,
      rowStatus: bridgeUint(fixture, rows).view,
      status: {
        candidateOverflow: bridgeUint(fixture).view,
        invalidCount: bridgeUint(fixture).view
      }
    };
    const labels = bridgeUint(fixture, rows);
    const clusterOutput = {
      labels: labels.view,
      clusterSizes: bridgeUint(fixture, rows).view,
      rowStatus: bridgeUint(fixture, rows).view,
      status: {
        clusterCount: bridgeUint(fixture).view,
        converged: bridgeUint(fixture).view,
        iterationCount: bridgeUint(fixture).view,
        iterationLimitReached: bridgeUint(fixture).view,
        candidateOverflow: bridgeUint(fixture).view,
        invalidCount: bridgeUint(fixture).view
      }
    };
    const reversedPort = {...reversed.output, capacity, queryRows};
    expect(reversed.port.queryOrder).toEqual({kind: 'explicit', queryRows});
    const queryOrderError =
      /neighbors\.queryRows is unsupported; supply one query per scene row in scene order/;
    expect(
      () => new GPUSplatDensity({scene, radius, neighbors: reversedPort, output: densityOutput})
    ).toThrow(queryOrderError);
    expect(
      () => new GPUSplatClustering({scene, neighbors: reversedPort, output: clusterOutput})
    ).toThrow(queryOrderError);
    for (const {port} of [reversed, explicitIdentity]) {
      expect(() => new GPUSplatDensity({scene, neighbors: port, output: densityOutput})).toThrow(
        queryOrderError
      );
      expect(() => new GPUSplatClustering({scene, neighbors: port, output: clusterOutput})).toThrow(
        queryOrderError
      );
    }
    fixture.graph.add(
      new GPUSplatDensity({scene, neighbors: identity.port, output: densityOutput})
    );
    fixture.graph.add(
      new GPUSplatClustering({
        scene,
        neighbors: identity.port,
        maximumIterations: 4,
        output: clusterOutput
      })
    );
    const outsideFlags = bridgeUint(fixture, rows);
    const outsideLoss = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatOverlap({
        scene,
        neighbors: outside.port,
        output: {
          overlaps: bridgeFloat(fixture, rows).view,
          maximumOverlaps: bridgeFloat(fixture, rows).view,
          maximumOverlapRows: bridgeUint(fixture, rows).view,
          overlapSums: bridgeFloat(fixture, rows).view,
          overlapCounts: bridgeUint(fixture, rows).view,
          rowStatus: outsideFlags.view,
          status: {candidateOverflow: outsideLoss.view, invalidCount: bridgeUint(fixture).view}
        }
      })
    );

    await fixture.run();
    expect(
      await readIntegers(reversed.indices.buffer),
      'slots are aligned to the query map'
    ).toEqual([0, 1]);
    expect(await readIntegers(identity.indices.buffer), 'implicit scene row order').toEqual([1, 0]);
    expect(await readFloats(field.buffer), 'coincident neighbours each contribute one').toEqual([
      1, 1
    ]);
    for (const density of await readFloats(geometric.buffer)) {
      expectBridgeNear(density, 3 / (4 * Math.PI), 2e-6, 'literal producer radius sets volume');
    }
    expect(await readIntegers(labels.buffer), 'both rows have the same canonical label').toEqual([
      0, 0
    ]);
    expect(await readIntegers(outside.counts.buffer), 'outside-grid lists are empty').toEqual([
      0, 0
    ]);
    expect(await readIntegers(outside.status.buffer)).toEqual(
      Array(rows).fill(GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY)
    );
    expect(await readIntegers(outsideFlags.buffer)).toEqual(
      Array(rows).fill(GPU_SPLAT_OVERLAP_STATUS_INCOMPLETE_NEIGHBORHOOD)
    );
    expect(await readIntegers(outsideLoss.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('requires status in a grid handoff and distinguishes excluded queries from valid empty lists', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = 2;
    const {scene} = makeBridgeScene(fixture, {
      positions: [0.25, 0.25, 0.25, 1.125, 0.25, 0.25],
      scales: [1, 1, 1, 1, 1, 1],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 1]
    });
    const counts = bridgeUint(fixture, rows);
    const props = {
      positions: scene.positions,
      capacity: 1,
      radius: 1,
      grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]} as const,
      output: {
        indices: bridgeUint(fixture, rows).view,
        squaredDistances: bridgeFloat(fixture, rows).view,
        counts: counts.view
      }
    };
    const standalone = new GPUPointCloudNeighborhoods(props);
    expect(() => standalone.outputNeighbors).toThrow(/outputNeighbors requires output\.status/);

    const queryStatus = bridgeUint(fixture, rows);
    const neighborhood = new GPUPointCloudNeighborhoods({
      ...props,
      output: {...props.output, status: queryStatus.view}
    });
    fixture.graph.add(neighborhood);
    const rowStatus = bridgeUint(fixture, rows);
    const candidateOverflow = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatDensity({
        scene,
        neighbors: neighborhood.outputNeighbors,
        output: {
          fieldDensities: bridgeFloat(fixture, rows).view,
          neighborDensities: bridgeFloat(fixture, rows).view,
          supportCounts: bridgeUint(fixture, rows).view,
          rowStatus: rowStatus.view,
          status: {
            candidateOverflow: candidateOverflow.view,
            invalidCount: bridgeUint(fixture).view
          }
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(counts.buffer)).toEqual([0, 0]);
    expect(await readIntegers(queryStatus.buffer)).toEqual([
      0,
      GPU_POINT_CLOUD_NEIGHBORHOODS_STATUS_INVALID_QUERY
    ]);
    expect(await readIntegers(rowStatus.buffer)).toEqual([
      0,
      GPU_SPLAT_DENSITY_FLAGS.NEIGHBORHOOD_INCOMPLETE
    ]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});

it('recovers a nonzero distance from a real neighbourhood whose squared distance underflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const separation = 2 ** -76;
    const rows = 2;
    const radius = 1;
    const capacity = 1;
    const {scene, positions} = makeBridgeScene(fixture, {
      positions: [0, 0, 0, separation, 0, 0],
      scales: Array(6).fill(separation / 2),
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 1]
    });
    const indices = bridgeUint(fixture, rows);
    const squaredDistances = bridgeFloat(fixture, rows);
    const neighborhood = new GPUPointCloudNeighborhoods({
      positions: scene.positions,
      radius,
      capacity,
      output: {
        indices: indices.view,
        squaredDistances: squaredDistances.view,
        counts: bridgeUint(fixture, rows).view,
        status: bridgeUint(fixture, rows).view
      }
    });
    fixture.graph.add(neighborhood);
    const neighbors = neighborhood.outputNeighbors;
    const kthDistances = bridgeFloat(fixture, rows);
    const kthDensities = bridgeFloat(fixture, rows);
    const densityFlags = bridgeUint(fixture, rows);
    fixture.graph.add(
      new GPUSplatDensity({
        scene,
        neighbors,
        neighborCount: 1,
        output: {
          fieldDensities: bridgeFloat(fixture, rows).view,
          neighborDensities: bridgeFloat(fixture, rows).view,
          supportCounts: bridgeUint(fixture, rows).view,
          kthDistances: kthDistances.view,
          kthDensities: kthDensities.view,
          rowStatus: densityFlags.view,
          status: {
            candidateOverflow: bridgeUint(fixture).view,
            invalidCount: bridgeUint(fixture).view
          }
        }
      })
    );
    const reasons = bridgeUint(fixture, rows);
    const outlierMask = bridgeUint(fixture, rows);
    const outlierFlags = bridgeUint(fixture, rows);
    const outlierLoss = bridgeUint(fixture);
    fixture.graph.add(
      new GPUSplatOutlierDetection({
        scene,
        neighbors,
        neighborCount: 1,
        scaleMultiplier: 1,
        criteria: {oversized: true},
        output: {
          reasons: reasons.view,
          mask: outlierMask.view,
          scores: bridgeFloat(fixture, rows).view,
          rowStatus: outlierFlags.view,
          status: {
            flaggedCount: bridgeUint(fixture).view,
            invalidCount: bridgeUint(fixture).view,
            candidateOverflow: outlierLoss.view
          }
        }
      })
    );

    async function check(coincident: boolean) {
      await fixture.run();
      expect(await readIntegers(indices.buffer), 'each row retains the other').toEqual([1, 0]);
      expect(
        await readFloats(squaredDistances.buffer),
        'producer stores the same two zero squares'
      ).toEqual([0, 0]);
      expect(await readFloats(kthDistances.buffer)).toEqual(
        Array(rows).fill(coincident ? 0 : separation)
      );
      const maximumFloat32 = (2 - 2 ** -23) * 2 ** 127;
      expect(await readFloats(kthDensities.buffer)).toEqual(
        Array(rows).fill(coincident ? 0 : maximumFloat32)
      );
      expect(await readIntegers(densityFlags.buffer)).toEqual(
        Array(rows).fill(coincident ? GPU_SPLAT_DENSITY_FLAGS.KTH_ZERO_DISTANCE : 0)
      );
      // The scale is half the recovered mean distance, and exceeds the true coincident mean of zero.
      expect(await readIntegers(reasons.buffer)).toEqual(
        Array(rows).fill(coincident ? GPU_SPLAT_OUTLIER_REASON_OVERSIZED : 0)
      );
      expect(await readIntegers(outlierMask.buffer)).toEqual(Array(rows).fill(Number(!coincident)));
      expect(await readIntegers(outlierFlags.buffer)).toEqual([0, 0]);
      expect(await readIntegers(outlierLoss.buffer)).toEqual([0]);
    }

    await check(false);
    positions.buffer.write(new Float32Array(6));
    await check(true);
  } finally {
    fixture.destroy();
  }
});
