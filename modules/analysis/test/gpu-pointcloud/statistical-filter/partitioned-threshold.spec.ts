// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUPointCloudStatisticalFilter} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-statistical-filter';
import {
  mergePointCloudStatisticalFilterPartitions,
  summarizePointCloudStatisticalFilterPartition
} from '../../../src/pointcloud-analysis/statistical-filter/partitioned-threshold';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getPooledStatisticalFilterOracle} from './partitioned-threshold-oracle';

it('classifies uniquely identified partitions on one graph and rewrites masks on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const thresholdOffset = 12;
    const completeOffset = 20;
    const threshold = fixture.view('float32', Float32Array.of(-1), thresholdOffset);
    const mergedComplete = fixture.view('uint32', Uint32Array.of(0), completeOffset);
    const partitionedThreshold = {
      threshold: threshold.view,
      status: {complete: mergedComplete.view}
    };
    // Row zero in the first part averages 0 and 2. Tail slots for counts below 2 are padding.
    const ownedMeans = [[1, 1, 1, -1], [7, -1], []];
    const partitions = [
      {squaredDistances: [0, 4, 1, 81, 1, 81, 81, 81], counts: [2, 1, 1, 0], status: [2, 0, 0, 0]},
      {squaredDistances: [49, 169, 9, 25], counts: [1, 0], status: [0, 0]},
      {squaredDistances: [], counts: [], status: []}
    ].map((part, index) => {
      const squaredDistances = fixture.view('float32', Float32Array.from(part.squaredDistances));
      const neighborhoodStatus = fixture.view('uint32', Uint32Array.from(part.status));
      const counts = fixture.view('uint32', Uint32Array.from(part.counts));
      const meanDistances = fixture.view('float32', new Float32Array(part.counts.length));
      const validity = fixture.view('uint32', new Uint32Array(part.counts.length).fill(9));
      const thresholdComplete = fixture.view('uint32', Uint32Array.of(9));
      fixture.graph.add(
        new GPUPointCloudStatisticalFilter({
          id: `statistical-filter-partition-${index}`,
          squaredDistances: squaredDistances.view,
          counts: counts.view,
          capacity: 2,
          neighborhoodStatus: neighborhoodStatus.view,
          partitionedThreshold,
          output: {
            meanDistances: meanDistances.view,
            validity: validity.view,
            thresholdComplete: thresholdComplete.view
          }
        })
      );
      return {
        squaredDistances,
        neighborhoodStatus,
        meanDistances,
        validity,
        thresholdComplete,
        status: part.status
      };
    });

    const run = async (value: number, complete: number) => {
      threshold.buffer.write(Float32Array.of(value), thresholdOffset);
      mergedComplete.buffer.write(Uint32Array.of(complete), completeOffset);
      await fixture.run();
    };
    const expectPart = async (index: number, mask: number[], complete: number) => {
      const part = partitions[index];
      if (mask.length > 0) expect(await readIntegers(part.validity.buffer)).toEqual(mask);
      expect(await readIntegers(part.thresholdComplete.buffer)).toEqual([complete]);
    };

    // Read the row means with the certificate still clear. The caller then uploads the cutoff
    // and can replay the same graph without rebuilding any of the partitions.
    await fixture.run();
    const summaries = await Promise.all(
      partitions.map(async (part, index) => {
        const means = ownedMeans[index].length ? await readFloats(part.meanDistances.buffer) : [];
        expect(means).toEqual(ownedMeans[index]);
        return summarizePointCloudStatisticalFilterPartition(
          Float32Array.from(means),
          Uint32Array.from(part.status)
        );
      })
    );
    // A local singleton threshold would keep 7 even with one standard deviation. The global one drops it.
    for (const multiplier of [1, 2]) {
      const merged = mergePointCloudStatisticalFilterPartitions(summaries, multiplier);
      const oracle = getPooledStatisticalFilterOracle(ownedMeans, multiplier);
      expect(merged.threshold).toBe(oracle.threshold);
      await run(merged.threshold, merged.status.complete);
      for (const [index, means] of ownedMeans.entries()) {
        if (means.length > 0) {
          expect(await readFloats(partitions[index].meanDistances.buffer)).toEqual(means);
        }
        await expectPart(index, oracle.validity[index], 1);
      }
    }

    // One unsupported owned row clears the merged certificate for every partition on replay.
    const unsupportedStatus = Uint32Array.of(2, 4, 0, 0);
    partitions[0].neighborhoodStatus.buffer.write(unsupportedStatus);
    const incomplete = mergePointCloudStatisticalFilterPartitions([
      summarizePointCloudStatisticalFilterPartition(
        Float32Array.from(ownedMeans[0]),
        unsupportedStatus
      ),
      ...summaries.slice(1)
    ]);
    expect(incomplete.threshold).toBe(-1);
    expect(incomplete.status.complete).toBe(0);
    await run(incomplete.threshold, incomplete.status.complete);
    await expectPart(0, [0, 0, 0, 0], 0);
    await expectPart(1, [0, 0], 0);
    await expectPart(2, [], 0);

    // A cutoff word from a previous frame cannot survive an incomplete global certificate.
    await run(8, 0);
    await expectPart(0, [0, 0, 0, 0], 0);
    await expectPart(1, [0, 0], 0);
    await expectPart(2, [], 0);

    // Local invalid support also suppresses that partition even if its caller supplies a stale certificate.
    await run(7, 1);
    await expectPart(0, [0, 0, 0, 0], 0);
    await expectPart(1, [1, 0], 1); // Inclusive boundary and no-support sentinel in adjacent rows.
    await expectPart(2, [], 1);

    // Restore support, and classify a float32 tie after a cutoff that rounds upward to 7.
    const predecessor = 7 - 2 ** -21;
    partitions[0].neighborhoodStatus.buffer.write(Uint32Array.of(2, 0, 0, 0));
    partitions[0].squaredDistances.buffer.write(
      Float32Array.of(predecessor ** 2, predecessor ** 2, 49, 81, 49, 81, 81, 81)
    );
    const boundaryMeans = [[predecessor, 7, 7, -1], ownedMeans[1]];
    const boundary = getPooledStatisticalFilterOracle(boundaryMeans, 0);
    const boundaryMerged = mergePointCloudStatisticalFilterPartitions(
      boundaryMeans.map(values =>
        summarizePointCloudStatisticalFilterPartition(Float32Array.from(values))
      ),
      0
    );
    expect(boundary.threshold).toBe(7);
    expect(boundaryMerged.threshold).toBe(boundary.threshold);
    await run(boundaryMerged.threshold, boundaryMerged.status.complete);
    expect(await readFloats(partitions[0].meanDistances.buffer)).toEqual(boundaryMeans[0]);
    await expectPart(0, [1, 1, 1, 0], 1);
    await expectPart(1, [1, 0], 1);

    // Unusable cutoff words and the complete-empty sentinel clear stale masks with distinct status.
    for (const [value, complete] of [
      [Infinity, 0],
      [-1, 1]
    ]) {
      await run(value, 1);
      await expectPart(0, [0, 0, 0, 0], complete);
      await expectPart(1, [0, 0], complete);
      await expectPart(2, [], complete);
    }
  } finally {
    fixture.destroy();
  }
});
