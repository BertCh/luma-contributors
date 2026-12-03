// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {afterAll, expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUPointCloudStatisticalFilter,
  type GPUPointCloudStatisticalFilterProps
} from '../../../src/pointcloud-analysis/operations/gpu-pointcloud-statistical-filter';
import {
  mergePointCloudStatisticalFilterPartitions,
  summarizePointCloudStatisticalFilterPartition
} from '../../../src/pointcloud-analysis/statistical-filter/partitioned-threshold';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {getPooledStatisticalFilterOracle} from './partitioned-threshold-oracle';

const device = createNullWebGPUDevice();
afterAll(() => device.destroy());

const ID = 'gpu-pointcloud-statistical-filter';
const empty = {validCount: 0, mean: 0, sumSquaredDeviations: 0, status: {complete: 1}} as const;
const singleton = {validCount: 1, mean: 7, sumSquaredDeviations: 0, status: {complete: 1}} as const;

it('combines count-weighted centers and within- and between-partition variation', () => {
  // [1, 3, 3, 3, 5] has mean 3 and M2 8. Pooling with 7 gives mean 11/3 and M2 64/3.
  const parts = [[1, 3, 3, 3, 5], [], [7]];
  const first = summarizePointCloudStatisticalFilterPartition(Float32Array.from(parts[0]));
  expect(first.mean).toBe(3);
  expect(first.sumSquaredDeviations).toBeCloseTo(8, 14);
  const actual = mergePointCloudStatisticalFilterPartitions([first, empty, singleton], 1);
  const expected = getPooledStatisticalFilterOracle(parts, 1);
  expect(actual.validCount).toBe(6);
  expect(actual.mean).toBeCloseTo(11 / 3, 14);
  expect(actual.standardDeviation).toBeCloseTo(Math.sqrt(32 / 9), 14);
  expect(actual.standardDeviation).toBeCloseTo(expected.standardDeviation, 14);
  expect(actual.threshold).toBe(expected.threshold);
  expect(actual.status.complete).toBe(1);
});

it('includes both within-partition sums of squares when the means coincide', () => {
  // Both means are 2. The M2 contributions are 2 and 8, so the pooled variance is 10 / 5.
  const smaller = summarizePointCloudStatisticalFilterPartition(Float32Array.of(1, 3));
  const larger = summarizePointCloudStatisticalFilterPartition(Float32Array.of(0, 2, 4));
  for (const partitions of [
    [smaller, larger],
    [larger, smaller]
  ]) {
    const merged = mergePointCloudStatisticalFilterPartitions(partitions);
    expect(merged.validCount).toBe(5);
    expect(merged.mean).toBe(2);
    expect(merged.standardDeviation).toBe(Math.sqrt(2));
  }
});

it('publishes one rounded threshold at the inclusive boundary', () => {
  // The exact mean of three 7s and the float32 predecessor of 7 is one-quarter ULP below 7.
  const previousDistance = 7 - 2 ** -21;
  const rounded = mergePointCloudStatisticalFilterPartitions(
    [
      {...singleton, validCount: 3},
      {...singleton, mean: previousDistance}
    ],
    0
  );
  expect(rounded.mean).toBe(7 - 2 ** -23);
  expect(rounded.threshold).toBe(7);
  expect(
    mergePointCloudStatisticalFilterPartitions([{...singleton, mean: 3}, singleton], 1).threshold
  ).toBe(7);
});

it('rounds exact float32 midpoints to the even cutoff from both sides', () => {
  const float32Spacing = 2 ** -21;
  for (const offset of [-float32Spacing, float32Spacing]) {
    const merged = mergePointCloudStatisticalFilterPartitions(
      [singleton, {...singleton, mean: 7 + offset}],
      0
    );
    expect(merged.mean).toBe(7 + offset / 2);
    expect(merged.threshold).toBe(7);
  }
});

it('retains float64 central moments and saturates a cutoff beyond finite float32', () => {
  const maximumDistance = (2 - 2 ** -23) * 2 ** 127;
  const spread = summarizePointCloudStatisticalFilterPartition(Float32Array.of(0, maximumDistance));
  expect(spread.sumSquaredDeviations).toBe(maximumDistance ** 2 / 2);
  const actual = mergePointCloudStatisticalFilterPartitions([spread], 2);
  expect(actual.mean).toBe(maximumDistance / 2);
  expect(actual.standardDeviation).toBe(maximumDistance / 2);
  expect(actual.threshold).toBe(maximumDistance);
});

it('preserves intentional truncation and distinguishes incomplete support from an empty population', () => {
  const part = summarizePointCloudStatisticalFilterPartition(
    Float32Array.of(2, 4, -1, Infinity, NaN, 99, 100),
    // 2 is truncation, 1 is invalid query, and 4 is unsupported query.
    Uint32Array.of(2, 0, 0, 0, 0, 1, 4)
  );
  expect(part).toEqual({validCount: 2, mean: 3, sumSquaredDeviations: 2, status: {complete: 0}});
  const incomplete = mergePointCloudStatisticalFilterPartitions([part, singleton]);
  expect(incomplete).toEqual({
    validCount: 3,
    mean: NaN,
    standardDeviation: NaN,
    threshold: -1,
    status: {complete: 0}
  });
  expect(mergePointCloudStatisticalFilterPartitions([empty])).toEqual({
    validCount: 0,
    mean: NaN,
    standardDeviation: NaN,
    threshold: -1,
    status: {complete: 1}
  });
  expect(
    mergePointCloudStatisticalFilterPartitions([singleton, {...empty, status: {complete: 0}}])
      .status.complete
  ).toBe(0);
});

it('refuses malformed summaries, unsafe totals and invalid multipliers with named bounds', () => {
  expect(() =>
    summarizePointCloudStatisticalFilterPartition(Float32Array.of(1), new Uint32Array(2))
  ).toThrow(`${ID} neighborhoodStatus must have 1 rows`);
  expect(() => mergePointCloudStatisticalFilterPartitions([], Infinity)).toThrow(
    `${ID} standardDeviations must be a finite number in`
  );
  expect(() => mergePointCloudStatisticalFilterPartitions([], -Number.MIN_VALUE)).toThrow(
    `${ID} standardDeviations must be nonnegative`
  );
  expect(() =>
    mergePointCloudStatisticalFilterPartitions([{...singleton, validCount: 0.5}])
  ).toThrow(`${ID} partitions[0].validCount must be an integer in [0, ${Number.MAX_SAFE_INTEGER}]`);
  expect(() => mergePointCloudStatisticalFilterPartitions([{...empty, mean: 1}])).toThrow(
    `${ID} partitions[0].mean must be in [0, 0]`
  );
  expect(() =>
    mergePointCloudStatisticalFilterPartitions([{...singleton, sumSquaredDeviations: 1}])
  ).toThrow(`${ID} partitions[0].sumSquaredDeviations must be in [0, 0]`);
  expect(() =>
    mergePointCloudStatisticalFilterPartitions([{...singleton, status: {complete: 2 as 0}}])
  ).toThrow(`${ID} partitions[0].status.complete must be an integer in [0, 1]`);
  expect(() =>
    mergePointCloudStatisticalFilterPartitions([
      {...singleton, validCount: Number.MAX_SAFE_INTEGER},
      singleton
    ])
  ).toThrow(`${ID} total validCount must be at most ${Number.MAX_SAFE_INTEGER}`);
});

function makeDeclaration(rowCount = 2) {
  const graph = new GPUCommandGraph(device);
  const threshold = createTransientView(graph, 'broadcast-threshold', 'float32', 1);
  const mergedComplete = createTransientView(graph, 'broadcast-complete', 'uint32', 1);
  const props = {
    counts: createTransientView(graph, 'counts', 'uint32', rowCount),
    squaredDistances: createTransientView(graph, 'distances', 'float32', rowCount),
    partitionedThreshold: {threshold, status: {complete: mergedComplete}},
    output: {
      meanDistances: createTransientView(graph, 'means', 'float32', rowCount),
      validity: createTransientView(graph, 'validity', 'uint32', rowCount),
      thresholdComplete: createTransientView(graph, 'threshold-complete', 'uint32', 1)
    }
  } satisfies GPUPointCloudStatisticalFilterProps;
  return {graph, props, threshold, mergedComplete};
}

it('validates shared threshold shape, supported status, multiplier exclusivity and output aliasing', () => {
  const {graph, props, threshold, mergedComplete} = makeDeclaration();
  const declare = (input: unknown) =>
    new GPUPointCloudStatisticalFilter(input as GPUPointCloudStatisticalFilterProps);
  const withThreshold = (partitionedThreshold: unknown) =>
    declare({...props, partitionedThreshold});
  expect(() => withThreshold(null)).toThrow(
    `${ID} partitionedThreshold must provide a threshold and status.complete`
  );
  expect(() => withThreshold({threshold})).toThrow(
    `${ID} partitionedThreshold.status must provide one complete view`
  );
  expect(() => withThreshold({threshold, status: {}})).toThrow(
    `${ID} partitionedThreshold.status.complete must be a data graph view of uint32`
  );
  expect(() => withThreshold({status: {complete: mergedComplete}})).toThrow(
    `${ID} partitionedThreshold.threshold must be a data graph view of float32`
  );
  expect(() =>
    withThreshold({threshold: mergedComplete, status: {complete: mergedComplete}})
  ).toThrow(`${ID} partitionedThreshold.threshold must have format float32`);
  expect(() => withThreshold({threshold, status: {complete: threshold}})).toThrow(
    `${ID} partitionedThreshold.status.complete must have format uint32`
  );
  expect(() =>
    withThreshold({threshold: props.squaredDistances, status: {complete: mergedComplete}})
  ).toThrow(`${ID} partitionedThreshold.threshold must have 1 rows`);
  expect(() => withThreshold({threshold, status: {complete: props.counts}})).toThrow(
    `${ID} partitionedThreshold.status.complete must have 1 rows`
  );
  expect(() =>
    withThreshold({threshold, status: {complete: mergedComplete, overflow: mergedComplete}})
  ).toThrow(`${ID} partitionedThreshold.status.overflow is unsupported`);
  for (const setting of [{standardDeviations: 0}, {parameters: threshold}]) {
    expect(() => declare({...props, ...setting})).toThrow(
      `${ID} partitionedThreshold requires parameters and standardDeviations to be omitted`
    );
  }
  expect(() =>
    declare({...props, output: {...props.output, thresholdComplete: mergedComplete}})
  ).toThrow(/gpu-pointcloud-statistical-filter.*logical.*overlap/);
  const sharedCounts = graph.createDataView(threshold.buffer, {format: 'uint32', length: 1});
  expect(() => withThreshold({threshold, status: {complete: sharedCounts}})).toThrow(
    /gpu-pointcloud-statistical-filter.*logical.*overlap/
  );
  const stridedThreshold = graph.createDataView(props.squaredDistances.buffer, {
    format: 'float32',
    length: 1,
    byteStride: 8
  });
  expect(() =>
    withThreshold({threshold: stridedThreshold, status: {complete: mergedComplete}})
  ).toThrow(`${ID} partitionedThreshold.threshold must be packed`);
  const sharedStorage = createTransientView(graph, 'co-bound-storage', 'uint32', 3).buffer;
  const sharedValidity = graph.createDataView(sharedStorage, {format: 'uint32', length: 2});
  const coBoundThreshold = graph.createDataView(sharedStorage, {
    format: 'float32',
    length: 1,
    byteOffset: 8
  });
  expect(() =>
    declare({
      ...props,
      partitionedThreshold: {threshold: coBoundThreshold, status: {complete: mergedComplete}},
      output: {...props.output, validity: sharedValidity}
    })
  ).toThrow(
    `${ID} input partitionedThreshold.threshold and writable outputs must not share a physical storage buffer`
  );
});

it.each([
  'resident',
  'partitioned'
])('captures and validates getter-backed inputs and outputs once on the %s route', route => {
  const {graph, props} = makeDeclaration();
  const wrongMeans = createTransientView(graph, 'wrong-means-format', 'uint32', 2);
  const wrongCounts = createTransientView(graph, 'wrong-counts-format', 'float32', 2);
  let countsReads = 0;
  let outputReads = 0;
  let meanDistancesReads = 0;
  const output = {...props.output};
  Object.defineProperty(output, 'meanDistances', {
    get: () => (++meanDistancesReads === 1 ? props.output.meanDistances : wrongMeans)
  });
  const input = {
    ...props,
    partitionedThreshold: route === 'partitioned' ? props.partitionedThreshold : undefined
  };
  Object.defineProperties(input, {
    counts: {get: () => (++countsReads === 1 ? props.counts : wrongCounts)},
    output: {
      get: () => {
        outputReads++;
        return output;
      }
    }
  });
  const contributor = new GPUPointCloudStatisticalFilter(input);
  expect([countsReads, outputReads, meanDistancesReads]).toEqual([1, 1, 1]);
  expect(contributor.props.counts).toBe(props.counts);
  expect(contributor.props.output.meanDistances).toBe(props.output.meanDistances);
});

it('refuses a wrong-format view captured from an output getter', () => {
  const {graph, props} = makeDeclaration();
  const wrongMeans = createTransientView(graph, 'wrong-means-format', 'uint32', 2);
  const output = {...props.output};
  Object.defineProperty(output, 'meanDistances', {get: () => wrongMeans});
  expect(() => new GPUPointCloudStatisticalFilter({...props, output})).toThrow(
    `${ID} output.meanDistances must have format float32`
  );
});

it('preflights both shared scalars on an empty partition without a status output', () => {
  const {graph, props, threshold, mergedComplete} = makeDeclaration(0);
  const emptyProps = {
    ...props,
    capacity: 1,
    output: {...props.output, thresholdComplete: undefined}
  };
  expect(new GPUPointCloudStatisticalFilter(emptyProps).getCommandNodes(graph)).toEqual([]);

  const otherGraph = new GPUCommandGraph(device);
  const foreignThreshold = createTransientView(otherGraph, 'foreign-threshold', 'float32', 1);
  const foreignComplete = createTransientView(otherGraph, 'foreign-complete', 'uint32', 1);
  for (const partitionedThreshold of [
    {threshold: foreignThreshold, status: {complete: mergedComplete}},
    {threshold, status: {complete: foreignComplete}}
  ]) {
    const contributor = new GPUPointCloudStatisticalFilter({...emptyProps, partitionedThreshold});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${ID} views must belong to the target graph`
    );
  }

  const copyOnly = graph.importBuffer({id: 'copy-only', byteLength: 4, usage: Buffer.COPY_DST});
  const copyOnlyThreshold = graph.createDataView(copyOnly, {format: 'float32', length: 1});
  const contributor = new GPUPointCloudStatisticalFilter({
    ...emptyProps,
    partitionedThreshold: {threshold: copyOnlyThreshold, status: {complete: mergedComplete}}
  });
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    `${ID} partitionedThreshold chunk 0 buffer usage must include Buffer.STORAGE`
  );
});

it('requires distinct command IDs for populated partitions sharing the same graph', () => {
  const {graph, props} = makeDeclaration();
  const secondPartition = {
    ...props,
    output: {
      meanDistances: createTransientView(graph, 'second-means', 'float32', 2),
      validity: createTransientView(graph, 'second-validity', 'uint32', 2)
    }
  };
  graph.add(new GPUPointCloudStatisticalFilter(props));
  expect(() => graph.add(new GPUPointCloudStatisticalFilter(secondPartition))).toThrow(
    `GPUCommandGraph node id "${ID}-means" is already in use`
  );
  expect(() =>
    graph.add(
      new GPUPointCloudStatisticalFilter({...secondPartition, id: 'statistical-filter-partition-1'})
    )
  ).not.toThrow();
});

it('snapshots shared bindings and declares classification without local moment passes', () => {
  const {graph, props, threshold, mergedComplete} = makeDeclaration();
  const contributor = new GPUPointCloudStatisticalFilter(props);
  props.partitionedThreshold.threshold = props.squaredDistances;
  props.partitionedThreshold.status.complete = props.counts;
  expect(contributor.props.partitionedThreshold?.threshold).toBe(threshold);
  expect(contributor.props.partitionedThreshold?.status.complete).toBe(mergedComplete);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([`${ID}-means`, `${ID}-complete`, `${ID}-classify`]);
  const classifier = getParsedKernelSources(nodes).configurations.find(kernel =>
    kernel.source.includes('writeMask(index,')
  );
  expect(classifier?.source).toContain('readMergedComplete(0u) == 1u');
  expect(classifier?.source).toContain('distanceKey <= thresholdKey');
  expect(classifier?.source).not.toContain('readVariance');
});
