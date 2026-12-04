// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTrajectoryConvoys,
  getGPUTrajectoryConvoyParameterValues,
  type GPUTrajectoryConvoyOutput,
  type GPUTrajectoryConvoyParameters
} from '../../../../src/gpu-spatial-analysis/trajectory-encounters/convoys/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readUint32,
  submitGraph
} from '../../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../utils/require-test-device';
import {
  BORDER_OBSERVATIONS,
  computeConvoysOracle,
  DENSITY_CHAIN_OBSERVATIONS,
  DENSITY_CLIQUE_OBSERVATIONS,
  SPLIT_REUNION_OBSERVATIONS,
  type ConvoyOracleRow,
  type EncounterObservation
} from './convoy-oracle';

const STATUS_NAMES = [
  'count',
  'requiredCount',
  'overflow',
  'candidateOverflow',
  'inputIncomplete',
  'complete',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached'
] as const satisfies readonly (keyof GPUTrajectoryConvoyOutput['status'])[];

const ROW_NAMES = ['ids', 'firstBuckets', 'lastBuckets', 'memberMasks'] as const;
const SENTINEL = 0xffffffff;

function fixture(
  device: Device,
  shape: {
    trackCount: number;
    bucketCount: number;
    outputCapacity: number;
    maximumIterations: number;
  },
  observations: readonly EncounterObservation[],
  thresholds: GPUTrajectoryConvoyParameters,
  {
    tail = [],
    certifySource = true
  }: {
    tail?: readonly EncounterObservation[];
    certifySource?: boolean;
  } = {}
) {
  const {outputCapacity, ...inputShape} = shape;
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const {maximumIterations} = inputShape;
  const importWords = (name: string, buffer: Buffer, length: number) =>
    importGraphBuffer(graph, name, buffer, 'uint32', length);
  const input = (words: Uint32Array) => {
    const buffer = createInputBuffer(device, words);
    buffers.push(buffer);
    return buffer;
  };
  const destination = (length: number) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    buffer.write(new Uint32Array(Math.max(1, length)).fill(SENTINEL));
    return buffer;
  };
  try {
    const rowBuffers = ROW_NAMES.map(name => ({name, buffer: destination(outputCapacity)}));
    const statusBuffers = STATUS_NAMES.map(name => ({name, buffer: destination(1)}));
    const rowViews = Object.fromEntries(
      rowBuffers.map(({name, buffer}) => [name, importWords(name, buffer, outputCapacity)] as const)
    ) as Pick<GPUTrajectoryConvoyOutput, (typeof ROW_NAMES)[number]>;
    const status = Object.fromEntries(
      statusBuffers.map(({name, buffer}) => [name, importWords(name, buffer, 1)] as const)
    ) as GPUTrajectoryConvoyOutput['status'];
    const edgeCapacity = observations.length + Math.max(1, tail.length);
    const edgeColumn = (name: string, column: 0 | 1 | 2) => {
      const words = new Uint32Array(edgeCapacity).fill(SENTINEL);
      words.set(observations.map(row => row[column]));
      words.set(
        tail.map(row => row[column]),
        observations.length
      );
      return importWords(name, input(words), edgeCapacity);
    };
    const count = input(Uint32Array.of(observations.length));
    const requiredCount = input(Uint32Array.of(observations.length));
    const overflow = input(Uint32Array.of(0));
    const candidateOverflow = input(Uint32Array.of(0));
    const complete = input(Uint32Array.of(1));
    const parameters = input(getGPUTrajectoryConvoyParameterValues(thresholds));
    graph.add(
      new GPUTrajectoryConvoys({
        ...inputShape,
        edges: {
          leftRows: edgeColumn('left-rows', 1),
          rightRows: edgeColumn('right-rows', 2),
          buckets: edgeColumn('buckets', 0),
          status: {
            count: importWords('edge-count', count, 1),
            requiredCount: importWords('edge-required-count', requiredCount, 1),
            overflow: importWords('edge-overflow', overflow, 1),
            candidateOverflow: importWords('edge-candidate-overflow', candidateOverflow, 1),
            ...(certifySource ? {complete: importWords('edge-complete', complete, 1)} : {})
          }
        },
        parameters: importWords('parameters', parameters, 2),
        output: {...rowViews, status}
      })
    );
    const compiled = graph.compile();
    return {
      count,
      requiredCount,
      overflow,
      candidateOverflow,
      complete,
      parameters,
      async run() {
        submitGraph(device, compiled);
        const statusValues = await Promise.all(
          statusBuffers.map(async ({name, buffer}) => {
            const [value] = await readUint32(buffer, 1);
            return [name, value] as const;
          })
        );
        const rowValues = await Promise.all(
          rowBuffers.map(async ({name, buffer}) => {
            const values = outputCapacity > 0 ? await readUint32(buffer, outputCapacity) : [];
            return [name, values] as const;
          })
        );
        const statuses = Object.fromEntries(statusValues) as Record<
          (typeof STATUS_NAMES)[number],
          number
        >;
        const rows = Object.fromEntries(rowValues) as Record<(typeof ROW_NAMES)[number], number[]>;
        expect(statuses.iterationCount).toBeGreaterThanOrEqual(1);
        expect(statuses.iterationCount).toBeLessThanOrEqual(maximumIterations);
        return {statuses, rows};
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

function expectedColumns(rows: readonly ConvoyOracleRow[]) {
  return {
    ids: rows.map(row => row.members[0]),
    firstBuckets: rows.map(row => row.firstBucket),
    lastBuckets: rows.map(row => row.lastBucket),
    memberMasks: rows.map(row => row.members.reduce((mask, member) => mask + 2 ** member, 0))
  };
}

it('compares maximal split and reunion runs to the exhaustive host oracle and rewrites loss status on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const observations = SPLIT_REUNION_OBSERVATIONS;
  const runner = fixture(
    device,
    {trackCount: 4, bucketCount: 6, outputCapacity: 2, maximumIterations: 8},
    observations,
    {minimumGroupSize: 2, minimumBucketCount: 2}
  );
  try {
    const allExpected = computeConvoysOracle(observations, 4, 6, 2, 2);
    const first = await runner.run();
    expect(first.rows).toEqual(expectedColumns(allExpected.slice(0, 2)));
    expect(first.statuses).toMatchObject({
      count: 2,
      requiredCount: 3,
      overflow: 1,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete: 0,
      invalidCount: 0,
      converged: 1,
      iterationLimitReached: 0
    });

    const stricter = {minimumGroupSize: 3, minimumBucketCount: 2};
    runner.parameters.write(getGPUTrajectoryConvoyParameterValues(stricter));
    const second = await runner.run();
    const narrower = computeConvoysOracle(observations, 4, 6, 3, 2);
    expect(second.rows).toEqual(expectedColumns([...narrower, allExpected[1]]));
    expect(second.statuses).toMatchObject({count: 1, requiredCount: 1, overflow: 0, complete: 1});

    runner.candidateOverflow.write(Uint32Array.of(1));
    const candidateLoss = await runner.run();
    expect(candidateLoss.rows).toEqual(second.rows);
    expect(candidateLoss.statuses).toMatchObject({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      candidateOverflow: 1,
      inputIncomplete: 1,
      complete: 0
    });

    runner.candidateOverflow.write(Uint32Array.of(0));
    runner.complete.write(Uint32Array.of(0));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      candidateOverflow: 0,
      inputIncomplete: 1,
      complete: 0
    });

    runner.complete.write(Uint32Array.of(1));
    runner.overflow.write(Uint32Array.of(1));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      overflow: 0,
      candidateOverflow: 1,
      inputIncomplete: 1,
      complete: 0
    });

    runner.overflow.write(Uint32Array.of(0));
    runner.requiredCount.write(Uint32Array.of(observations.length + 1));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      candidateOverflow: 1,
      invalidCount: 0,
      inputIncomplete: 1,
      complete: 0
    });

    runner.requiredCount.write(Uint32Array.of(observations.length));
    runner.parameters.write(Uint32Array.of(1, 2));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      candidateOverflow: 0,
      invalidCount: 0,
      inputIncomplete: 1,
      complete: 0
    });

    runner.parameters.write(getGPUTrajectoryConvoyParameterValues(stricter));
    runner.requiredCount.write(Uint32Array.of(observations.length - 1));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      candidateOverflow: 0,
      invalidCount: 0,
      inputIncomplete: 1,
      complete: 0
    });

    runner.count.write(Uint32Array.of(0));
    runner.requiredCount.write(Uint32Array.of(0));
    expect((await runner.run()).statuses).toEqual({
      count: 0,
      requiredCount: 0,
      overflow: 0,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete: 1,
      invalidCount: 0,
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0
    });
  } finally {
    runner.destroy();
  }
});

it('counts each malformed observation when exactly one of its three fields is out of range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = fixture(
    device,
    {trackCount: 2, bucketCount: 1, outputCapacity: 1, maximumIterations: 2},
    [[0, 0, 1]],
    {minimumGroupSize: 2, minimumBucketCount: 1},
    {
      tail: [
        [0, 2, 1],
        [0, 0, 2],
        [1, 0, 1]
      ]
    }
  );
  try {
    expect((await runner.run()).statuses).toMatchObject({count: 1, invalidCount: 0, complete: 1});

    runner.count.write(Uint32Array.of(4));
    runner.requiredCount.write(Uint32Array.of(4));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      requiredCount: 0,
      candidateOverflow: 0,
      invalidCount: 3,
      inputIncomplete: 1,
      complete: 0
    });

    runner.count.write(Uint32Array.of(5));
    runner.requiredCount.write(Uint32Array.of(5));
    expect((await runner.run()).statuses).toMatchObject({
      count: 0,
      candidateOverflow: 1,
      invalidCount: 3,
      inputIncomplete: 1,
      complete: 0
    });
  } finally {
    runner.destroy();
  }
});

it.each([
  {
    name: 'sparse chain',
    observations: DENSITY_CHAIN_OBSERVATIONS,
    trackCount: 4,
    bucketCount: 2,
    expected: []
  },
  {
    name: 'dense clique',
    observations: DENSITY_CLIQUE_OBSERVATIONS,
    trackCount: 4,
    bucketCount: 2,
    expected: [{firstBucket: 0, lastBucket: 1, members: [0, 1, 2, 3]}]
  },
  {
    name: 'shared border',
    observations: BORDER_OBSERVATIONS,
    trackCount: 11,
    bucketCount: 1,
    expected: [
      {firstBucket: 0, lastBucket: 0, members: [0, 5, 6, 7, 8, 9]},
      {firstBucket: 0, lastBucket: 0, members: [1, 2, 3, 4]}
    ]
  }
])('uses core neighborhoods and deterministic borders for a $name', async ({
  observations,
  trackCount,
  bucketCount,
  expected
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = fixture(
    device,
    {trackCount, bucketCount, outputCapacity: expected.length, maximumIterations: 8},
    observations,
    {minimumGroupSize: 4, minimumBucketCount: bucketCount}
  );
  try {
    expect(computeConvoysOracle(observations, trackCount, bucketCount, 4, bucketCount)).toEqual(
      expected
    );
    const result = await runner.run();
    expect(result.rows).toEqual(expectedColumns(expected));
    expect(result.statuses).toMatchObject({
      count: expected.length,
      requiredCount: expected.length,
      overflow: 0,
      complete: 1
    });
  } finally {
    runner.destroy();
  }
});

it.each([
  1, 2
])('distinguishes a two-hit pair with last observation at bucket %d', async lastBucket => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const runner = fixture(
    device,
    {trackCount: 2, bucketCount: 3, outputCapacity: 1, maximumIterations: 2},
    [
      [0, 0, 1],
      [lastBucket, 0, 1]
    ],
    {minimumGroupSize: 2, minimumBucketCount: 2}
  );
  try {
    const result = await runner.run();
    expect(result.statuses).toMatchObject({count: lastBucket === 1 ? 1 : 0, complete: 1});
    if (lastBucket === 1) {
      expect(result.rows).toEqual(
        expectedColumns([{firstBucket: 0, lastBucket: 1, members: [0, 1]}])
      );
    }
  } finally {
    runner.destroy();
  }
});

it('preserves the highest original track bit across a 64-bucket interval with alternating bridge tracks', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const observations: EncounterObservation[] = [];
  for (let bucket = 0; bucket < 64; bucket++) {
    const bridge = (bucket % 2) + 1;
    observations.push([bucket, 31, bridge], [bucket, bridge, 0]);
  }
  const runner = fixture(
    device,
    {trackCount: 32, bucketCount: 64, outputCapacity: 1, maximumIterations: 8},
    observations,
    {minimumGroupSize: 2, minimumBucketCount: 64}
  );
  try {
    const result = await runner.run();
    const expected = computeConvoysOracle(observations, 32, 64, 2, 64);
    expect(expected).toEqual([{firstBucket: 0, lastBucket: 63, members: [0, 31]}]);
    expect(result.rows).toEqual(expectedColumns(expected));
    expect(result.statuses).toMatchObject({count: 1, requiredCount: 1, overflow: 0, complete: 1});
  } finally {
    runner.destroy();
  }
});

it.each([
  {maximumIterations: 1, certifySource: true, converged: 0, complete: 0},
  {maximumIterations: 2, certifySource: true, converged: 1, complete: 1},
  {maximumIterations: 2, certifySource: false, converged: 1, complete: 0}
])('publishes solver evidence with $maximumIterations rounds and source certificate $certifySource', async ({
  maximumIterations,
  certifySource,
  converged,
  complete
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const observations = [[0, 1, 0]] as const;
  const runner = fixture(
    device,
    {trackCount: 2, bucketCount: 1, outputCapacity: 1, maximumIterations},
    observations,
    {minimumGroupSize: 2, minimumBucketCount: 1},
    {certifySource}
  );
  try {
    const result = await runner.run();
    expect(result.rows).toEqual(expectedColumns(computeConvoysOracle(observations, 2, 1, 2, 1)));
    expect(result.statuses).toMatchObject({
      count: 1,
      candidateOverflow: 0,
      inputIncomplete: 0,
      complete,
      iterationCount: maximumIterations,
      converged,
      iterationLimitReached: 1 - converged
    });
  } finally {
    runner.destroy();
  }
});
