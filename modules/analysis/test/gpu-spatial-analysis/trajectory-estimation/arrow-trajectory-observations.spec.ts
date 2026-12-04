// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it, vi} from 'vitest';
import {CPUTrajectorySplitOperation} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-split-operation';
import {
  getGPUMapMatchingParameterValues,
  GPUMapMatching
} from '../../../src/gpu-network/map-matching/gpu-map-matching';
import {
  getGPUTrajectorySplitParameterValues,
  GPUTrajectorySplit
} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-split';
import {
  GPUTrajectorySplitOperation,
  type TrajectorySplitOperationProps
} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-split-operation';
import {GPUTrajectoryTrackRelativeTimes} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-track-relative-times';
import {prepareTrajectoryObservationsFromArrow} from '../../../src/gpu-spatial-analysis/trajectory-estimation/prepare-arrow-trajectory-observations';
import {readFloat32, readUint32} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {withTrajectoryGraphFixture} from './arrow-trajectory-graph-fixture';
import {
  decodePackedTicks,
  expectedPackedPositions,
  expectedTrackRelativeTicks,
  GAP_SEGMENTS,
  makeArrowTrackTable,
  makeTextTrackTable,
  makeThresholdTrackTable,
  PACKED_TICKS,
  TRACK_COLUMNS
} from './arrow-trajectory-observations-oracle';

async function cleanTracks(
  device: Device,
  prepared: ReturnType<typeof prepareTrajectoryObservationsFromArrow>,
  maximumGap: number,
  rowCount: number,
  segmentCapacity: number
) {
  return withTrajectoryGraphFixture(device, async fixture => {
    const positions = fixture.input('float32x2', prepared.positions);
    const timestamps = fixture.input('uint32x2', prepared.timeWords);
    const trackOffsets = fixture.input('uint32', prepared.trackOffsets);
    const temporalContext = prepared.timeWordsTemporalContext;
    const relative = fixture.output('float32', rowCount);
    fixture.graph.add(
      new GPUTrajectoryTrackRelativeTimes({
        timestamps,
        trackOffsets,
        temporalContext,
        output: relative.view
      })
    );

    const segmentOffsets = fixture.output('uint32', segmentCapacity + 1);
    const segmentTracks = fixture.output('uint32', segmentCapacity);
    const rowIds = fixture.output('uint32', rowCount);
    const cleanedTimestamps = fixture.output('uint32x2', rowCount);
    const count = fixture.output('uint32', 1);
    const overflow = fixture.output('uint32', 1);
    fixture.graph.add(
      new GPUTrajectorySplit({
        mode: 'gap',
        positions,
        timestamps,
        trackOffsets,
        temporalContext,
        parameters: fixture.input('float32', getGPUTrajectorySplitParameterValues({maximumGap})),
        output: {
          segmentOffsets: segmentOffsets.view,
          segmentTracks: segmentTracks.view,
          rowIds: rowIds.view,
          timestamps: cleanedTimestamps.view,
          status: {count: count.view, overflow: overflow.view}
        }
      })
    );
    return fixture.run(async () => ({
      relative: await readFloat32(relative.buffer, rowCount),
      count: (await readUint32(count.buffer, 1))[0],
      overflow: (await readUint32(overflow.buffer, 1))[0],
      offsets: await readUint32(segmentOffsets.buffer, segmentCapacity + 1),
      tracks: await readUint32(segmentTracks.buffer, segmentCapacity),
      rows: await readUint32(rowIds.buffer, rowCount),
      ticks: decodePackedTicks(await readUint32(cleanedTimestamps.buffer, rowCount * 2))
    }));
  });
}

it('passes exact sliced Arrow time words to GPU time differences and gap cleaning', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareTrajectoryObservationsFromArrow({
    ...TRACK_COLUMNS,
    table: makeArrowTrackTable()
  });
  const result = await cleanTracks(device, prepared, 6, 7, 3);
  expect(result.relative).toEqual(expectedTrackRelativeTicks());
  expect(result.count).toBe(3);
  expect(result.overflow).toBe(0);
  expect(result.offsets).toEqual([0, 2, 4, 7]);
  expect(result.tracks).toEqual([0, 0, 1]);
  expect(
    result.offsets
      .slice(0, -1)
      .map((first, segment) =>
        result.rows.slice(first, result.offsets[segment + 1]).map(row => prepared.sourceRows[row])
      )
  ).toEqual(GAP_SEGMENTS);
  expect(result.ticks).toEqual(PACKED_TICKS);
});

it.each([
  1_000_000_000n,
  4_294_968_320n,
  1n << 55n
])('splits a one-tick excess over the exact packed float32 threshold %s', async maximumGap => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareTrajectoryObservationsFromArrow({
    ...TRACK_COLUMNS,
    table: makeThresholdTrackTable(maximumGap)
  });
  const result = await cleanTracks(device, prepared, Number(maximumGap), 4, 2);
  expect(result.ticks).toEqual([0n, 1n, maximumGap + 2n, maximumGap + 3n]);
  expect(result.ticks[2] - result.ticks[1]).toBe(maximumGap + 1n);
  expect(result.count).toBe(2);
  expect(result.overflow).toBe(0);
  expect(result.offsets).toEqual([0, 2, 4]);
  expect(result.rows).toEqual([0, 1, 2, 3]);
});

it('splits the one-tick excess over 2^53 in both graph operation forms', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const threshold = 1n << 53n;
  const prepared = prepareTrajectoryObservationsFromArrow({
    ...TRACK_COLUMNS,
    table: makeThresholdTrackTable(threshold)
  });
  const timestamps = decodePackedTicks(prepared.timeWords);
  expect(timestamps[2] - timestamps[1]).toBe(threshold + 1n);
  const props: TrajectorySplitOperationProps = {
    mode: 'gap',
    positions: 'positions',
    timestamps: 'timestamps',
    timestampFormat: 'uint32x2',
    temporalContext: prepared.timeWordsTemporalContext,
    trackOffsets: 'trackOffsets',
    parameters: 'parameters',
    rowCount: 4,
    segmentCapacity: 2,
    rowCapacity: 4,
    output: {
      segmentOffsets: 'segmentOffsets',
      segmentTracks: 'segmentTracks',
      rowIds: 'rowIds',
      status: {count: 'count', requiredCount: 'requiredCount', overflow: 'overflow'}
    }
  };
  const inputs = {
    positions: {format: 'float32x2' as const, values: prepared.positions},
    timestamps: {format: 'uint32x2' as const, values: prepared.timeWords},
    trackOffsets: {format: 'uint32' as const, values: prepared.trackOffsets},
    parameters: {
      format: 'float32' as const,
      values: getGPUTrajectorySplitParameterValues({maximumGap: Number(threshold)})
    }
  };
  const expected = {
    count: [2],
    requiredCount: [2],
    overflow: [0],
    segmentOffsets: [0, 2, 4],
    segmentTracks: [0, 0],
    rowIds: [0, 1, 2, 3]
  };
  for (const Operation of [CPUTrajectorySplitOperation, GPUTrajectorySplitOperation]) {
    const result = await runOperationGraph(device, {
      inputs,
      operations: [new Operation(props)],
      outputs: Object.keys(expected)
    });
    for (const [name, values] of Object.entries(expected)) {
      expect(Array.from(result[name]), `${Operation.name} ${name}`).toEqual(values);
    }
  }
});

it('maps interleaved CSV tracks to two directed roads in the returned local frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const prepared = prepareTrajectoryObservationsFromArrow({
    ...TRACK_COLUMNS,
    table: makeTextTrackTable(),
    timestampUnit: 'nanosecond'
  });
  const result = await withTrajectoryGraphFixture(device, async fixture => {
    const matchedEdges = fixture.output('uint32', 7);
    const snappedPositions = fixture.output('float32x2', 7);
    const breaks = fixture.output('uint32', 7);
    const matchedCount = fixture.output('uint32', 1);
    const candidateOverflow = fixture.output('uint32', 1);
    fixture.graph.add(
      new GPUMapMatching({
        positions: fixture.input('float32x2', prepared.positions),
        trackOffsets: fixture.input('uint32', prepared.trackOffsets),
        spatialContext: prepared.spatialContext,
        topology: {
          nodePositions: fixture.input('float32x2', Float32Array.of(0, 0, 12, 0, 0, 20, 12, 20)),
          offsets: fixture.input('uint32', Uint32Array.of(0, 1, 1, 2, 2)),
          neighbors: fixture.input('uint32', Uint32Array.of(1, 3))
        },
        parameters: fixture.input(
          'float32',
          getGPUMapMatchingParameterValues({
            spatialContext: prepared.spatialContext,
            sigma: 1,
            beta: 2,
            searchRadius: 3
          })
        ),
        bounds: {minimum: [-4, -4], maximum: [16, 24]},
        cellSize: 4,
        candidateCount: 1,
        output: {
          matchedEdges: matchedEdges.view,
          snappedPositions: snappedPositions.view,
          breaks: breaks.view,
          matchedCount: matchedCount.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );
    return fixture.run(async () => ({
      edges: await readUint32(matchedEdges.buffer, 7),
      snapped: await readFloat32(snappedPositions.buffer, 14),
      breaks: await readUint32(breaks.buffer, 7),
      count: await readUint32(matchedCount.buffer, 1),
      overflow: await readUint32(candidateOverflow.buffer, 1)
    }));
  });
  expect(result.overflow).toEqual([0]);
  expect(result.count).toEqual([7]);
  expect(result.edges).toEqual([0, 0, 0, 0, 1, 1, 1]);
  expect(result.breaks).toEqual([0, 0, 0, 0, 0, 0, 0]);
  const positions = expectedPackedPositions();
  for (let row = 0; row < 7; row++) {
    // Projection on a horizontal segment preserves east and replaces north with the road's north.
    expect(Math.abs(result.snapped[row * 2] - positions[row * 2])).toBeLessThan(0.0001);
    expect(result.snapped[row * 2 + 1]).toBe(row < 4 ? 0 : 20);
  }
});

it.each(['setup', 'compilation'])('releases test-owned buffers after %s fails', async stage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const destroyed = vi.fn();
  const fail = () => {
    throw new Error(`${stage} failed`);
  };
  await expect(
    withTrajectoryGraphFixture(device, async fixture => {
      const {buffer} = fixture.output('uint32', 1);
      const destroy = buffer.destroy.bind(buffer);
      vi.spyOn(buffer, 'destroy').mockImplementation(() => {
        destroy();
        destroyed();
      });
      if (stage === 'setup') fail();
      vi.spyOn(fixture.graph, 'compile').mockImplementationOnce(fail);
      await fixture.run(async () => {});
    })
  ).rejects.toThrow(`${stage} failed`);
  expect(destroyed).toHaveBeenCalledTimes(1);
});
