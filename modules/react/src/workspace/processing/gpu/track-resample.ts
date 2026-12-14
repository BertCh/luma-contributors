// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUTrajectoryClockWordParameterValues,
  GPUTrajectoryMetrics,
  GPUTrajectoryResample
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import {reportProgress} from '../motion-progress';
import type {ToolImplementation, ToolRun} from '../types';
import {checkColumnCapacity} from './column-graph';
import {
  GREAT_CIRCLE,
  NO_PATHS,
  bindTrajectory,
  checkTrackOutput,
  clampTrackLatitude,
  collectTrackRows,
  describeTrackSource,
  finiteTrackValue,
  packMetricPositions,
  packTrajectory,
  readGap,
  splitTrackRows,
  stampTrackTime,
  validateTrackCapacity,
  withTrackGraph,
  wrapTrackLongitude,
  type TrackRows
} from './gm-1-tracks';
import {readFloat32Buffer} from './pack';

const CONTRIBUTORS = ['GPUTrajectorySplit', 'GPUTrajectoryResample', 'GPUTrajectoryMetrics'];
const MAXIMUM_SAMPLES = 100_000;
const MAXIMUM_CLOCK_TICKS = 2 ** 24;
const CLOCK_INTERVAL =
  'WebGPU resampling requires an interval of whole milliseconds. Choose the CPU engine for this interval.';
const CLOCK_RANGE =
  'WebGPU resampling needs clock progress within 16,777,216 ticks. Filter to a shorter time span or choose the CPU engine.';
type SampleSegment = {segment: TrackRows; outputStart: number};
type SampleGroup = {sampleCount: number; tick: number; segments: SampleSegment[]};

function isWholeMillisecondInterval(interval: number) {
  return Number.isSafeInteger(interval) && interval >= 1;
}

function readIntervalMilliseconds(input: Pick<ToolRun, 'values'>) {
  const seconds = Number(input.values['interval']);
  const interval = Math.round(seconds * 1000);
  // Decimal seconds such as 1.001 can multiply to just below an integer.
  return interval / 1000 === seconds ? interval : NaN;
}

function greatestCommonDivisor(left: number, right: number) {
  while (right) {
    const remainder = left % right;
    left = right;
    right = remainder;
  }
  return left;
}

export function planTrackSamples(
  segments: TrackRows[],
  interval: number,
  outputLimits?: ToolRun['outputLimits']
) {
  if (!isWholeMillisecondInterval(interval)) throw new Error(CLOCK_INTERVAL);
  const groups = new Map<string, SampleGroup>();
  let count = 0;
  for (const segment of segments) {
    const {fixes} = segment;
    const start = fixes[0].time;
    const span = fixes[fixes.length - 1].time - start;
    if (!Number.isSafeInteger(span)) throw new Error(CLOCK_RANGE);
    const sampleCount = Math.floor(span / interval) + 1;
    if (count + sampleCount > MAXIMUM_SAMPLES)
      throw new Error('Increase the interval to keep at most 100,000 resampled points.');
    // A segment's own clock can use coarse ticks even if another segment needs finer ticks.
    let tick = interval;
    for (const fix of fixes) {
      if (tick === 1) break;
      tick = greatestCommonDivisor(tick, fix.time - start);
    }
    if (span / tick > MAXIMUM_CLOCK_TICKS) throw new Error(CLOCK_RANGE);
    const key = sampleCount + '-' + tick;
    const group = groups.get(key) ?? {sampleCount, tick, segments: []};
    group.segments.push({segment, outputStart: count});
    groups.set(key, group);
    count += sampleCount;
  }
  checkTrackOutput(outputLimits, {features: count, fields: 5});
  return {groups, count};
}

export function publishTrackSamples(
  features: MapFeature[],
  {segments, sampleCount, tick}: SampleGroup,
  interval: number,
  positions: Float32Array,
  stepSpeeds: Float32Array,
  offsets: Uint32Array
) {
  for (const [index, {segment, outputStart}] of segments.entries()) {
    const {fixes, identifier} = segment;
    const first = fixes[0];
    let next = 1;
    for (let sampleIndex = 0; sampleIndex < sampleCount; sampleIndex++) {
      const elapsed = sampleIndex * interval;
      const time = first.time + elapsed;
      // Attach the measured arriving leg to the feature. At a fix the workspace attributes
      // it to the incoming step, even though the adjacent segments share that position.
      while (next < fixes.length - 1 && fixes[next].time < time) next++;
      const offset = (index * sampleCount + sampleIndex) * 2;
      const longitude = finiteTrackValue(positions[offset]);
      const latitude = finiteTrackValue(positions[offset + 1]);
      const before = fixes[next - 1];
      const after = fixes[next];
      const observed = time === before.time ? before : time === after.time ? after : undefined;
      features[outputStart + sampleIndex] = {
        type: 'Feature',
        geometry: {
          type: 'Point',
          coordinates: observed?.point ?? [
            wrapTrackLongitude(first.point[0] + longitude),
            clampTrackLatitude(first.point[1] + latitude)
          ]
        },
        properties: {
          track: identifier,
          time: stampTrackTime(time),
          elapsedSeconds: elapsed / 1000,
          interpolated: !observed,
          stepSpeed: finiteTrackValue(stepSpeeds[offsets[index] + next]) * (1000 / tick)
        }
      };
    }
  }
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32, so gaps near the limit and tiny movements far from a segment’s first fix can differ. For whole-second workspace intervals, choose CPU if a segment exceeds the WebGPU clock precision limit.',
  async run(input) {
    const device = validateTrackCapacity(input, 'Resample tracks');
    const gap = readGap(input);
    const interval = readIntervalMilliseconds(input);
    if (!isWholeMillisecondInterval(interval)) throw new Error(CLOCK_INTERVAL);
    const tracks = await collectTrackRows(input);
    const segments = await splitTrackRows(input, tracks, gap);
    if (!segments.length) throw new Error(NO_PATHS);
    const {groups, count} = planTrackSamples(segments, interval, input.outputLimits);
    // Dense results can be larger than the observation buffers checked in the split pass.
    const largestSampleBinding = Math.max(
      ...Array.from(groups.values(), ({sampleCount, segments}) => 8 * sampleCount * segments.length)
    );
    checkColumnCapacity(
      device,
      'Resample tracks',
      count,
      MAXIMUM_SAMPLES,
      largestSampleBinding,
      256 * input.rows.length + 16 * count,
      'samples'
    );
    await reportProgress(input, 0.55, 'Resampling tracks on WebGPU');
    const features = await withTrackGraph(input, 'track-resample', async context => {
      const {graph, column, submit} = context;
      const builds = Array.from(groups, ([key, group]) => {
        const {sampleCount, tick, segments} = group;
        const name = 'samples-' + key;
        const clock = column(
          name + '-clock',
          'uint32',
          getGPUTrajectoryClockWordParameterValues({start: 0n, step: interval / tick})
        ).view;
        const groupSegments = segments.map(({segment}) => segment);
        const packed = packTrajectory(groupSegments, 'local', tick);
        const trajectory = bindTrajectory(context, name, packed);
        const samples = column(name + '-positions-out', 'float32x2', sampleCount * segments.length);
        const stepSpeeds = column(name + '-speeds-out', 'float32', packed.fixes.length);
        graph.add(
          new GPUTrajectoryResample({
            ...trajectory,
            id: name,
            clock,
            sampleCount,
            spacing: 'clock',
            output: {samples: samples.view}
          })
        );
        graph.add(
          new GPUTrajectoryMetrics({
            ...trajectory,
            id: name + '-metrics',
            positions: column(
              name + '-metric-positions',
              'float32x2',
              packMetricPositions(groupSegments, packed.fixes.length)
            ).view,
            spatialContext: GREAT_CIRCLE,
            output: {stepSpeeds: stepSpeeds.view}
          })
        );
        return {group, samples, stepSpeeds, offsets: packed.offsets};
      });
      await submit();
      const output = new Array<MapFeature>(count);
      for (const {group, samples, stepSpeeds, offsets} of builds) {
        const [positions, speeds] = await Promise.all([
          readFloat32Buffer(samples.buffer, input.signal, samples.view.length * 2),
          readFloat32Buffer(stepSpeeds.buffer, input.signal, stepSpeeds.view.length)
        ]);
        publishTrackSamples(output, group, interval, positions, speeds, offsets);
      }
      return output;
    });
    input.progress?.(1, 'Track resampling complete');
    return {
      name: 'Resampled · ' + input.layer.name,
      source:
        describeTrackSource(input, tracks, CONTRIBUTORS) +
        ' · every ' +
        input.values['interval'] +
        ' s',
      features,
      style: {field: 'stepSpeed'}
    };
  }
};

export default implementation;
