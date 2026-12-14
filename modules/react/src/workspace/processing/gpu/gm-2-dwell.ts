// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {GPUGroupStatistics} from '@luma-contributors/analysis/dataframe-analysis';
import {
  getGPUTrajectoryMetricsParameterValues,
  GPUPointInPolygonJoin,
  GPUTrajectoryMetrics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {Coordinate} from '../../../map/projection';
import type {MapLayer} from '../../session';
import {readGroup, readTime} from '../motion-time';
import type {ToolInput, ToolValues} from '../types';
import {
  clampTrackLatitude,
  GREAT_CIRCLE,
  packTrajectory,
  wrapTrackLongitude,
  type TrackRows
} from './gm-1-tracks';
import {runMotionGraph} from './gm-2-graph';
import {checkStatusWord, packPolygonRings, readFloat32Buffer, readUint32Buffer} from './pack';

export const DWELL_EXTENT_ISSUE =
  'Choose the CPU engine for a connected segment that crosses the antimeridian or spans more than 180° of longitude.';

/** Only prepare times and track groups when the selection could straddle the seam. */
export function supportsDwellExtent(input: ToolInput & {values: ToolValues}, gap: number) {
  if (!Number.isFinite(gap) || gap <= 0) return true;
  const {layer, rows, values} = input;
  let west = Infinity;
  let east = -Infinity;
  for (const row of rows) {
    const geometry = layer.features[row].geometry;
    if (geometry.type !== 'Point') return true; // Tool validation diagnoses multipart input.
    west = Math.min(west, geometry.coordinates[0]);
    east = Math.max(east, geometry.coordinates[0]);
  }
  if (east - west <= 180) return true;

  const tracks = new Map<string | number, {longitude: number; time: number}[]>();
  try {
    const readTimestamp = readTime(input);
    for (const row of rows) {
      const {geometry, properties} = layer.features[row];
      if (geometry.type !== 'Point') return true;
      const identifier = readGroup(properties[String(values['track'])], row);
      const fixes = tracks.get(identifier) ?? [];
      fixes.push({longitude: geometry.coordinates[0], time: readTimestamp(row)});
      tracks.set(identifier, fixes);
    }
  } catch {
    return true; // Let the normal execution path report invalid fields or timestamps.
  }
  const maximumGap = BigInt(gap);
  for (const fixes of tracks.values()) {
    fixes.sort((first, second) => first.time - second.time);
    let previous: number | undefined;
    for (const {longitude, time} of fixes) {
      if (
        previous === undefined ||
        time === previous ||
        BigInt(time) - BigInt(previous) > maximumGap
      ) {
        west = longitude;
        east = longitude;
      } else {
        west = Math.min(west, longitude);
        east = Math.max(east, longitude);
        if (east - west > 180) return false;
      }
      previous = time;
    }
  }
  return true;
}

export type DwellStops = {centers: Float32Array; durations: Float32Array; tracks: Float32Array};
type StopRange = {start: number; end: number};

export async function detectDwellStops(
  device: Device,
  signal: AbortSignal,
  segments: TrackRows[],
  trackIndices: ReadonlyMap<TrackRows['identifier'], number>,
  speed: number,
  duration: number
) {
  const packed = packTrajectory(segments, 'metric');
  const capacity = Math.floor(packed.fixes.length / 2);
  return await runMotionGraph(device, signal, 'fleet-stops', async ({graph, storage, submit}) => {
    const starts = storage('stop-starts', 'uint32', capacity);
    const ends = storage('stop-ends', 'uint32', capacity);
    const durations = storage('stop-durations', 'float32', capacity);
    const tracks = storage('stop-tracks', 'uint32', capacity);
    const count = storage('stop-count', 'uint32', 1);
    const overflow = storage('stop-overflow', 'uint32', 1);
    const required = storage('required-stops', 'uint32', 1);
    graph.add(
      new GPUTrajectoryMetrics({
        spatialContext: GREAT_CIRCLE,
        positions: storage('positions', 'float32x2', packed.positions).view,
        timestamps: storage('times', 'uint32x2', packed.timestamps).view,
        trackOffsets: storage('track-offsets', 'uint32', packed.offsets).view,
        parameters: storage(
          'stop-thresholds',
          'float32',
          getGPUTrajectoryMetricsParameterValues({
            stopSpeedThreshold: speed,
            stopMinimumDuration: duration
          })
        ).view,
        output: {
          stops: {
            ids: tracks.view,
            startRows: starts.view,
            endRows: ends.view,
            durations: durations.view,
            status: {count: count.view, overflow: overflow.view, requiredCount: required.view}
          }
        }
      })
    );
    await submit();
    const [[stopCount], [loss], [needed]] = await Promise.all(
      [count, overflow, required].map(({buffer}) => readUint32Buffer(buffer, signal, 1))
    );
    checkStatusWord(loss, 'GPUTrajectoryMetrics stop capacity');
    if (stopCount > capacity || stopCount !== needed)
      throw new Error('GPUTrajectoryMetrics returned incomplete stops.');
    const [startRows, endRows, stopDurations, segmentRows] = await Promise.all([
      readUint32Buffer(starts.buffer, signal, stopCount),
      readUint32Buffer(ends.buffer, signal, stopCount),
      readFloat32Buffer(durations.buffer, signal, stopCount),
      readUint32Buffer(tracks.buffer, signal, stopCount)
    ]);
    const stopTracks = new Float32Array(stopCount);
    const ranges = Array.from(segmentRows, (segmentIndex, index) => {
      const segment = segments[segmentIndex];
      const track = segment && trackIndices.get(segment.identifier);
      const start = startRows[index];
      const end = endRows[index];
      if (
        track === undefined ||
        start < packed.offsets[segmentIndex] ||
        end >= packed.offsets[segmentIndex + 1] ||
        end <= start ||
        (index > 0 && start <= endRows[index - 1]) ||
        !Number.isFinite(stopDurations[index])
      )
        throw new Error('GPUTrajectoryMetrics returned invalid stop rows. Choose the CPU engine.');
      stopTracks[index] = track;
      return {start, end};
    });
    return {fixes: packed.fixes, ranges, durations: stopDurations, tracks: stopTracks};
  });
}

/** Average the original geographic offsets, independently of the distance frame. */
export async function measureDwellCenters(
  device: Device,
  signal: AbortSignal,
  fixes: TrackRows['fixes'],
  ranges: StopRange[],
  origin: Coordinate
) {
  const offsets = new Uint32Array(ranges.length + 1);
  const longitudes = new Float32Array(fixes.length);
  const latitudes = new Float32Array(fixes.length);
  let row = 0;
  for (const [index, {start, end}] of ranges.entries()) {
    const [longitude, latitude] = fixes[start].point;
    offsets[index] = row;
    for (let fix = start; fix <= end; fix++) {
      const point = fixes[fix].point;
      longitudes[row] = wrapTrackLongitude(point[0] - longitude);
      latitudes[row] = point[1] - latitude;
      row++;
    }
  }
  offsets[ranges.length] = row;
  const [longitudeSums, latitudeSums] = await runMotionGraph(
    device,
    signal,
    'fleet-centers',
    async ({graph, storage, submit}) => {
      const segmentOffsets = storage('offsets', 'uint32', offsets).view;
      const buffers = [longitudes, latitudes].map((values, axis) => {
        const sums = storage(`center-sums-${axis}`, 'float32', ranges.length);
        graph.add(
          new GPUSegmentedReduction({
            id: `dwell-centers-${axis}`,
            segmentOffsets,
            operation: 'sum',
            input: storage(`coordinate-offsets-${axis}`, 'float32', values.subarray(0, row)).view,
            output: sums.view
          })
        );
        return sums.buffer;
      });
      await submit();
      return await Promise.all(
        buffers.map(buffer => readFloat32Buffer(buffer, signal, ranges.length))
      );
    }
  );
  const centers = new Float32Array(ranges.length * 2);
  for (const [index, {start, end}] of ranges.entries()) {
    if (!Number.isFinite(longitudeSums[index]) || !Number.isFinite(latitudeSums[index]))
      throw new RangeError('WebGPU returned nonfinite stop centers. Choose the CPU engine.');
    const [longitude, latitude] = fixes[start].point;
    const observations = end - start + 1;
    centers[2 * index] =
      wrapTrackLongitude(longitude + longitudeSums[index] / observations) - origin[0];
    centers[2 * index + 1] =
      clampTrackLatitude(latitude + latitudeSums[index] / observations) - origin[1];
  }
  return centers;
}

export type ZoneDwell = {
  visits: Uint32Array;
  tracks: Uint32Array;
  durations: Float32Array;
  means: Float32Array;
};

export async function summarizeDwellZones(
  device: Device,
  signal: AbortSignal,
  zones: MapLayer,
  origin: Coordinate,
  stops: DwellStops,
  candidateCapacity: number
): Promise<ZoneDwell> {
  const polygons = packPolygonRings(
    {layer: zones, layers: [zones], kind: 'polygon', rows: zones.features.map((_, index) => index)},
    origin
  );
  const {count} = zones;
  return await runMotionGraph(device, signal, 'fleet-zones', async ({graph, storage, submit}) => {
    const zoneKeys = createTransientView(graph, 'stop-zones', 'uint32', stops.durations.length);
    const joinOverflow = storage('join-overflow', 'uint32', 1);
    const uncertain = storage('join-uncertain', 'uint32', 1);
    graph.add(
      new GPUPointInPolygonJoin({
        points: {
          kind: 'points',
          positions: storage('stop-centers', 'float32x2', stops.centers).view
        },
        polygons: {
          kind: 'polygons',
          positions: storage('zone-vertices', 'float32x2', polygons.vertices).view,
          featureOffsets: storage('zone-features', 'uint32', polygons.featureOffsets).view,
          polygonOffsets: storage('zone-polygons', 'uint32', polygons.polygonOffsets).view,
          ringOffsets: storage('zone-rings', 'uint32', polygons.ringOffsets).view
        },
        boundaryRule: 'closed',
        candidateCapacity,
        output: {
          pointFeatureIds: zoneKeys,
          status: {overflow: joinOverflow.view, uncertainCount: uncertain.view}
        }
      })
    );
    const visits = storage('zone-visits', 'uint32', count);
    const tracks = storage('zone-tracks', 'uint32', count);
    const durations = storage('zone-durations', 'float32', count);
    const means = storage('zone-means', 'float32', count);
    const groupCount = storage('zone-count', 'uint32', 1);
    const groupOverflow = storage('zone-overflow', 'uint32', 1);
    graph.add(
      new GPUGroupStatistics({
        keys: zoneKeys,
        keyCount: count,
        scaleMode: 'per-group',
        columns: [
          {
            values: storage('stop-durations', 'float32', stops.durations).view,
            statistics: ['sum', 'mean'],
            output: {sum: durations.view, mean: means.view}
          },
          {
            values: storage('stop-tracks', 'float32', stops.tracks).view,
            statistics: ['uniqueCount'],
            output: {uniqueCount: tracks.view}
          }
        ],
        output: {
          keys: createTransientView(graph, 'zone-keys', 'uint32', count),
          rowCount: visits.view,
          status: {count: groupCount.view, overflow: groupOverflow.view}
        }
      })
    );
    await submit();
    const [
      [[joinLoss], [uncertainCount], [groupLoss], [groups]],
      visitCounts,
      trackCounts,
      durationSums,
      durationMeans
    ] = await Promise.all([
      Promise.all(
        [joinOverflow, uncertain, groupOverflow, groupCount].map(({buffer}) =>
          readUint32Buffer(buffer, signal, 1)
        )
      ),
      readUint32Buffer(visits.buffer, signal, count),
      readUint32Buffer(tracks.buffer, signal, count),
      readFloat32Buffer(durations.buffer, signal, count),
      readFloat32Buffer(means.buffer, signal, count)
    ]);
    if (joinLoss)
      throw new RangeError(
        `GPUPointInPolygonJoin exceeded the ${candidateCapacity} stop-zone candidate limit. Filter the input or choose the CPU engine.`
      );
    checkStatusWord(uncertainCount, 'GPUPointInPolygonJoin uncertain matches');
    checkStatusWord(groupLoss, 'GPUGroupStatistics zone capacity');
    if (groups !== count) throw new Error('GPUGroupStatistics returned incomplete zones.');
    return {
      visits: visitCounts,
      tracks: trackCounts,
      durations: durationSums,
      means: durationMeans
    };
  });
}
