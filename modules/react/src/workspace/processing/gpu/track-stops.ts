// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUSegmentedReduction} from '@luma.gl/graph/gpu-primitives';
import {
  getGPUTrajectoryMetricsParameterValues,
  GPUTrajectoryMetrics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import {reportProgress} from '../motion-progress';
import {readDurationMilliseconds} from '../motion-time';
import type {ToolImplementation, ToolRun} from '../types';
import {
  GREAT_CIRCLE,
  bindTrajectory,
  checkTrackOutput,
  clampTrackLatitude,
  collectTrackRows,
  describeTrackSource,
  finiteTrackValue,
  packTrajectory,
  readGap,
  readTrackThreshold,
  splitTrackRows,
  stampTrackTime,
  validateTrackCapacity,
  withTrackGraph,
  wrapTrackLongitude,
  type TrackRows
} from './gm-1-tracks';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

const CONTRIBUTORS = ['GPUTrajectorySplit', 'GPUTrajectoryMetrics', 'GPUSegmentedReduction'];
const NO_STOPS = 'No stops match. Check timestamps or relax the speed and duration limits.';
type StopRange = {start: number; end: number; identifier: TrackRows['identifier']};

async function measureStopCenters(input: ToolRun, fixes: TrackRows['fixes'], stops: StopRange[]) {
  const longitude = new Float32Array(fixes.length);
  const latitude = new Float32Array(fixes.length);
  const offsets = new Uint32Array(stops.length + 1);
  let row = 0;
  for (const [index, {start, end}] of stops.entries()) {
    const [originLongitude, originLatitude] = fixes[start].point;
    offsets[index] = row;
    for (let fix = start; fix <= end; fix++) {
      const [longitudeValue, latitudeValue] = fixes[fix].point;
      longitude[row] = wrapTrackLongitude(longitudeValue - originLongitude);
      latitude[row] = latitudeValue - originLatitude;
      row++;
    }
  }
  offsets[stops.length] = row;
  return withTrackGraph(input, 'track-stop-centers', async ({graph, column, submit}) => {
    const segmentOffsets = column('stop-offsets', 'uint32', offsets).view;
    const outputs = [longitude, latitude].map((coordinates, index) => {
      const {buffer, view} = column('stop-sums-' + index, 'float32', stops.length);
      graph.add(
        new GPUSegmentedReduction({
          id: 'stop-center-' + index,
          input: column('stop-coordinates-' + index, 'float32', coordinates.subarray(0, row)).view,
          segmentOffsets,
          output: view,
          operation: 'sum'
        })
      );
      return buffer;
    });
    await submit();
    return Promise.all(
      outputs.map(buffer => readFloat32Buffer(buffer, input.signal, stops.length))
    );
  });
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU treats a moving step at the speed limit as travel. Float32 can also change results near the speed, gap and duration limits or for small movements far from the first fix of a long segment.',
  async run(input) {
    validateTrackCapacity(input, 'Detect stops');
    const gap = readGap(input);
    const speed = readTrackThreshold(Number(input.values['slow']) / 1000, 'Maximum stop speed');
    const duration = readTrackThreshold(
      readDurationMilliseconds(input.values['minutes']),
      'Minimum stop duration'
    );
    const tracks = await collectTrackRows(input);
    const segments = await splitTrackRows(input, tracks, gap);
    if (!segments.length) throw new Error(NO_STOPS);
    const packed = packTrajectory(segments, 'metric');
    const capacity = Math.floor(packed.fixes.length / 2);
    await reportProgress(input, 0.55, 'Finding consecutive slow steps on WebGPU');
    const stops = await withTrackGraph(input, 'track-stops', async context => {
      const {graph, column, submit} = context;
      const count = column('count', 'uint32', 1);
      const overflow = column('overflow', 'uint32', 1);
      const requiredCount = column('required-count', 'uint32', 1);
      const ids = column('ids', 'uint32', capacity);
      const starts = column('starts', 'uint32', capacity);
      const ends = column('ends', 'uint32', capacity);
      graph.add(
        new GPUTrajectoryMetrics({
          ...bindTrajectory(context, 'stops', packed),
          spatialContext: GREAT_CIRCLE,
          parameters: column(
            'limits',
            'float32',
            getGPUTrajectoryMetricsParameterValues({
              stopSpeedThreshold: speed,
              stopMinimumDuration: duration
            })
          ).view,
          output: {
            stops: {
              ids: ids.view,
              startRows: starts.view,
              endRows: ends.view,
              status: {
                count: count.view,
                overflow: overflow.view,
                requiredCount: requiredCount.view
              }
            }
          }
        })
      );
      await submit();
      const {signal} = input;
      const [loss, [stopCount], [required]] = await Promise.all([
        readUint32Buffer(overflow.buffer, signal, 1),
        readUint32Buffer(count.buffer, signal, 1),
        readUint32Buffer(requiredCount.buffer, signal, 1)
      ]);
      checkStatusWord(loss, 'GPUTrajectoryMetrics stop overflow');
      if (stopCount > capacity || stopCount !== required)
        throw new Error('GPUTrajectoryMetrics exceeded its stop capacity.');
      if (!stopCount) throw new Error(NO_STOPS);
      checkTrackOutput(input.outputLimits, {features: stopCount, fields: 6});
      const [segmentIds, startRows, endRows] = await Promise.all([
        readUint32Buffer(ids.buffer, signal, stopCount),
        readUint32Buffer(starts.buffer, signal, stopCount),
        readUint32Buffer(ends.buffer, signal, stopCount)
      ]);
      return Array.from(segmentIds, (segmentId, index): StopRange => {
        const start = startRows[index];
        const end = endRows[index];
        const segment = segments[segmentId];
        if (
          !segment ||
          start < packed.offsets[segmentId] ||
          end >= packed.offsets[segmentId + 1] ||
          end <= start ||
          (index > 0 && start <= endRows[index - 1])
        )
          throw new Error('GPUTrajectoryMetrics returned invalid stop rows.');
        return {start, end, identifier: segment.identifier};
      });
    });
    // The rotated coordinates are for distance. Average geographic offsets from each
    // stop's first fix to keep the CPU engine's centroid definition.
    await reportProgress(input, 0.8, 'Measuring stop centers on WebGPU');
    const [longitudes, latitudes] = await measureStopCenters(input, packed.fixes, stops);
    const features = stops.map(({identifier, start, end}, index): MapFeature => {
      const arrival = packed.fixes[start].time;
      const departure = packed.fixes[end].time;
      const [originLongitude, originLatitude] = packed.fixes[start].point;
      const observations = end - start + 1;
      return {
        type: 'Feature',
        geometry: {
          type: 'Point',
          coordinates: [
            wrapTrackLongitude(
              originLongitude + finiteTrackValue(longitudes[index]) / observations
            ),
            clampTrackLatitude(originLatitude + finiteTrackValue(latitudes[index]) / observations)
          ]
        },
        properties: {
          name: String(identifier),
          track: identifier,
          arrival: stampTrackTime(arrival),
          departure: stampTrackTime(departure),
          observations,
          dwellMinutes: (departure - arrival) / 60000
        }
      };
    });
    input.progress?.(1, 'Track stops complete');
    return {
      name: 'Stops · ' + input.layer.name,
      source:
        describeTrackSource(input, tracks, CONTRIBUTORS) +
        ' · stop speed threshold ' +
        input.values['slow'] +
        ' m/s · dwell at least ' +
        input.values['minutes'] +
        ' min',
      features,
      style: {field: 'dwellMinutes', size: 7}
    };
  }
};

export default implementation;
