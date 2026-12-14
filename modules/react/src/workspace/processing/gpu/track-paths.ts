// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUGeodesicPairs,
  GPUTrajectoryMetrics
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import type {Coordinate} from '../../../map/projection';
import {reportProgress} from '../motion-progress';
import type {ToolImplementation} from '../types';
import {
  GREAT_CIRCLE,
  NO_PATHS,
  bindTrajectory,
  checkTrackOutput,
  collectTrackRows,
  describeTrackSource,
  finiteTrackValue,
  packTrajectory,
  readGap,
  splitTrackRows,
  stampTrackTime,
  validateTrackCapacity,
  withTrackGraph,
  wrapTrackLongitude,
  type TrackRows
} from './gm-1-tracks';
import {getFloat32Summary} from './gv-7-precision';
import {readFloat32Buffer} from './pack';

const CONTRIBUTORS = ['GPUTrajectorySplit', 'GPUTrajectoryMetrics', 'GPUGeodesicPairs'];

export function drawTrackPath(fixes: TrackRows['fixes']): MapFeature['geometry'] {
  let line: Coordinate[] = [fixes[0].point];
  const lines = [line];
  for (let index = 1; index < fixes.length; index++) {
    const [previousLongitude, previousLatitude] = fixes[index - 1].point;
    const [longitude, latitude] = fixes[index].point;
    const delta = longitude - previousLongitude;
    if (Math.abs(delta) > 180) {
      const seam = previousLongitude > 0 ? 180 : -180;
      const wrapped = wrapTrackLongitude(delta);
      const fraction = wrapped ? (seam - previousLongitude) / wrapped : 0;
      const intersection = previousLatitude + fraction * (latitude - previousLatitude);
      line.push([seam, intersection]);
      line = [[-seam, intersection]];
      lines.push(line);
    }
    line.push(fixes[index].point);
  }
  return lines.length === 1
    ? {type: 'LineString', coordinates: lines[0]}
    : {type: 'MultiLineString', coordinates: lines};
}

const implementation: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 in a coordinate frame centered on each path, so small movements far from its first fix and gaps close to the limit can differ.',
  async run(input) {
    validateTrackCapacity(input, 'Build paths');
    const gap = readGap(input);
    const tracks = await collectTrackRows(input);
    const segments = await splitTrackRows(input, tracks, gap);
    if (!segments.length) throw new Error(NO_PATHS);
    const count = segments.length;
    checkTrackOutput(input.outputLimits, {features: count, fields: 10});
    const packed = packTrajectory(segments, 'metric');
    const targets = new Float32Array(count * 2);
    for (let index = 0; index < count; index++) {
      const last = (packed.offsets[index + 1] - 1) * 2;
      targets[index * 2] = packed.positions[last];
      targets[index * 2 + 1] = packed.positions[last + 1];
    }
    await reportProgress(input, 0.55, 'Measuring path lengths and speeds on WebGPU');
    const metrics = await withTrackGraph(input, 'track-paths', async context => {
      const {graph, column, submit} = context;
      const lengths = column('lengths', 'float32', count);
      const meanSpeeds = column('mean-speeds', 'float32', count);
      const peakSpeeds = column('peak-speeds', 'float32', count);
      const displacements = column('displacements', 'float32', count);
      graph.add(
        new GPUTrajectoryMetrics({
          ...bindTrajectory(context, 'paths', packed),
          spatialContext: GREAT_CIRCLE,
          output: {
            trackLengths: lengths.view,
            averageSpeeds: meanSpeeds.view,
            maximumSpeeds: peakSpeeds.view
          }
        })
      );
      graph.add(
        new GPUGeodesicPairs({
          id: 'path-displacements',
          origins: column('origins', 'float32x2', new Float32Array(count * 2)).view,
          targets: column('targets', 'float32x2', targets).view,
          spatialContext: GREAT_CIRCLE,
          output: {distances: displacements.view}
        })
      );
      return submit().then(() =>
        Promise.all(
          [lengths, meanSpeeds, peakSpeeds, displacements].map(({buffer}) =>
            readFloat32Buffer(buffer, input.signal, count)
          )
        )
      );
    });
    const [lengths, means, peaks, displacements] = metrics;
    const features = segments.map(({fixes, identifier}, index): MapFeature => {
      const start = fixes[0].time;
      const end = fixes[fixes.length - 1].time;
      return {
        type: 'Feature',
        geometry: drawTrackPath(fixes),
        properties: {
          name: String(identifier),
          track: identifier,
          started: stampTrackTime(start),
          ended: stampTrackTime(end),
          observations: fixes.length,
          meters: finiteTrackValue(lengths[index]),
          seconds: (end - start) / 1000,
          meanSpeed: finiteTrackValue(means[index]) * 1000,
          maximumSpeed: finiteTrackValue(peaks[index]) * 1000,
          displacementMeters: finiteTrackValue(displacements[index])
        }
      };
    });
    input.progress?.(1, 'Track paths complete');
    return {
      name: 'Paths · ' + input.layer.name,
      source: describeTrackSource(input, tracks, CONTRIBUTORS),
      features,
      summary: getFloat32Summary({...input.layer, keys: []}, ['meters', 'displacementMeters']),
      style: {field: 'meters', size: 4}
    };
  }
};

export default implementation;
