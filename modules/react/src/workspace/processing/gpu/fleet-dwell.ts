// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getGPUGroupStatisticsMaximumGroupCount} from '@luma-contributors/analysis/dataframe-analysis';
import type {MapDataset, MapLayer} from '../../session';
import {reportProgress} from '../motion-progress';
import {readDurationMilliseconds} from '../motion-time';
import type {ToolImplementation, ToolInput, ToolRun, ToolValues} from '../types';
import {preserveVectorSummary} from '../vector-common';
import {collectTrackRows, splitTrackRows} from './gm-1-tracks';
import {
  detectDwellStops,
  DWELL_EXTENT_ISSUE,
  measureDwellCenters,
  supportsDwellExtent,
  summarizeDwellZones,
  type ZoneDwell
} from './gm-2-dwell';
import {
  checkMotionCapacity,
  checkMotionOutput,
  MAXIMUM_MOTION_ROWS,
  requireMotionDevice
} from './gm-2-graph';
import {supportsSpatialLimits} from './gv-5-graph';

const OPERATION = 'Dwell by zone';
const CONTRIBUTORS = [
  'GPUTrajectorySplit',
  'GPUTrajectoryMetrics',
  'GPUSegmentedReduction',
  'GPUPointInPolygonJoin',
  'GPUGroupStatistics'
];
const MAXIMUM_ZONE_VERTICES = 500_000;
const MAXIMUM_STOP_CANDIDATES = 500_000;
const MAXIMUM_POSSIBLE_STOP_ZONE_PAIRS = 25_000_000;
const MILLISECONDS_PER_MINUTE = 60_000;
const OUTPUT_FIELDS = ['visits', 'tracks', 'dwellMinutes', 'meanMinutes'];

function checkDwellZones(zones: MapLayer, device?: ToolRun['device']) {
  const limits = device?.limits ?? {maxBufferSize: Infinity, maxStorageBufferBindingSize: Infinity};
  const maximumZones = device
    ? Math.min(MAXIMUM_MOTION_ROWS, getGPUGroupStatisticsMaximumGroupCount(device))
    : MAXIMUM_MOTION_ROWS;
  checkMotionCapacity(
    limits,
    OPERATION,
    'zones',
    zones.count,
    maximumZones,
    zones.count * 16,
    zones.count * 256
  );
  let vertexCount = 0;
  for (const {geometry} of zones.features) {
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('Choose polygon zones.');
    const polygons = geometry.type === 'Polygon' ? [geometry.coordinates] : geometry.coordinates;
    for (const polygon of polygons) {
      for (const ring of polygon) vertexCount += ring.length;
    }
  }
  const geometryBytes = zones.count * 128 + vertexCount * 96;
  checkMotionCapacity(
    limits,
    OPERATION,
    'zone vertices',
    vertexCount,
    MAXIMUM_ZONE_VERTICES,
    vertexCount * 16,
    geometryBytes
  );
  return geometryBytes;
}

function supportsDwell(
  input: ToolInput & {values: ToolValues} & Pick<ToolRun, 'device' | 'engine'>
) {
  const zones = input.layers.find(layer => layer.id === input.values['zones']);
  if (zones?.kind === 'polygon') {
    try {
      checkDwellZones(zones, input.device);
    } catch (error) {
      if (error instanceof RangeError) return supportsSpatialLimits(input, error.message);
      // Normal execution reports invalid zone geometry.
    }
  }
  return supportsDwellExtent(input, Math.fround(readDurationMilliseconds(input.values['gap'])));
}

export function assembleDwell(
  input: ToolRun,
  zones: MapLayer,
  trackCount: number,
  detected: number,
  table?: ZoneDwell,
  contributors: readonly string[] = CONTRIBUTORS
): MapDataset {
  let assigned = 0;
  const features = zones.features.map((zone, index) => {
    const visits = table?.visits[index] ?? 0;
    const dwellMinutes = (table?.durations[index] ?? 0) / MILLISECONDS_PER_MINUTE;
    const meanMinutes = visits && table ? table.means[index] / MILLISECONDS_PER_MINUTE : null;
    const tracks = table?.tracks[index] ?? 0;
    if (
      !Number.isFinite(dwellMinutes) ||
      (visits && !Number.isFinite(meanMinutes)) ||
      tracks > visits
    )
      throw new Error('GPUGroupStatistics returned invalid zone totals. Choose the CPU engine.');
    assigned += visits;
    return {...zone, properties: {...zone.properties, visits, tracks, dwellMinutes, meanMinutes}};
  });
  if (assigned > detected) throw new Error('WebGPU assigned a stop to more than one zone.');
  const {gap, slow, minutes} = input.values;
  const engine = contributors.length
    ? `WebGPU (${contributors.join(', ')})`
    : 'WebGPU engine · fewer than two selected observations';
  return preserveVectorSummary(
    zones,
    {
      name: 'Dwell by zone · ' + input.layer.name,
      source: `${input.layer.name} · ${trackCount} tracks · gap threshold ${gap} min · moving steps below ${slow} m/s · dwell at least ${minutes} min · ${zones.name} · ${assigned} of ${detected} stops inside zones · ${engine}`,
      summary: [
        {label: 'Detected stops', value: detected},
        {label: 'Inside zones', value: assigned},
        {label: 'Unassigned', value: detected - assigned}
      ],
      style: {field: 'dwellMinutes', palette: 'Viridis'},
      features
    },
    OUTPUT_FIELDS
  );
}

const fleetDwell: ToolImplementation = {
  contributors: CONTRIBUTORS,
  difference:
    'WebGPU uses float32 and treats a moving step exactly at the speed limit as travel. Use CPU for segments that cross the antimeridian or span more than 180° of longitude, or when a stop near a cutoff or zone edge needs higher precision.',
  supports: supportsDwell,
  async run(input) {
    const device = requireMotionDevice(input, OPERATION);
    const {signal, rows, values} = input;
    const zones = input.layers.find(layer => layer.id === values['zones']);
    if (zones?.kind !== 'polygon') throw new Error('Choose a polygon layer for the stop zones.');
    const gap = Math.fround(readDurationMilliseconds(values['gap']));
    const speed = Math.fround(Number(values['slow']) / 1000);
    const duration = Math.fround(readDurationMilliseconds(values['minutes']));
    if (gap <= 0 || speed < 0 || duration < 0 || ![gap, speed, duration].every(Number.isFinite))
      throw new RangeError(
        'Choose a positive maximum gap and finite nonnegative speed and duration limits in float32 range, or choose the CPU engine.'
      );
    checkMotionCapacity(
      device.limits,
      OPERATION,
      'observations',
      rows.length,
      MAXIMUM_MOTION_ROWS,
      rows.length * 16,
      rows.length * 256
    );
    const geometryBytes = checkDwellZones(zones, device);
    checkMotionOutput(input.outputLimits, zones, zones.count, [
      ...new Set([...zones.keys, ...OUTPUT_FIELDS])
    ]);
    if (!supportsDwellExtent(input, gap)) throw new RangeError(DWELL_EXTENT_ISSUE);
    const tracks = await collectTrackRows(input);
    let detected = 0;
    let table: ZoneDwell | undefined;
    let stageCount = 0;
    if (rows.length >= 2) {
      const segments = await splitTrackRows(input, tracks, gap);
      stageCount = 1;
      if (segments.length) {
        await reportProgress(input, 0.5, 'Detecting stops on WebGPU');
        const trackIndices = new Map(tracks.map(({identifier}, index) => [identifier, index]));
        const stops = await detectDwellStops(
          device,
          signal,
          segments,
          trackIndices,
          speed,
          duration
        );
        stageCount = 2;
        detected = stops.durations.length;
        if (detected && zones.count) {
          const possiblePairs = detected * zones.count;
          const candidateCapacity = Math.min(possiblePairs, MAXIMUM_STOP_CANDIDATES);
          checkMotionCapacity(
            device.limits,
            OPERATION,
            'possible stop-zone pairs',
            possiblePairs,
            MAXIMUM_POSSIBLE_STOP_ZONE_PAIRS,
            candidateCapacity * 16,
            geometryBytes + detected * 192 + candidateCapacity * 96
          );
          await reportProgress(input, 0.65, 'Measuring stop centers on WebGPU');
          const origin = segments[0].fixes[0].point;
          const centers = await measureDwellCenters(
            device,
            signal,
            stops.fixes,
            stops.ranges,
            origin
          );
          await reportProgress(
            input,
            0.75,
            'Assigning stop centers and summarizing zones on WebGPU'
          );
          table = await summarizeDwellZones(
            device,
            signal,
            zones,
            origin,
            {centers, durations: stops.durations, tracks: stops.tracks},
            candidateCapacity
          );
          stageCount = CONTRIBUTORS.length;
        }
      }
    }
    signal.throwIfAborted();
    const result = assembleDwell(
      input,
      zones,
      tracks.length,
      detected,
      table,
      CONTRIBUTORS.slice(0, stageCount)
    );
    input.progress?.(1, 'Read WebGPU fleet dwell');
    return result;
  }
};

export default fleetDwell;
