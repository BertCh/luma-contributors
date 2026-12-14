// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import {booleanPointInPolygon} from '@turf/boolean-point-in-polygon';
import KDBush from 'kdbush';
import {getFeatureBounds, type MapFeature} from '../../map/features';
import {measureDistance, type Coordinate} from '../../map/projection';
import {reportProgress} from './motion-progress';
import {readDurationMilliseconds, readGroup, readTime} from './motion-time';
import type {ToolRun} from './types';
import {preserveVectorSummary} from './vector-common';
import {createWorkflowBudget} from './workflow-model';

type Observation = {
  index: number;
  point: Coordinate;
  time: number;
  stepMilliseconds: number;
  meters: number;
  speed: number;
};
type Track = {identifier: string | number; fixes: Observation[]};
type Stop = {
  track: Track['identifier'];
  center: Coordinate;
  arrival: number;
  departure: number;
  observations: number;
};
type Product = 'quality' | 'paths' | 'stops' | 'zones' | 'resample';
const MAXIMUM_RESAMPLED_POINTS = 100000;
const RESAMPLED_POINT_FIELDS = 5;
const QUALITY_FIELDS = [
  'needsReview',
  'qualityFlags',
  'quality',
  'stepSeconds',
  'stepMeters',
  'speedMetersPerSecond',
  'trackObservations',
  'trackFlagged',
  'trackMeters',
  'trackSeconds',
  'trackMaximumSpeed'
];
const DWELL_FIELDS = ['visits', 'tracks', 'dwellMinutes', 'meanMinutes'];

function stamp(milliseconds: number) {
  return new Date(milliseconds).toISOString();
}

/** Keep numeric and text identifiers distinct and sort only within the selected rows. */
async function readTracks(input: ToolRun) {
  const {rows, layer, values} = input;
  const track = String(values['track']);
  const readTimestamp = readTime(input);
  const tracks = new Map<Track['identifier'], Track>();
  for (const [index, row] of rows.entries()) {
    if (!(index % 8192)) await reportProgress(input, (0.2 * index) / rows.length, 'Grouping fixes');
    const {geometry, properties} = layer.features[row];
    if (geometry.type !== 'Point')
      throw new Error('Tracks require one point per timestamp. Split multipart features first.');
    const identifier = readGroup(properties[track], row);
    const milliseconds = readTimestamp(row);
    const record = tracks.get(identifier) ?? {identifier, fixes: []};
    const [longitude, latitude] = geometry.coordinates;
    record.fixes.push({
      index,
      point: [longitude, latitude],
      time: milliseconds,
      meters: 0,
      stepMilliseconds: 0,
      speed: 0
    });
    tracks.set(identifier, record);
  }
  await reportProgress(input, 0.2, 'Ordering timestamps');
  for (const {fixes} of tracks.values()) {
    fixes.sort((first, second) => first.time - second.time);
    for (let index = 1; index < fixes.length; index++) {
      const fix = fixes[index];
      const previous = fixes[index - 1];
      fix.stepMilliseconds = fix.time - previous.time;
      fix.meters = measureDistance([previous.point, fix.point]);
      fix.speed = fix.stepMilliseconds > 0 ? fix.meters / (fix.stepMilliseconds / 1000) : 0;
      if (!Number.isFinite(fix.speed))
        throw new Error('Step speed exceeds numeric range. Check the timestamp units.');
    }
  }
  return tracks;
}

/** Match the endpoint and interior rules in addTrackQualityRecipe. */
function flagQuality(
  input: ToolRun,
  {fixes, identifier}: Track,
  features: MapFeature[],
  gapMilliseconds: number
) {
  const {layer, rows, values} = input;
  const threshold = Number(values['maximumSpeed']);
  const fast = (index: number) =>
    Boolean(fixes[index] && compareWithThreshold(fixes[index].speed, '>', threshold));
  let length = 0;
  let maximumSpeed = 0;
  let flagged = 0;
  const flags = fixes.map((fix, index) => {
    length += fix.meters;
    maximumSpeed = Math.max(maximumSpeed, fix.speed);
    const excessive =
      values['mode'] === 'step'
        ? fast(index)
        : index === 0
          ? fast(1) && !fast(2)
          : index === fixes.length - 1
            ? fast(index) && !fast(index - 1)
            : fast(index) && fast(index + 1);
    const tied = index > 0 && !fix.stepMilliseconds;
    const mask =
      (tied ? 2 : 0) |
      (excessive ? 4 : 0) |
      (compareWithThreshold(fix.stepMilliseconds, '>', gapMilliseconds) ? 8 : 0);
    if (mask) flagged++;
    return mask;
  });
  const duration = (fixes[fixes.length - 1].time - fixes[0].time) / 1000;
  for (const [index, fix] of fixes.entries()) {
    const feature = layer.features[rows[fix.index]];
    const mask = flags[index];
    const reasons = [
      mask & 2 && 'Duplicate time',
      mask & 4 && 'Excess speed',
      mask & 8 && 'Long gap'
    ];
    features[fix.index] = {
      ...feature,
      properties: {
        ...feature.properties,
        needsReview: Number(Boolean(mask)),
        qualityFlags: mask,
        quality: reasons.filter(Boolean).join(' · ') || 'OK',
        stepSeconds: index ? fix.stepMilliseconds / 1000 : null,
        stepMeters: index ? fix.meters : null,
        speedMetersPerSecond: fix.stepMilliseconds > 0 ? fix.speed : null,
        trackObservations: fixes.length,
        trackFlagged: flagged,
        trackMeters: length,
        trackSeconds: duration,
        trackMaximumSpeed: maximumSpeed
      }
    };
  }
  return {
    Track: identifier,
    Observations: fixes.length,
    Flagged: flagged,
    Meters: length,
    Seconds: duration,
    'Peak (m/s)': maximumSpeed
  };
}

function wrapLongitude(longitude: number) {
  if (longitude > 180) return longitude - 360;
  if (longitude < -180) return longitude + 360;
  return longitude;
}

function interpolatePosition(first: Coordinate, second: Coordinate, fraction: number): Coordinate {
  return [
    wrapLongitude(first[0] + fraction * wrapLongitude(second[0] - first[0])),
    first[1] + fraction * (second[1] - first[1])
  ];
}

// Split display geometry at the world seam. Lengths use the original great-circle steps.
function pathGeometry(fixes: Observation[]): MapFeature['geometry'] {
  const paths: Coordinate[][] = [[fixes[0].point]];
  for (let index = 1; index < fixes.length; index++) {
    const previous = fixes[index - 1].point;
    const next = fixes[index].point;
    const path = paths[paths.length - 1];
    if (Math.abs(next[0] - previous[0]) > 180) {
      const seam = previous[0] > 0 ? 180 : -180;
      const delta = wrapLongitude(next[0] - previous[0]);
      const fraction = delta ? (seam - previous[0]) / delta : 0;
      const latitude = previous[1] + fraction * (next[1] - previous[1]);
      path.push([seam, latitude]);
      paths.push([[-seam, latitude]]);
    }
    paths[paths.length - 1].push(next);
  }
  return paths.length === 1
    ? {type: 'LineString', coordinates: paths[0]}
    : {type: 'MultiLineString', coordinates: paths};
}

function addPath(features: MapFeature[], identifier: Track['identifier'], fixes: Observation[]) {
  const first = fixes[0];
  const last = fixes[fixes.length - 1];
  const seconds = (last.time - first.time) / 1000;
  let meters = 0;
  let maximumSpeed = 0;
  for (let index = 1; index < fixes.length; index++) {
    meters += fixes[index].meters;
    maximumSpeed = Math.max(maximumSpeed, fixes[index].speed);
  }
  features.push({
    type: 'Feature',
    geometry: pathGeometry(fixes),
    properties: {
      name: String(identifier),
      track: identifier,
      started: stamp(first.time),
      ended: stamp(last.time),
      observations: fixes.length,
      meters,
      seconds,
      meanSpeed: meters / seconds,
      maximumSpeed,
      displacementMeters: measureDistance([first.point, last.point])
    }
  });
}

function addSamples(
  features: MapFeature[],
  identifier: Track['identifier'],
  fixes: Observation[],
  interval: number,
  outputBudget: ReturnType<typeof createWorkflowBudget> | undefined
) {
  const start = fixes[0].time;
  const count = Math.floor((fixes[fixes.length - 1].time - start) / interval) + 1;
  const outputRows = count + features.length;
  if (!Number.isSafeInteger(count) || outputRows > MAXIMUM_RESAMPLED_POINTS)
    throw new Error('Increase the interval to keep at most 100,000 resampled points.');
  outputBudget?.check(outputRows, outputRows * (1 + 2 * RESAMPLED_POINT_FIELDS));
  let next = 1;
  for (let index = 0; index < count; index++) {
    const time = start + index * interval;
    while (next < fixes.length - 1 && fixes[next].time < time) next++;
    const first = fixes[next - 1];
    const second = fixes[next];
    const fraction = (time - first.time) / (second.time - first.time);
    features.push({
      type: 'Feature',
      geometry: {
        type: 'Point',
        coordinates: interpolatePosition(first.point, second.point, fraction)
      },
      properties: {
        track: identifier,
        time: stamp(time),
        elapsedSeconds: (time - start) / 1000,
        interpolated: fraction > 0 && fraction < 1,
        stepSpeed: second.speed
      }
    });
  }
}

function addStop(
  stops: Stop[],
  identifier: Track['identifier'],
  fixes: Observation[],
  minimumMilliseconds: number
) {
  const arrival = fixes[0].time;
  const departure = fixes[fixes.length - 1].time;
  if (compareWithThreshold(departure - arrival, '<', minimumMilliseconds)) return;
  const reference = fixes[0].point[0];
  let longitude = 0;
  let latitude = 0;
  for (const fix of fixes) {
    longitude += wrapLongitude(fix.point[0] - reference);
    latitude += fix.point[1];
  }
  stops.push({
    track: identifier,
    center: [wrapLongitude(reference + longitude / fixes.length), latitude / fixes.length],
    arrival,
    departure,
    observations: fixes.length
  });
}

function stopFeature(stop: Stop): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: stop.center},
    properties: {
      name: String(stop.track),
      track: stop.track,
      arrival: stamp(stop.arrival),
      departure: stamp(stop.departure),
      observations: stop.observations,
      dwellMinutes: (stop.departure - stop.arrival) / 60000
    }
  };
}

async function summarizeZones(input: ToolRun, stops: Stop[]) {
  const zones = input.layers.find(layer => layer.id === input.values['zones']);
  if (zones?.kind !== 'polygon') throw new Error('Choose a polygon layer for the stop zones.');
  const features: MapFeature[] = [];
  const index = new KDBush(stops.length);
  for (const stop of stops) index.add(...stop.center);
  index.finish();
  const assigned = new Set<number>();
  let candidates = 0;
  for (const [row, zone] of zones.features.entries()) {
    if (!(row % 512))
      await reportProgress(
        input,
        0.7 + (0.3 * row) / zones.count,
        'Assigning stop centers to zones'
      );
    const {geometry} = zone;
    if (geometry.type !== 'Polygon' && geometry.type !== 'MultiPolygon')
      throw new Error('Choose polygon zones.');
    const polygon = geometry.bbox ? {...geometry, bbox: undefined} : geometry;
    const tracks = new Set<Track['identifier']>();
    let duration = 0;
    let visits = 0;
    for (const candidate of index.range(...getFeatureBounds([zone]))) {
      if (++candidates > 5000000)
        throw new Error('Too many candidate matches. Filter the tracks or use smaller zones.');
      if (assigned.has(candidate)) continue;
      const stop = stops[candidate];
      if (!booleanPointInPolygon(stop.center, polygon)) continue;
      assigned.add(candidate);
      visits++;
      tracks.add(stop.track);
      duration += stop.departure - stop.arrival;
    }
    features.push({
      ...zone,
      properties: {
        ...zone.properties,
        visits,
        tracks: tracks.size,
        dwellMinutes: duration / 60000,
        meanMinutes: visits ? duration / 60000 / visits : null
      }
    });
  }
  return {
    zones,
    features,
    assigned: assigned.size,
    source: zones.name + ' · ' + assigned.size + ' of ' + stops.length + ' stops inside zones'
  };
}

export async function analyzeTracks(input: ToolRun, product: Product) {
  const {values, layer, outputLimits} = input;
  const outputBudget =
    product === 'resample' && outputLimits ? createWorkflowBudget(outputLimits) : undefined;
  const gapMilliseconds = readDurationMilliseconds(values['gap']);
  const minimumMilliseconds = readDurationMilliseconds(values['minutes']);
  const maximumDwellSpeed = Number(values['slow']);
  const tracks = await readTracks(input);
  const source =
    layer.name + ' · ' + tracks.size + ' tracks · gap threshold ' + values['gap'] + ' min';
  const features: MapFeature[] = [];
  const stops: Stop[] = [];
  const table: ReturnType<typeof flagQuality>[] = [];
  let processed = 0;
  let checkpoint = 0;
  for (const track of tracks.values()) {
    if (processed >= checkpoint) {
      await reportProgress(
        input,
        0.3 + (0.4 * processed) / input.rows.length,
        'Measuring movement'
      );
      checkpoint = processed + 8192;
    }
    processed += track.fixes.length;
    if (product === 'quality') {
      table.push(flagQuality(input, track, features, gapMilliseconds));
      continue;
    }
    const {identifier, fixes} = track;
    let start = 0;
    for (let index = 1; index <= fixes.length; index++) {
      const fix = fixes[index];
      const moving =
        (product === 'stops' || product === 'zones') &&
        fix &&
        compareWithThreshold(fix.speed, '>', maximumDwellSpeed);
      if (
        fix &&
        fix.stepMilliseconds > 0 &&
        compareWithThreshold(fix.stepMilliseconds, '<=', gapMilliseconds) &&
        !moving
      )
        continue;
      if (index - start >= 2) {
        const segment = fixes.slice(start, index);
        if (product === 'paths') addPath(features, identifier, segment);
        else if (product === 'resample')
          addSamples(
            features,
            identifier,
            segment,
            Number(values['interval']) * 1000,
            outputBudget
          );
        else addStop(stops, identifier, segment, minimumMilliseconds);
      }
      start = index;
    }
  }
  await reportProgress(input, 0.7, 'Preparing map results');
  if (product === 'quality')
    return preserveVectorSummary(
      layer,
      {
        name: 'Track quality · ' + layer.name,
        source: source + ' · review above ' + values['maximumSpeed'] + ' m/s · ' + values['mode'],
        features,
        table,
        summary: [
          {label: 'Tracks', value: tracks.size},
          {label: 'Flagged fixes', value: table.reduce((count, row) => count + row.Flagged, 0)}
        ],
        style: {field: 'needsReview', palette: 'Diverging', method: 'equal' as const, classes: 2}
      },
      QUALITY_FIELDS
    );
  if (product === 'paths' || product === 'resample') {
    if (!features.length)
      throw new Error('No connected tracks. Check the track ID, time field and maximum gap.');
    return product === 'paths'
      ? {name: 'Paths · ' + layer.name, source, features, style: {field: 'meters', size: 4}}
      : {
          name: 'Resampled · ' + layer.name,
          source: source + ' · every ' + values['interval'] + ' s',
          features,
          style: {field: 'stepSpeed'}
        };
  }
  const details =
    source + ' · at most ' + values['slow'] + ' m/s for at least ' + values['minutes'] + ' min';
  if (product === 'zones') {
    const summary = await summarizeZones(input, stops);
    return preserveVectorSummary(
      summary.zones,
      {
        name: 'Dwell by zone · ' + layer.name,
        source: details + ' · ' + summary.source,
        features: summary.features,
        summary: [
          {label: 'Detected stops', value: stops.length},
          {label: 'Inside zones', value: summary.assigned},
          {label: 'Unassigned', value: stops.length - summary.assigned}
        ],
        style: {field: 'dwellMinutes', palette: 'Viridis'}
      },
      DWELL_FIELDS
    );
  }
  if (!stops.length)
    throw new Error('No stops match. Check timestamps or relax the speed and duration limits.');
  return {
    name: 'Stops · ' + layer.name,
    source: details,
    features: stops.map(stopFeature),
    style: {field: 'dwellMinutes', size: 7}
  };
}
