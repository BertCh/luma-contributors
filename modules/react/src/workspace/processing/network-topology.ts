// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {compareWithThreshold} from '../threshold';
import KDBush from 'kdbush';
import {measureDistance, type Coordinate} from '../../map/projection';
import {readNumericAttribute} from '../../map/features';
import type {MapLayer} from '../session';
import type {ToolRun} from './types';

type Street = {
  first: number;
  last: number;
  forward: number;
  reverse: number;
  closed: boolean;
  stops: Map<number, number>;
};

export type StreetGraph = {
  positions: Coordinate[];
  streets: Street[];
};
export type StreetStop = {node: number; snapMeters: number};

const MAXIMUM_SEGMENTS = 50000;
const MAXIMUM_STOPS = 25000;
const MAXIMUM_CANDIDATES = 5000000;

function readDirection(value: unknown, row: number) {
  switch (String(value).trim().toLowerCase()) {
    case 'true':
    case 'yes':
    case '1':
    case 'forward':
      return 1;
    case 'false':
    case 'no':
    case '0':
    case 'both':
      return 0;
    case '-1':
    case 'reverse':
      return -1;
    default:
      throw new Error('Set one-way to 1, 0 or −1 at street row ' + (row + 1) + '.');
  }
}

function readClosure(value: unknown, row: number) {
  if (value === true || value === 1 || value === '1' || value === 'true') return true;
  if (value === false || value === 0 || value === '0' || value === 'false') return false;
  throw new Error('Use true/false or 1/0 for closures at street row ' + (row + 1) + '.');
}

/** Only original vertices form junctions. Interior projections are local to their street. */
export function buildStreets({layer, rows, values, signal}: ToolRun): StreetGraph {
  const positions: Coordinate[] = [];
  const nodes = new Map<string, number>();
  const streets: Street[] = [];
  function node(point: number[]) {
    const key = point[0] + ',' + point[1];
    const known = nodes.get(key);
    if (known !== undefined) return known;
    nodes.set(key, positions.length);
    positions.push([point[0], point[1]]);
    return positions.length - 1;
  }
  const speed = Number(values['speed'] ?? 30);
  for (const row of rows) {
    signal.throwIfAborted();
    const {geometry, properties} = layer.features[row];
    if (geometry.type !== 'LineString' && geometry.type !== 'MultiLineString')
      throw new Error('Select street lines only.');
    const parts = geometry.type === 'LineString' ? [geometry.coordinates] : geometry.coordinates;
    let total = 0;
    const start = streets.length;
    for (const line of parts) {
      let first = node(line[0]);
      for (let index = 1; index < line.length; index++) {
        const last = node(line[index]);
        if (first === last) continue;
        if (streets.length >= MAXIMUM_SEGMENTS)
          throw new Error('Filter streets to at most 50,000 segments.');
        if (Math.abs(positions[first][0] - positions[last][0]) > 180)
          throw new Error('Split streets at the antimeridian before routing.');
        const length = measureDistance([positions[first], positions[last]]);
        total += length;
        streets.push({first, last, forward: length, reverse: 0, closed: false, stops: new Map()});
        first = last;
      }
    }
    if (!(total > 0)) throw new Error('Zero-length street at row ' + (row + 1) + '.');
    const direction = values['oneWay']
      ? readDirection(properties[String(values['oneWay'])], row)
      : 0;
    const closed = values['closure']
      ? readClosure(properties[String(values['closure'])], row)
      : false;
    const timed = values['cost'] === 'field';
    const forward = timed
      ? readNumericAttribute(properties[String(values['minutes'])])
      : (total * 0.06) / speed;
    const reverse =
      timed && values['reverse']
        ? readNumericAttribute(properties[String(values['reverse'])])
        : forward;
    if (![forward, reverse].every(cost => Number.isFinite(cost) && cost >= 0 && cost <= 1e9))
      throw new Error(
        'Invalid travel time at street row ' + (row + 1) + '. Use 0–1 billion minutes.'
      );
    for (let index = start; index < streets.length; index++) {
      const street = streets[index];
      const share = street.forward / total;
      street.forward = direction === -1 ? Infinity : forward * share;
      street.reverse = direction === 1 ? Infinity : reverse * share;
      street.closed = closed;
    }
  }
  if (!streets.length) throw new Error('Include at least one street.');
  return {positions, streets};
}

/** Bound candidates by midpoint±half-span, then evaluate each perpendicular projection in
 * local longitude/latitude scales. Final distances use the same sphere as map measurement. */
export async function snapStops(
  {positions, streets}: StreetGraph,
  layers: {layer: MapLayer; row?: number}[],
  {values, signal, progress}: ToolRun
) {
  const limit = Number(values['snap'] ?? 250);
  const count = layers.reduce(
    (total, {layer, row}) => total + (row === undefined ? layer.count : 1),
    0
  );
  if (count > MAXIMUM_STOPS) throw new Error('Choose at most 25,000 combined point features.');
  const index = new KDBush(streets.length);
  let halfWidth = 0;
  let halfHeight = 0;
  for (const {first, last} of streets) {
    const start = positions[first];
    const end = positions[last];
    index.add((start[0] + end[0]) / 2, (start[1] + end[1]) / 2);
    halfWidth = Math.max(halfWidth, Math.abs(start[0] - end[0]) / 2);
    halfHeight = Math.max(halfHeight, Math.abs(start[1] - end[1]) / 2);
  }
  index.finish();
  let completed = 0;
  let candidates = 0;
  let remaining = MAXIMUM_CANDIDATES;
  const matches: StreetStop[][] = [];
  for (const {layer, row} of layers) {
    const stops: StreetStop[] = [];
    matches.push(stops);
    if (row !== undefined && !layer.features[row - 1])
      throw new Error('Choose a row from 1 to ' + layer.count + ' in ' + layer.name + '.');
    const points = row === undefined ? layer.features : [layer.features[row - 1]];
    for (const {geometry} of points) {
      if (completed % 512 === 0 || candidates > 100000) {
        progress?.((0.5 * completed) / count, 'Snapping points to streets');
        await new Promise(resolve => setTimeout(resolve, 0));
        signal.throwIfAborted();
        candidates = 0;
      }
      completed++;
      if (geometry.type !== 'Point')
        throw new Error('Use individual points in ' + layer.name + '.');
      const [longitude, latitude] = geometry.coordinates;
      const scale = Math.cos((latitude * Math.PI) / 180);
      const angular = limit / 110000 + 1e-12;
      const height = halfHeight + angular;
      const width =
        halfWidth + angular / Math.cos(((Math.abs(latitude) + angular) * Math.PI) / 180);
      if (Math.abs(latitude) + angular > 85.1)
        throw new Error('Use local street data within the Web Mercator map.');
      let best = Infinity;
      let selected = -1;
      let fraction = 0;
      let position: Coordinate = [0, 0];
      const nearby = index.range(
        longitude - width,
        latitude - height,
        longitude + width,
        latitude + height
      );
      candidates += nearby.length;
      remaining -= nearby.length;
      if (remaining < 0)
        throw new Error(
          'More than 5 million street candidates. Reduce the snap distance or use fewer points.'
        );
      for (const candidate of nearby) {
        const street = streets[candidate];
        const start = positions[street.first];
        const end = positions[street.last];
        const east = (end[0] - start[0]) * scale;
        const north = end[1] - start[1];
        const dot = (longitude - start[0]) * scale * east + (latitude - start[1]) * north;
        const ratio = Math.max(0, Math.min(1, dot / (east * east + north * north)));
        const projected: Coordinate = [
          start[0] + (end[0] - start[0]) * ratio,
          start[1] + north * ratio
        ];
        // A point already on a segment can move by a few ulps during projection.
        const separation = measureDistance([geometry.coordinates, projected]);
        const meters = separation < 1e-8 ? 0 : separation;
        if (
          compareWithThreshold(meters, '>', limit) ||
          meters > best ||
          (meters === best && candidate > selected)
        )
          continue;
        selected = candidate;
        best = meters;
        fraction = ratio;
        position = projected;
      }
      if (selected < 0)
        throw new Error(
          layer.name +
            ' row ' +
            (row ?? stops.length + 1) +
            ' is outside the snap distance. Check street coverage or increase the distance.'
        );
      const street = streets[selected];
      let node =
        fraction === 0 ? street.first : fraction === 1 ? street.last : street.stops.get(fraction);
      if (node === undefined) {
        node = positions.length;
        positions.push(position);
        street.stops.set(fraction, node);
      }
      stops.push({node, snapMeters: best});
    }
  }
  return matches;
}

/** Keep node IDs and CSR slots stable between scenarios. Negative weights are impassable
 * in the analysis CPU routing contract. Transpose for travel toward facilities. */
export function packStreets({positions, streets}: StreetGraph, transpose = false, close = false) {
  const outgoing: {target: number; cost: number}[][] = positions.map(() => []);
  const add = (from: number, to: number, minutes: number, closed: boolean) => {
    if (Number.isFinite(minutes))
      outgoing[transpose ? to : from].push({
        target: transpose ? from : to,
        cost: close && closed ? -1 : minutes
      });
  };
  for (const street of streets) {
    let previous = street.first;
    let fraction = 0;
    const stops = [...street.stops.entries()].sort(([first], [second]) => first - second);
    stops.push([1, street.last]);
    for (const [next, target] of stops) {
      const share = next - fraction;
      add(previous, target, street.forward * share, street.closed);
      add(target, previous, street.reverse * share, street.closed);
      previous = target;
      fraction = next;
    }
  }
  const offsets = new Uint32Array(positions.length + 1);
  outgoing.forEach((list, row) => {
    offsets[row + 1] = offsets[row] + list.length;
  });
  const neighbors = new Uint32Array(offsets[positions.length]);
  const weights = new Float32Array(neighbors.length);
  let slot = 0;
  for (const row of outgoing) {
    for (const {target, cost} of row) {
      neighbors[slot] = target;
      weights[slot++] = cost;
    }
  }
  return {offsets, neighbors, weights};
}
