// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../map/features';
import {measureArea, measureDistance, orientation, type Coordinate} from '../../map/projection';
import {createDistanceBandWeights} from '../neighborhood';
import type {MapDataset} from '../session';
import {collectObservations, yieldPointWork} from './points-grid';
import type {ToolRun} from './types';

function getHull(points: Coordinate[]) {
  const sorted = points
    .slice()
    .sort(([left, bottom], [right, top]) => left - right || bottom - top);
  function chain(ordered: Coordinate[]) {
    const output: Coordinate[] = [];
    for (const point of ordered) {
      while (
        output.length >= 2 &&
        orientation(output[output.length - 2], output[output.length - 1], point) <= 0
      )
        output.pop();
      output.push(point);
    }
    output.pop();
    return output;
  }
  const hull = [...chain(sorted), ...chain(sorted.reverse())];
  return hull.length >= 3 ? [...hull, hull[0]] : undefined;
}

export function prepareClusters(run: ToolRun) {
  const {layer, rows, values, signal} = run;
  signal.throwIfAborted();
  const {observations} = collectObservations(layer, rows);
  const radius = Number(values['radius']);
  const minimum = Number(values['minimum']);
  if (!Number.isInteger(minimum) || minimum < 1 || minimum > observations.length)
    throw new Error('Choose a minimum between 1 and the number of selected locations.');
  const points = observations.map(
    ({point, row}): MapFeature => ({
      type: 'Feature',
      geometry: {type: 'Point', coordinates: point},
      properties: layer.features[row].properties
    })
  );
  return {observations, points, radius, minimum};
}

export async function clusterPoints(run: ToolRun, footprints: boolean): Promise<MapDataset> {
  const input = prepareClusters(run);
  const {points, radius, minimum} = input;
  const {offsets, neighbors} = createDistanceBandWeights(points, radius * 1000);
  await yieldPointWork(run, 0.45, 'Linking nearby observations');
  const assignments = new Uint32Array(points.length);
  const core = (index: number) => offsets[index + 1] - offsets[index] + 1 >= minimum;
  let clusterCount = 0;
  // Grow a full component before visiting the next seed. A shared border point stays
  // with the earliest component. Only core observations can extend a component.
  for (let index = 0; index < points.length; index++) {
    if (assignments[index] || !core(index)) continue;
    const identifier = ++clusterCount;
    assignments[index] = identifier;
    const pending = [index];
    while (pending.length) {
      const current = pending.pop()!;
      for (let edge = offsets[current]; edge < offsets[current + 1]; edge++) {
        const other = neighbors[edge];
        if (assignments[other]) continue;
        assignments[other] = identifier;
        if (core(other)) pending.push(other);
      }
    }
  }
  return publishClusters(run, footprints, input, assignments, core);
}

/** Keep the original coordinates and source attributes when publishing either engine's labels. */
export async function publishClusters(
  run: ToolRun,
  footprints: boolean,
  {observations, points, radius, minimum}: ReturnType<typeof prepareClusters>,
  assignments: Uint32Array,
  core: (index: number) => boolean
): Promise<MapDataset> {
  await yieldPointWork(run, 0.8, 'Measuring cluster footprints');
  const {layer} = run;
  const clusters: Coordinate[][] = [];
  for (const [index, identifier] of assignments.entries()) {
    if (!identifier) continue;
    clusters[identifier - 1] ??= [];
    clusters[identifier - 1].push(observations[index].point);
  }
  const polygons: MapFeature[] = [];
  const table = clusters.map((cluster, index) => {
    const longitudes = cluster.map(point => point[0]);
    const wrapped = Math.max(...longitudes) - Math.min(...longitudes) > 180;
    const hull = wrapped ? undefined : getHull(cluster);
    const properties = {
      Cluster: index + 1,
      Members: cluster.length,
      'Area (km²)': hull ? measureArea(hull) / 1e6 : null,
      'Perimeter (km)': hull ? measureDistance(hull) / 1000 : null,
      Footprint: wrapped
        ? 'Crosses the date line or spans over 180°'
        : hull
          ? 'Convex hull'
          : 'Degenerate'
    };
    if (hull)
      polygons.push({
        type: 'Feature',
        geometry: {type: 'Polygon', coordinates: [hull]},
        properties
      });
    return properties;
  });
  if (footprints && !polygons.length)
    throw new Error(
      'No regional cluster has three non-collinear locations. Try a larger radius or inspect DBSCAN labels.'
    );
  if (!footprints) {
    const conflict = ['Cluster', 'Membership', 'Members'].find(key => layer.keys.includes(key));
    if (conflict)
      throw new Error('The field “' + conflict + '” already exists. Choose the source layer.');
    for (const [index, feature] of points.entries()) {
      const cluster = assignments[index];
      feature.properties = {
        ...feature.properties,
        Cluster: cluster,
        Membership: !cluster ? 'Noise' : core(index) ? 'Core' : 'Border',
        Members: cluster ? clusters[cluster - 1].length : 0
      };
    }
  }
  return {
    name: (footprints ? 'Cluster footprints' : 'DBSCAN') + ' · ' + layer.name,
    features: footprints ? polygons : points,
    style: {field: 'Cluster', method: 'equal', palette: 'Viridis'},
    source: [
      radius + ' km great-circle radius',
      'minimum ' + minimum + ' including self',
      'Noise = 0',
      'Planar hulls with spherical measurements',
      layer.source
    ]
      .filter(Boolean)
      .join(' · '),
    summary: [
      {label: 'Clusters', value: clusters.length},
      {
        label: 'Noise locations',
        value: assignments.reduce((sum, value) => sum + Number(!value), 0)
      },
      {label: 'Valid footprints', value: polygons.length}
    ],
    table
  };
}
