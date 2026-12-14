// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  GPUGeometryMeasures,
  GPU_DBSCAN_NOISE
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import type {MapFeature} from '../../../map/features';
import {packMapPolygons} from '../../../map/polygons';
import {EARTH_CIRCUMFERENCE_METERS, orientation, type Coordinate} from '../../../map/projection';
import type {MapDataset} from '../../session';
import type {prepareClusters} from '../points-clusters';
import type {Observation} from '../points-grid';
import type {ToolRun} from '../types';
import {preserveVectorSummary} from '../vector-common';
import {createWorkflowBudget} from '../workflow-model';
import {runPointGraph} from './gp-1-graph';
import {checkStatusWord, readFloat32Buffer, readUint32Buffer} from './pack';

export const SPHERICAL_CONTEXT = {
  coordinateSpace: 'longitude-latitude',
  metric: 'great-circle',
  units: 'meters',
  edgeModel: 'linear',
  sphereRadius: EARTH_CIRCUMFERENCE_METERS / (2 * Math.PI)
} as const;

export const CLUSTER_LABEL_FIELDS = ['Cluster', 'Membership', 'Members'] as const;

type ClusterColumns = {
  labels: Uint32Array;
  core?: Uint32Array;
  sizes: Uint32Array;
  bounds: Float32Array;
  offsets: Uint32Array;
  counts: Uint32Array;
  indices: Uint32Array;
};

export function assembleClusterRows(
  observations: Observation[],
  {labels, sizes, bounds, offsets, counts, indices}: ClusterColumns
) {
  // The translated longitudes are within ±360°. Two float32 ULPs there cover the
  // combined rounding of both endpoints plus the original translation.
  const longitudeSpanMargin = 2 ** -14;
  const ambiguous = new Map<number, [west: number, east: number]>();
  const wrapped = new Uint8Array(sizes.length);
  let noiseCount = observations.length;
  for (const [label, members] of sizes.entries()) {
    const span = bounds[4 * label + 2] - bounds[4 * label];
    if (!members || !Number.isFinite(span) || span < 0)
      throw new Error('GPUGroupGeometry returned an invalid cluster size or bounds.');
    noiseCount -= members;
    if (span > Math.fround(180 + longitudeSpanMargin)) wrapped[label] = 1;
    else if (span >= Math.fround(180 - longitudeSpanMargin))
      ambiguous.set(label, [Infinity, -Infinity]);
  }
  if (noiseCount < 0) throw new Error('GPUGroupGeometry cluster sizes exceed the selection.');
  if (ambiguous.size) {
    // Resolve only near-half-world clusters on their original, unrounded longitude branch.
    for (const [index, label] of labels.entries()) {
      const extent = ambiguous.get(label);
      if (!extent) continue;
      const longitude = observations[index].point[0];
      extent[0] = Math.min(extent[0], longitude);
      extent[1] = Math.max(extent[1], longitude);
    }
    for (const [label, [west, east]] of ambiguous) wrapped[label] = Number(east - west > 180);
  }
  const clusters = Array.from(sizes, (members, label) => {
    if (wrapped[label]) return {members, footprint: 'Crosses the date line or spans over 180°'};
    const start = offsets[label];
    const end = offsets[label + 1];
    if (end - start !== counts[label] || end > indices.length)
      throw new Error('GPUGroupConvexHull returned invalid vertex offsets.');
    if (counts[label] < 3) return {members, footprint: 'Degenerate'};
    const ring = Array.from(indices.subarray(start, end), index => {
      if (labels[index] !== label)
        throw new Error('GPUGroupConvexHull returned an invalid vertex row.');
      return observations[index].point;
    });
    // Packing can manufacture a turn. Check the restored coordinates before publishing a ring.
    const first = ring[0];
    const second = ring.find(point => point[0] !== first[0] || point[1] !== first[1]);
    if (!second || !ring.some(point => orientation(first, second, point) !== 0))
      return {members, footprint: 'Degenerate'};
    return {members, footprint: 'Convex hull', ring};
  });
  return {clusters, noiseCount};
}

type ClusterMeasurements = {areas: Float32Array; perimeters: Float32Array};

export function packClusterRings(rings: Coordinate[][]) {
  const ringOffsets = new Uint32Array(rings.length + 1);
  for (const [index, ring] of rings.entries())
    ringOffsets[index + 1] = ringOffsets[index] + ring.length;
  const vertices = new Float32Array(ringOffsets[rings.length] * 2);
  const partOffsets = Uint32Array.from({length: rings.length + 1}, (_, index) => index);
  for (const [index, ring] of rings.entries()) {
    // Rotation preserves spherical measurements. Check float32 collisions inside each frame.
    const origin = ring[0][0];
    try {
      const packed = packMapPolygons([
        {
          type: 'Feature',
          geometry: {
            type: 'Polygon',
            coordinates: [ring.map(([longitude, latitude]) => [longitude - origin, latitude])]
          },
          properties: {}
        }
      ]);
      vertices.set(packed.vertices, ringOffsets[index] * 2);
    } catch (cause) {
      if (!(cause instanceof RangeError)) throw cause;
      throw new Error(
        'The hull coordinates coincide at WebGPU measurement precision. Choose CPU.',
        {cause}
      );
    }
  }
  return {vertices, ringOffsets, partOffsets};
}

export async function measureClusterRings(
  run: ToolRun,
  device: Device,
  rings: Coordinate[][]
): Promise<ClusterMeasurements> {
  if (!rings.length) return {areas: new Float32Array(), perimeters: new Float32Array()};
  const {signal, progress} = run;
  signal.throwIfAborted();
  progress?.(0.75, 'Measuring cluster footprints on WebGPU');
  signal.throwIfAborted();
  const geometry = packClusterRings(rings);
  return runPointGraph(
    device,
    signal,
    'atlas-cluster-measures',
    ({graph, storage}) => {
      const areas = storage('areas', 'float32', rings.length);
      const perimeters = storage('perimeters', 'float32', rings.length);
      const invalid = storage('invalid', 'uint32', 1);
      const partOffsets = storage('single-part-offsets', 'uint32', geometry.partOffsets).view;
      graph.add(
        new GPUGeometryMeasures({
          geometryType: 'polygons',
          spatialContext: SPHERICAL_CONTEXT,
          positions: storage('vertices', 'float32x2', geometry.vertices).view,
          ringOffsets: storage('rings', 'uint32', geometry.ringOffsets).view,
          polygonOffsets: partOffsets,
          featureOffsets: partOffsets,
          output: {
            areas: areas.view,
            lengths: perimeters.view,
            status: {invalidCount: invalid.view}
          }
        })
      );
      return {areas, perimeters, invalid};
    },
    async ({areas, perimeters, invalid}) => {
      progress?.(0.9, 'Reading cluster measurements');
      checkStatusWord(
        await readUint32Buffer(invalid.buffer, signal, 1),
        'GPUGeometryMeasures hull validation (choose CPU)'
      );
      const [areaValues, perimeterValues] = await Promise.all([
        readFloat32Buffer(areas.buffer, signal, rings.length),
        readFloat32Buffer(perimeters.buffer, signal, rings.length)
      ]);
      return {areas: areaValues, perimeters: perimeterValues};
    }
  );
}

export function publishClusterRows(
  run: ToolRun,
  footprints: boolean,
  {points, radius, minimum}: ReturnType<typeof prepareClusters>,
  {labels, core, sizes}: ClusterColumns,
  clusters: ReturnType<typeof assembleClusterRows>['clusters'],
  noiseCount: number,
  {areas, perimeters}: ClusterMeasurements
): MapDataset {
  if (run.outputLimits) {
    const featureCount = footprints ? areas.length : points.length;
    const reportCount = clusters.length;
    // Table and polygon rows share the five footprint fields. Point rows add three fields.
    const getCells = (fieldCount: number) =>
      featureCount * (1 + 2 * fieldCount) + reportCount * (1 + 5);
    createWorkflowBudget(run.outputLimits).check(
      featureCount + reportCount,
      getCells(footprints ? 5 : run.layer.keys.length + 3),
      footprints
        ? undefined
        : () => {
            const selectedFields = new Set<string>();
            for (const point of points) {
              for (const field of Object.keys(point.properties)) selectedFields.add(field);
            }
            return getCells(selectedFields.size + 3);
          }
    );
  }
  const polygons: MapFeature[] = [];
  const table = clusters.map(({members, footprint, ring}, index) => {
    const area = ring ? areas[polygons.length] / 1e6 : null;
    const perimeter = ring ? perimeters[polygons.length] / 1000 : null;
    if (
      area !== null &&
      perimeter !== null &&
      (!(area > 0) || !Number.isFinite(area) || !(perimeter > 0) || !Number.isFinite(perimeter))
    )
      throw new Error(
        'GPUGeometryMeasures returned a nonpositive or invalid footprint measurement. Choose CPU.'
      );
    const properties = {
      Cluster: index + 1,
      Members: members,
      'Area (km²)': area,
      'Perimeter (km)': perimeter,
      Footprint: footprint
    };
    if (ring)
      polygons.push({
        type: 'Feature',
        geometry: {type: 'Polygon', coordinates: [[...ring, ring[0]]]},
        properties
      });
    return properties;
  });
  const {layer} = run;
  const dataset: MapDataset = {
    name: (footprints ? 'Cluster footprints' : 'DBSCAN') + ' · ' + layer.name,
    features: footprints
      ? polygons
      : points.map((point, index) => {
          const label = labels[index];
          const noise = label === GPU_DBSCAN_NOISE;
          if (!noise && !(label < sizes.length))
            throw new Error('GPUDBSCAN returned an invalid cluster label.');
          return {
            ...point,
            properties: {
              ...point.properties,
              Cluster: noise ? 0 : label + 1,
              Membership: noise ? 'Noise' : core?.[index] === 1 ? 'Core' : 'Border',
              Members: noise ? 0 : sizes[label]
            }
          };
        }),
    style: {field: 'Cluster', method: 'equal', palette: 'Viridis'},
    source: [
      'WebGPU GPUDBSCAN, GPUGroupGeometry, GPUGroupConvexHull, GPUGeometryMeasures',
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
      {label: 'Noise locations', value: noiseCount},
      {label: 'Valid footprints', value: polygons.length}
    ],
    table
  };
  if (footprints) return dataset;

  const {summary} = preserveVectorSummary(layer, dataset, CLUSTER_LABEL_FIELDS);
  if (!summary?.some(item => item.label === 'grid')) return {...dataset, summary};
  const retainsPointGrid =
    run.rows.every(row => layer.features[row].geometry.type === 'Point') &&
    new Set(run.rows).size === run.rows.length;
  return {
    ...dataset,
    summary: retainsPointGrid ? summary : summary.filter(item => item.label !== 'grid')
  };
}
