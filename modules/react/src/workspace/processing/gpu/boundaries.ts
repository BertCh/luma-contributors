// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {ToolImplementation} from '../types';
import {
  checkResultCells,
  checkRowCapacity,
  countSelectedFields,
  describeGPU,
  getFeature,
  requireRowDevice,
  runRowGraph
} from './gv-7-graph';
import {
  addOffsetExpansion,
  OFFSET_CONTRIBUTORS,
  packOffsets,
  readOffsetExpansion
} from './gv-7-offsets';
import {getFloat32Summary} from './gv-7-precision';

function getPolygons({geometry}: MapFeature): readonly GeoJSON.Polygon['coordinates'][] {
  if (geometry.type === 'Polygon') return [geometry.coordinates];
  if (geometry.type === 'MultiPolygon') return geometry.coordinates;
  throw new Error('Boundary extraction requires polygons.');
}

const boundaries: ToolImplementation = {
  contributors: OFFSET_CONTRIBUTORS,
  async run(input) {
    const {layer, rows, signal} = input;
    const device = requireRowDevice(input);
    checkRowCapacity(device, 'Polygon boundaries', rows.length, (rows.length + 1) * 4, 0);

    const featureOffsets = packOffsets(Math.max(1, rows.length), owner =>
      rows.length ? getPolygons(getFeature(layer, rows[owner])).length : 0
    );
    const polygonCount = featureOffsets.childCount;
    checkRowCapacity(
      device,
      'Polygon boundaries',
      polygonCount,
      (polygonCount + 2) * 4,
      0,
      'polygon parts'
    );

    // Pack polygon references without moving vertices. Both ownership maps come from the GPU.
    const polygons = rows.flatMap(row => getPolygons(getFeature(layer, row)));
    const ringOffsets = packOffsets(
      Math.max(1, polygonCount),
      owner => polygons[owner]?.length ?? 0
    );
    const ringCount = ringOffsets.childCount;
    checkRowCapacity(
      device,
      'Polygon boundaries',
      ringCount,
      ringCount * 4,
      (featureOffsets.offsets.length +
        ringOffsets.offsets.length +
        2 * (polygonCount + ringCount)) *
        4,
      'rings'
    );
    checkResultCells('Polygon boundaries', rows.length, layer.keys.length, {
      outputLimits: input.outputLimits,
      countEmittedColumns: () => countSelectedFields(layer, rows)
    });
    return runRowGraph(
      input,
      device,
      'boundaries',
      context => ({
        polygonRows: addOffsetExpansion(context, 'polygons', featureOffsets.offsets, polygonCount),
        ringRows: addOffsetExpansion(context, 'rings', ringOffsets.offsets, ringCount)
      }),
      async ({polygonRows, ringRows}) => {
        const {owners: featureOwners} = await readOffsetExpansion(polygonRows, signal);
        const {owners: polygonOwners, local} = await readOffsetExpansion(ringRows, signal);
        const rings = rows.map((): GeoJSON.LineString['coordinates'][] => []);
        for (const [position, polygon] of polygonOwners.entries()) {
          rings[featureOwners[polygon]].push(polygons[polygon][local[position]]);
        }
        return {
          name: 'Boundaries · ' + layer.name,
          source: describeGPU(layer.name, OFFSET_CONTRIBUTORS),
          features: rows.map((row, position): MapFeature => {
            const coordinates = rings[position];
            return {
              ...getFeature(layer, row),
              geometry:
                coordinates.length === 1
                  ? {type: 'LineString', coordinates: coordinates[0]}
                  : {type: 'MultiLineString', coordinates}
            };
          }),
          summary: getFloat32Summary(layer),
          style: {field: layer.style.field}
        };
      }
    );
  }
};

export default boundaries;
