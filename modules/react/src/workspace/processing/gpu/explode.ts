// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {ToolImplementation} from '../types';
import {getPrefix} from '../vector-common';
import {
  addPropertyFields,
  checkResultCells,
  checkRowCapacity,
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

function getPart(geometry: MapFeature['geometry'], part: number): MapFeature['geometry'] {
  switch (geometry.type) {
    case 'MultiPoint':
      return {type: 'Point', coordinates: geometry.coordinates[part]};
    case 'MultiLineString':
      return {type: 'LineString', coordinates: geometry.coordinates[part]};
    case 'MultiPolygon':
      return {type: 'Polygon', coordinates: geometry.coordinates[part]};
    default:
      return geometry;
  }
}

const explode: ToolImplementation = {
  contributors: OFFSET_CONTRIBUTORS,
  async run(input) {
    const {layer, rows, signal} = input;
    const device = requireRowDevice(input);
    const source = describeGPU(layer.name, OFFSET_CONTRIBUTORS);
    const name = 'Parts · ' + layer.name;
    checkRowCapacity(device, 'Split multipart features', rows.length, (rows.length + 1) * 4, 0);
    const {offsets, childCount} = packOffsets(Math.max(1, rows.length), position => {
      if (!rows.length) return 0;
      const {geometry} = getFeature(layer, rows[position]);
      switch (geometry.type) {
        case 'MultiPoint':
        case 'MultiLineString':
        case 'MultiPolygon':
          return geometry.coordinates.length;
        default:
          return 1;
      }
    });
    checkRowCapacity(
      device,
      'Split multipart features',
      childCount,
      childCount * 4,
      (2 * childCount + offsets.length) * 4,
      'parts'
    );
    checkResultCells('Split multipart features', childCount, layer.keys.length + 3, {
      outputLimits: input.outputLimits,
      countEmittedColumns() {
        const fields = new Set<string>();
        for (const [position, row] of rows.entries()) {
          if (offsets[position] < offsets[position + 1])
            addPropertyFields(fields, getFeature(layer, row));
        }
        return fields.size + 3;
      }
    });
    const prefix = getPrefix(layer.keys, 'part');
    return runRowGraph(
      input,
      device,
      'explode',
      context => ({parts: addOffsetExpansion(context, 'parts', offsets, childCount)}),
      async ({parts}) => {
        const {owners, local} = await readOffsetExpansion(parts, signal);
        const features = Array.from(owners, (owner, position): MapFeature => {
          const row = rows[owner];
          const feature = getFeature(layer, row);
          const part = local[position];
          return {
            type: 'Feature',
            geometry: getPart(feature.geometry, part),
            properties: {
              ...feature.properties,
              [prefix + 'row']: row + 1,
              [prefix + 'id']: feature.id ?? null,
              [prefix + 'number']: part + 1
            }
          };
        });
        return {name, source, features, summary: getFloat32Summary(layer), style: layer.style};
      }
    );
  }
};

export default explode;
