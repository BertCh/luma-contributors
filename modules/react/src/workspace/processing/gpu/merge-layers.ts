// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import type {ToolImplementation, ToolRun} from '../types';
import {getPrefix, getTarget, getVectorFloat32Fields} from '../vector-common';
import {
  addPropertyFields,
  checkResultCells,
  checkRowCapacity,
  countSelectedFields,
  describeGPU,
  getFeature,
  requireRowDevice,
  runRowGraph
} from './gv-7-graph';
import {addOffsetExpansion, OFFSET_CONTRIBUTORS, readOffsetExpansion} from './gv-7-offsets';
import {getFloat32Summary} from './gv-7-precision';

function getMergedFieldSummary(
  {layer, rows}: Pick<ToolRun, 'layer' | 'rows'>,
  target: ToolRun['layer']
) {
  const sourcePrecision = new Set(getVectorFloat32Fields(layer));
  const targetPrecision = new Set(getVectorFloat32Fields(target));
  if (!sourcePrecision.size && !targetPrecision.size) return undefined;
  const targetKeys = new Set(target.keys);
  const retained = new Set(
    [...sourcePrecision].filter(field => !targetKeys.has(field) || targetPrecision.has(field))
  );
  const selectedSourceFields = new Set<string>();
  if (targetPrecision.size) {
    for (const row of rows) addPropertyFields(selectedSourceFields, getFeature(layer, row));
  }
  for (const field of targetPrecision) {
    if (sourcePrecision.has(field) || !selectedSourceFields.has(field)) retained.add(field);
  }
  return getFloat32Summary({...layer, keys: []}, [...retained]);
}

const mergeLayers: ToolImplementation = {
  contributors: OFFSET_CONTRIBUTORS,
  async run(input) {
    const {layer, rows, values, signal} = input;
    const device = requireRowDevice(input);
    const target = getTarget(input, values);
    const count = rows.length + target.count;
    checkRowCapacity(device, 'Merge layers', count, Math.max(3, count) * 4, (7 + 2 * count) * 4);
    const fields = [...new Set([...layer.keys, ...target.keys])];
    checkResultCells('Merge layers', count, fields.length + 3, {
      outputLimits: input.outputLimits,
      countEmittedColumns: () => countSelectedFields(layer, rows, new Set(target.keys)) + 3
    });
    const prefix = getPrefix(fields, 'source');
    return runRowGraph(
      input,
      device,
      'merge-layers',
      context => ({
        merged: addOffsetExpansion(context, 'merged', Uint32Array.of(0, rows.length, count), count)
      }),
      async ({merged}) => {
        const {owners, local} = await readOffsetExpansion(merged, signal);
        const features = Array.from(owners, (owner, position): MapFeature => {
          const source = owner === 0 ? layer : target;
          const row = owner === 0 ? rows[local[position]] : local[position];
          const feature = getFeature(source, row);
          return {
            type: 'Feature',
            geometry: feature.geometry,
            properties: {
              ...feature.properties,
              [prefix + 'layer']: source.name,
              [prefix + 'row']: row + 1,
              [prefix + 'id']: feature.id ?? null
            }
          };
        });
        return {
          name: 'Merged · ' + layer.name,
          source: describeGPU(layer.name + ' + ' + target.name, OFFSET_CONTRIBUTORS),
          features,
          summary: getMergedFieldSummary(input, target)
        };
      }
    );
  }
};

export default mergeLayers;
