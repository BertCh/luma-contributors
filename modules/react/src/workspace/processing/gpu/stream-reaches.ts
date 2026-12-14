// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {MapFeature} from '../../../map/features';
import {latticeCellCenter} from '../raster-grid';
import type {ToolImplementation} from '../types';
import {decodeReachRows, FLOW_CONTRIBUTORS, FLOW_ROUTING_DIFFERENCE, runFlow} from './gr-3-flow';

const streamReaches: ToolImplementation = {
  contributors: FLOW_CONTRIBUTORS,
  difference:
    FLOW_ROUTING_DIFFERENCE +
    ' Routing distances and reach lengths use midpoint WGS84 spacing and can differ from the CPU’s spherical measurements.',
  async run(input) {
    const {layout, accumulation, filled, orders, basins, network, fill, threshold} = await runFlow(
      input,
      false
    );
    const features: MapFeature[] = decodeReachRows(layout, network).map(
      ({source, target, length, cells}) => {
        const drop = filled[source] - filled[target];
        if (
          !Number.isFinite(drop) ||
          !Number.isFinite(accumulation[source]) ||
          orders[source] < 1 ||
          orders[source] > accumulation.length ||
          basins[source] >= accumulation.length
        )
          throw new Error('Unresolved or nonfinite WebGPU stream results. Choose the CPU engine.');
        return {
          type: 'Feature',
          id: source + 1,
          geometry: {
            type: 'LineString',
            coordinates: cells.map(cell => latticeCellCenter(layout, cell))
          },
          properties: {
            name: 'Reach ' + (source + 1),
            'Reach ID': source + 1,
            'Stream order': orders[source],
            'Contributing cells': accumulation[source],
            'Length (m)': length,
            'Drop (m)': drop,
            Basin: basins[source] + 1
          }
        };
      }
    );
    input.progress?.(1, 'Stream reaches ready');
    input.signal.throwIfAborted();
    return {
      name: 'Streams · ' + input.layer.name,
      source:
        input.layer.name +
        ' · ' +
        input.values['field'] +
        ' · D8 · ' +
        (fill ? 'filled' : 'unfilled') +
        ' · ' +
        threshold +
        ' cells · WebGPU · ' +
        FLOW_CONTRIBUTORS.join(', '),
      features,
      summary: [{label: 'float32Fields', value: JSON.stringify(['Length (m)'])}],
      style: {field: 'Stream order', method: 'equal', palette: 'Ocean', size: 2, outline: false}
    };
  }
};

export default streamReaches;
