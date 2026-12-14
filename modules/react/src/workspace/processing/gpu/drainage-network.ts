// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {rasterResult} from '../raster-grid';
import type {ToolImplementation} from '../types';
import {
  assembleReachIds,
  decodeReachRows,
  FLOW_CONTRIBUTORS,
  FLOW_ROUTING_DIFFERENCE,
  runFlow
} from './gr-3-flow';

const drainageNetwork: ToolImplementation = {
  contributors: FLOW_CONTRIBUTORS,
  difference:
    FLOW_ROUTING_DIFFERENCE +
    ' WGS84 cell areas and midpoint routing distances can differ from the CPU’s spherical estimates.',
  async run(input) {
    const {
      layout,
      values,
      drainage,
      accumulation,
      filled,
      orders,
      basins,
      network,
      fill,
      threshold
    } = await runFlow(input, true);
    if (!drainage) throw new Error('WebGPU did not publish drainage bands.');
    const {area, directions, streams} = drainage;
    const reaches = decodeReachRows(layout, network);
    const bands = {
      'Contributing cells': accumulation,
      'Upstream km²': area.map(squareMeters => squareMeters / 1e6),
      'Direction (°)': Float64Array.from(directions, code =>
        code > 0 && code <= 128 ? (90 + 45 * Math.log2(code)) % 360 : NaN
      ),
      Stream: Float64Array.from(streams, (stream, cell) => {
        if (!Number.isFinite(values[cell])) return NaN;
        if (
          !Number.isFinite(accumulation[cell]) ||
          !Number.isFinite(filled[cell]) ||
          !(Number.isFinite(area[cell]) && area[cell] > 0) ||
          directions[cell] > 128 ||
          stream > 1 ||
          orders[cell] > values.length ||
          Boolean(orders[cell]) !== Boolean(stream) ||
          basins[cell] >= values.length
        )
          throw new Error(
            'Unresolved or nonfinite WebGPU drainage results. Choose the CPU engine.'
          );
        return stream;
      }),
      'Stream order': Float64Array.from(orders, order => order || NaN),
      'Reach ID': assembleReachIds(streams, directions, reaches),
      Basin: Float64Array.from(basins, outlet => (outlet < values.length ? outlet + 1 : NaN)),
      'Filled elevation': filled,
      'Fill depth': filled.map((value, cell) => value - values[cell])
    };
    const result = rasterResult(
      input,
      layout,
      'Drainage',
      'Contributing cells',
      bands,
      String(input.values['field']) +
        ' · D8 · ' +
        (fill ? 'filled' : 'unfilled') +
        ' · streams from ' +
        threshold +
        ' cells · WebGPU · ' +
        FLOW_CONTRIBUTORS.join(', '),
      'Ocean'
    );
    input.progress?.(1, 'Drainage network ready');
    input.signal.throwIfAborted();
    return result;
  }
};

export default drainageNetwork;
