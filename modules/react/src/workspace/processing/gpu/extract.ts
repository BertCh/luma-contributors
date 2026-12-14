// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import type {MapDataset, MapLayer} from '../../session';
import type {ToolImplementation, ToolRun} from '../types';
import {
  bindRowBuffer,
  checkResultCells,
  checkRowCapacity,
  countSelectedFields,
  describeGPU,
  getFeature,
  packRowIds,
  requireRowDevice,
  runRowGraph
} from './gv-7-graph';
import {getPreservedFieldSummary} from './gv-7-precision';
import {readUint32Buffer} from './pack';

const contributors = ['GPUGather'] as const;

export function publishExtract(
  layer: MapLayer,
  rows: ArrayLike<number>,
  operations: readonly string[],
  outputLimits?: ToolRun['outputLimits']
): MapDataset {
  checkResultCells('Extract', rows.length, layer.keys.length, {
    outputLimits,
    countEmittedColumns: () => countSelectedFields(layer, rows)
  });
  const summary = getPreservedFieldSummary(layer);
  return {
    name: `Extract · ${layer.name}`,
    source: describeGPU(`${layer.name} · ${rows.length.toLocaleString()} features`, operations),
    features: Array.from(rows, row => getFeature(layer, row)),
    ...(summary && {summary}),
    style: layer.style
  };
}

const extract: ToolImplementation = {
  contributors,
  async run(input) {
    const {layer, rows, signal} = input;
    const device = requireRowDevice(input);
    if (!rows.length || !layer.count) throw new Error('Select at least one feature.');
    checkRowCapacity(
      device,
      'Extract',
      Math.max(layer.count, rows.length),
      Math.max(layer.count, rows.length) * 4,
      (layer.count + 2 * rows.length) * 4
    );
    const indices = Uint32Array.from(rows, row => {
      getFeature(layer, row);
      return row;
    });
    return runRowGraph(
      input,
      device,
      'extract',
      context => {
        const source = bindRowBuffer(context, 'source-rows', 'uint32', packRowIds(layer.count));
        const selection = bindRowBuffer(context, 'selection', 'uint32', indices);
        const output = bindRowBuffer(context, 'extracted-rows', 'uint32', rows.length);
        context.graph.add(
          new GPUGather({source: source.view, indices: selection.view, output: output.view})
        );
        return {output};
      },
      async ({output}) =>
        publishExtract(
          layer,
          await readUint32Buffer(output.buffer, signal, rows.length),
          contributors,
          input.outputLimits
        )
    );
  }
};

export default extract;
