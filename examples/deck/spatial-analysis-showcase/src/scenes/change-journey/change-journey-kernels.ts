// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {GPU_RASTER_BFAST_MONITOR_NO_BREAK} from '@luma-contributors/analysis/raster-analysis';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';

type Floats = GraphDataView<'float32'>;
type Words = GraphDataView<'uint32'>;

/**
 * Publish a binary foreground band and a float copy for zonal counts. A cell is monitored if at
 * least one process value is finite. A usable composite whose process overflows sets incomplete.
 */
export function addChangeJourneyMask(
  graph: GPUCommandGraph<undefined>,
  composites: Floats,
  cellSummary: Words,
  process: Floats,
  sliceCount: number,
  historySliceCount: number,
  output: {mask: Words; values: Floats; validity: Words; incomplete: Words}
): void {
  const monitoringSliceCount = sliceCount - historySliceCount;
  graph.add(
    createWGSLKernelNode(graph, {
      id: 'classify-breaks',
      operation: 'ChangeJourneyClassifyBreaks',
      invocationCount: output.mask.length,
      bindings: [
        {name: 'composites', view: composites, type: 'f32', access: 'read'},
        {name: 'cellSummary', view: cellSummary, type: 'u32', access: 'read'},
        {name: 'process', view: process, type: 'f32', access: 'read'},
        {name: 'changeMask', view: output.mask, type: 'u32', access: 'read_write'},
        {name: 'changeValues', view: output.values, type: 'f32', access: 'read_write'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
        {name: 'incomplete', view: output.incomplete, type: 'u32', access: 'read_write'}
      ],
      declarations: /* wgsl */ `
fn isFiniteWord(value: f32) -> bool {
  return (bitcast<u32>(value) & 0x7fffffffu) < 0x7f800000u;
}`,
      body: /* wgsl */ `
let summary = cellSummaryOffset + 3u * index;
let breakSlice = cellSummary[summary];
let fitValid = cellSummary[summary + 1u] == 0u;
var monitored = false;
var numericalLoss = false;
for (var slice = 0u; slice < ${monitoringSliceCount}u; slice++) {
  let compositeWord = compositesOffset + index * ${sliceCount}u + ${historySliceCount}u + slice;
  if (fitValid && isFiniteWord(composites[compositeWord])) {
    let usable = isFiniteWord(process[processOffset + index * ${monitoringSliceCount}u + slice]);
    monitored = monitored || usable;
    numericalLoss = numericalLoss || !usable;
  }
}
let changed = monitored && breakSlice != ${GPU_RASTER_BFAST_MONITOR_NO_BREAK}u;
changeMask[changeMaskOffset + index] = u32(changed);
changeValues[changeValuesOffset + index] = f32(u32(changed));
validity[validityOffset + index] = u32(monitored);
incomplete[incompleteOffset + index] = u32(numericalLoss);`
    })
  );
}
