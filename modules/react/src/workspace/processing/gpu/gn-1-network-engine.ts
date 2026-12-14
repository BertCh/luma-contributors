// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createNetworkEngine} from '../network-analysis';
import type {ToolImplementation, ToolRun} from '../types';

type NetworkTask = 'route' | 'nearest' | 'junctions';
const MAXIMUM_STREET_ROWS = 50_000;
const MAXIMUM_INPUT_VERTICES = 150_000;

/** Bound host topology packing before allocating the street and snap indexes. */
function validateStreetSelection({layer, rows, signal}: ToolRun) {
  if (!rows.length) throw new Error('Include at least one street.');
  if (rows.length > MAXIMUM_STREET_ROWS)
    throw new Error('WebGPU street row limit is 50,000. Filter the selection or choose CPU.');
  let vertexCount = 0;
  for (const row of rows) {
    signal.throwIfAborted();
    const geometry = layer.features[row]?.geometry;
    if (geometry?.type === 'LineString') vertexCount += geometry.coordinates.length;
    else if (geometry?.type === 'MultiLineString') {
      for (const part of geometry.coordinates) vertexCount += part.length;
    } else throw new Error('Select street lines only.');
    if (vertexCount > MAXIMUM_INPUT_VERTICES)
      throw new Error('WebGPU input vertex limit is 150,000. Filter the selection or choose CPU.');
  }
}

/** Use the same street preparation and dataset assembly as the CPU engines. */
export function createCheckedNetworkEngine(
  task: NetworkTask,
  contributors: string[],
  difference?: string
): ToolImplementation {
  const implementation = createNetworkEngine(task, contributors);
  const provenance = 'WebGPU · ' + contributors.join(', ');
  return {
    ...implementation,
    difference,
    async run(input) {
      const {device, signal, progress} = input;
      signal.throwIfAborted();
      if (!device || device.type !== 'webgpu' || device.isLost)
        throw new Error('Street analysis requires a live shared WebGPU device.');
      validateStreetSelection(input);
      progress?.(0, 'Preparing streets');
      const dataset = await implementation.run(input);
      signal.throwIfAborted();
      progress?.(1, 'Finished street analysis');
      if (dataset.source?.endsWith(provenance)) return dataset;
      return {
        ...dataset,
        source: [dataset.source, provenance].filter(Boolean).join(' · ')
      };
    }
  };
}
