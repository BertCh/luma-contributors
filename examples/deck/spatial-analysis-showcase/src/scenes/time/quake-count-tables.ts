// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  addGPUCommandNodes,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUGroupAggregation} from '@luma.gl/graph/gpu-primitives';
import {
  GPUGroupStatistics,
  type GPUGroupStatisticsOutput
} from '@luma-contributors/analysis/dataframe-analysis';

/** Declares the two count-only tables read by the quake plate-boundaries scene. */
export function addQuakeCountTables(
  graph: GPUCommandGraph,
  props: {
    id: string;
    classKeys: GraphDataView<'uint32'>;
    magnitudeKeys: GraphDataView<'uint32'>;
    mask: GraphDataView<'uint32'>;
    classCounts: GraphDataView<'uint32'>;
    magnitudeCounts: GraphDataView<'uint32'>;
    createLegacyOutput: (
      name: string,
      binCount: number
    ) => Pick<GPUGroupStatisticsOutput, 'keys' | 'status'>;
  }
): void {
  const tables = [
    {
      name: 'class-by-distance',
      outputName: 'class',
      keys: props.classKeys,
      mask: props.mask,
      counts: props.classCounts
    },
    {
      name: 'magnitude-counts',
      outputName: 'magnitude-table',
      keys: props.magnitudeKeys,
      mask: undefined,
      counts: props.magnitudeCounts
    }
  ];
  for (const {name, outputName, keys, mask, counts} of tables) {
    const id = `${props.id}-${name}`;
    const binCount = counts.length;
    // The local preparation alone declares exactly one invocation per event. Keep each
    // published pass within that bound so padding cannot introduce an oversized step.
    if (
      keys.length >= binCount &&
      binCount * Uint32Array.BYTES_PER_ELEMENT <= graph.device.limits.maxComputeWorkgroupStorageSize
    ) {
      const nodes = new GPUGroupAggregation({
        id,
        keys,
        mask,
        output: counts,
        operation: 'count'
      }).getCommandNodes(graph);
      if (nodes.every(node => (node.workload?.maximumInvocationCount ?? Infinity) <= keys.length)) {
        addGPUCommandNodes(graph, nodes);
        continue;
      }
    }
    graph.add(
      new GPUGroupStatistics({
        id,
        keys,
        mask,
        keyCount: binCount,
        columns: [],
        output: {...props.createLegacyOutput(outputName, binCount), rowCount: counts}
      })
    );
  }
}
