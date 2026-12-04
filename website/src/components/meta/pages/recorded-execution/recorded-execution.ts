// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUComputationMetrics,
  GPUComputationNodeMetrics,
  GPUComputationRecordWithSidecars
} from '@luma-contributors/analysis/computation-record';

export type RecordedExecutionInput = Pick<
  GPUComputationRecordWithSidecars,
  'runId' | 'executionId' | 'graphs' | 'refs' | 'metrics'
>;

export type RecordedExecutionTiming = Pick<
  GPUComputationNodeMetrics,
  'cpuEncodeMs' | 'gpuTimeMs' | 'gpuBegin' | 'gpuEnd' | 'outcome'
> &
  Pick<GPUComputationMetrics, 'timebase'>;

export type RecordedExecutionNode = {
  id: string;
  label: string;
  source?: string;
  entryPoint?: string;
  timing?: RecordedExecutionTiming;
};

export type RecordedExecution = {
  graphs: {id: string; label: string; nodes: RecordedExecutionNode[]}[];
  shaders: {id: string; text?: string}[];
};

/** Extracts only the execution facts used by the explanation pages, in recorded schedule order. */
export function extractRecordedExecution(record: RecordedExecutionInput): RecordedExecution {
  const sources = new Map(record.refs.sources.map(source => [source.id, source]));
  const shaders = new Map<string, RecordedExecution['shaders'][number]>();
  const metricsByGraph = new Map<string, GPUComputationMetrics>();
  for (const sidecar of record.metrics ?? []) {
    if (sidecar.runId === record.runId && sidecar.executionId === record.executionId)
      metricsByGraph.set(sidecar.graph, sidecar);
  }
  const graphs = record.graphs
    .filter(graph => graph.form === 'compiled' || metricsByGraph.has(graph.id))
    .map(graph => {
      const metrics = metricsByGraph.get(graph.id);
      const nodes = graph.nodes.map(node => {
        const source = node.source === undefined ? undefined : sources.get(node.source);
        const shader = source?.language === 'wgsl' ? source : undefined;
        if (shader && !shaders.has(shader.id)) {
          const {id, text} = shader;
          shaders.set(id, {id, ...(text !== undefined && {text})});
        }
        const entryPoint = node.entryPoint ?? shader?.entryPoint;
        const measurement =
          metrics && Object.hasOwn(metrics.nodes, node.id) ? metrics.nodes[node.id] : undefined;
        const fact: RecordedExecutionNode = {id: node.id, label: node.label};
        if (shader) fact.source = shader.id;
        if (entryPoint !== undefined) fact.entryPoint = entryPoint;
        if (metrics && measurement) {
          const {cpuEncodeMs, gpuTimeMs, gpuBegin, gpuEnd, outcome} = measurement;
          fact.timing = {
            timebase: metrics.timebase,
            cpuEncodeMs,
            ...(gpuTimeMs !== undefined && {gpuTimeMs}),
            ...(gpuBegin !== undefined && {gpuBegin}),
            ...(gpuEnd !== undefined && {gpuEnd}),
            ...(outcome !== undefined && {outcome})
          };
        }
        return fact;
      });
      const label = graph.label ?? graph.id;
      return {
        id: graph.id,
        label: graph.form === 'compiled' ? label : `${label} (${graph.form})`,
        nodes
      };
    });
  return {graphs, shaders: [...shaders.values()]};
}
