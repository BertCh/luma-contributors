// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUComputationMetrics,
  GPUComputationNode
} from '@luma-contributors/analysis/computation-record';
import type {RecordedExecutionInput} from '../../../../website/src/components/meta/pages/recorded-execution/index';

export const RECORDED_SHADER =
  '\r\n// café & <literal>\r\n@compute @workgroup_size(1) fn main() { }  \r\n';

function command(id: string, facts: Partial<GPUComputationNode> = {}): GPUComputationNode {
  return {
    id,
    label: id,
    kind: 'compute',
    namespace: '',
    reads: [],
    writes: [],
    attrs: {},
    ...facts
  };
}

export function makeRecordedExecutionOracle(): RecordedExecutionInput {
  const runId = 'recorded-execution-oracle';
  const executionId = 'execution-oracle';
  const metrics: GPUComputationMetrics = {
    schema: 'luma.computation-metrics/1',
    runId,
    executionId,
    graph: 'calculation',
    timebase: 'ns',
    encoding: {coalesced: false, timestamped: true, taps: 1, lensTwin: false},
    nodes: {
      'first-total': {cpuEncodeMs: 0.012345678901, gpuTimeMs: 0, gpuBegin: 125, gpuEnd: 1000},
      offsets: {cpuEncodeMs: 0, gpuBegin: 1001, gpuEnd: 3142},
      'lookalike-finalize': {cpuEncodeMs: 0.001953125, gpuTimeMs: 0.00000019},
      readback: {cpuEncodeMs: 0.0078125}
    }
  };
  return {
    runId,
    executionId,
    graphs: [
      {
        id: 'calculation',
        form: 'compiled',
        domain: 'gpu-core',
        nodes: [
          command('first-total', {op: 'GPUReduction', source: 'total-shader', entryPoint: 'main'}),
          command('second-total', {workload: {operation: 'GPUReduction'}}),
          command('offsets', {op: 'GPUScan', source: 'offsets-shader'}),
          command('lookalike-level-0', {source: 'total-shader'}),
          command('lookalike-finalize'),
          command('readback', {kind: 'copy', op: 'GPUReduction'})
        ],
        edges: [{from: 'first-total', to: 'second-total', kind: 'explicit'}]
      },
      {
        id: 'passes',
        form: 'encoded',
        domain: 'gpu-core',
        nodes: [command('second-total', {kind: 'pass', op: 'GPUReduction'})],
        edges: []
      }
    ],
    refs: {
      formulas: [],
      sources: [
        {
          id: 'total-shader',
          hash: 'total',
          language: 'wgsl',
          moduleId: 'GPUReduction/first-level',
          entryPoint: 'alternate',
          text: RECORDED_SHADER
        },
        {
          id: 'offsets-shader',
          hash: 'offsets',
          language: 'wgsl',
          moduleId: 'GPUScan/exclusive',
          entryPoint: 'main'
        }
      ]
    },
    metrics: [metrics, {...metrics, graph: 'passes', nodes: {'second-total': {cpuEncodeMs: 88}}}]
  };
}
