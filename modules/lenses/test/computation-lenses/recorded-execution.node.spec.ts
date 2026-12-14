// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraphComputeNode} from '@luma.gl/graph/api';
import {expect, test} from 'vitest';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {
  describeGPUCommandGraph,
  GPUComputationRecorder
} from '@luma-contributors/analysis/computation-record';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {summarizeRecordedBuildingBlocks} from '../../../../website/src/components/meta/pages/building-blocks/recorded-usage';
import terrainExecution from '../../../../website/src/components/meta/pages/kernels/recorded-execution.json';
import {extractRecordedExecution} from '../../../../website/src/components/meta/pages/recorded-execution/index';
import terrainRecord from '../../../../docs/lens-records/gpu-terrain.terrain-rgb-decode.json';
import spatialLagRecord from '../../../../docs/lens-records/gpu-spatial-analysis.spatial-lag.json';
import {fromRecordedLensFile} from '../../src/computation-lenses/registry';
import {makeRecordedExecutionOracle, RECORDED_SHADER} from './recorded-execution-oracle';

test('attributes repeated reduction nodes and tracks unidentified kernels', () => {
  const record = makeRecordedExecutionOracle();
  const withoutCompiledGraph = {...record, graphs: record.graphs.slice(1)};
  const emptyCompiledGraph = {
    ...record,
    graphs: [{...record.graphs[0], nodes: [], edges: []}]
  };

  // The two total commands are distinct even with the same primitive name. Neither the copy nor
  // the encoded pass counts. Sharing source with the named reduction cannot identify the lookalike.
  const {uses, ...coverage} = summarizeRecordedBuildingBlocks([
    record,
    withoutCompiledGraph,
    emptyCompiledGraph
  ]);
  expect(coverage).toEqual({
    recordCount: 3,
    recordsWithoutCompiledGraphs: 1,
    unattributedKernelCount: 2,
    kernelsWithoutShaderText: 3
  });
  expect(uses.reduction).toEqual({kernelCount: 2, recordCount: 1, unknownRecordCount: 1});
  // The explicit GPUScan annotation supplies a name even when the shader retained only a hash.
  expect(uses.scan).toEqual({kernelCount: 1, recordCount: 1, unknownRecordCount: 1});
  for (const key of ['sort', 'gridIndex', 'compaction'] as const) {
    expect(uses[key]).toEqual({kernelCount: 0, recordCount: 0, unknownRecordCount: 2});
  }
});

test('confirms the archived spatial-lag merge-path kernel and ignores commented declarations', () => {
  const record = fromRecordedLensFile(spatialLagRecord).record;
  const graph = record.graphs.find(candidate => candidate.form === 'compiled')!;
  const node = graph.nodes.find(candidate => candidate.id === 'spatial-lag-lag')!;
  const source = record.refs.sources.find(candidate => candidate.id === node.source)!;
  const singleKernel = {...record, graphs: [{...graph, nodes: [node], edges: []}]};
  expect(summarizeRecordedBuildingBlocks([singleKernel]).uses.loadBalanced).toEqual({
    kernelCount: 1,
    recordCount: 1,
    unknownRecordCount: 0
  });

  const commentOnly = {
    ...singleKernel,
    refs: {
      formulas: [],
      sources: [
        {
          ...source,
          text: `// fn getLoadBalancedRowEnd() {}
/* /* nested */ fn getLoadBalancedRowEnd() {} */
fn searchLoadBalancedPath() {}`
        }
      ]
    }
  };
  const missingSource = {...singleKernel, refs: {formulas: [], sources: []}};
  expect(summarizeRecordedBuildingBlocks([commentOnly, missingSource]).uses.loadBalanced).toEqual({
    kernelCount: 0,
    recordCount: 0,
    unknownRecordCount: 1
  });
});

test('recorder module names derived from caller-chosen node IDs supply no primitive evidence', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device, {id: 'caller-chosen-module-id'});
  const recorder = new GPUComputationRecorder({sourceText: true});
  try {
    recorder.addNode(graph, {
      type: 'compute',
      id: 'GPUReduction',
      compile: () => ({encode() {}}),
      kernel: {
        entryPoint: 'main',
        workgroupSize: [1, 1, 1],
        bindings: [],
        source: '@compute @workgroup_size(1) fn main() {}'
      }
    } satisfies GPUCommandGraphComputeNode);
    const compiled = graph.compile({kernelMetadata: 'source'});
    try {
      const description = describeGPUCommandGraph(compiled, {recorder});
      expect(description.sources).toMatchObject([{moduleId: 'GPUReduction'}]);
      expect(description.graph.nodes[0].op).toBeUndefined();
      const usage = summarizeRecordedBuildingBlocks([
        {graphs: [description.graph], refs: {formulas: [], sources: description.sources}}
      ]);
      expect(usage.uses.reduction).toEqual({kernelCount: 0, recordCount: 0, unknownRecordCount: 1});
    } finally {
      compiled.destroy();
    }
  } finally {
    device.destroy();
  }
});

test.each([
  ['aggregate', {kernelCount: 1, recordCount: 1, unknownRecordCount: 0}],
  ['GPUScan', {kernelCount: 0, recordCount: 0, unknownRecordCount: 1}]
] as const)('preserves explicit primitive evidence with workload %s or marks a conflict', (operation, expected) => {
  const record = makeRecordedExecutionOracle();
  const graph = record.graphs[0];
  const node = {...graph.nodes[0], workload: {operation}};
  const singleKernel = {...record, graphs: [{...graph, nodes: [node], edges: []}]};
  expect(summarizeRecordedBuildingBlocks([singleKernel]).uses.reduction).toEqual(expected);
});

test('copies recorded source bytes, measured zero, raw endpoints and missing evidence', () => {
  const input = makeRecordedExecutionOracle();
  const before = structuredClone(input);
  const execution = extractRecordedExecution(input);

  expect(input).toEqual(before);
  expect(execution.graphs.map(graph => graph.id)).toEqual(['calculation', 'passes']);
  expect(execution.shaders).toEqual([
    {id: 'total-shader', text: RECORDED_SHADER},
    {id: 'offsets-shader'}
  ]);
  const [firstTotal, secondTotal, offsets, shared, lookalike, readback] = execution.graphs[0].nodes;
  expect(firstTotal.source).toBe('total-shader');
  expect(firstTotal.entryPoint).toBe('main');
  expect(shared.source).toBe('total-shader');
  expect(shared.entryPoint).toBe('alternate');
  expect(firstTotal.timing).toEqual({
    timebase: 'ns',
    cpuEncodeMs: 0.012345678901,
    gpuTimeMs: 0,
    gpuBegin: 125,
    gpuEnd: 1000
  });
  expect(secondTotal).toEqual({id: 'second-total', label: 'second-total'});
  expect(execution.graphs[1].nodes).toEqual([
    {id: 'second-total', label: 'second-total', timing: {timebase: 'ns', cpuEncodeMs: 88}}
  ]);
  expect(lookalike.timing).toStrictEqual({
    timebase: 'ns',
    cpuEncodeMs: 0.001953125,
    gpuTimeMs: 0.00000019
  });
  expect(offsets.timing).toEqual({timebase: 'ns', cpuEncodeMs: 0, gpuBegin: 1001, gpuEnd: 3142});
  expect(readback.timing).toEqual({timebase: 'ns', cpuEncodeMs: 0.0078125});
  const untimed = extractRecordedExecution({...input, metrics: undefined});
  expect(untimed.graphs[0].nodes.every(node => node.timing === undefined)).toBe(true);

  const sidecars = input.metrics!;
  const previousRun = {...sidecars[0], runId: 'other-run'};
  const previousExecution = {...sidecars[0], executionId: 'other-execution'};
  expect(extractRecordedExecution({...input, metrics: [previousRun, previousExecution]})).toEqual(
    untimed
  );
});

test('the shipped terrain example preserves the archive source and measured values', () => {
  const record = fromRecordedLensFile(terrainRecord).record;
  const graph = record.graphs.find(candidate => candidate.form === 'compiled')!;
  const decoder = graph.nodes.find(node => node.op === 'GPUTerrainRGBDecode')!;
  const source = record.refs.sources.find(candidate => candidate.id === decoder.source)!;
  const metrics = record.metrics!.find(sidecar => sidecar.graph === graph.id)!;
  const recorded = metrics.nodes[decoder.id];
  const displayed = terrainExecution.graphs[0].nodes.find(node => node.id === decoder.id)!;

  expect(source.text).toBeTruthy();
  expect(terrainExecution.shaders.find(shader => shader.id === displayed.source)?.text).toBe(
    source.text
  );
  expect(Number.isFinite(recorded.gpuTimeMs)).toBe(true);
  expect(recorded.gpuTimeMs).toBeGreaterThanOrEqual(0);
  expect(displayed.timing).toEqual({
    timebase: metrics.timebase,
    cpuEncodeMs: recorded.cpuEncodeMs,
    gpuTimeMs: recorded.gpuTimeMs,
    gpuBegin: recorded.gpuBegin,
    gpuEnd: recorded.gpuEnd
  });
});
