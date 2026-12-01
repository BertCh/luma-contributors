// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraph, GPUGraphCompiler, type GPUGraphVectorFormat} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPULineSimplificationOperation} from '../../../src/gpu-spatial-analysis/line-simplification/gpu-line-simplification-operation';
import {GPURasterReconstructionOperation} from '../../../src/raster-analysis/raster-morphology/gpu-raster-reconstruction-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createPoisonedOracleGraph} from '../../gpu-spatial-analysis/spatial-clustering/output-oracle-test-utils';

it('checks raster band formats after forwarding to the named operation ports', () => {
  const device = createNullWebGPUDevice();
  const compile = (valuesFormat: GPUGraphVectorFormat, validityFormat: GPUGraphVectorFormat) => {
    const operation = new GPURasterReconstructionOperation({
      id: 'raster-forwarding',
      grid: {width: 2, height: 1, affine: [1, 0, 0, 0, -1, 1], pixelInterpretation: 'area'},
      marker: {
        id: 'seed-band',
        format: 'sint32',
        storage: {kind: 'buffer', values: 'seed-values'},
        validity: 'seed-flags'
      },
      mask: {
        id: 'mask-band',
        format: 'uint32',
        storage: {kind: 'buffer', values: 'mask-values'}
      },
      maximumIterations: 1,
      output: {values: 'result', validity: 'validity', status: {converged: 'converged'}}
    });
    const graph = new GPUGraph();
    graph.vector('seed-values', valuesFormat, 2);
    graph.vector('seed-flags', validityFormat, 2);
    graph.vector('mask-values', 'uint32', 2);
    graph.add(operation);
    try {
      return new GPUGraphCompiler(device).compile(graph).lowering.nodes;
    } finally {
      operation.destroy();
    }
  };
  try {
    expect(compile('sint32', 'uint32').length).toBeGreaterThan(0);
    expect(() => compile('float32', 'uint32')).toThrow(
      'raster-forwarding port "marker" (graph value "seed-values") must have format sint32, not float32'
    );
    expect(() => compile('sint32', 'float32')).toThrow(
      'raster-forwarding port "markerValidity" (graph value "seed-flags") must have format uint32, not float32'
    );
  } finally {
    device.destroy();
  }
});

it.each([
  true,
  false
])('compiles empty line simplification with optional inputs and computeImportance=%s', computeImportance => {
  const device = createNullWebGPUDevice();
  const operation = new GPULineSimplificationOperation({
    rowCount: 2,
    lineCount: 0,
    positions: 'positions',
    lineOffsets: 'offsets',
    timestamps: 'times',
    parameters: 'parameters',
    importance: 'importance',
    computeImportance,
    output: {ids: 'selection', status: {count: 'count', overflow: 'overflow'}}
  });
  const graph = new GPUGraph();
  graph.vector('positions', 'float32x2', 2);
  graph.vector('offsets', 'uint32', 1);
  graph.vector('times', 'float32', 2);
  graph.vector('parameters', 'float32', 4);
  if (!computeImportance) graph.vector('importance', 'float32', 2);
  graph.add(operation);
  try {
    const {lowering} = new GPUGraphCompiler(device).compile(graph);
    expect(lowering.nodes.map(node => node.nodeId)).toContain('line-simplification-empty-count');
  } finally {
    operation.destroy();
    device.destroy();
  }
});

it('checks requested oracle formats for input and output fixtures', () => {
  const device = createNullWebGPUDevice();
  const harness = createPoisonedOracleGraph(
    device,
    {positions: {format: 'float32x2', length: 1, values: Float32Array.of(1, 2)}},
    {result: {format: 'uint32', length: 1}}
  );
  try {
    expect(harness.getView('positions', ['float32x2', 'uint32'] as const).format).toBe('float32x2');
    expect(() => harness.getView('positions', 'uint32')).toThrow(
      'Oracle port "positions" must have format uint32, not float32x2'
    );
    expect(harness.getView('result').format).toBe('uint32');
    expect(harness.getView('result', 'uint32').format).toBe('uint32');
    expect(() => harness.getView('result', ['float32', 'sint32'] as const)).toThrow(
      'Oracle port "result" must have format float32 or sint32, not uint32'
    );
  } finally {
    harness.destroy();
    device.destroy();
  }
});
