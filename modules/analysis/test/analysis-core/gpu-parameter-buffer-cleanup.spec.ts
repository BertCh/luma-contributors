// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi, type MockInstance} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPURasterReprojection} from '../../src/raster-analysis/gpu-raster-reprojection';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../src/testing/gpu-contributor-test-utils';
import {getGPUResourceCounts} from '../../src/testing/gpu-resource-counts';
import {requireTestDevice} from '../../src/testing/require-test-device';

it('reports a live affine buffer on WebGPU, drains it on retry and permits graph registration', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const source = createInputBuffer(device, Float32Array.of(13, -7));
  const output = createOutputBuffer(device, 2);
  const validity = createOutputBuffer(device, 2);
  let compiled: CompiledGPUCommandGraph | undefined;
  let contributor: GPURasterReprojection | undefined;
  let refusedDestruction: MockInstance<() => void> | undefined;
  try {
    const graph = new GPUCommandGraph(device);
    const grid = {
      width: 2,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0] as const,
      pixelInterpretation: 'area' as const
    };
    const reversedGrid = {...grid, affine: [-1, 0, 2, 0, 1, 0] as const};
    const reprojection = new GPURasterReprojection({
      id: 'parameter-retry',
      sourceGrid: grid,
      destinationGrid: reversedGrid,
      method: 'nearest',
      input: {
        id: 'source',
        format: 'float32',
        storage: {kind: 'buffer', values: importGraphBuffer(graph, 'source', source, 'float32')}
      },
      output: {
        values: importGraphBuffer(graph, 'values', output, 'float32'),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32')
      }
    });
    contributor = reprojection;
    const baseline = getGPUResourceCounts();
    const uploadFailure = new Error('injected affine upload refusal');
    const cleanupFailure = new Error('injected affine cleanup refusal');
    const createBuffer = device.createBuffer.bind(device);
    const allocations = vi.spyOn(device, 'createBuffer').mockImplementationOnce(props => {
      const buffer = createBuffer(props);
      vi.spyOn(buffer, 'write').mockImplementation(() => {
        throw uploadFailure;
      });
      const refuse = () => {
        throw cleanupFailure;
      };
      refusedDestruction = vi
        .spyOn(buffer, 'destroy')
        .mockImplementationOnce(refuse)
        .mockImplementationOnce(refuse);
      return buffer;
    });
    try {
      expect(() => graph.add(reprojection)).toThrow(uploadFailure);
    } finally {
      allocations.mockRestore();
    }

    expect(() => reprojection.destroy()).toThrow(/parameter buffer cleanup is pending/);
    expect(getGPUResourceCounts()).toEqual({...baseline, buffers: baseline.buffers + 1});
    reprojection.destroy();
    expect(refusedDestruction).toHaveBeenCalledTimes(3);
    expect(getGPUResourceCounts()).toEqual(baseline);

    graph.add(reprojection);
    compiled = graph.compile();
    submitGraph(device, compiled, undefined);
    // The destination cell centers x=1.5 and x=0.5 land in source cells 1 and 0.
    expect(await readFloat32(output)).toEqual([-7, 13]);
    expect(await readUint32(validity)).toEqual([1, 1]);
  } finally {
    refusedDestruction?.mockRestore();
    try {
      compiled?.destroy();
    } finally {
      try {
        contributor?.destroy();
      } finally {
        source.destroy();
        output.destroy();
        validity.destroy();
      }
    }
  }
});
