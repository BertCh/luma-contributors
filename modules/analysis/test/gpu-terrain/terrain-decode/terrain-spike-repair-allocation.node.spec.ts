// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi, type MockInstance} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUTerrainSpikeRepair} from '../../../src/gpu-terrain/terrain-decode/gpu-terrain-spike-repair';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid';
import {getGPUResourceCounts} from '../../../src/testing/gpu-resource-counts';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';

it('A-18 declares graph-owned scratch and releases it on compilation failure and disposal', () => {
  const device = createNullWebGPUDevice();
  const elevation = device.createBuffer({
    byteLength: 16,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const validity = device.createBuffer({
    byteLength: 16,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const output = device.createBuffer({
    byteLength: 16,
    usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
  });
  const callerDestructions = [
    vi.spyOn(elevation, 'destroy'),
    vi.spyOn(output, 'destroy'),
    vi.spyOn(validity, 'destroy')
  ];
  const baseline = getGPUResourceCounts();
  const declareRepair = () => {
    const graph = new GPUCommandGraph(device);
    const declarations = vi.spyOn(graph, 'createTransientBuffer');
    const contributor = new GPUTerrainSpikeRepair({
      id: 'fault-repair',
      grid: makeGPURasterMetadata({width: 2, height: 2}),
      elevation: {
        id: 'elevation',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importGraphBuffer(graph, 'elevation', elevation, 'float32', 4)
        }
      },
      maximumComponentIterations: 2,
      output: {
        values: importGraphBuffer(graph, 'output', output, 'float32', 4),
        validity: importGraphBuffer(graph, 'validity', validity, 'uint32', 4)
      }
    });
    try {
      // The null device can plan and allocate graph resources. Skip backend shader compilation.
      const compile = () => ({encode() {}});
      for (const node of contributor.getCommandNodes(graph)) {
        graph.add(node.type === 'compute' ? {...node, compile} : node);
      }
      expect(declarations.mock.calls.map(([descriptor]) => descriptor)).toEqual(
        expect.arrayContaining(
          [
            ['fault-repair-offsets', 20],
            ['fault-repair-neighbors', 32],
            ['fault-repair-labels', 16],
            ['fault-repair-converged', 4]
          ].map(([id, byteLength]) => expect.objectContaining({id, byteLength}))
        )
      );
      return {graph, contributor};
    } finally {
      declarations.mockRestore();
    }
  };
  const allocate = device.createBuffer.bind(device);
  const destructions: MockInstance<() => void>[] = [];
  let allocationCount = 0;
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(properties => {
    allocationCount++;
    if (allocationCount === 3) throw new Error('injected third allocation failure');
    const buffer = allocate(properties);
    destructions.push(vi.spyOn(buffer, 'destroy'));
    return buffer;
  });
  try {
    const failed = declareRepair();
    expect(allocation).not.toHaveBeenCalled();
    expect(() => failed.graph.compile()).toThrow('injected third allocation failure');
    expect(destructions).toHaveLength(2);
    for (const destruction of destructions) expect(destruction).toHaveBeenCalledTimes(1);
    failed.contributor.destroy();
    expect(getGPUResourceCounts()).toEqual(baseline);

    // A failed compile freezes its definition. Re-import the same buffers into a fresh graph.
    // Repeat after successful disposal to exercise redeclaration with the same resource IDs.
    for (let attempt = 0; attempt < 2; attempt++) {
      const before = destructions.length;
      const {graph, contributor} = declareRepair();
      expect(destructions).toHaveLength(before);
      const compiled = graph.compile();
      const graphDestructions = destructions.slice(before);
      try {
        expect(graphDestructions.length).toBeGreaterThan(0);
        contributor.destroy();
        contributor.destroy();
        for (const destruction of graphDestructions) expect(destruction).not.toHaveBeenCalled();
      } finally {
        compiled.destroy();
      }
      compiled.destroy();
      for (const destruction of destructions) expect(destruction).toHaveBeenCalledTimes(1);
      for (const destruction of callerDestructions) expect(destruction).not.toHaveBeenCalled();
      expect(getGPUResourceCounts()).toEqual(baseline);
    }
  } finally {
    allocation.mockRestore();
    elevation.destroy();
    output.destroy();
    validity.destroy();
    vi.restoreAllMocks();
    device.destroy();
  }
});
