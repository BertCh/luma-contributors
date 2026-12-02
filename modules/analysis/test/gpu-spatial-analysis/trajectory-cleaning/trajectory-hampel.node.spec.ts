// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUTrajectoryHampel,
  getGPUTrajectoryHampelParameterValues
} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-hampel';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';

it('packs the numberOfSigmas value that passed validation', () => {
  let reads = 0;
  const packed = getGPUTrajectoryHampelParameterValues({
    get numberOfSigmas() {
      return ++reads === 1 ? 2 : NaN;
    }
  });
  expect(new Uint32Array(packed.buffer)).toEqual(Uint32Array.of(0x40000000, 0, 0, 0));
  expect(reads).toBe(1);
});

it('binds the inputs and outputs captured and validated at construction', () => {
  const context = createKernelAuditContext('hampel-construction');
  try {
    const {graph, view} = context;
    const values = view('float32', 3);
    const parameters = view('float32', 4);
    const filtered = view('float32', 3);
    const flags = view('uint32', 3);
    const outlierCount = view('uint32', 1);
    let reads = 0;
    const output = {
      filtered,
      flags,
      outlierCount
    };
    const props = {
      values,
      parameters,
      windowSize: 3,
      trackOffsets: view('uint32', 2),
      get output() {
        reads++;
        return output;
      }
    };
    recordWGSLKernelNodes(graph);
    const filter = new GPUTrajectoryHampel(props);
    props.parameters = view('float32', 4);
    output.filtered = view('float32', 1);
    output.flags = view('uint32', 1);
    output.outlierCount = view('uint32', 1);
    filter.getCommandNodes(graph);
    const bindings = getWGSLKernelNodeRecord(graph, 'trajectory-hampel-filter')!.bindings;
    for (const [name, expected] of Object.entries({
      values,
      parameters,
      filtered,
      flags,
      outlierCount
    })) {
      expect.soft(bindings.find(binding => binding.name === name)?.view).toBe(expected);
    }
    expect(reads).toBe(1);
  } finally {
    context.device.destroy();
  }
});
