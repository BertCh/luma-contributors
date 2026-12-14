// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUUtilizationVolumeIsopleths} from '../../../src/gpu-spatial-analysis/trajectory-home-range/gpu-utilization-volume-isopleths';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

const FLOAT32_MAXIMUM = 3.4028234663852886e38;

function runIsopleth(values: number[], level: number) {
  const context = createKernelAuditContext('isopleth-mass');
  try {
    const density = context.view('float32', values.length);
    const parameters = context.view('float32', 4);
    const output = {
      volume: context.view('float32', values.length),
      inside: context.view('uint32', values.length),
      totalMass: context.view('float32', 1)
    };
    const nodes = new GPUUtilizationVolumeIsopleths({
      id: 'surface',
      density,
      parameters,
      output
    }).getCommandNodes(context.graph);
    const getNode = (suffix: string) => {
      const node = nodes.find(node => node.id === `surface-${suffix}`)!;
      expect(node.type).toBe('compute');
      return node;
    };
    const memory = createCPUGraphMemory();
    memory.write(density, Float32Array.from(values));
    memory.write(parameters, Float32Array.of(level, 0, 0, 0));
    const keyNode = getNode('keys');
    const valuesNode = getNode('values');
    const scatter = getNode('volume');
    const buffer = (node: typeof keyNode, index: number) =>
      (node.resources![index] as {buffer: GraphDataView}).buffer;
    executeCommandNodesOnCPU([keyNode], memory);
    // Stand in for GPUSort and the uniform-backed prefix passes for one small block.
    const keys = memory.readUint32(buffer(keyNode, 1));
    const order = Uint32Array.from(keys.keys()).sort(
      (first, second) => keys[second] - keys[first] || first - second
    );
    memory.write(
      buffer(valuesNode, 0),
      order.map(cell => keys[cell])
    );
    memory.write(buffer(scatter, 0), order);
    executeCommandNodesOnCPU([valuesNode], memory);
    const sortedValues = memory.readFloat32(buffer(valuesNode, 1));
    let total = 0;
    const preceding = sortedValues.map(value => {
      const before = total;
      total = Math.fround(total + value);
      return before;
    });
    memory.write(buffer(scatter, 2), preceding);
    memory.write(buffer(scatter, 3), Float32Array.of(total));
    executeCommandNodesOnCPU([scatter, getNode('publish-total')], memory);
    return {
      inside: Array.from(memory.readUint32(output.inside)),
      volume: Array.from(memory.readFloat32(output.volume)),
      volumeWords: Array.from(memory.readUint32(output.volume)),
      total: memory.readFloat32(output.totalMass)[0]
    };
  } finally {
    context.device.destroy();
  }
}

it('includes the largest finite density and excludes nonfinite or nonpositive cells', () => {
  expect(runIsopleth([FLOAT32_MAXIMUM, 1, Infinity, NaN, -1], 0.5)).toMatchObject({
    inside: [1, 0, 0, 0, 0],
    total: FLOAT32_MAXIMUM
  });
});

it('includes every positive finite cell at the full level even when its mass rounds away', () => {
  expect(runIsopleth([2 ** 24, 1, 0, 2 ** -149], 1)).toMatchObject({
    inside: [1, 1, 0, 1],
    total: 2 ** 24
  });
});

it('normalizes overflowing mass and preserves stable tie membership', () => {
  expect(runIsopleth([2 ** 127, 2 ** 127], 0.5)).toMatchObject({
    inside: [1, 0],
    volume: [0.5, 1],
    total: Infinity
  });
});

it('keeps the fixed-order float32 volume words on ordinary densities', () => {
  const values = [1.75, 0.3, 1.75, 0.1, 0].map(Math.fround);
  const total = Math.fround(
    Math.fround(Math.fround(values[0] + values[2]) + values[1]) + values[3]
  );
  const expected = Float32Array.of(
    values[0] / total,
    Math.fround(Math.fround(values[0] + values[2]) + values[1]) / total,
    Math.fround(values[0] + values[2]) / total,
    1,
    1
  );
  expect(runIsopleth(values, 0.55)).toMatchObject({
    inside: [1, 0, 1, 0, 0],
    volumeWords: Array.from(new Uint32Array(expected.buffer)),
    total
  });
});
