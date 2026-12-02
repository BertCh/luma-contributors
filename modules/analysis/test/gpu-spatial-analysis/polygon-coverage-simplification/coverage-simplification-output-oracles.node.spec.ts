// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUCoverageSimplification} from '../../../src/gpu-spatial-analysis/polygon-coverage-simplification';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {createOutputOracleFixture} from '../outline-geometry/output-oracle-fixture';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {createUnrepairableCrossingOracle} from './coverage-simplification-output-oracles';

useCPUExecutorTestHooks();

it.each([
  'positions',
  'ringOffsets',
  'overflow',
  'requiredCount'
] as const)('rejects a co-bound outputMask sharing a buffer with %s at construction', destination => {
  const device = createNullWebGPUDevice();
  const fixture = createOutputOracleFixture(device);
  const {graph, column, output} = fixture;
  try {
    const packed = output('packed', 'uint32', 9);
    const outputMask = graph.createDataView(packed.buffer, {format: 'uint32', length: 3});
    const uint32Destination = (length: number) =>
      graph.createDataView(packed.buffer, {format: 'uint32', length, byteOffset: 12});
    expect(
      () =>
        new GPUCoverageSimplification({
          positions: column('input', 'float32x2', Float32Array.of(0, 0, 2, 0, 0, 2)),
          ringOffsets: column('rings', 'uint32', Uint32Array.of(0, 3)),
          polygonOffsets: column('polygons', 'uint32', Uint32Array.of(0, 1)),
          featureOffsets: column('features', 'uint32', Uint32Array.of(0, 1)),
          parameters: column('parameters', 'float32', Float32Array.of(0, 0, 0, 0)),
          topologyIterationCount: 0,
          output: {
            outputMask,
            positions:
              destination === 'positions'
                ? graph.createDataView(packed.buffer, {
                    format: 'float32x2',
                    length: 3,
                    byteOffset: 12
                  })
                : output('result', 'float32x2', 3),
            ringOffsets:
              destination === 'ringOffsets' ? uint32Destination(2) : output('offsets', 'uint32', 2),
            status: {
              overflow:
                destination === 'overflow' ? uint32Destination(1) : output('overflow', 'uint32', 1),
              requiredCount: destination === 'requiredCount' ? uint32Destination(1) : undefined
            }
          }
        })
    ).toThrow(/coverage-simplification.*read-only storage.*writable storage/);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it.each([
  {packedWithMask: false},
  {packedWithMask: true}
])('keeps overflow and snap uncertainty separate across dispatches ($packedWithMask)', ({
  packedWithMask
}) => {
  const device = createNullWebGPUDevice();
  const fixture = createOutputOracleFixture(device);
  const {graph, column, output} = fixture;
  try {
    const status = output('status', 'uint32', 2);
    const overflow = graph.createDataView(status.buffer, {format: 'uint32', length: 1});
    const adjacentWord = graph.createDataView(status.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const maskAndUncertainty = packedWithMask
      ? output('mask-and-uncertainty', 'uint32', 4)
      : undefined;
    const uncertainCount = maskAndUncertainty
      ? graph.createDataView(maskAndUncertainty.buffer, {format: 'uint32', length: 1})
      : adjacentWord;
    const outputMask = maskAndUncertainty
      ? graph.createDataView(maskAndUncertainty.buffer, {
          format: 'uint32',
          length: 3,
          byteOffset: 4
        })
      : undefined;
    const requiredCount = output('required', 'uint32', 1);
    const props = {
      positions: column('input', 'float32x2', Float32Array.of(0, 0, 2, 0, 0, 2)),
      ringOffsets: column('rings', 'uint32', Uint32Array.of(0, 3)),
      polygonOffsets: column('polygons', 'uint32', Uint32Array.of(0, 1)),
      featureOffsets: column('features', 'uint32', Uint32Array.of(0, 1)),
      parameters: column('parameters', 'float32', Float32Array.of(0, 0, 0, 0)),
      topologyIterationCount: 0,
      output: {
        positions: output('result', 'float32x2', 2),
        ringOffsets: output('offsets', 'uint32', 2),
        outputMask,
        status: {overflow, requiredCount, uncertainCount}
      }
    };
    const contributor = new GPUCoverageSimplification(props);
    const memory = createCPUGraphMemory();
    for (const entry of fixture.columns) memory.write(entry.view, entry.values);
    executeCommandNodesOnCPU(contributor.getCommandNodes(graph), memory);
    expect(memory.readUint32(overflow)).toEqual(Uint32Array.of(1));
    expect(memory.readUint32(uncertainCount)).toEqual(Uint32Array.of(0));
    if (outputMask) expect(memory.readUint32(outputMask)).toEqual(Uint32Array.of(1, 1, 1));
    expect(memory.readUint32(requiredCount)).toEqual(Uint32Array.of(3));
    expect(
      () =>
        new GPUCoverageSimplification({
          ...props,
          output: {...props.output, status: {...props.output.status, overflow: uncertainCount}}
        })
    ).toThrow(/coverage-simplification.*overflow.*uncertainCount.*overlap/);
    expect(
      () =>
        new GPUCoverageSimplification({
          ...props,
          output: {...props.output, status: {overflow, requiredCount: adjacentWord}}
        })
    ).toThrow(/coverage-simplification.*aligned binding.*overlap/);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('measures the crossing still present after the final repair round', () => {
  const device = createNullWebGPUDevice();
  const fixture = createUnrepairableCrossingOracle(device);
  try {
    const memory = createCPUGraphMemory();
    for (const entry of fixture.columns) memory.write(entry.view, entry.values);
    executeCommandNodesOnCPU(fixture.nodes, memory);
    expect(
      Array.from(
        memory.readUint32(fixture.columns.find(entry => entry.name === 'statistics')!.view)
      )
    ).toEqual([1, 1, 0, 0]);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});
