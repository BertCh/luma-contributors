// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUTrajectorySplit,
  getGPUTrajectorySplitParameterValues
} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/gpu-trajectory-split';
import {createKernelAuditContext} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {computeTrajectorySplitOnCPU} from '../../../src/gpu-spatial-analysis/trajectory-cleaning/cpu-trajectory-split-operation';

// Same hand-derived literals as the headless spec: three two-row runs require
// three segments and six rows; isolated singleton runs produce nothing.
for (const scenario of [
  {name: 'exact fit', segmentCapacity: 3, rowCapacity: 6, empty: false, status: [3, 3, 0]},
  {name: 'segment loss', segmentCapacity: 2, rowCapacity: 6, empty: false, status: [2, 3, 1]},
  {name: 'row loss', segmentCapacity: 3, rowCapacity: 5, empty: false, status: [2, 3, 1]},
  {name: 'singletons dropped', segmentCapacity: 3, rowCapacity: 6, empty: true, status: [0, 0, 0]}
]) {
  it(`CPU split publishes independently derived status: ${scenario.name}`, () => {
    const result = computeTrajectorySplitOnCPU(
      {
        positions: new Float32Array(12),
        timestamps: new Float32Array(scenario.empty ? [0, 4, 8, 12, 16, 20] : [0, 1, 4, 5, 9, 10]),
        trackOffsets: new Uint32Array([0, 6]),
        parameters: new Float32Array([2, 0, 0, 0])
      },
      {mode: 'gap', segmentCapacity: scenario.segmentCapacity, rowCapacity: scenario.rowCapacity}
    );
    expect([...result.count, ...result.requiredCount, ...result.overflow]).toEqual(scenario.status);
  });
}

it('packs the maximumGap value that passed validation', () => {
  let reads = 0;
  const packed = getGPUTrajectorySplitParameterValues({
    get maximumGap() {
      return ++reads === 1 ? 2 : NaN;
    }
  });
  expect(new Uint32Array(packed.buffer)).toEqual(Uint32Array.of(0x40000000, 0, 0, 0));
  expect(reads).toBe(1);
});

it.each([
  {segmentCapacity: 2, rowCapacity: 6, retainedRows: 4, offsets: [0, 2, 4]},
  {segmentCapacity: 3, rowCapacity: 3, retainedRows: 2, offsets: [0, 2, 0xffffffff, 0xffffffff]}
])('keeps whole tracks at capacities ($segmentCapacity, $rowCapacity)', scenario => {
  const {segmentCapacity, rowCapacity, retainedRows, offsets} = scenario;
  const context = createKernelAuditContext('split-whole-prefix');
  try {
    const {graph, view} = context;
    const props = {
      mode: 'gap',
      positions: view('float32x2', 6),
      timestamps: view('float32', 6),
      trackOffsets: view('uint32', 4),
      parameters: view('float32', 4),
      output: {
        segmentOffsets: view('uint32', segmentCapacity + 1),
        segmentTracks: view('uint32', segmentCapacity),
        rowIds: view('uint32', rowCapacity),
        positions: view('float32x2', rowCapacity),
        timestamps: view('float32', rowCapacity),
        status: {
          count: view('uint32', 1),
          requiredCount: view('uint32', 1),
          overflow: view('uint32', 1)
        }
      }
    } as const;
    const input = {
      positions: Float32Array.from({length: 12}, (_, component) => component + 1),
      timestamps: Float32Array.of(10, 11, 20, 21, 30, 31),
      trackOffsets: Uint32Array.of(0, 2, 4, 6),
      parameters: new Float32Array(4)
    };
    const cpu = computeTrajectorySplitOnCPU(input, {
      mode: props.mode,
      segmentCapacity,
      rowCapacity
    });
    const count = retainedRows / 2;
    const tracks = Uint32Array.from({length: segmentCapacity}, (_, index) =>
      index < count ? index : 0xffffffff
    );
    const rowIds = Uint32Array.from({length: rowCapacity}, (_, index) =>
      index < retainedRows ? index : 0
    );
    const positions = Float32Array.from({length: rowCapacity * 2}, (_, index) =>
      index < retainedRows * 2 ? input.positions[index] : 0
    );
    const timestamps = Float32Array.from({length: rowCapacity}, (_, index) =>
      index < retainedRows ? input.timestamps[index] : 0
    );
    const {output} = props;
    recordWGSLKernelNodes(graph);
    const nodes = new GPUTrajectorySplit(props).getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    memory.write(props.positions, input.positions);
    memory.write(props.timestamps, input.timestamps);
    memory.write(props.trackOffsets, input.trackOffsets);
    memory.write(props.parameters, input.parameters);
    memory.write(output.rowIds, new Uint32Array(rowCapacity).fill(99));
    memory.write(output.positions, new Float32Array(rowCapacity * 2).fill(-1));
    memory.write(output.timestamps, new Float32Array(rowCapacity).fill(-1));
    // The interpreter cannot run the upstream cooperative scans. Seed their inclusive outputs
    // from the three hand-counted runs and execute every analysis-owned split kernel.
    for (const [name, inclusive] of [
      ['segment', Uint32Array.of(1, 2, 3)],
      ['row', Uint32Array.of(2, 4, 6)]
    ] as const) {
      const scan = getWGSLKernelNodeRecord(graph, `trajectory-split-${name}-prefix-saturate`)!;
      memory.write(scan.bindings.find(binding => binding.name === 'low')!.view, inclusive);
    }
    executeCommandNodesOnCPU(
      nodes.filter(node => getWGSLKernelNodeRecord(graph, node.id)),
      memory
    );
    expect.soft(cpu.segmentOffsets).toEqual(Uint32Array.from(offsets));
    expect.soft(memory.readUint32(output.segmentOffsets)).toEqual(Uint32Array.from(offsets));
    expect(cpu.count[0]).toBe(count);
    expect(cpu.requiredCount[0]).toBe(3);
    expect(cpu.overflow[0]).toBe(1);
    expect(cpu.segmentTracks).toEqual(tracks);
    expect(cpu.rowIds).toEqual(rowIds);
    expect(cpu.outputPositions).toEqual(positions);
    expect(cpu.outputTimestamps).toEqual(timestamps);
    expect(memory.readUint32(output.status.count)[0]).toBe(count);
    expect(memory.readUint32(output.status.requiredCount)[0]).toBe(3);
    expect(memory.readUint32(output.status.overflow)[0]).toBe(1);
    expect(memory.readUint32(output.segmentTracks)).toEqual(tracks);
    expect(memory.readUint32(output.rowIds)).toEqual(rowIds.fill(99, retainedRows));
    expect(memory.readFloat32(output.positions)).toEqual(positions.fill(-1, retainedRows * 2));
    expect(memory.readFloat32(output.timestamps)).toEqual(timestamps.fill(-1, retainedRows));
  } finally {
    context.device.destroy();
  }
});

it('captures inherited stop loss and executes its dispatch from the original view', () => {
  const context = createKernelAuditContext('split-inherited-loss');
  try {
    const {graph, view} = context;
    let reads = 0;
    const overflow = view('uint32', 1);
    const unused = view('uint32', 1);
    const staypointStatus = new (class {
      get overflow() {
        reads++;
        return reads === 1 ? overflow : unused;
      }
    })();
    const candidateOverflow = view('uint32', 1);
    recordWGSLKernelNodes(graph);
    const nodes = new GPUTrajectorySplit({
      mode: 'stop',
      positions: view('float32x2', 2),
      timestamps: view('float32', 2),
      trackOffsets: view('uint32', 2),
      staypointIds: view('uint32', 2),
      staypointStatus,
      output: {
        segmentOffsets: view('uint32', 2),
        segmentTracks: view('uint32', 1),
        rowIds: view('uint32', 2),
        status: {count: view('uint32', 1), overflow: view('uint32', 1), candidateOverflow}
      }
    }).getCommandNodes(graph);
    const status = nodes.find(node => node.id === 'trajectory-split-staypoint-loss-status')!;
    const memory = createCPUGraphMemory();
    memory.write(overflow, Uint32Array.of(1));
    memory.write(unused, Uint32Array.of(0));
    executeCommandNodesOnCPU([status], memory);
    expect(memory.readUint32(candidateOverflow)).toEqual(Uint32Array.of(1));
    expect(reads).toBe(1);
  } finally {
    context.device.destroy();
  }
});

it('accepts adjacent split status words and rejects overlap across their dispatches', () => {
  const context = createKernelAuditContext('split-packed-status');
  try {
    const {graph, view} = context;
    const packed = view('uint32', 2);
    const count = graph.createDataView(packed.buffer, {format: 'uint32', length: 1});
    const overflow = view('uint32', 1);
    const props = {
      mode: 'stop',
      positions: view('float32x2', 2),
      timestamps: view('float32', 2),
      trackOffsets: view('uint32', 2),
      staypointIds: view('uint32', 2)
    } as const;
    const output = {
      segmentOffsets: view('uint32', 2),
      segmentTracks: view('uint32', 1),
      rowIds: view('uint32', 2)
    };
    const declare = (byteOffset: number) =>
      new GPUTrajectorySplit({
        ...props,
        output: {
          ...output,
          status: {
            count,
            overflow,
            candidateOverflow: graph.createDataView(packed.buffer, {
              format: 'uint32',
              length: 1,
              byteOffset
            })
          }
        }
      }).getCommandNodes(graph);
    expect(() => declare(0)).toThrow(/overlap/);
    expect(() => declare(4)).not.toThrow();
  } finally {
    context.device.destroy();
  }
});
