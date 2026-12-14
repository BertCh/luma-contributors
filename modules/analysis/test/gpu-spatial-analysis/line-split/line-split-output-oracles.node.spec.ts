// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, expectTypeOf, it} from 'vitest';
import {GPULineSplit} from '../../../src/gpu-spatial-analysis/line-split/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import type {OracleView} from '../line-merge/line-merge-output-oracle-fixture';
import {createSplitOracleFixture} from './line-split-output-oracle-fixture';

useCPUExecutorTestHooks();

it('split publishes the required source feature row destination', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view: OracleView = (format, length) =>
      createTransientView(graph, `split-provenance-${serial++}`, format, length);
    const fixture = createSplitOracleFixture(view, true, 'absent');
    const pieces = fixture.contributor.props.output.pieces;
    expectTypeOf<typeof pieces.sourceFeatureRows>().toExtend<GraphDataView<'uint32'>>();
    expectTypeOf(pieces).not.toHaveProperty('sourceIds');
    expect(pieces.sourceFeatureRows).toBe(fixture.sourceFeatureRows);
    expect(pieces.sourceFeatureIds).toBeUndefined();
    expect(pieces).not.toHaveProperty('sourceIds');
  } finally {
    device.destroy();
  }
});

it('split accepts source feature rows packed beside output positions', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    let serial = 0;
    const view: OracleView = (format, length) =>
      createTransientView(graph, `split-packed-${serial++}`, format, length);
    const storage = view('uint32', 68).buffer;
    const positions = graph.createDataView(storage, {format: 'float32x2', length: 16});
    const sourceFeatureRows = graph.createDataView(storage, {
      format: 'uint32',
      length: 4,
      byteOffset: 256
    });
    const contributor = new GPULineSplit({
      lines: {kind: 'lines', positions: view('float32x2', 2), lineOffsets: view('uint32', 2)},
      intersectionCapacity: 8,
      output: {
        pieces: {
          geometry: {kind: 'lines', positions, lineOffsets: view('uint32', 5)},
          sourceFeatureRows,
          status: {count: view('uint32', 1), overflow: view('uint32', 1)}
        }
      }
    });
    expect(contributor.props.output.pieces.geometry.positions).toBe(positions);
    expect(contributor.props.output.pieces.sourceFeatureRows).toBe(sourceFeatureRows);
  } finally {
    device.destroy();
  }
});

it('split refuses top-level uncertainCount aliased to input line offsets', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let serial = 0;
  const view: OracleView = (format, length) =>
    createTransientView(graph, `alias-${serial++}`, format, length);
  const lineOffsets = view('uint32', 3);
  const uncertainCount = graph.createDataView(lineOffsets.buffer, {format: 'uint32', length: 1});
  expect(
    () =>
      new GPULineSplit({
        lines: {kind: 'lines', positions: view('float32x2', 5), lineOffsets},
        intersectionCapacity: 8,
        output: {
          pieces: {
            geometry: {
              kind: 'lines',
              positions: view('float32x2', 8),
              lineOffsets: view('uint32', 5)
            },
            sourceFeatureRows: view('uint32', 4),
            status: {count: view('uint32', 1), overflow: view('uint32', 1)}
          },
          status: {uncertainCount}
        }
      })
  ).toThrow(/^line-split outputs must not share buffers with inputs/);
});

for (const port of [
  'geometry.sourceIds',
  'uncertainCount',
  'invalidCount',
  'iterationCount',
  'converged',
  'iterationLimitReached',
  'approximation',
  'ringCount',
  'requiredRingCount'
]) {
  it(`split refuses unwritten pieces.${port} instead of accepting a poisoned output`, () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    let serial = 0;
    const view = <Format extends 'uint32' | 'float32x2'>(format: Format, length: number) =>
      createTransientView(graph, `split-${serial++}`, format, length);
    const unsupported = view('uint32', 1);
    expect(
      () =>
        new GPULineSplit({
          lines: {kind: 'lines', positions: view('float32x2', 2), lineOffsets: view('uint32', 2)},
          intersectionCapacity: 8,
          output: {
            pieces: {
              geometry: {
                kind: 'lines',
                positions: view('float32x2', 4),
                lineOffsets: view('uint32', 2),
                ...(port === 'geometry.sourceIds' ? {sourceIds: unsupported} : {})
              },
              sourceFeatureRows: view('uint32', 1),
              status: {
                count: view('uint32', 1),
                overflow: view('uint32', 1),
                vertexCount: view('uint32', 1),
                ...(port !== 'geometry.sourceIds' ? {[port]: unsupported} : {})
              }
            }
          }
        })
    ).toThrow(`line-split output.pieces.${port.startsWith('geometry.') ? port : `status.${port}`}`);
  });
}

for (const selfContact of [false, true]) {
  it(`split executes outgoing edge and self-contact literals (selfContact=${selfContact})`, () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice());
    const memory = createCPUGraphMemory();
    let serial = 0;
    const view: OracleView = (format, length, values) => {
      const result = createTransientView(graph, `edge-${serial++}`, format, length);
      const data = values ?? new Array<number>(length * (format === 'float32x2' ? 2 : 1)).fill(93);
      memory.write(result, format === 'uint32' ? Uint32Array.from(data) : Float32Array.from(data));
      return result;
    };
    const fixture = createSplitOracleFixture(view, selfContact, 'edges');
    executeCommandNodesOnCPU(fixture.contributor.getCommandNodes(graph), memory);
    expect(Array.from(memory.readUint32(fixture.count))).toEqual([selfContact ? 3 : 4]);
    expect(Array.from(memory.readUint32(fixture.lineOffsets))).toEqual(
      selfContact ? [0, 2, 6, 8, 8] : [0, 2, 4, 6, 8]
    );
    const edges = memory.readUint32(fixture.vertexSourceEdges!);
    expect((selfContact ? [0, 2, 3, 4, 6] : [0, 2, 4, 6]).map(row => edges[row])).toEqual(
      selfContact ? [2147483648, 2147483648, 1, 2147483650, 2147483650] : [0, 0, 2, 2]
    );
  });
}
