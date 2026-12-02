// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslReflect} from 'wgsl_reflect';
import {GPUGreatCircleArcs} from '../../../src/gpu-spatial-analysis/line-segmentize/gpu-great-circle-arcs';
import {GPULineSegmentize} from '../../../src/gpu-spatial-analysis/line-segmentize/gpu-line-segmentize';
import type {GPULineGeometryOutput} from '../../../src/gpu-spatial-analysis/line-segmentize/line-segmentize-types';
import {createArcEmitNode} from '../../../src/gpu-spatial-analysis/line-segmentize/line-segmentize-kernels';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';
import {
  createFlatLines,
  segmentizeLines,
  tessellateGreatCircleArcs
} from './line-segmentize-oracle';

useCPUExecutorTestHooks();

it('arc emission unwraps the target itself instead of reconstructing it from the source (B3)', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const node = createArcEmitNode(graph, {
    id: 'arc-emit',
    operation: 'GPUGreatCircleArcs',
    radius: 1,
    sources: createTransientView(graph, 'sources', 'float32x2', 1),
    targets: createTransientView(graph, 'targets', 'float32x2', 1),
    counts: createTransientView(graph, 'counts', 'uint32', 1),
    starts: createTransientView(graph, 'starts', 'uint32', 1),
    outputPositions: createTransientView(graph, 'positions', 'float32x2', 5)
  });
  const source = getGPUCommandNodeKernelSources([node])[0].source;
  expect(source).toContain('geodesicUnwrapTarget(source, destination)');
  expect(source).not.toContain('source.x + geodesicLongitudeDelta(source.x, destination.x)');
  expect(source).toContain('destination.x - 360.0 * turn');
  expect(() => new WgslReflect(source)).not.toThrow();
});

for (const route of ['arcs', 'segmentize'] as const) {
  it(`${route} keeps approximation and overflow independent across passes`, () => {
    const device = createNullWebGPUDevice();
    try {
      const graph = new GPUCommandGraph(device);
      const memory = createCPUGraphMemory();
      const packedStatus = createTransientView(graph, 'status', 'uint32', 2);
      const approximation = graph.createDataView(packedStatus.buffer, {
        format: 'uint32',
        length: 1
      });
      const overflow = graph.createDataView(packedStatus.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: 4
      });
      const output: GPULineGeometryOutput = {
        positions: createTransientView(graph, 'vertices', 'float32x2', 2),
        lineOffsets: createTransientView(graph, 'published-offsets', 'uint32', 2),
        status: {
          count: createTransientView(graph, 'line-count', 'uint32', 1),
          approximation,
          overflow
        }
      };
      const parameters = createTransientView(graph, 'parameters', 'float32', 4);
      const sources = createTransientView(graph, 'sources', 'float32x2', 1);
      const targets = createTransientView(graph, 'targets', 'float32x2', 1);
      const positions = createTransientView(graph, 'positions', 'float32x2', 2);
      const lineOffsets = createTransientView(graph, 'offsets', 'uint32', 2);
      const createContributor = (status: GPULineGeometryOutput['status']) =>
        route === 'arcs'
          ? new GPUGreatCircleArcs({
              sources,
              targets,
              parameters,
              maximumSegmentCount: 1,
              output: {...output, status}
            })
          : new GPULineSegmentize({
              positions,
              lineOffsets,
              parameters,
              maximumPieceCount: 1,
              output: {...output, status}
            });
      const sameWord = graph.createDataView(packedStatus.buffer, {format: 'uint32', length: 1});
      expect(() => createContributor({...output.status, overflow: sameWord})).toThrow(
        /logical byte ranges must not overlap/
      );
      expect(() => createContributor({...output.status, vertexCount: approximation})).toThrow(
        /logical byte ranges must not overlap/
      );
      expect(() =>
        createContributor({...output.status, approximation: undefined, vertexCount: approximation})
      ).toThrow(/aligned binding byte ranges must not overlap/);
      memory.write(parameters, Float32Array.of(route === 'arcs' ? 1000 : 0.25, 1, 0, 0));
      memory.write(sources, Float32Array.of(0, 0));
      memory.write(targets, Float32Array.of(1, 0));
      memory.write(positions, Float32Array.of(0, 0, 1, 0));
      memory.write(lineOffsets, Uint32Array.of(0, 2));
      memory.write(packedStatus, Uint32Array.of(9, 9));
      const nodes = createContributor(output.status).getCommandNodes(graph);
      // These passes publish status independently of vertex emission.
      executeCommandNodesOnCPU(
        nodes.filter(node => !node.id.endsWith('-emit')),
        memory
      );
      expect(Array.from(memory.readUint32(packedStatus))).toEqual([1, 0]);
      expect(Array.from(memory.readUint32(output.lineOffsets))).toEqual([0, 2]);
    } finally {
      device.destroy();
    }
  });

  it(`${route} reference applies the antipodal interior contract without changing endpoints (S1, S2)`, () => {
    for (const [start, end, invalid] of [
      [[-30, 20], [150, -20], true],
      [[0, 0], [Math.fround(179.99998), 0], true],
      [[0, 0], [Math.fround(179.9998), 0], false]
    ] as const) {
      const result =
        route === 'arcs'
          ? tessellateGreatCircleArcs([start], [end], {
              maximumSegmentLength: 0,
              minimumSegments: 4,
              maximumSegmentCount: 4,
              radius: 1
            })
          : segmentizeLines(createFlatLines([[Array.from(start), Array.from(end)]]), {
              maximumSegmentLength: Math.PI / 3.9,
              maximumPieces: 4,
              spherical: true
            });
      expect(result.positions).toHaveLength(5);
      expect(result.positions[0]).toEqual(start);
      // Both representations of the half-turn are allowed for the unwrapped terminal longitude.
      expect(result.positions[4][1]).toBe(end[1]);
      expect(Math.abs(result.positions[4][0] - end[0]) % 360).toBe(0);
      for (const vertex of result.positions.slice(1, 4)) {
        if (invalid) {
          expect(vertex[0]).toBeNaN();
          expect(vertex[1]).toBeNaN();
        } else {
          expect(vertex.every(Number.isFinite)).toBe(true);
        }
      }
    }
  });
}

it('segmentize checks metadata binding ranges only when the same pass writes them', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const packedMetadata = createTransientView(graph, 'metadata', 'uint32', 4);
    const props = {
      positions: createTransientView(graph, 'positions', 'float32x2', 2),
      lineOffsets: createTransientView(graph, 'offsets', 'uint32', 2),
      parameters: createTransientView(graph, 'parameters', 'float32', 4),
      spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'} as const,
      output: {
        positions: createTransientView(graph, 'vertices', 'float32x2', 2),
        lineOffsets: createTransientView(graph, 'published-offsets', 'uint32', 2),
        measures: graph.createDataView(packedMetadata.buffer, {format: 'float32', length: 2}),
        sourceRows: graph.createDataView(packedMetadata.buffer, {
          format: 'uint32',
          length: 2,
          byteOffset: 8
        }),
        status: {
          count: createTransientView(graph, 'line-count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    };
    expect(() => new GPULineSegmentize(props)).toThrow(
      /aligned binding byte ranges must not overlap/
    );
    const closed = new GPULineSegmentize({...props, closedLines: true});
    expect(
      closed.getCommandNodes(graph).some(node => node.id === 'line-segmentize-source-rows')
    ).toBe(true);
  } finally {
    device.destroy();
  }
});
