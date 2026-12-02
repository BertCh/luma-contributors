// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  GPURandomPointsOnLine,
  type GPURandomPointsOnLineProps
} from '../../../src/gpu-spatial-analysis/dot-density/gpu-random-points-on-line';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {WGSL_RESERVED_WORDS} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createWGSLKernelNode,
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPUDotDensityParameterValues} from '../../../src/gpu-spatial-analysis/dot-density/dot-density-parameters';
import {useCPUExecutorTestHooks} from '../segment-intersection/cpu-executor-test-hooks';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

const SEED = 7;

function sampleLine(vertices: number[], count: number) {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    recordWGSLKernelNodes(graph);
    const positions = createTransientView(graph, 'vertices', 'float32x2', vertices.length / 2);
    const lineOffsets = createTransientView(graph, 'offsets', 'uint32', 2);
    const counts = createTransientView(graph, 'requested', 'uint32', 1);
    const parameterValues = getGPUDotDensityParameterValues({seed: SEED});
    const parameters = createTransientView(graph, 'parameters', 'uint32', parameterValues.length);
    const output = {
      positions: createTransientView(graph, 'positions', 'float32x2', count),
      fractions: createTransientView(graph, 'fractions', 'float32', count),
      points: {
        ids: createTransientView(graph, 'ids', 'uint32', count),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1),
          requiredCount: createTransientView(graph, 'required-count', 'uint32', 1)
        }
      }
    };
    memory.write(positions, Float32Array.from(vertices));
    memory.write(lineOffsets, Uint32Array.of(0, positions.length));
    memory.write(counts, Uint32Array.of(count));
    memory.write(parameters, parameterValues);
    const nodes = new GPURandomPointsOnLine({
      id: 'line',
      positions,
      lineOffsets,
      counts,
      parameters,
      output
    }).getCommandNodes(graph);
    const sample = getWGSLKernelNodeRecord(graph, 'line-sample')!;
    const sampleOnCPU = createWGSLKernelNode(graph, {
      id: 'line-sample-on-cpu',
      operation: 'RandomPointsOnLineTest',
      invocationCount: count,
      bindings: sample.bindings,
      declarations: sample.declarations,
      // The interpreter returns a scalar for vector endpoints and a scalar weight.
      body: sample.body.replace(
        'point = mix(readVertex(low), readVertex(low + 1u), segmentFraction);',
        `let start = readVertex(low);
        let end = readVertex(low + 1u);
        point = vec2f(mix(start.x, end.x, segmentFraction), mix(start.y, end.y, segmentFraction));`
      )
    });
    executeCommandNodesOnCPU(
      nodes.map(node => (node.id === 'line-sample' ? sampleOnCPU : node)),
      memory
    );
    const arcLengths = sample.bindings.find(binding => binding.name === 'arcLengths')!.view;
    return {
      lengthWord: memory.readUint32(arcLengths)[2 * (positions.length - 1)],
      count: memory.readUint32(output.points.status.count)[0],
      requiredCount: memory.readUint32(output.points.status.requiredCount)[0],
      overflow: memory.readUint32(output.points.status.overflow)[0],
      ids: memory.readUint32(output.points.ids),
      fractions: memory.readFloat32(output.fractions),
      positions: memory.readFloat32(output.positions)
    };
  } finally {
    device.destroy();
  }
}

function createProps(graph: GPUCommandGraph): GPURandomPointsOnLineProps {
  return {
    positions: createTransientView(graph, 'positions', 'float32x2', 4),
    lineOffsets: createTransientView(graph, 'offsets', 'uint32', 3),
    counts: createTransientView(graph, 'counts', 'uint32', 2),
    parameters: createTransientView(graph, 'parameters', 'uint32', 8),
    output: {
      positions: createTransientView(graph, 'point-positions', 'float32x2', 1),
      points: {
        ids: createTransientView(graph, 'ids', 'uint32', 1),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    }
  };
}

it('uses atomic shared clamping, accepts separate-pass packing and rejects co-bound overlap', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const packed = createTransientView(graph, 'packed', 'uint32', 4);
  props.output.positions = graph.createDataView(packed.buffer, {format: 'float32x2', length: 1});
  props.output.points.ids = graph.createDataView(packed.buffer, {
    format: 'uint32',
    byteOffset: 8,
    length: 1
  });
  const contributor = new GPURandomPointsOnLine(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(() => graph.add(nodes)).not.toThrow();
  expect(
    () =>
      new GPURandomPointsOnLine({
        ...props,
        output: {
          ...props.output,
          fractions: graph.createDataView(packed.buffer, {
            format: 'float32',
            byteOffset: 8,
            length: 1
          })
        }
      })
  ).toThrow(/must not overlap/);
  const sources = getGPUCommandNodeKernelSources(nodes);
  expect(sources.find(entry => entry.source.includes('const LINE_LIMIT:'))!.source).toContain(
    'atomicStore(&clampFlag[clampFlagOffset], 1u)'
  );
  for (const {source} of sources)
    expect(
      (
        source.replace(/\/\/[^\n]*|\/\*[\s\S]*?\*\//g, '').match(/[A-Za-z_][A-Za-z_0-9]*/g) ?? []
      ).filter(word => WGSL_RESERVED_WORDS.has(word))
    ).toEqual([]);
  device.destroy();
});

it('preflights a non-aligned oversized source without declaring resources', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const props = createProps(graph);
  const packed = createTransientView(graph, 'large-positions', 'float32x2', 16_777_217);
  props.positions = graph.createDataView(packed.buffer, {
    format: 'float32x2',
    byteOffset: 4,
    length: 16_777_216
  });
  const contributor = new GPURandomPointsOnLine(props);
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  expect(() => contributor.getCommandNodes(graph)).toThrow(/needs 134217732 bytes/);
  expect(allocate).not.toHaveBeenCalled();
  vi.restoreAllMocks();
  device.destroy();
});

it('uses the validated line sampling views after mutations to nested maps', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    recordWGSLKernelNodes(graph);
    const props = createProps(graph);
    const positions = props.positions;
    const pointPositions = createTransientView(graph, 'matching-capacity-output', 'float32x2', 4);
    props.output.positions = pointPositions;
    props.output.points.ids = createTransientView(graph, 'matching-capacity-ids', 'uint32', 4);
    const ids = props.output.points.ids;
    const count = props.output.points.status.count;
    const contributor = new GPURandomPointsOnLine(props);
    props.output.positions = props.positions;
    props.output.points.ids = createTransientView(graph, 'replacement-ids', 'uint32', 4);
    props.output.points.status.count = createTransientView(graph, 'replacement-count', 'uint32', 1);
    expect(() => new GPURandomPointsOnLine(props)).toThrow(
      /outputs must not share buffers with inputs/
    );
    props.positions = createTransientView(graph, 'replacement-positions', 'float32x2', 4);

    const nodes = contributor.getCommandNodes(graph);
    expect(() => graph.add(nodes)).not.toThrow();
    const view = (stage: string, name: string) =>
      getWGSLKernelNodeRecord(graph, `${contributor.id}-${stage}`)?.bindings.find(
        binding => binding.name === name
      )?.view;
    expect(view('sample', 'positions')).toBe(positions);
    expect(view('sample', 'pointsOut')).toBe(pointPositions);
    expect(view('locate', 'lineIds')).toBe(ids);
    expect(view('publish', 'countOut')).toBe(count);
  } finally {
    device.destroy();
  }
});

it('rejects unsupported writable line-point status before discarding it', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = createProps(graph);
    const status = {
      ...props.output.points.status,
      complete: createTransientView(graph, 'unsupported-complete', 'uint32', 1)
    };
    props.output.points.status = status;
    expect(() => new GPURandomPointsOnLine(props)).toThrow(
      /random-points-on-line output.points.status.complete is unsupported/
    );
  } finally {
    device.destroy();
  }
});

describe('line segment magnitudes', () => {
  useCPUExecutorTestHooks();

  it('allocates points on both extreme segments and preserves ordinary segment length words', () => {
    const device = createNullWebGPUDevice();
    const graph = new GPUCommandGraph(device);
    const memory = createCPUGraphMemory();
    try {
      recordWGSLKernelNodes(graph);
      const extremeLengths = [2 ** 66, 2 ** -80];
      const round = Math.fround;
      const ordinarySegments = Array.from({length: 31}, (_, index) => {
        const scale = 2 ** (index - 15);
        return [round((index % 2 ? 0.91 : -0.61) * scale), round(1.17 * scale)];
      });
      const ends = [...extremeLengths.map(length => [length, 0]), ...ordinarySegments];
      const lineCount = ends.length;
      const positions = createTransientView(graph, 'positions', 'float32x2', 2 * lineCount);
      const lineOffsets = createTransientView(graph, 'line-offsets', 'uint32', lineCount + 1);
      const counts = createTransientView(graph, 'counts', 'uint32', lineCount);
      const parameters = createTransientView(graph, 'parameters', 'uint32', 8);
      const output = {
        positions: createTransientView(graph, 'sample-positions', 'float32x2', lineCount),
        points: {
          ids: createTransientView(graph, 'sample-ids', 'uint32', lineCount),
          status: {
            count: createTransientView(graph, 'sample-count', 'uint32', 1),
            overflow: createTransientView(graph, 'sample-overflow', 'uint32', 1)
          }
        }
      };
      memory.write(positions, Float32Array.from(ends.flatMap(end => [0, 0, ...end])));
      memory.write(
        lineOffsets,
        Uint32Array.from({length: lineCount + 1}, (_, row) => 2 * row)
      );
      memory.write(counts, new Uint32Array(lineCount).fill(1));
      const contributor = new GPURandomPointsOnLine({
        positions,
        lineOffsets,
        counts,
        parameters,
        output
      });
      // The interpreter cannot execute vector mix in the sampling kernel. The headless spec
      // checks the seeded positions. Run the real length, count, locate and publication kernels.
      const nodes = contributor.getCommandNodes(graph);
      executeCommandNodesOnCPU(
        nodes.filter(node => node.id !== `${contributor.id}-sample`),
        memory
      );
      expect(memory.readUint32(output.points.status.count)[0]).toBe(lineCount);
      expect(memory.readUint32(output.points.status.overflow)[0]).toBe(0);
      expect(memory.readUint32(output.points.ids)).toEqual(Uint32Array.from(ends.keys()));
      const arcLengths = getWGSLKernelNodeRecord(graph, `${contributor.id}-lengths`)!.bindings.find(
        binding => binding.name === 'arcLengths'
      )!.view;
      const prefixWords = memory.readUint32(arcLengths);
      const totalWords = Uint32Array.from(ends, (_, row) => prefixWords[2 * (2 * row + 1)]);
      const originalLengths = Float32Array.from(ordinarySegments, ([x, y]) =>
        Math.sqrt(round(round(x * x) + round(y * y)))
      );
      expect(new Float32Array(totalWords.buffer).slice(0, extremeLengths.length)).toEqual(
        Float32Array.from(extremeLengths)
      );
      expect(totalWords.slice(extremeLengths.length)).toEqual(
        new Uint32Array(originalLengths.buffer)
      );
    } finally {
      device.destroy();
    }
  });

  it('samples a normal-length line made of two subnormal-length segments', () => {
    const smallestNormal = 2 ** -126;
    const result = sampleLine(
      [smallestNormal, 0, 1.5 * smallestNormal, 0, 2 * smallestNormal, 0],
      1
    );
    expect(result.count).toBe(1);
    expect(result.requiredCount).toBe(1);
    expect(result.overflow).toBe(0);
    expect(result.ids).toEqual(Uint32Array.of(0));
    expect(result.positions).toEqual(
      Float32Array.of(smallestNormal * (1 + result.fractions[0]), 0)
    );
  });

  it('preserves ordinary arc length and sample position words across a magnitude sweep', () => {
    const words = (values: Float32Array) => new Uint32Array(values.buffer);
    const round = Math.fround;
    const ranks = 8;
    for (let exponent = -48; exponent <= 48; exponent += 8) {
      const scale = 2 ** exponent;
      const vertices = [
        [0, 0],
        [3 * scale, 0],
        [3 * scale, 4 * scale]
      ];
      const result = sampleLine(vertices.flat(), ranks);
      const positions = Float32Array.from(
        Array.from(result.fractions).flatMap(fraction => {
          const target = round(fraction * (7 * scale));
          const later = target >= 3 * scale;
          const start = vertices[Number(later)];
          const end = vertices[Number(later) + 1];
          const segmentFraction = round(
            later ? round(target - 3 * scale) / (4 * scale) : target / (3 * scale)
          );
          return start.map(
            (value, axis) => value * (1 - segmentFraction) + end[axis] * segmentFraction
          );
        })
      );
      expect(result.count).toBe(ranks);
      expect(result.lengthWord).toBe(words(Float32Array.of(7 * scale))[0]);
      expect(words(result.positions)).toEqual(words(positions));
    }
  });
});
