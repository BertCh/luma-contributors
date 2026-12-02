// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUInhomogeneousPointPattern} from '../../../src/gpu-spatial-analysis/point-process/gpu-inhomogeneous-point-pattern';
import {GPUStudyWindowPreparation} from '../../../src/gpu-spatial-analysis/study-window/gpu-study-window-preparation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../segment-intersection/wgsl-graph-executor';

function createPattern(
  graph: GPUCommandGraph,
  radii: number[],
  edgeCorrection: 'border' | 'translation' = 'border'
) {
  const memory = createCPUGraphMemory();
  const studyWindow = new GPUStudyWindowPreparation({
    positions: createTransientView(graph, 'window-positions', 'float32x2', 5),
    ringOffsets: createTransientView(graph, 'ring-offsets', 'uint32', 2),
    polygonOffsets: createTransientView(graph, 'polygon-offsets', 'uint32', 2),
    featureOffsets: createTransientView(graph, 'feature-offsets', 'uint32', 2)
  });
  graph.add(studyWindow);
  const positions = createTransientView(graph, 'positions', 'float32x2', 2);
  const suppliedIntensity = createTransientView(graph, 'supplied-intensity', 'float32', 2);
  const radiusView = createTransientView(graph, 'radii', 'float32', radii.length);
  const output = {
    intensity: createTransientView(graph, 'intensity', 'float32', 2),
    k: createTransientView(graph, 'k', 'float32', radii.length),
    pairCorrelation: createTransientView(graph, 'correlation', 'float32', radii.length),
    status: createTransientView(graph, 'status', 'uint32', radii.length)
  };
  recordWGSLKernelNodes(graph);
  const contributor = new GPUInhomogeneousPointPattern({
    positions,
    studyWindow,
    suppliedIntensity,
    radii: radiusView,
    edgeCorrection,
    output
  });
  memory.write(positions, Float32Array.of(4, 5, 5, 5));
  memory.write(output.intensity, Float32Array.of(1, 1));
  memory.write(radiusView, Float32Array.from(radii));
  return {contributor, memory, output};
}

function runBorderPattern(graph: GPUCommandGraph, pattern: ReturnType<typeof createPattern>) {
  const {contributor, memory} = pattern;
  const nodes = contributor.getCommandNodes(graph);
  const intensity = nodes.find(node => node.id.endsWith('-intensity'))!;
  const boundary = getWGSLKernelNodeRecord(graph, intensity.id)!.bindings.find(
    binding => binding.name === 'boundary'
  )!.view;
  // Analytic distances to the boundary of [0, 0, 10, 10], with unit supplied intensities.
  memory.write(boundary, Float32Array.of(4, 5));
  executeCommandNodesOnCPU(
    nodes.filter(node => node !== intensity),
    memory
  );
}

it.each([
  [1, 1, 2],
  [1, 0.5, 2],
  [0, 1, 2],
  [1, NaN, 2],
  [1, 2, Infinity]
])('invalidates the entire border curve for malformed radii %j, %j, %j', (...radii) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const pattern = createPattern(graph, radii);
    runBorderPattern(graph, pattern);
    const {memory, output} = pattern;
    expect([...memory.readUint32(output.status)]).toEqual([2, 2, 2]);
    expect([...memory.readFloat32(output.k)]).toEqual([NaN, NaN, NaN]);
    expect([...memory.readFloat32(output.pairCorrelation)]).toEqual([NaN, NaN, NaN]);
  } finally {
    device.destroy();
  }
});

it('retains empty erosion status and publishes zero for a valid tiny empty annulus', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const pattern = createPattern(graph, [2 ** -100, 1, 5]);
    runBorderPattern(graph, pattern);
    const {memory, output} = pattern;
    expect([...memory.readUint32(output.status)]).toEqual([0, 0, 1]);
    expect([...memory.readFloat32(output.k)]).toEqual([0, 1, NaN]);
    expect([...memory.readFloat32(output.pairCorrelation)]).toEqual([
      0,
      Math.fround(1 / Math.PI),
      NaN
    ]);
  } finally {
    device.destroy();
  }
});

it.each([
  'border',
  'translation'
] as const)('%s annular kernel preserves ordinary words and scales extreme nonzero increments', edgeCorrection => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const smallRadius = 2 ** -70;
    const adjacentRadius = smallRadius + 2 ** -93;
    const radii = [2 ** -100, smallRadius / 2, smallRadius, adjacentRadius, 1, 1.5, 2, 2 ** 70];
    const {contributor, memory, output} = createPattern(graph, radii, edgeCorrection);
    const annular = contributor
      .getCommandNodes(graph)
      .find(node => /-(?:pair-correlation|translation-annular)$/.test(node.id))!;
    memory.write(
      output.k,
      Float32Array.of(0, 2 ** -126, 2 ** -126 + 2 ** -149, 2 ** -60, 1, 2.75, 2, 2 ** 100)
    );
    executeCommandNodesOnCPU([annular], memory);
    const values = memory.readFloat32(output.pairCorrelation);
    expect([...memory.readUint32(output.pairCorrelation).slice(4, 7)]).toEqual([
      1050868099, 1055140382, 3188437324
    ]);
    expect(values[0]).toBe(0);
    expect(values[1] / (2 ** 16 / Math.PI)).toBeCloseTo(1, 6);
    expect(values[2] / (2 ** -7 / (3 * Math.PI))).toBeCloseTo(1, 6);
    const adjacentArea = Math.PI * (adjacentRadius - smallRadius) * (adjacentRadius + smallRadius);
    expect(values[3] / (2 ** -60 / adjacentArea)).toBeCloseTo(1, 6);
    expect(values[7] / (2 ** -40 / Math.PI)).toBeCloseTo(1, 6);
  } finally {
    device.destroy();
  }
});

it('writes to the pair correlation view captured before the caller replaces it', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const pattern = createPattern(graph, [1]);
    const {memory, output} = pattern;
    const original = output.pairCorrelation;
    const replacement = createTransientView(graph, 'replacement', 'float32', 1);
    memory.write(original, Float32Array.of(-11));
    memory.write(replacement, Float32Array.of(-12));
    output.pairCorrelation = replacement;
    runBorderPattern(graph, pattern);
    expect(memory.readFloat32(original)[0]).toBe(Math.fround(1 / Math.PI));
    expect(memory.readFloat32(replacement)[0]).toBe(-12);
  } finally {
    device.destroy();
  }
});
