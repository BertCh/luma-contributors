// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {addVisibilityGraphRecipe} from '../../../src/gpu-network/visibility-graph/visibility-graph';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';

it('SCL-04 automatic feasible sampling uses the planned pivots on a five-node path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(device, Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0, 4, 0));
  const segments = createInputBuffer(device, Float32Array.of(100, 100, 101, 100));
  const closeness = createOutputBuffer(device, 3);
  const approximation = createOutputBuffer(device, 1);
  const converged = createOutputBuffer(device, 1);
  const props = {
    mode: 'csr' as const,
    positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 5),
    segments: importGraphBuffer(graph, 'segments', segments, 'float32x4', 1),
    maximumDistance: 1.1,
    edgeCapacity: 8,
    laneCount: 3,
    maximumIterations: 5,
    output: {
      closeness: importGraphBuffer(graph, 'closeness', closeness, 'float32', 3),
      status: {
        approximation: importGraphBuffer(graph, 'approximation', approximation, 'uint32', 1),
        converged: importGraphBuffer(graph, 'converged', converged, 'uint32', 1)
      }
    }
  };
  const plan = addVisibilityGraphRecipe.getExecutionPlan(graph, props);
  const result = addVisibilityGraphRecipe(graph, props);
  expect(result.provenance.executionPlan).toEqual(plan);
  expect(plan.pivotCount).toBe(3);
  const compiled = graph.compile();
  try {
    await submitGraph(device, compiled, undefined);
    expect(await readUint32(approximation, 1)).toEqual([1]);
    expect(await readUint32(converged, 1)).toEqual([1]);
    // Systematic pivots floor(i*5/3) = [0,1,3]. Four reachable other nodes have
    // total hop depths [10,7,7], hence closeness [4/10,4/7,4/7].
    const values = await readFloat32(closeness, 3);
    expect(values.every(Number.isFinite)).toBe(true);
    for (const [index, expected] of [0.4, 4 / 7, 4 / 7].entries())
      expect(values[index]).toBeCloseTo(expected);
  } finally {
    compiled.destroy();
    for (const buffer of [positions, segments, closeness, approximation, converged])
      buffer.destroy();
  }
});

it('W5-01 writes caller-owned degree and metrics destinations on a three-node path', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const positions = createInputBuffer(device, Float32Array.of(0, 0, 1, 0, 2, 0));
  const segments = createInputBuffer(device, Float32Array.of(100, 100, 101, 100));
  const degree = createOutputBuffer(device, 3);
  const metrics = createOutputBuffer(device, 12);
  const degreeView = importGraphBuffer(graph, 'degree', degree, 'uint32', 3);
  const metricsView = importGraphBuffer(graph, 'metrics', metrics, 'float32x4', 3);
  const result = addVisibilityGraphRecipe(graph, {
    mode: 'csr',
    positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', 3),
    segments: importGraphBuffer(graph, 'segments', segments, 'float32x4', 1),
    maximumDistance: 1.1,
    edgeCapacity: 4,
    output: {degree: degreeView, metrics: metricsView}
  });
  expect(result.outputs.degree).toBe(degreeView);
  expect(result.outputs.metrics).toBe(metricsView);
  const compiled = graph.compile();
  try {
    await submitGraph(device, compiled, undefined);
    expect(await readUint32(degree, 3)).toEqual([1, 2, 1]);
    // Path endpoints have hop depths 1+2=3; middle has 1+1=2, each reaches two others.
    const expected = [1, 2, 3, 2 / 3, 2, 2, 2, 1, 1, 2, 3, 2 / 3];
    const values = await readFloat32(metrics, 12);
    expect(values).toHaveLength(expected.length);
    expect(values.every(Number.isFinite)).toBe(true);
    values.forEach((value, index) => expect(value).toBeCloseTo(expected[index]));
  } finally {
    compiled.destroy();
    for (const buffer of [positions, segments, degree, metrics]) buffer.destroy();
  }
});

it.each([
  false,
  true
])('matches multi-batch visibility metrics and statuses across round budgets (overflow=%s)', async overflow => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const count = 8;
  const positions = createInputBuffer(
    device,
    Float32Array.of(0, 0, 1, 0, 2, 0, 3, 0, 10, 0, 11, 0, 12, 0, 20, 0)
  );
  const segments = createInputBuffer(device, Float32Array.of(100, 100, 101, 100));
  try {
    const run = async (maximumIterations: number) => {
      const graph = new GPUCommandGraph(device);
      const buffers = new Map<string, ReturnType<typeof createOutputBuffer>>();
      const output = <Format extends 'uint32' | 'float32' | 'float32x4'>(
        name: string,
        format: Format,
        length: number
      ) => {
        const buffer = createOutputBuffer(device, length * (format === 'float32x4' ? 4 : 1));
        buffers.set(name, buffer);
        return importGraphBuffer(graph, name, buffer, format, length);
      };
      const status = (name: string) => output(name, 'uint32', 1);
      let compiled: ReturnType<typeof graph.compile> | undefined;
      try {
        addVisibilityGraphRecipe(graph, {
          mode: 'csr',
          positions: importGraphBuffer(graph, 'positions', positions, 'float32x2', count),
          segments: importGraphBuffer(graph, 'segments', segments, 'float32x4', 1),
          maximumDistance: 1.1,
          edgeCapacity: overflow ? 1 : 16,
          pivotCount: count,
          laneCount: 2,
          localIterations: 1,
          maximumIterations,
          output: {
            degree: output('degree', 'uint32', count),
            metrics: output('metrics', 'float32x4', count),
            integration: output('integration', 'float32x4', count),
            extendedIntegration: output('extended', 'float32x4', count),
            normalizedChoice: output('choice', 'float32', count),
            betweenness: output('betweenness', 'float32', count),
            closeness: output('closeness', 'float32', count),
            reachedCounts: output('reached', 'uint32', count),
            status: {
              count: status('count'),
              requiredCount: status('requiredCount'),
              overflow: status('overflow'),
              candidateOverflow: status('candidateOverflow'),
              invalidCount: status('invalidCount'),
              approximation: status('approximation'),
              converged: status('converged'),
              iterationLimitReached: status('iterationLimitReached'),
              zeroWeightCycle: status('zeroWeightCycle')
            }
          }
        });
        compiled = graph.compile();
        await submitGraph(device, compiled, undefined);
        return Object.fromEntries(
          await Promise.all(
            Array.from(buffers, async ([name, buffer]) => [name, await readUint32(buffer)] as const)
          )
        );
      } finally {
        compiled?.destroy();
        for (const buffer of buffers.values()) buffer.destroy();
      }
    };
    // The longest component is a four-vertex path; both schedules have enough rounds.
    const shorter = await run(count - 1);
    const full = await run(count);
    expect(full).toEqual(shorter);
    expect(full['overflow']).toEqual([Number(overflow)]);
    expect(full['converged']).toEqual([Number(!overflow)]);
    const metrics = new Float32Array(Uint32Array.from(full['metrics']).buffer);
    expect(Number.isNaN(metrics.at(-1))).toBe(true);
    if (!overflow) expect(Array.from(metrics.slice(0, 4))).toEqual([1, 3, 6, 0.5]);
  } finally {
    positions.destroy();
    segments.destroy();
  }
});
