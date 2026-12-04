// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {GPUContributorOperation} from '../../../src/analysis-core/operations/gpu-contributor-operation';
import {addResistanceConnectivityRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity';
import {
  CPUPairwiseResistanceOperation,
  type CPUResistanceConnectivityInput
} from '../../../src/gpu-spatial-analysis/landscape-ecology/resistance-solves/index';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {RecipeTestFixture} from '../recipes/recipe-harness';
import {
  FOCAL_NODES,
  RESISTANCE_NETWORK,
  SINK_RESIDUAL_NETWORK,
  solveDenseResistanceReference
} from './pairwise-resistance-oracle';

function expectFloatRows(actual: ArrayLike<number>, expected: number[], tolerance = 2e-6): void {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, row) => {
    if (Number.isNaN(value)) expect(actual[row], `row ${row}`).toBeNaN();
    else expect(Math.abs(actual[row] - value), `row ${row}`).toBeLessThanOrEqual(tolerance);
  });
}

it('matches mixed focal rows and the legacy GPU outputs to a dense Laplacian oracle', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {edges, conductances, vertexCount} = RESISTANCE_NETWORK;
  const edgeCount = conductances.length;
  const mixedGraph = new GPUGraph();
  const legacy = addResistanceConnectivityRecipe(mixedGraph, {
    edges: 'edges',
    conductances: 'conductances',
    edgeCount,
    vertexCount,
    source: 0,
    sink: 2,
    output: {
      potentials: 'potentials',
      currents: 'currents',
      diagnostics: 'diagnostics',
      status: 'legacyStatus'
    }
  });
  const pairwise = new CPUPairwiseResistanceOperation({
    edges: 'edges',
    conductances: 'conductances',
    focalNodes: 'focalNodes',
    edgeCount,
    focalCount: FOCAL_NODES.length,
    vertexCount,
    output: {
      pairs: 'pairs',
      resistance: 'resistance',
      validity: 'validity',
      status: {
        complete: 'complete',
        invalidCount: 'invalidCount',
        unresolvedCount: 'unresolvedCount',
        iterationLimitReached: 'iterationLimitReached'
      }
    }
  });
  // Force a GPU-to-CPU graph edge so the mixed executor has to materialize the computed weights.
  const copyConductances = new GPUContributorOperation({
    id: 'copy-conductances',
    inputs: {weights: 'inputConductances'},
    outputs: {conductances: {value: 'conductances', format: 'float32', length: edgeCount}},
    createContributor: getView => ({
      getCommandNodes(graph) {
        return [
          createWGSLKernelNode(graph, {
            id: 'copy-conductances',
            operation: 'copy-conductances',
            invocationCount: edgeCount,
            bindings: [
              {name: 'weights', view: getView('weights', 'float32'), type: 'f32', access: 'read'},
              {
                name: 'output',
                view: getView<'float32'>('conductances'),
                type: 'f32',
                access: 'read_write'
              }
            ],
            body: 'output[outputOffset + index] = weights[weightsOffset + index];'
          })
        ];
      }
    })
  });
  const mixed = await runOperationGraph(device, {
    inputs: {
      edges: {format: 'uint32x2', values: edges},
      inputConductances: {format: 'float32', values: conductances},
      focalNodes: {format: 'uint32', values: FOCAL_NODES}
    },
    operations: [copyConductances, ...mixedGraph.operations, pairwise],
    outputs: [...Object.values(legacy.outputs), legacy.status, ...Object.keys(pairwise.outputs)]
  });

  const fixture = new RecipeTestFixture(device, 'focal-pairs-on-gpu');
  try {
    const edgeView = fixture.input('edges', edges, 'uint32x2', edgeCount);
    const conductanceView = fixture.input('conductances', conductances, 'float32', edgeCount);
    const solutions = [];
    const expectedPairs: number[] = [];
    for (let left = 0; left < FOCAL_NODES.length; left++) {
      for (let right = left + 1; right < FOCAL_NODES.length; right++) {
        const source = FOCAL_NODES[left];
        const sink = FOCAL_NODES[right];
        expectedPairs.push(source, sink);
        const id = `pair-${left}-${right}`;
        const potentials = fixture.output(`${id}-potentials`, 'float32', vertexCount);
        const currents = fixture.output(`${id}-currents`, 'float32', edgeCount);
        const diagnostics = fixture.output(`${id}-diagnostics`, 'float32x4', 1);
        const status = fixture.output(`${id}-status`, 'uint32x4', 1);
        addResistanceConnectivityRecipe(fixture.graph, {
          id,
          edges: edgeView,
          conductances: conductanceView,
          vertexCount,
          source,
          sink,
          output: {
            potentials: potentials.view,
            currents: currents.view,
            diagnostics: diagnostics.view,
            status: status.view
          }
        });
        solutions.push({source, sink, potentials, currents, diagnostics, status});
      }
    }
    fixture.run();
    expect(Array.from(mixed['pairs'])).toEqual(expectedPairs);
    expect(Array.from(mixed['complete'])).toEqual([1]);
    expect(Array.from(mixed['invalidCount'])).toEqual([0]);
    expect(Array.from(mixed['unresolvedCount'])).toEqual([0]);
    expect(Array.from(mixed['iterationLimitReached'])).toEqual([0]);
    for (const [row, solution] of solutions.entries()) {
      const {source, sink, potentials, currents, diagnostics, status} = solution;
      const expected = solveDenseResistanceReference(RESISTANCE_NETWORK, source, sink);
      const connected = Number(Number.isFinite(expected.resistance));
      expect(mixed['validity'][row]).toBe(connected);
      expectFloatRows([mixed['resistance'][row]], [expected.resistance]);
      expectFloatRows(await fixture.readFloat32(potentials, vertexCount), expected.potentials);
      expectFloatRows(await fixture.readFloat32(currents, edgeCount), expected.currents);
      const diagnosticValues = await fixture.readFloat32(diagnostics, 4);
      expectFloatRows(
        diagnosticValues,
        connected ? [expected.resistance, 0, expected.resistance, 0] : [NaN, NaN, NaN, 1]
      );
      const [converged, iterationCount, reachable, invalidCount] = await fixture.readUint32(
        status,
        4
      );
      expect([converged, reachable, invalidCount]).toEqual([connected, connected, 0]);
      if (connected) expect(iterationCount).toBeGreaterThan(0);
      else expect(iterationCount).toBe(0);
    }
    const expected = solveDenseResistanceReference(RESISTANCE_NETWORK, 0, 2);
    expectFloatRows(mixed['potentials'], expected.potentials);
    expectFloatRows(mixed['currents'], expected.currents);
    expectFloatRows(mixed['diagnostics'], [1, 0, 1, 0]);
    const [converged, , reachable, invalidCount] = mixed['legacyStatus'];
    expect([converged, reachable, invalidCount]).toEqual([1, 1, 0]);
  } finally {
    fixture.destroy();
  }
});

async function runLegacyRoutes({edges, conductances, ...props}: CPUResistanceConnectivityInput) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const edgeCount = conductances.length;
  const graph = new GPUGraph();
  const mixedRecipe = addResistanceConnectivityRecipe(graph, {
    ...props,
    edges: 'edges',
    conductances: 'conductances',
    edgeCount,
    output: {
      potentials: 'potentials',
      currents: 'currents',
      diagnostics: 'diagnostics',
      status: 'status'
    }
  });
  const mixed = await runOperationGraph(device, {
    inputs: {
      edges: {format: 'uint32x2', values: edges},
      conductances: {format: 'float32', values: conductances}
    },
    operations: graph.operations,
    outputs: [...Object.values(mixedRecipe.outputs), mixedRecipe.status]
  });
  const fixture = new RecipeTestFixture(device, 'legacy-resistance-cross-route');
  try {
    const potentials = fixture.output('potentials', 'float32', props.vertexCount);
    const currents = fixture.output('currents', 'float32', edgeCount);
    const diagnostics = fixture.output('diagnostics', 'float32x4', 1);
    const status = fixture.output('status', 'uint32x4', 1);
    const result = addResistanceConnectivityRecipe(fixture.graph, {
      ...props,
      edges: fixture.input('edges', edges, 'uint32x2', edgeCount),
      conductances: fixture.input('conductances', conductances, 'float32', edgeCount),
      output: {
        potentials: potentials.view,
        currents: currents.view,
        diagnostics: diagnostics.view,
        status: status.view
      }
    });
    expect(result.status).toBe(status.view);
    fixture.run();
    return [
      {
        potentials: await fixture.readFloat32(potentials, props.vertexCount),
        currents: await fixture.readFloat32(currents, edgeCount),
        diagnostics: await fixture.readFloat32(diagnostics, 4),
        status: await fixture.readUint32(status, 4)
      },
      {
        potentials: Array.from(mixed['potentials']),
        currents: Array.from(mixed['currents']),
        diagnostics: Array.from(mixed['diagnostics']),
        status: Array.from(mixed['status'])
      }
    ];
  } finally {
    fixture.destroy();
  }
}

it.each([
  {
    name: 'converged',
    weights: [1, 1],
    maximumIterations: 2,
    potentials: [2, 1, 0],
    currents: [1, -1],
    diagnostics: [2, 0, 2, 0],
    status: [1, 2, 1, 0]
  },
  {
    name: 'iteration limit',
    weights: [1, 1],
    maximumIterations: 1,
    potentials: [1, 0, 0],
    currents: [NaN, NaN],
    diagnostics: [NaN, 1, 1, 1],
    status: [0, 1, 1, 0]
  },
  {
    name: 'invalid edge',
    weights: [1, -1],
    maximumIterations: 2,
    potentials: [NaN, NaN, NaN],
    currents: [NaN, NaN],
    diagnostics: [NaN, NaN, NaN, 1],
    status: [0, 0, 0, 1]
  }
])('keeps exactly representable legacy words on the $name route', async expected => {
  const routes = await runLegacyRoutes({
    vertexCount: 3,
    source: 0,
    sink: 2,
    maximumIterations: expected.maximumIterations,
    edges: Uint32Array.of(0, 1, 2, 1),
    conductances: Float32Array.from(expected.weights)
  });
  const {potentials, currents, diagnostics, status} = expected;
  for (const result of routes) expect(result).toEqual({potentials, currents, diagnostics, status});
});

it('withholds resistance when float32 voltage publication loses current balance', async () => {
  const routes = await runLegacyRoutes({
    vertexCount: 3,
    source: 0,
    sink: 2,
    maximumIterations: 2,
    edges: Uint32Array.of(0, 1, 1, 2),
    conductances: Float32Array.of(1000, 1)
  });
  for (const {potentials, currents, diagnostics, status} of routes) {
    expectFloatRows(potentials, [1.001, 1, 0], 2e-6);
    const [sourceVoltage, middleVoltage] = potentials;
    const firstDrop = sourceVoltage - middleVoltage;
    const firstFlow = 1000 * firstDrop;
    const residual = Math.max(
      Math.abs(firstFlow - 1),
      Math.abs(middleVoltage - firstFlow),
      Math.abs(1 - middleVoltage)
    );
    expect(residual).toBeGreaterThan(1e-5);
    expect(diagnostics[1]).toBeGreaterThan(1e-5);
    expectFloatRows(
      [diagnostics[1], diagnostics[2]],
      [residual, 1000 * firstDrop ** 2 + middleVoltage ** 2],
      3e-7
    );
    expect(diagnostics[0]).toBeNaN();
    expect(currents).toEqual([NaN, NaN]);
    expect(status).toEqual([0, 2, 1, 0]);
  }
});

it('keeps the legacy masks and uses the next iteration on the mixed route when sink balance fails', async () => {
  const [boundView, mixed] = await runLegacyRoutes(SINK_RESIDUAL_NETWORK);
  expect(boundView.status).toEqual([0, 1, 1, 0]);
  expect(boundView.currents).toEqual([NaN, NaN, NaN]);
  expectFloatRows(boundView.potentials, [1 / 12, 0, 0, 0]);
  expectFloatRows(boundView.diagnostics, [NaN, 1 / 6, 1 / 12, Math.sqrt(2) / 12]);

  expect(mixed.status).toEqual([1, 2, 1, 0]);
  expectFloatRows(mixed.potentials, [0.1, 0, 0.1, 0.1]);
  expectFloatRows(mixed.currents, [1, 0, 0]);
  expectFloatRows(mixed.diagnostics, [0.1, 0, 0.1, 0]);
});
