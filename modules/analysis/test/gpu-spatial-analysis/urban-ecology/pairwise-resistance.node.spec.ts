// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  GPUGraph,
  type GPUCPUVector
} from '@luma.gl/graph/api';
import {CPUAnalysisOperation} from '../../../src/analysis-core/operations/cpu-analysis-operation';
import {expect, it} from 'vitest';
import {addResistanceConnectivityRecipe} from '../../../src/gpu-spatial-analysis/landscape-ecology/resistance-connectivity';
import {
  computePairwiseResistanceOnCPU,
  computeResistanceConnectivityOnCPU,
  CPUPairwiseResistanceOperation,
  CPUResistanceConnectivityOperation,
  type PairwiseResistanceOperationProps,
  type ResistanceConnectivityOperationProps
} from '../../../src/gpu-spatial-analysis/landscape-ecology/resistance-solves/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  FOCAL_NODES,
  RESISTANCE_NETWORK,
  SINK_RESIDUAL_NETWORK,
  solveDenseResistanceReference
} from './pairwise-resistance-oracle';

const PAIRWISE_PROPS: PairwiseResistanceOperationProps = {
  id: 'focal-check',
  edges: 'edges',
  conductances: 'conductances',
  focalNodes: 'focalNodes',
  edgeCount: 7,
  focalCount: 5,
  vertexCount: 6,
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
};

const LEGACY_PROPS: ResistanceConnectivityOperationProps = {
  id: 'dense-check',
  edges: 'edges',
  conductances: 'conductances',
  edgeCount: 7,
  vertexCount: 6,
  source: 0,
  sink: 2,
  output: {
    potentials: 'potentials',
    currents: 'currents',
    diagnostics: 'diagnostics',
    status: 'status'
  }
};

function callbackVector(
  format: GPUCPUVector['format'],
  length: number,
  values: Float32Array | Uint32Array
): GPUCPUVector {
  return {format, length, chunks: [{length, values}], pack: () => values};
}

it('checks pairwise shapes, iteration budgets and graph destinations at construction', () => {
  const build = (changes: Partial<PairwiseResistanceOperationProps>) =>
    new CPUPairwiseResistanceOperation({...PAIRWISE_PROPS, ...changes});
  expect(() => build({vertexCount: 0})).toThrow(
    'focal-check vertexCount must be an integer in [1, 1048576]'
  );
  expect(() => build({edgeCount: 2097153})).toThrow(
    'focal-check edgeCount must be an integer in [0, 2097152]'
  );
  expect(() => build({focalCount: 33})).toThrow(
    'focal-check focalCount must be an integer in [2, 32]'
  );
  expect(() => build({maximumIterations: 0})).toThrow(
    'focal-check maximumIterations must be an integer in [1, 67108864]'
  );
  expect(() => build({tolerance: NaN})).toThrow(
    'focal-check tolerance must be a positive finite number'
  );
  expect(() => build({tolerance: 1})).toThrow(
    'focal-check tolerance must be less than 1 for unit injection'
  );
  expect(() => build({edgeCount: 65536, focalCount: 32})).toThrow(
    'focal-check pairCount * maximumIterations * (edgeCount + vertexCount) must be at most 67108864'
  );
  expect(() => build({focalNodes: ''})).toThrow(
    'focal-check inputs.focalNodes must be a non-empty graph value name'
  );
  expect(() => build({conductances: 'edges'})).toThrow(
    'focal-check edges, conductances and focalNodes must name distinct graph values'
  );
  expect(() => build({focalNodes: 'conductances'})).toThrow(
    'focal-check edges, conductances and focalNodes must name distinct graph values'
  );
  expect(() => build({output: {...PAIRWISE_PROPS.output, resistance: 'edges'}})).toThrow(
    'focal-check outputs.resistance must name a graph value ("edges") that no other port uses'
  );
  const status = {...PAIRWISE_PROPS.output.status, overflow: 'overflow'};
  expect(() => build({output: {...PAIRWISE_PROPS.output, status}})).toThrow(
    'focal-check output.status.overflow has no writer'
  );
  expect(() => build({output: undefined})).toThrow(
    'focal-check output must name the pair, resistance, validity and status vectors'
  );
  const missingStatus = {
    ...PAIRWISE_PROPS.output,
    status: undefined
  } as unknown as PairwiseResistanceOperationProps['output'];
  expect(() => build({output: missingStatus})).toThrow(
    'focal-check output.status must name all four scalar vectors'
  );
});

it('rejects a status destination added by a getter during pairwise construction', () => {
  const status = {
    ...PAIRWISE_PROPS.output.status,
    get complete() {
      Object.assign(this, {overflow: 'overflow-destination'});
      return 'complete';
    }
  };
  expect(
    () =>
      new CPUPairwiseResistanceOperation({
        ...PAIRWISE_PROPS,
        output: {...PAIRWISE_PROPS.output, status}
      })
  ).toThrow(
    'focal-check output.status.overflow was added or removed while output.status was being read'
  );
});

it('checks legacy mixed-solver terminals and names before modifying the graph', () => {
  const graph = new GPUGraph();
  const build = (changes: Partial<ResistanceConnectivityOperationProps>) =>
    addResistanceConnectivityRecipe(graph, {...LEGACY_PROPS, ...changes});
  expect(() => build({vertexCount: 257})).toThrow(
    'dense-check vertexCount must be an integer in [2, 256]'
  );
  expect(() => build({edgeCount: 0})).toThrow(
    'dense-check edgeCount must be an integer in [1, 65536]'
  );
  expect(() => build({source: -1})).toThrow('dense-check source must be an integer in [0, 5]');
  expect(() => build({sink: 6})).toThrow('dense-check sink must be an integer in [0, 5]');
  expect(() => build({sink: 0})).toThrow('dense-check source and sink must be different vertices');
  expect(() => build({maximumIterations: 4097})).toThrow(
    'dense-check maximumIterations must be an integer in [1, 4096]'
  );
  expect(() => build({tolerance: 0})).toThrow(
    'dense-check tolerance must be a positive finite number'
  );
  expect(() => build({conductances: 'edges'})).toThrow(
    'dense-check edges and conductances must name distinct graph values'
  );
  expect(() => build({output: {...LEGACY_PROPS.output, status: ''}})).toThrow(
    'dense-check outputs.status.value must be a non-empty graph value name'
  );
  expect(() => build({output: undefined})).toThrow(
    'dense-check output must name all four destination vectors'
  );
  expect(graph.operations).toHaveLength(0);
  expect(build({})).toEqual({
    outputs: {potentials: 'potentials', currents: 'currents', diagnostics: 'diagnostics'},
    status: 'status',
    provenance: {
      edges: 'edges',
      conductances: 'conductances',
      source: 0,
      sink: 2,
      injection: 1,
      tolerance: 1e-5,
      maximumIterations: 256,
      solver: 'grounded-conjugate-gradient'
    }
  });
  expect(graph.operations[0]).toBeInstanceOf(CPUAnalysisOperation);
});

it('captures logical destinations and keeps the legacy GPU node IDs and caller view identity', () => {
  const output = {...PAIRWISE_PROPS.output, status: {...PAIRWISE_PROPS.output.status}};
  const props = {...PAIRWISE_PROPS, output};
  const operation = new CPUPairwiseResistanceOperation(props);
  props.focalCount = 2;
  output.resistance = 'other';
  output.status.complete = 'another';
  expect(operation.outputs['resistance']).toMatchObject({format: 'float32', length: 10});
  expect(operation.outputs['complete']).toMatchObject({format: 'uint32', length: 1});
  expect(operation.outputs['other']).toBeUndefined();

  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const edges = createTransientView(graph, 'edges', 'uint32x2', 2);
    const conductances = createTransientView(graph, 'conductances', 'float32', 2);
    const status = createTransientView(graph, 'result-status', 'uint32x4', 1);
    const result = addResistanceConnectivityRecipe(graph, {
      id: 'dense-check',
      edges,
      conductances,
      vertexCount: 3,
      source: 0,
      sink: 2,
      output: {status}
    });
    expect(result.status).toBe(status);
    expect(result.provenance.edges).toBe(edges);
    expect(result.provenance.conductances).toBe(conductances);
    const nodes = (graph as unknown as {nodes: readonly {id: string}[]}).nodes;
    expect(nodes.map(node => node.id)).toEqual(['dense-check-solve', 'dense-check-edge-currents']);
  } finally {
    device.destroy();
  }
});

it('refuses overlapping current and diagnostic destinations before changing the GPU graph', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const edges = createTransientView(graph, 'edges', 'uint32x2', 4);
    const conductances = createTransientView(graph, 'conductances', 'float32', 4);
    const currents = createTransientView(graph, 'shared-result', 'float32', 4);
    const diagnostics = graph.createDataView(currents.buffer, {format: 'float32x4', length: 1});
    const graphState = graph as unknown as {
      nodes: readonly unknown[];
      buffers: ReadonlyMap<string, unknown>;
    };
    const bufferCount = graphState.buffers.size;
    const props = {id: 'dense-check', edges, conductances, vertexCount: 2, source: 0, sink: 1};
    expect(() =>
      addResistanceConnectivityRecipe(graph, {...props, output: {currents, diagnostics}})
    ).toThrow('dense-check outputs must not share a buffer');
    expect(graphState.nodes).toHaveLength(0);
    expect(graphState.buffers.size).toBe(bufferCount);
    addResistanceConnectivityRecipe(graph, {...props, output: {currents}});
    expect(graphState.nodes).toHaveLength(2);
  } finally {
    device.destroy();
  }
});

it('rejects runtime vector lengths different from the declared mixed shape', () => {
  const inputs = {
    edges: callbackVector('uint32x2', 7, RESISTANCE_NETWORK.edges),
    conductances: callbackVector('float32', 7, RESISTANCE_NETWORK.conductances),
    focalNodes: callbackVector('uint32', 5, FOCAL_NODES)
  };
  const legacy = new CPUResistanceConnectivityOperation(LEGACY_PROPS);
  const pairwise = new CPUPairwiseResistanceOperation(PAIRWISE_PROPS);
  const shortConductances = callbackVector(
    'float32',
    6,
    RESISTANCE_NETWORK.conductances.slice(0, 6)
  );
  const shortFocalNodes = callbackVector('uint32', 4, FOCAL_NODES.slice(0, 4));
  expect(() => legacy.execute({inputs: {...inputs, conductances: shortConductances}})).toThrow(
    'dense-check conductances must have 7 rows'
  );
  expect(() => pairwise.execute({inputs: {...inputs, focalNodes: shortFocalNodes}})).toThrow(
    'focal-check focalNodes must have 5 rows'
  );
});

it('checks packed CPU arrays and distinguishes series, parallel conductance and disconnected pairs', () => {
  const input = {...RESISTANCE_NETWORK, focalNodes: FOCAL_NODES};
  expect(() => computePairwiseResistanceOnCPU({...input, edges: new Uint32Array(13)})).toThrow(
    'pairwise-resistance edges must have 7 uint32x2 rows'
  );
  expect(() =>
    computeResistanceConnectivityOnCPU({...input, edges: new Uint32Array(13), source: 0, sink: 2})
  ).toThrow('resistance-connectivity edges must have 7 uint32x2 rows');
  const result = computePairwiseResistanceOnCPU(input);
  expect(Array.from(result.pairs)).toEqual([
    2, 4, 2, 0, 2, 3, 2, 1, 4, 0, 4, 3, 4, 1, 0, 3, 0, 1, 3, 1
  ]);
  // 2–0: two 2-ohm routes in parallel. 0–1 and 2–1: 1 ohm in parallel with 3 ohms.
  expect(Array.from(result.resistance)).toEqual([NaN, 1, NaN, 0.75, NaN, 0.5, NaN, NaN, 0.75, NaN]);
  expect(Array.from(result.validity)).toEqual([0, 1, 0, 1, 0, 1, 0, 0, 1, 0]);
  expect(Array.from(result.status.complete)).toEqual([1]);
  expect(Array.from(result.status.unresolvedCount)).toEqual([0]);
  for (let row = 0; row < result.resistance.length; row++) {
    const oracle = solveDenseResistanceReference(
      input,
      result.pairs[2 * row],
      result.pairs[2 * row + 1]
    );
    if (Number.isNaN(oracle.resistance)) expect(result.resistance[row]).toBeNaN();
    else expect(result.resistance[row]).toBeCloseTo(oracle.resistance, 6);
  }
});

it('keeps duplicate and out-of-range focal identities and distinguishes invalid edges from exhaustion', () => {
  const empty = {vertexCount: 2, edges: new Uint32Array(), conductances: new Float32Array()};
  const focalNodes = Uint32Array.of(1, 0, 1, 0xffffffff);
  const isolated = computePairwiseResistanceOnCPU({...empty, focalNodes});
  expect(Array.from(isolated.pairs)).toEqual([
    1, 0, 1, 1, 1, 0xffffffff, 0, 1, 0, 0xffffffff, 1, 0xffffffff
  ]);
  expect(Array.from(isolated.resistance)).toEqual([NaN, 0, NaN, NaN, NaN, NaN]);
  expect(Array.from(isolated.validity)).toEqual([0, 1, 0, 0, 0, 0]);
  expect(Array.from(isolated.status.complete)).toEqual([0]);
  expect(Array.from(isolated.status.unresolvedCount)).toEqual([3]);
  expect(Array.from(isolated.status.iterationLimitReached)).toEqual([0]);

  const series = {
    vertexCount: 3,
    edges: Uint32Array.of(0, 1, 1, 2),
    conductances: Float32Array.of(1, 1),
    focalNodes: Uint32Array.of(0, 2),
    maximumIterations: 1
  };
  const exhausted = computePairwiseResistanceOnCPU(series);
  expect(Array.from(exhausted.resistance)).toEqual([1]);
  expect(Array.from(exhausted.validity)).toEqual([0]);
  expect(Array.from(exhausted.status.complete)).toEqual([0]);
  expect(Array.from(exhausted.status.invalidCount)).toEqual([0]);
  expect(Array.from(exhausted.status.unresolvedCount)).toEqual([1]);
  expect(Array.from(exhausted.status.iterationLimitReached)).toEqual([1]);

  const invalid = computePairwiseResistanceOnCPU({
    ...series,
    edges: Uint32Array.of(0, 8, 1, 2),
    conductances: Float32Array.of(1, NaN)
  });
  expect(Array.from(invalid.resistance)).toEqual([NaN]);
  expect(Array.from(invalid.validity)).toEqual([0]);
  expect(Array.from(invalid.status.complete)).toEqual([0]);
  expect(Array.from(invalid.status.invalidCount)).toEqual([2]);
  expect(Array.from(invalid.status.unresolvedCount)).toEqual([1]);
  expect(Array.from(invalid.status.iterationLimitReached)).toEqual([0]);
});

it('does not certify a finite binary64 resistance outside the float32 output range', () => {
  const result = computePairwiseResistanceOnCPU({
    vertexCount: 2,
    edges: Uint32Array.of(0, 1),
    conductances: Float32Array.of(2 ** -130),
    focalNodes: Uint32Array.of(0, 1)
  });
  expect(Array.from(result.resistance)).toEqual([NaN]);
  expect(Array.from(result.validity)).toEqual([0]);
  expect(Array.from(result.status.complete)).toEqual([0]);
  expect(Array.from(result.status.unresolvedCount)).toEqual([1]);
  expect(Array.from(result.status.iterationLimitReached)).toEqual([0]);
});

it('keeps legacy packed values and only certifies balance of the published voltages', () => {
  const series = {vertexCount: 3, edges: Uint32Array.of(0, 1, 2, 1), source: 0, sink: 2};
  const exact = computeResistanceConnectivityOnCPU({
    ...series,
    conductances: Float32Array.of(1, 1)
  });
  expect(Array.from(exact.potentials)).toEqual([2, 1, 0]);
  expect(Array.from(exact.currents)).toEqual([1, -1]);
  expect(Array.from(exact.diagnostics)).toEqual([2, 0, 2, 0]);
  expect(Array.from(exact.status)).toEqual([1, 2, 1, 0]);
  const contrast = computeResistanceConnectivityOnCPU({
    ...series,
    conductances: Float32Array.of(1000, 1),
    maximumIterations: 2
  });
  const publishedSource = Math.fround(1.001);
  const difference = publishedSource - 1;
  expect(Array.from(contrast.potentials)).toEqual([publishedSource, 1, 0]);
  expect(Array.from(contrast.currents)).toEqual([NaN, NaN]);
  expect(contrast.diagnostics[0]).toBeNaN();
  expect(contrast.diagnostics[1]).toBe(Math.fround(1000 * difference - 1));
  expect(contrast.diagnostics[2]).toBe(Math.fround(1 + 1000 * difference ** 2));
  expect(Array.from(contrast.status)).toEqual([0, 2, 1, 0]);
});

it('continues after the recursive norm passes tolerance while sink balance still fails', () => {
  const first = computeResistanceConnectivityOnCPU({
    ...SINK_RESIDUAL_NETWORK,
    maximumIterations: 1
  });
  expect(first.diagnostics[3]).toBeLessThan(SINK_RESIDUAL_NETWORK.tolerance);
  expect(first.diagnostics[1]).toBeCloseTo(1 / 6, 6);
  expect(Array.from(first.status)).toEqual([0, 1, 1, 0]);
  const second = computeResistanceConnectivityOnCPU(SINK_RESIDUAL_NETWORK);
  expect(second.diagnostics[0]).toBe(Math.fround(0.1));
  expect(second.diagnostics[1]).toBeLessThan(1e-6);
  expect(Array.from(second.status)).toEqual([1, 2, 1, 0]);
});

it('admits standalone CPU graphs beyond the legacy private-array bound', () => {
  const network = {
    vertexCount: 257,
    edges: Uint32Array.of(0, 1),
    conductances: Float32Array.of(1),
    maximumIterations: 1
  };
  const single = computeResistanceConnectivityOnCPU({...network, source: 0, sink: 1});
  expect(single.potentials).toHaveLength(257);
  expect(single.potentials[256]).toBeNaN();
  expect(Array.from(single.diagnostics)).toEqual([1, 0, 1, 0]);
  const operation = new CPUResistanceConnectivityOperation({
    ...LEGACY_PROPS,
    vertexCount: network.vertexCount,
    edgeCount: 1,
    sink: 1,
    maximumIterations: 1
  });
  expect(operation.outputs['potentials']).toMatchObject({length: 257});
  const focalNodes = Uint32Array.of(0, 1);
  const pairwise = computePairwiseResistanceOnCPU({...network, focalNodes});
  expect(Array.from(pairwise.resistance)).toEqual([1]);
  expect(Array.from(pairwise.status.complete)).toEqual([1]);
  const pairwiseOperation = new CPUPairwiseResistanceOperation({
    ...PAIRWISE_PROPS,
    vertexCount: network.vertexCount,
    edgeCount: 1,
    focalCount: 2,
    maximumIterations: 1
  });
  expect(pairwiseOperation.outputs['resistance']).toMatchObject({length: 1});
  expect(() =>
    computeResistanceConnectivityOnCPU({
      ...network,
      source: 0,
      sink: 1,
      maximumIterations: 1000000
    })
  ).toThrow(
    'resistance-connectivity maximumIterations * (edgeCount + vertexCount) must be at most 67108864'
  );
});

it('handles an empty standalone edge list as a known disconnection', () => {
  const result = computeResistanceConnectivityOnCPU({
    vertexCount: 2,
    edges: new Uint32Array(),
    conductances: new Float32Array(),
    source: 0,
    sink: 1
  });
  expect(Array.from(result.potentials)).toEqual([NaN, NaN]);
  expect(result.currents).toHaveLength(0);
  expect(Array.from(result.status)).toEqual([0, 0, 0, 0]);
  const operation = new CPUResistanceConnectivityOperation({...LEGACY_PROPS, edgeCount: 0});
  expect(operation.outputs['currents']).toMatchObject({length: 0});
});

it('uses Jacobi preconditioning to solve unequal branches within two iterations', () => {
  const result = computePairwiseResistanceOnCPU({
    vertexCount: 4,
    edges: Uint32Array.of(0, 1, 0, 2, 0, 3),
    conductances: Float32Array.of(1, 1, 2),
    focalNodes: Uint32Array.of(0, 1),
    maximumIterations: 2
  });
  expect(Array.from(result.resistance)).toEqual([1]);
  expect(Array.from(result.validity)).toEqual([1]);
  expect(Array.from(result.status.complete)).toEqual([1]);
});
