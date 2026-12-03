// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUWaveFunctionCollapseParameterValues,
  GPUWaveFunctionCollapse,
  GPUWaveFunctionCollapsePropagation,
  type GPUWaveFunctionCollapseProps
} from '../../../src/raster-analysis/wave-function-collapse/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  FULL_PRIORITY_TIE,
  NONCOMMUTING_SQUARE,
  RESTART_WITNESS_SEED,
  resolveArcConsistency,
  runWaveFunctionCollapseReference,
  runWaveFunctionCollapsePropagationReference
} from './wave-function-collapse-reference';

const MISSING_TILE = 0xffffffff;
const CONTRIBUTOR_ID = 'wave-function-collapse';

function setup(width = 5, height = 1) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'uint32' | 'float32'>(
    format: Format,
    length: number,
    byteStride = 4
  ) =>
    graph.createDataView(
      graph.importBuffer({
        id: `view-${sequence++}`,
        byteLength: length * byteStride,
        usage: Buffer.STORAGE
      }),
      {format, length, byteStride}
    );
  const props: GPUWaveFunctionCollapseProps = {
    grid: {width, height, affine: [1, 0, 0, 0, -1, 0], pixelInterpretation: 'area'},
    tileCount: 2,
    maximumIterations: 3,
    maximumRestarts: 1,
    initialDomains: view('uint32', width * height),
    parameters: view('uint32', 5),
    output: {
      tileIds: view('uint32', width * height),
      status: {
        complete: view('uint32', 1),
        converged: view('uint32', 1),
        contradiction: view('uint32', 1),
        iterationCount: view('uint32', 1),
        iterationLimitReached: view('uint32', 1),
        restartCount: view('uint32', 1)
      }
    }
  };
  return {device, graph, props, view};
}

it('validates construction shape, packed lengths, supported status and buffer identity', () => {
  const {device, props, view} = setup();
  const {output} = props;
  const inheritedStatus = Object.assign(
    Object.create({approximation: output.status.complete}),
    output.status
  );
  const cases: [Partial<GPUWaveFunctionCollapseProps>, string][] = [
    [{grid: undefined}, 'grid must supply raster metadata'],
    [{grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers'],
    [
      {grid: {...props.grid, affine: [1, 0, 0, 0, Infinity, 0]}},
      'grid affine must be six finite values'
    ],
    [{grid: {...props.grid, width: 65537}}, 'grid cell count must be an integer in [1, 65536]'],
    [{tileCount: 0}, 'tileCount must be an integer in [1, 32]'],
    [{tileCount: 33}, 'tileCount must be an integer in [1, 32]'],
    [{maximumIterations: 1025}, 'maximumIterations must be an integer in [0, 1024]'],
    [{maximumRestarts: -1}, 'maximumRestarts must be an integer in [0, 32]'],
    [{initialDomains: view('uint32', 4)}, 'initialDomains must have 5 rows'],
    [
      {initialDomains: view('uint32', 5, 8)},
      'initialDomains must be packed, uint32-aligned uint32 GPU data'
    ],
    [{parameters: view('uint32', 6)}, 'parameters must have 5 rows'],
    [
      {parameters: view('float32', 5) as never},
      'parameters must be packed, uint32-aligned uint32 GPU data'
    ],
    [{output: undefined}, 'output must supply tileIds and status'],
    [{output: {...output, tileIds: view('uint32', 4)}}, 'output.tileIds must have 5 rows'],
    [
      {
        output: {
          ...output,
          status: {...output.status, approximation: output.status.complete} as never
        }
      },
      'output.status must contain only'
    ],
    [{output: {...output, status: inheritedStatus}}, 'output.status must contain only'],
    [
      {output: {...output, status: {...output.status, complete: undefined as never}}},
      'output.status.complete must be one packed view'
    ],
    [
      {output: {...output, status: {...output.status, restartCount: view('uint32', 2)}}},
      'output.status.restartCount must have 1 rows'
    ],
    [
      {output: {...output, tileIds: props.parameters}},
      'outputs must not share buffers with inputs: output.tileIds conflicts with parameters'
    ],
    [
      {output: {...output, status: {...output.status, converged: output.status.complete}}},
      'output.status.converged must use a different buffer from output.status.complete'
    ]
  ];
  try {
    expect(() => new GPUWaveFunctionCollapse(undefined as never)).toThrow(
      `${CONTRIBUTOR_ID} props must supply the wave function collapse configuration`
    );
    for (const [overrides, message] of cases) {
      expect(() => new GPUWaveFunctionCollapse({...props, ...overrides})).toThrow(
        `${CONTRIBUTOR_ID} ${message}`
      );
    }
    const contributor = new GPUWaveFunctionCollapse(props);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      `${CONTRIBUTOR_ID} views must belong to the target graph`
    );
  } finally {
    device.destroy();
  }
});

it('packs interleaved directional masks, including the unsigned 32nd bit', () => {
  const options = {tileCount: 2, seed: 23, east: [2, 0], south: [1, 3]};
  expect(Array.from(getGPUWaveFunctionCollapseParameterValues(options))).toEqual([23, 2, 1, 0, 3]);
  const masks = new Uint32Array(32);
  masks[31] = 0x80000000;
  const high = getGPUWaveFunctionCollapseParameterValues({
    tileCount: 32,
    east: masks,
    south: masks
  });
  expect(Array.from(high.slice(-2))).toEqual([0x80000000, 0x80000000]);

  const cases: [Partial<typeof options>, string][] = [
    [{tileCount: 33}, 'tileCount must be an integer in [1, 32]'],
    [{seed: -1}, 'seed must be an integer in [0, 4294967295]'],
    [{east: [0]}, 'east must contain 2 masks'],
    [{south: [0]}, 'south must contain 2 masks'],
    [{east: [4, 0]}, 'east[0] must be an integer in [0, 3]'],
    [{south: [0, -1]}, 'south[1] must be an integer in [0, 3]']
  ];
  for (const [overrides, message] of cases) {
    expect(() => getGPUWaveFunctionCollapseParameterValues({...options, ...overrides})).toThrow(
      `${CONTRIBUTOR_ID} ${message}`
    );
  }
});

it('packs the exact masks validated from getter-backed rule arrays', () => {
  let eastReads = 0;
  let southReads = 0;
  const east = {
    length: 1,
    get 0() {
      return ++eastReads;
    }
  };
  const south = {
    length: 1,
    get 0() {
      return ++southReads;
    }
  };
  expect(
    Array.from(getGPUWaveFunctionCollapseParameterValues({tileCount: 1, east, south}))
  ).toEqual([0, 1, 1]);
  expect([eastReads, southReads]).toEqual([1, 1]);
});

it('declares 1-by-1 command graphs for zero and nonzero sweep budgets', () => {
  for (const maximumIterations of [0, 1]) {
    const {device, graph, props} = setup(1, 1);
    try {
      const contributor = new GPUWaveFunctionCollapse({...props, maximumIterations});
      expect(() => graph.add(contributor)).not.toThrow();
    } finally {
      device.destroy();
    }
  }
});

it('captures construction fields and gates both levels and finalization of a multi-workgroup reduction', () => {
  const {device, graph, props} = setup(257, 1);
  try {
    recordWGSLKernelNodes(graph);
    const contributor = new GPUWaveFunctionCollapse(props);
    const originalComplete = props.output.status.complete;
    props.grid.width = 1;
    props.maximumIterations = 0;
    props.output.status.complete = props.output.status.converged;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(31);
    expect(
      getWGSLKernelNodeRecord(graph, `${CONTRIBUTOR_ID}-publish-status`)?.bindings.find(
        binding => binding.name === 'complete'
      )?.view
    ).toBe(originalComplete);
    expect(
      nodes.find(node => node.id === `${CONTRIBUTOR_ID}-propagate-0`)?.condition
    ).toMatchObject({source: 'gpu', byteOffset: 0});
    expect(
      nodes
        .filter(node => node.id.startsWith(`${CONTRIBUTOR_ID}-minimum-0`))
        .map(node => node.condition)
    ).toMatchObject([
      {source: 'gpu', byteOffset: 12},
      {source: 'gpu', byteOffset: 24},
      {source: 'gpu', byteOffset: 24}
    ]);
    const sources = getParsedKernelSources(nodes);
    const [propagation] = sources.getConfigurations(`${CONTRIBUTOR_ID}-propagate-0`);
    expect(propagation.source).toContain('const WIDTH: u32 = 257u;');
    expect(propagation.source).toContain(
      'getReverseSupport(domain, getSourceDomain(index - 1u), 0u)'
    );
    expect(propagation.source).toContain(
      'getForwardSupport(domain, getSourceDomain(index + WIDTH), 1u)'
    );
    expect(propagation.source).toContain('OBSERVATION_KEY_BASE +');
    const [advance] = sources.getConfigurations(`${CONTRIBUTOR_ID}-advance-2`);
    expect(advance.constants).toMatchObject({HAS_NEXT_ROUND: 0, MAXIMUM_RESTARTS: 1});
    expect(advance.source).toContain(
      'dispatch[dispatchOffset + NEXT_ROUND_WORD_OFFSET + 6u] = 1u;'
    );
    for (const {source} of sources.configurations)
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  } finally {
    device.destroy();
  }
});

it('gates all round work and arms a distinct record in the opposite dispatch buffer', () => {
  const {device, graph, props} = setup(1, 1);
  try {
    recordWGSLKernelNodes(graph);
    const nodes = new GPUWaveFunctionCollapse({...props, maximumIterations: 5}).getCommandNodes(
      graph
    );
    expect(nodes.filter(node => !node.condition).map(node => node.id)).toEqual([
      `${CONTRIBUTOR_ID}-initialize-run`,
      `${CONTRIBUTOR_ID}-initialize-domains`,
      `${CONTRIBUTOR_ID}-publish-tiles`,
      `${CONTRIBUTOR_ID}-publish-status`
    ]);
    const advances = nodes.filter(node => node.id.startsWith(`${CONTRIBUTOR_ID}-advance-`));
    expect(advances).toHaveLength(5);
    const advanceConditions = advances.map(node => {
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
      if (node.condition?.source !== 'gpu')
        throw new Error(`Missing indirect condition on ${node.id}`);
      return node.condition;
    });
    expect(advanceConditions.map(condition => condition.byteOffset)).toEqual([24, 24, 60, 60, 96]);
    for (let round = 0; round < advances.length - 1; round++) {
      const kernel = getWGSLKernelNodeRecord(graph, advances[round].id);
      const nextTable = kernel?.bindings.find(binding => binding.name === 'dispatch')?.view.buffer;
      expect(nextTable).toBe(advanceConditions[round + 1].buffer);
      expect(nextTable).not.toBe(advanceConditions[round].buffer);
      expect(kernel?.constants['NEXT_ROUND_WORD_OFFSET']).toBe(Math.floor((round + 1) / 2) * 9);
    }
    const initialize = getWGSLKernelNodeRecord(graph, `${CONTRIBUTOR_ID}-initialize-run`);
    expect(initialize?.source).toContain('select(0u, 1u, index == 0u)');
    expect(initialize?.source).toContain(
      'secondDispatch[secondDispatchOffset + recordBase + 6u] = 0u;'
    );
  } finally {
    device.destroy();
  }
});

it('declares propagation-only publication with no observation or restart bindings', () => {
  const {device, graph, props, view} = setup(1, 1);
  const {complete, converged, contradiction, iterationCount, iterationLimitReached} =
    props.output.status;
  const status = {complete, converged, contradiction, iterationCount, iterationLimitReached};
  const domains = view('uint32', 1);
  try {
    recordWGSLKernelNodes(graph);
    const propagation = new GPUWaveFunctionCollapsePropagation({
      ...props,
      output: {domains, status}
    });
    const nodes = propagation.getCommandNodes(graph);
    expect(nodes).toHaveLength(16);
    expect(nodes.some(node => node.id.includes('resolve-tie'))).toBe(false);
    const publication = getWGSLKernelNodeRecord(graph, `${propagation.id}-publish-domains`);
    expect(publication?.bindings.find(binding => binding.name === 'resultValues')?.view).toBe(
      domains
    );
    expect(publication?.body).toContain('resultValues[resultValuesOffset + index] = domain;');
    expect(
      () =>
        new GPUWaveFunctionCollapsePropagation({
          ...props,
          output: {domains, status: props.output.status}
        })
    ).toThrow('wave-function-collapse-propagation output.status must contain only');
  } finally {
    device.destroy();
  }
});

it('propagates a pinned alternating line one edge per sweep and certifies only at a fixed point', () => {
  const line = {
    width: 5,
    height: 1,
    tileCount: 2,
    east: [2, 1],
    south: [0, 0],
    initialDomains: [1, 3, 3, 3, 3]
  };
  expect(resolveArcConsistency({...line, maximumIterations: 5})).toEqual([[0], [1], [0], [1], [0]]);
  expect(runWaveFunctionCollapseReference({...line, maximumIterations: 5})).toEqual({
    tileIds: [0, 1, 0, 1, 0],
    status: {
      complete: 1,
      converged: 1,
      contradiction: 0,
      iterationCount: 5,
      iterationLimitReached: 0,
      restartCount: 0
    }
  });
  expect(runWaveFunctionCollapseReference({...line, maximumIterations: 2})).toEqual({
    tileIds: [0, 1, 0, MISSING_TILE, MISSING_TILE],
    status: {
      complete: 0,
      converged: 0,
      contradiction: 0,
      iterationCount: 2,
      iterationLimitReached: 1,
      restartCount: 0
    }
  });
  expect(runWaveFunctionCollapseReference({...line, maximumIterations: 0})).toEqual({
    tileIds: [0, MISSING_TILE, MISSING_TILE, MISSING_TILE, MISSING_TILE],
    status: {
      complete: 0,
      converged: 0,
      contradiction: 0,
      iterationCount: 0,
      iterationLimitReached: 1,
      restartCount: 0
    }
  });
});

it('observes the least-entropy domain and distinguishes an arc-consistent square from a solved one', () => {
  const choices = {
    width: 4,
    height: 1,
    tileCount: 3,
    east: [7, 7, 7],
    south: [7, 7, 7],
    initialDomains: [7, 7, 3, 7],
    maximumIterations: 2
  };
  for (const seed of [0, 1, 17]) {
    const result = runWaveFunctionCollapseReference({...choices, seed});
    expect(result.tileIds.slice(0, 2)).toEqual([MISSING_TILE, MISSING_TILE]);
    expect([0, 1]).toContain(result.tileIds[2]);
    expect(result.tileIds[3]).toBe(MISSING_TILE);
    expect(result.status).toMatchObject({iterationCount: 2, iterationLimitReached: 1});
  }
  expect(resolveArcConsistency(NONCOMMUTING_SQUARE)).toEqual(
    Array.from({length: 4}, () => [0, 1, 2, 3])
  );
  expect(resolveArcConsistency({...NONCOMMUTING_SQUARE, initialDomains: [1, 15, 15, 15]})).toEqual([
    [],
    [],
    [],
    []
  ]);
  expect(resolveArcConsistency({...NONCOMMUTING_SQUARE, initialDomains: [8, 15, 15, 15]})).toEqual([
    [3],
    [3],
    [3],
    [3]
  ]);
  const seed = RESTART_WITNESS_SEED;
  const firstObservation = runWaveFunctionCollapseReference({
    ...NONCOMMUTING_SQUARE,
    seed,
    maximumIterations: 2
  });
  expect(firstObservation.tileIds).toEqual([0, 1, 0, MISSING_TILE]);
  expect(runWaveFunctionCollapseReference({...NONCOMMUTING_SQUARE, seed}).status).toMatchObject({
    complete: 0,
    contradiction: 1,
    iterationCount: 3,
    restartCount: 0
  });
  const restarted = runWaveFunctionCollapseReference({
    ...NONCOMMUTING_SQUARE,
    seed,
    maximumRestarts: 1
  });
  expect(restarted.tileIds).toEqual([3, 3, 3, 3]);
  expect(restarted.status).toMatchObject({
    complete: 1,
    contradiction: 0,
    iterationCount: 7,
    restartCount: 1
  });
});

it('uses all priority bits before falling back to row order', () => {
  const result = runWaveFunctionCollapseReference(FULL_PRIORITY_TIE);
  expect(result.tileIds[190]).toBe(MISSING_TILE);
  expect(result.tileIds[237]).toBe(0);
});

it('preserves ambiguous domains at a propagation fixed point', () => {
  const options = {
    width: 1,
    height: 1,
    tileCount: 2,
    east: [0, 0],
    south: [0, 0],
    maximumIterations: 1
  };
  expect(runWaveFunctionCollapsePropagationReference(options)).toEqual({
    domains: [3],
    status: {
      complete: 1,
      converged: 1,
      contradiction: 0,
      iterationCount: 1,
      iterationLimitReached: 0
    }
  });
  expect(runWaveFunctionCollapsePropagationReference({...options, initialDomains: [0]})).toEqual({
    domains: [0],
    status: {
      complete: 0,
      converged: 0,
      contradiction: 1,
      iterationCount: 1,
      iterationLimitReached: 0
    }
  });
});
