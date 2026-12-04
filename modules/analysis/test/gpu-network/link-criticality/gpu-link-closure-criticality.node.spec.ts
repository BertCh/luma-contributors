// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPULinkClosureCriticality,
  type GPULinkClosureCriticalityProps
} from '../../../src/gpu-network/link-criticality/index';
import {LINK_CLOSURE_WEIGHT_PREPARATION_WGSL} from '../../../src/gpu-network/link-criticality/link-criticality-kernels';
import {createInputBuffer, createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import fixture from './link-closure-fixture.json';
import {compareLinkClosureCosts, computeLinkClosureCosts} from './link-closure-reference';
import {
  ADDITIONAL_LINK_CLOSURE_CASES,
  createLinkClosureFixture,
  ROUNDING_NETWORK,
  withLinkClosureContributor
} from './link-closure-test-utils';

it('matches the hand-checked baseline and each independently recomputed directed closure', () => {
  const baseline = computeLinkClosureCosts(fixture);
  expect(baseline).toEqual([2, 5, 9, 0, 0, 3, 7, Infinity]);
  expect(baseline).toEqual(fixture.baselineCosts.map(cost => cost ?? Infinity));
  for (const {edgeRow, costs, ...expected} of fixture.closures) {
    const scenario = computeLinkClosureCosts(fixture, edgeRow);
    expect(scenario).toEqual(costs.map(cost => cost ?? Infinity));
    expect(compareLinkClosureCosts(baseline, scenario, fixture.demand)).toEqual(expected);
  }
  // Removing the slower parallel slot leaves the cheaper slot intact.
  expect(computeLinkClosureCosts(fixture, 1)).toEqual(baseline);
});

it('rounds each edge relaxation in the float32 oracle', () => {
  const baseline = computeLinkClosureCosts(ROUNDING_NETWORK);
  const scenario = computeLinkClosureCosts(ROUNDING_NETWORK, 3);
  expect(baseline).toEqual([1]);
  expect(scenario).toEqual([1]);
  expect(compareLinkClosureCosts(baseline, scenario, ROUNDING_NETWORK.demand).finiteCostDelta).toBe(
    0
  );
  expect(Math.fround(1 + 2 * 2 ** -24)).toBe(1 + 2 ** -23);
});

it.each(ADDITIONAL_LINK_CLOSURE_CASES)('matches the independent oracle for $name', network => {
  const baseline = computeLinkClosureCosts(network);
  expect(baseline).toEqual(network.baselineCosts.map(cost => cost ?? Infinity));
  for (const {edgeRow, costs, ...expected} of network.closures) {
    const scenario = computeLinkClosureCosts(network, edgeRow);
    expect(scenario).toEqual(costs.map(cost => cost ?? Infinity));
    expect(compareLinkClosureCosts(baseline, scenario, network.demand)).toEqual(expected);
  }
});

it('maps nonfinite and negative weight words to the closure sentinel before float relaxation', () => {
  const source = LINK_CLOSURE_WEIGHT_PREPARATION_WGSL;
  expect(source).toContain('let weightWord = select(rawWeight, 0u, magnitude == 0u)');
  expect(source).toContain('let impassable = weightWord > maximumWord');
  expect(source).toContain('select(weightWord, 0xbf800000u, impassable || index == closedEdge)');
});

it.each([
  'allocation',
  'upload'
] as const)('releases fixture buffers after a failed %s', failurePoint => {
  const device = createNullWebGPUDevice();
  const createBuffer = device.createBuffer.bind(device);
  const buffers: Buffer[] = [];
  const failure = new Error(`injected ${failurePoint} failure`);
  let restoreWrite: (() => void) | undefined;
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    if (failurePoint === 'allocation' && buffers.length === 1) throw failure;
    const buffer = createBuffer(props);
    buffers.push(buffer);
    if (failurePoint === 'upload' && buffers.length === 2) {
      const write = vi.spyOn(buffer, 'write').mockImplementationOnce(() => {
        throw failure;
      });
      restoreWrite = () => write.mockRestore();
    }
    return buffer;
  });
  try {
    expect(() => createLinkClosureFixture(device)).toThrow(failure);
    expect(buffers).toHaveLength(failurePoint === 'allocation' ? 1 : 2);
    for (const buffer of buffers) expect(buffer.destroyed).toBe(true);
  } finally {
    allocation.mockRestore();
    restoreWrite?.();
    for (const buffer of buffers) if (!buffer.destroyed) buffer.destroy();
    device.destroy();
  }
});

it('releases a completed fixture when contributor construction refuses its options', async () => {
  const device = createNullWebGPUDevice();
  const closureFixture = createLinkClosureFixture(device);
  const run = vi.fn();
  try {
    await expect(
      withLinkClosureContributor(closureFixture, run, {maximumIterations: 0})
    ).rejects.toThrow('link-closure-criticality maximumIterations');
    expect(run).not.toHaveBeenCalled();
    expect(closureFixture.props.topology.offsets.destroyed).toBe(true);
    expect(closureFixture.props.summary.validCount.destroyed).toBe(true);
  } finally {
    closureFixture.destroy();
    device.destroy();
  }
});

type ChangeProps = (props: GPULinkClosureCriticalityProps) => unknown;

const INVALID_PROPS: readonly [string, ChangeProps, string][] = [
  [
    'missing candidate list',
    props => ({...props, candidates: null}),
    'candidates must be an array'
  ],
  [
    'empty candidate list',
    props => ({...props, candidates: []}),
    'candidates.length must be an integer in [1, 128]'
  ],
  [
    'oversized candidate list',
    props => ({...props, candidates: Array(129).fill(props.candidates[0])}),
    'candidates.length must be an integer in [1, 128]'
  ],
  ['missing topology', props => ({...props, topology: null}), 'topology must supply a sized CSR'],
  [
    'missing baseline',
    props => ({...props, baseline: null}),
    'baseline must supply costs and a completeness word'
  ],
  [
    'empty CSR',
    props => ({...props, topology: {...props.topology, nodeCount: 0}}),
    'topology.nodeCount must be an integer in [1, 1048576]'
  ],
  [
    'no edge slots',
    props => ({...props, topology: {...props.topology, edgeCount: 0}}),
    'topology.edgeCount must be an integer in [1, 1048576]'
  ],
  [
    'fractional origin count',
    props => ({...props, originCount: 1.5}),
    'originCount must be an integer in [1, 1048576]'
  ],
  [
    'empty destination axis',
    props => ({...props, targetCount: 0}),
    'targetCount must be an integer in [1, 1048576]'
  ],
  [
    'routing product',
    props => ({...props, originCount: 524289}),
    'originCount * topology.nodeCount must be at most 1048576'
  ],
  [
    'OD product',
    props => ({...props, targetCount: 524289}),
    'originCount * targetCount must be at most 1048576'
  ],
  [
    'zero routing budget',
    props => ({...props, maximumIterations: 0}),
    'maximumIterations must be an integer in [1, 1024]'
  ],
  [
    'oversized local budget',
    props => ({...props, localIterations: 65}),
    'localIterations must be an integer in [1, 64]'
  ],
  [
    'missing candidate',
    props => ({...props, candidates: [null]}),
    'candidates[0] must supply edgeRow and output'
  ],
  [
    'missing candidate results',
    props => ({...props, candidates: [{edgeRow: props.candidates[0].edgeRow}]}),
    'candidates[0].output must supply result buffers'
  ],
  [
    'missing status',
    props => ({
      ...props,
      candidates: [{...props.candidates[0], output: {...props.candidates[0].output, status: null}}]
    }),
    'candidates[0].output.status must supply complete, inputIncomplete, converged, iterationLimitReached and invalidCount'
  ],
  [
    'missing baseline certificate',
    props => ({...props, baseline: {costs: props.baseline.costs}}),
    'baseline.complete must be a live buffer on device'
  ],
  [
    'short baseline',
    props => ({...props, baseline: {...props.baseline, costs: props.seed}}),
    'baseline.costs must hold at least 32 bytes'
  ],
  [
    'short candidate costs',
    props => ({
      ...props,
      candidates: [
        {...props.candidates[0], output: {...props.candidates[0].output, costs: props.seed}}
      ]
    }),
    'candidates[0].output.costs must hold at least 32 bytes'
  ],
  [
    'candidate results alias baseline',
    props => ({
      ...props,
      candidates: [
        {
          ...props.candidates[0],
          output: {...props.candidates[0].output, finiteCostDelta: props.baseline.costs}
        }
      ]
    }),
    'candidates[0].output.finiteCostDelta must not alias baseline.costs'
  ],
  [
    'candidate results alias each other',
    props => ({
      ...props,
      candidates: [props.candidates[0], props.candidates[0]]
    }),
    'candidates[1].output.costs must not alias candidates[0].output.costs'
  ],
  [
    'ensemble budget',
    props => ({
      ...props,
      maximumIterations: 1024,
      candidates: Array(32).fill(props.candidates[0])
    }),
    'estimated command node count must be at most 32768'
  ]
];

it.each(INVALID_PROPS)('refuses %s at construction', (_label, change, message) => {
  const {props, destroy} = createLinkClosureFixture(createNullWebGPUDevice());
  try {
    expect(
      () => new GPULinkClosureCriticality(change(props) as GPULinkClosureCriticalityProps)
    ).toThrow(`link-closure-criticality ${message}`);
  } finally {
    destroy();
  }
});

it('requires copy-source usage for the fold certificate and rejects unsupported writable status fields', () => {
  const device = createNullWebGPUDevice();
  const {props, destroy} = createLinkClosureFixture(device);
  try {
    const storageOnly = createInputBuffer(device, new Uint32Array(1));
    const [candidate] = props.candidates;
    try {
      expect(
        () =>
          new GPULinkClosureCriticality({
            ...props,
            candidates: [
              {
                ...candidate,
                output: {
                  ...candidate.output,
                  status: {...candidate.output.status, complete: storageOnly}
                }
              }
            ]
          })
      ).toThrow(
        'link-closure-criticality candidates[0].output.status.complete must have STORAGE and COPY_SRC usage'
      );
      const status = {...candidate.output.status, overflow: storageOnly};
      expect(
        () =>
          new GPULinkClosureCriticality({
            ...props,
            candidates: [{...candidate, output: {...candidate.output, status}}]
          })
      ).toThrow('candidates[0].output.status.overflow');
    } finally {
      storageOnly.destroy();
    }
  } finally {
    destroy();
  }
});

it('snapshots the candidate membership and geometry, and declares one budgeted forward model', async () => {
  const device = createNullWebGPUDevice();
  const closureFixture = createLinkClosureFixture(device);
  await withLinkClosureContributor(closureFixture, contributor => {
    const {props} = closureFixture;
    props.candidates.reverse();
    props.candidates[0].output.finiteCostDelta = props.baseline.costs;
    props.candidates.pop();
    props.topology.edgeCount = 0;
    props.maximumIterations = 1024;
    const nodes = contributor.getCommandNodes(new GPUCommandGraph(device));
    const model = nodes.filter(node => node.id.endsWith('-forward'));
    expect(model).toHaveLength(1);
    expect(model[0].id).toBe('link-closure-criticality-forward');
    expect(model[0].workload?.commandCount).toBeLessThanOrEqual(3 * (8 + 25));
    const forwardCommands = model[0].workload?.commandCount ?? 0;
    expect(forwardCommands).toBeGreaterThan(0);
    expect(forwardCommands + nodes.length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  });
});
