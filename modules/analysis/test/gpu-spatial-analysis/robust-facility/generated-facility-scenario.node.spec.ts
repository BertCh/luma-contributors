// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, expectTypeOf, it} from 'vitest';
import {
  GPUFacilityScenarioEvaluation,
  type GPUFacilityScenarioCandidateOutput,
  type GPUFacilityScenarioEvaluationProps,
  type GPUGeneratedFacilityScenarioEvaluationProps
} from '../../../src/gpu-spatial-analysis/robust-facility/scenario-evaluation/gpu-facility-scenario-evaluation';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateGeneratedFacilityScenarioReference,
  GENERATED_FACILITY_DEMAND,
  GENERATED_FACILITY_TRAVEL_COSTS,
  MISSING_FACILITY
} from './generated-facility-scenario-reference';

const CONTRIBUTOR_ID = 'facility-scenario-evaluation';
const GENERATE_NODE_ID = `${CONTRIBUTOR_ID}-internal-generate-candidates`;
type Format = 'float32' | 'uint32';

function createProps(replacement?: {port: string; format: Format; length: number}) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'generated-facility-test'});
  function makeView<Kind extends Format>(port: string, format: Kind, length: number) {
    if (port === replacement?.port) {
      return createTransientView(
        graph,
        port,
        replacement.format,
        replacement.length
      ) as GraphDataView<Kind>;
    }
    return createTransientView(graph, port, format, length);
  }
  const props = {
    decisionCount: 6,
    scenarioCount: 2,
    candidatesComplete: makeView('candidatesComplete', 'uint32', 1),
    parameters: makeView('parameters', 'float32', 1),
    scenario: {
      kind: 'generated-demand' as const,
      facilityCount: 4,
      selectCount: 2,
      demandCount: 4,
      mask: makeView('scenario.mask', 'uint32', 4),
      travelCosts: makeView('scenario.travelCosts', 'float32', 16),
      demand: makeView('scenario.demand', 'float32', 8),
      costsComplete: makeView('scenario.costsComplete', 'uint32', 1),
      demandComplete: makeView('scenario.demandComplete', 'uint32', 1)
    },
    output: {
      costs: makeView('output.costs', 'float32', 12),
      scenarioMinimum: makeView('output.scenarioMinimum', 'float32', 2),
      regrets: makeView('output.regrets', 'float32', 12),
      maximumRegret: makeView('output.maximumRegret', 'float32', 6),
      conditionalValueAtRisk: makeView('output.conditionalValueAtRisk', 'float32', 6),
      expectedCost: makeView('output.expectedCost', 'float32', 6),
      selectedDecisions: makeView('output.selectedDecisions', 'uint32', 3),
      selectedDecisionIds: makeView('output.selectedDecisionIds', 'uint32', 3),
      status: {
        complete: makeView('output.status.complete', 'uint32', 1),
        inputIncomplete: makeView('output.status.inputIncomplete', 'uint32', 1),
        invalidCount: makeView('output.status.invalidCount', 'uint32', 1)
      },
      candidates: {
        ids: makeView('output.candidates.ids', 'uint32', 6),
        selectedFacilities: makeView('output.candidates.selectedFacilities', 'uint32', 12),
        status: {
          count: makeView('output.candidates.status.count', 'uint32', 1),
          requiredCount: makeView('output.candidates.status.requiredCount', 'uint32', 1),
          overflow: makeView('output.candidates.status.overflow', 'uint32', 1),
          complete: makeView('output.candidates.status.complete', 'uint32', 1)
        }
      }
    }
  } satisfies GPUGeneratedFacilityScenarioEvaluationProps;
  return {graph, props};
}

function getSuppliedProps(
  generated: GPUGeneratedFacilityScenarioEvaluationProps
): GPUFacilityScenarioEvaluationProps {
  const {candidates, ...output} = generated.output;
  const {mask: _mask, ...scenario} = generated.scenario;
  return {
    ...generated,
    candidateIds: candidates.ids,
    scenario: {...scenario, kind: 'demand', selectedFacilities: candidates.selectedFacilities},
    output
  };
}

describe('GPUFacilityScenarioEvaluation generated-demand construction', () => {
  it('expresses candidate output ownership in the mode-specific props', () => {
    expectTypeOf<
      GPUFacilityScenarioEvaluationProps['output']['candidates']
    >().toEqualTypeOf<undefined>();
    expectTypeOf<
      GPUGeneratedFacilityScenarioEvaluationProps['output']['candidates']
    >().toEqualTypeOf<GPUFacilityScenarioCandidateOutput>();
  });

  it('reports a missing ID under the owning mode’s path with MISSING_PROP', () => {
    const {graph, props} = createProps();
    const {selectedFacilities, status} = props.output.candidates;
    const generated = {
      ...props,
      output: {...props.output, candidates: {selectedFacilities, status}}
    };
    const {candidateIds: _candidateIds, ...supplied} = getSuppliedProps(props);
    const cases = [
      [generated, 'output.candidates.ids'],
      [supplied, 'candidateIds'],
      [
        {
          ...supplied,
          scenario: {
            kind: 'costs',
            costs: createTransientView(graph, 'supplied-costs', 'float32', 12)
          }
        },
        'candidateIds'
      ]
    ] as const;
    for (const [invalid, path] of cases) {
      expect(
        () =>
          new GPUFacilityScenarioEvaluation(
            invalid as unknown as GPUFacilityScenarioEvaluationProps
          )
      ).toThrow(
        expect.objectContaining({
          name: 'AnalysisValidationError',
          code: 'MISSING_PROP',
          path,
          message: expect.stringContaining(`${CONTRIBUTOR_ID} ${path} must be one packed view`)
        })
      );
    }
  });

  it('requires unambiguous ownership and explicit destinations for the candidate pool', () => {
    const {props} = createProps();
    const {scenario, output} = props;
    const {candidates} = output;
    const cases = [
      [
        {...props, candidateIds: candidates.ids},
        'candidateIds must be omitted for scenario.kind generated-demand'
      ],
      [
        {...props, scenario: {...scenario, selectedFacilities: candidates.selectedFacilities}},
        'scenario.selectedFacilities must be omitted for scenario.kind generated-demand'
      ],
      [
        {...props, output: {...output, candidates: undefined}},
        'output.candidates must contain caller-owned ids, selectedFacilities and status'
      ],
      [
        {...props, output: {...output, candidates: {...candidates, status: undefined}}},
        'output.candidates.status must contain count, requiredCount, overflow and complete'
      ],
      [
        {
          ...props,
          candidateIds: candidates.ids,
          scenario: {...scenario, kind: 'demand', selectedFacilities: candidates.selectedFacilities}
        },
        'output.candidates must be omitted for supplied facility rows or costs'
      ],
      [
        {
          ...props,
          output: {
            ...output,
            candidates: {
              ...candidates,
              status: {...candidates.status, invalidCount: output.status.invalidCount}
            }
          }
        },
        'output.candidates.status.invalidCount has no writer'
      ],
      [{...props, decisionCount: 0}, 'decisionCount must be an integer in [1, 2047]'],
      [{...props, decisionCount: 2048}, 'decisionCount must be an integer in [1, 2047]'],
      [
        {...props, scenario: {...scenario, facilityCount: 33}},
        'scenario.facilityCount must be an integer in [1, 32]'
      ],
      [
        {...props, scenario: {...scenario, selectCount: 5}},
        'scenario.selectCount must be an integer in [1, 4]'
      ],
      [
        {...props, scenario: {...scenario, facilityCount: 32, selectCount: 9}},
        'scenario.selectCount must be an integer in [1, 8]'
      ]
    ] as const;
    for (const [invalid, message] of cases) {
      expect(
        () =>
          new GPUFacilityScenarioEvaluation(
            invalid as unknown as GPUGeneratedFacilityScenarioEvaluationProps
          )
      ).toThrow(`${CONTRIBUTOR_ID} ${message}`);
    }
  });

  it.each([
    ['scenario.mask', 4],
    ['candidatesComplete', 1],
    ['output.candidates.ids', 6],
    ['output.candidates.selectedFacilities', 12],
    ['output.candidates.status.count', 1],
    ['output.candidates.status.requiredCount', 1],
    ['output.candidates.status.overflow', 1],
    ['output.candidates.status.complete', 1]
  ] as const)('validates the packed uint32 shape of %s', (port, length) => {
    const wrongFormat = createProps({port, format: 'float32', length}).props;
    const wrongLength = createProps({port, format: 'uint32', length: length + 1}).props;
    expect(() => new GPUFacilityScenarioEvaluation(wrongFormat)).toThrow(
      `${CONTRIBUTOR_ID} ${port} must be packed, uint32-aligned uint32 GPU data`
    );
    expect(() => new GPUFacilityScenarioEvaluation(wrongLength)).toThrow(
      `${CONTRIBUTOR_ID} ${port} must have ${length} rows`
    );
  });

  it('refuses aliased ports even at disjoint offsets when a later dispatch reads and writes them', () => {
    const {props, graph} = createProps();
    const {output, scenario} = props;
    const {candidates} = output;
    const mask = graph.createDataView(candidates.ids.buffer, {format: 'uint32', length: 4});
    expect(
      () => new GPUFacilityScenarioEvaluation({...props, scenario: {...scenario, mask}})
    ).toThrow(
      `${CONTRIBUTOR_ID} outputs must not share buffers with inputs: output.candidates.ids conflicts with scenario.mask`
    );
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          candidatesComplete: candidates.status.complete
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} outputs must not share buffers with inputs: output.candidates.status.complete conflicts with candidatesComplete`
    );

    const shared = createTransientView(graph, 'shared-identity-storage', 'uint32', 67);
    const ids = graph.createDataView(shared.buffer, {format: 'uint32', length: 6});
    const selectedDecisionIds = graph.createDataView(shared.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          output: {...output, selectedDecisionIds, candidates: {...candidates, ids}}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} output.selectedDecisionIds must not share a buffer with read-only output.candidates.ids`
    );

    const sharedStatus = createTransientView(graph, 'shared-status-storage', 'uint32', 65);
    const complete = graph.createDataView(sharedStatus.buffer, {format: 'uint32', length: 1});
    const inputIncomplete = graph.createDataView(sharedStatus.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          output: {
            ...output,
            status: {...output.status, inputIncomplete},
            candidates: {...candidates, status: {...candidates.status, complete}}
          }
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} output.status.inputIncomplete must not share a buffer with read-only output.candidates.status.complete`
    );
  });

  it('snapshots the mask and output views and routes the generated pool through demand scoring', () => {
    const {graph, props} = createProps();
    const originalMask = props.scenario.mask;
    const originalIds = props.output.candidates.ids;
    const originalComplete = props.output.candidates.status.complete;
    const contributor = new GPUFacilityScenarioEvaluation(props);
    props.scenario.mask = props.output.candidates.ids;
    props.scenario.selectCount = 3;
    props.output.candidates.ids = props.output.candidates.selectedFacilities;
    props.output.candidates.status.complete = props.output.status.complete;

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(22);
    expect(nodes[0].id).toBe(GENERATE_NODE_ID);
    expect(nodes[0].resources).toEqual(
      expect.arrayContaining([
        expect.objectContaining({buffer: originalMask}),
        expect.objectContaining({buffer: originalIds}),
        expect.objectContaining({buffer: originalComplete})
      ])
    );
    expect(nodes[1].id).toBe(`${CONTRIBUTOR_ID}-score-demand`);
    expect(nodes[4].id).toBe(`${CONTRIBUTOR_ID}-publish-costs`);
    expect(nodes[4].resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: originalComplete})])
    );

    const kernels = getParsedKernelSources(nodes);
    expect(kernels.constantsById.get(GENERATE_NODE_ID)).toMatchObject({
      FACILITY_COUNT: 4,
      SELECT_COUNT: 2,
      DECISION_CAPACITY: 6,
      INVOCATION_COUNT: 6
    });
    const generation = kernels.get(GENERATE_NODE_ID) ?? '';
    expect(getStorageBindingCount(generation)).toBe(8);
    expect(generation).toContain('let retained = min(required, DECISION_CAPACITY)');
    expect(generation).toContain('eligibilityComplete[eligibilityCompleteOffset] == 1u');
    expect(kernels.get(`${CONTRIBUTOR_ID}-score-demand`)).toContain(
      'if (selectedFacilities[selectedFacilitiesOffset + decision * SELECT_COUNT] == 0xffffffffu)'
    );
    expect(kernels.get(`${CONTRIBUTOR_ID}-publish-costs`)).toContain(
      'candidatesComplete[candidatesCompleteOffset] == 1u'
    );
  });

  it('keeps sentinel validation on the supplied-facility path', () => {
    const {graph, props} = createProps();
    const contributor = new GPUFacilityScenarioEvaluation(getSuppliedProps(props));
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(21);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.has(GENERATE_NODE_ID)).toBe(false);
    const score = kernels.get(`${CONTRIBUTOR_ID}-score-demand`);
    expect(score).toContain('if (facilityRow >= FACILITY_COUNT) { return vec2u(0u, MALFORMED); }');
    expect(score).not.toContain('== 0xffffffffu');
  });

  it('allows caller buffers with the former evaluator and selector scratch IDs', () => {
    const {graph, props} = createProps();
    for (const id of ['plan-terms', 'plan-costs-complete', 'plan-choice-scenario-offsets']) {
      graph.importBuffer({id, byteLength: 4, usage: Buffer.STORAGE});
    }
    const contributor = new GPUFacilityScenarioEvaluation({...props, id: 'plan'});
    expect(() => graph.add(contributor)).not.toThrow();
  });

  it.each([
    'plan-internal-costs-complete',
    'plan-internal-terms',
    'plan-choice-internal-scenario-offsets'
  ])('retries occupied scratch ID %s', resource => {
    const {graph, props} = createProps();
    const descriptor = {byteLength: 4, usage: Buffer.STORAGE};
    graph.importBuffer({id: resource, ...descriptor});
    graph.add(new GPUFacilityScenarioEvaluation({...props, id: 'plan'}));
    expect(() => graph.importBuffer({id: `${resource}-1`, ...descriptor})).toThrow(
      'already in use'
    );
  });
});

describe('Generated facility scenarios by hand', () => {
  it('requires pinned GPU costs for inputs outside the exact-sum oracle', () => {
    const slightlyAboveHalf = 0.5 + 3 * 2 ** -24;
    const travelCosts = [
      [4, slightlyAboveHalf, slightlyAboveHalf],
      [4, 0.5, 0.5]
    ];
    const demand = [[1, 1, 1]];
    expect(() =>
      evaluateGeneratedFacilityScenarioReference([1, 1], 1, 2, travelCosts, demand)
    ).toThrow('Supply pinnedCosts for demand fixtures outside the exact float32 sum range');
    const result = evaluateGeneratedFacilityScenarioReference(
      [1, 1],
      1,
      2,
      travelCosts,
      demand,
      undefined,
      [[5], [5]]
    );
    expect(result.costs).toEqual([[5], [5]]);
    expect(result.selectedDecisions).toEqual([0, 0, 0]);
    expect(result.selectedDecisionIds).toEqual([1, 1, 1]);
  });

  it('enumerates all six pairs in lexicographic order and finds the later winning pair', () => {
    const result = evaluateGeneratedFacilityScenarioReference(
      [1, 1, 1, 1],
      2,
      6,
      GENERATED_FACILITY_TRAVEL_COSTS,
      GENERATED_FACILITY_DEMAND
    );
    expect(result.candidates).toEqual({
      ids: [3, 5, 9, 6, 10, 12],
      selectedFacilities: [0, 1, 0, 2, 0, 3, 1, 2, 1, 3, 2, 3],
      status: {count: 6, requiredCount: 6, overflow: 0, complete: 1}
    });
    // Each omitted facility adds the weight at its own demand row.
    expect(result.costs).toEqual([
      [1, 14],
      [5, 10],
      [6, 6],
      [9, 9],
      [10, 5],
      [14, 1]
    ]);
    expect(result.scenarioMinimum).toEqual([1, 1]);
    expect(result.maximumRegret).toEqual([13, 9, 5, 8, 9, 13]);
    expect(result.conditionalValueAtRisk).toEqual([14, 10, 6, 9, 10, 14]);
    expect(result.expectedCost).toEqual([7.5, 7.5, 6, 9, 7.5, 7.5]);
    expect(result.selectedDecisions).toEqual([2, 2, 2]);
    expect(result.selectedDecisionIds).toEqual([9, 9, 9]);
  });

  it('distinguishes overflow from spare capacity and preserves set identity when a row moves', () => {
    const truncated = evaluateGeneratedFacilityScenarioReference(
      [1, 1, 1, 1],
      2,
      2,
      GENERATED_FACILITY_TRAVEL_COSTS,
      GENERATED_FACILITY_DEMAND
    );
    expect(truncated.candidates.status).toEqual({
      count: 2,
      requiredCount: 6,
      overflow: 1,
      complete: 0
    });
    expect(truncated.costs).toEqual([
      [1, 14],
      [5, 10]
    ]);
    expect(truncated.complete).toBe(0);
    expect(truncated.selectedDecisionIds).toEqual(Array<number>(3).fill(MISSING_FACILITY));

    const sparse = evaluateGeneratedFacilityScenarioReference(
      [3, 0, 5, 7],
      2,
      6,
      GENERATED_FACILITY_TRAVEL_COSTS,
      GENERATED_FACILITY_DEMAND
    );
    expect(sparse.candidates.status).toEqual({
      count: 3,
      requiredCount: 3,
      overflow: 0,
      complete: 1
    });
    expect(sparse.candidates.ids).toEqual([
      5,
      9,
      12,
      MISSING_FACILITY,
      MISSING_FACILITY,
      MISSING_FACILITY
    ]);
    expect(sparse.selectedDecisions).toEqual([1, 1, 1]);
    expect(sparse.selectedDecisionIds).toEqual([9, 9, 9]);
    expect(sparse.invalidCount).toBe(0);
  });
});
