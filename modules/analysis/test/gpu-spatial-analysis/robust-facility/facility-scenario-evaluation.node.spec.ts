// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it} from 'vitest';
import {
  GPURobustFacilityChoice,
  type GPURobustFacilityChoiceProps
} from '../../../src/gpu-spatial-analysis/robust-facility/gpu-robust-facility-choice';
import {
  GPUFacilityScenarioEvaluation,
  type GPUFacilityScenarioEvaluationProps
} from '../../../src/gpu-spatial-analysis/robust-facility/scenario-evaluation/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  evaluateFacilityScenarioReference,
  FACILITY_SCENARIO_ALPHA,
  FACILITY_SCENARIO_CANDIDATE_IDS,
  FACILITY_SCENARIO_DEMAND,
  FACILITY_SCENARIO_SELECTED_FACILITIES,
  FACILITY_SCENARIO_TRAVEL_COSTS
} from './facility-scenario-evaluation-reference';

const CONTRIBUTOR_ID = 'facility-scenario-evaluation';
type Format = 'float32' | 'uint32';

function createProps(
  kind: 'costs' | 'demand' = 'demand',
  replacement?: {port: string; format: Format; length: number}
) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'facility-scenario-test'});
  function makeView<Kind extends Format>(port: string, format: Kind, length: number) {
    if (replacement?.port === port) {
      return createTransientView(
        graph,
        port,
        replacement.format,
        replacement.length
      ) as GraphDataView<Kind>;
    }
    return createTransientView(graph, port, format, length);
  }
  const demandSource = {
    kind: 'demand' as const,
    facilityCount: 3,
    selectCount: 2,
    demandCount: 4,
    travelCosts: makeView('scenario.travelCosts', 'float32', 12),
    demand: makeView('scenario.demand', 'float32', 16),
    selectedFacilities: makeView('scenario.selectedFacilities', 'uint32', 6),
    demandComplete: makeView('scenario.demandComplete', 'uint32', 1),
    costsComplete: makeView('scenario.costsComplete', 'uint32', 1)
  };
  const costsSource = {
    kind: 'costs' as const,
    costs: makeView('scenario.costs', 'float32', 12),
    costsComplete: demandSource.costsComplete
  };
  const props = {
    decisionCount: 3,
    scenarioCount: 4,
    candidateIds: makeView('candidateIds', 'uint32', 3),
    candidatesComplete: makeView('candidatesComplete', 'uint32', 1),
    parameters: makeView('parameters', 'float32', 1),
    scenario: kind === 'demand' ? demandSource : costsSource,
    output: {
      costs: makeView('output.costs', 'float32', 12),
      scenarioMinimum: makeView('output.scenarioMinimum', 'float32', 4),
      regrets: makeView('output.regrets', 'float32', 12),
      maximumRegret: makeView('output.maximumRegret', 'float32', 3),
      conditionalValueAtRisk: makeView('output.conditionalValueAtRisk', 'float32', 3),
      expectedCost: makeView('output.expectedCost', 'float32', 3),
      selectedDecisions: makeView('output.selectedDecisions', 'uint32', 3),
      selectedDecisionIds: makeView('output.selectedDecisionIds', 'uint32', 3),
      status: {
        complete: makeView('output.status.complete', 'uint32', 1),
        invalidCount: makeView('output.status.invalidCount', 'uint32', 1),
        inputIncomplete: makeView('output.status.inputIncomplete', 'uint32', 1)
      }
    }
  } satisfies GPUFacilityScenarioEvaluationProps;
  return {graph, props, demandSource, costsSource};
}

describe('GPUFacilityScenarioEvaluation construction', () => {
  it('rejects undefined records, unknown modes, and out-of-bounds shapes before graph declaration', () => {
    const {props, demandSource} = createProps();
    const cases = [
      [{...props, scenario: undefined}, 'scenario must supply the costs or demand source'],
      [{...props, scenario: {kind: 'routing'}}, 'scenario.kind must be costs or demand'],
      [{...props, output: undefined}, 'output must contain the caller-owned views'],
      [
        {...props, output: {...props.output, status: undefined}},
        'output.status must contain complete, invalidCount and inputIncomplete'
      ],
      [{...props, decisionCount: 2048}, 'decisionCount must be an integer in [1, 2047]'],
      [{...props, scenarioCount: 0}, 'scenarioCount must be an integer in [1, 256]'],
      [
        {...props, scenario: {...demandSource, facilityCount: 33}},
        'scenario.facilityCount must be an integer in [1, 32]'
      ],
      [
        {...props, scenario: {...demandSource, selectCount: 4}},
        'scenario.selectCount must be an integer in [1, 3]'
      ],
      [
        {...props, scenario: {...demandSource, facilityCount: 32, selectCount: 9}},
        'scenario.selectCount must be an integer in [1, 8]'
      ],
      [
        {...props, scenario: {...demandSource, demandCount: 257}},
        'scenario.demandCount must be an integer in [1, 256]'
      ],
      [
        {
          ...props,
          decisionCount: 17,
          scenarioCount: 256,
          scenario: {...demandSource, demandCount: 256}
        },
        'decisionCount * scenarioCount * scenario.demandCount must be at most 1048576'
      ]
    ] as const;
    for (const [invalidProps, message] of cases) {
      expect(
        () => new GPUFacilityScenarioEvaluation(invalidProps as GPUFacilityScenarioEvaluationProps)
      ).toThrow(`${CONTRIBUTOR_ID} ${message}`);
    }
  });

  it.each([
    ['candidateIds', 'uint32', 3],
    ['candidatesComplete', 'uint32', 1],
    ['parameters', 'float32', 1],
    ['scenario.costs', 'float32', 12],
    ['scenario.costsComplete', 'uint32', 1],
    ['scenario.travelCosts', 'float32', 12],
    ['scenario.demand', 'float32', 16],
    ['scenario.selectedFacilities', 'uint32', 6],
    ['scenario.demandComplete', 'uint32', 1],
    ['output.costs', 'float32', 12],
    ['output.scenarioMinimum', 'float32', 4],
    ['output.regrets', 'float32', 12],
    ['output.maximumRegret', 'float32', 3],
    ['output.conditionalValueAtRisk', 'float32', 3],
    ['output.expectedCost', 'float32', 3],
    ['output.selectedDecisions', 'uint32', 3],
    ['output.selectedDecisionIds', 'uint32', 3],
    ['output.status.complete', 'uint32', 1],
    ['output.status.invalidCount', 'uint32', 1],
    ['output.status.inputIncomplete', 'uint32', 1]
  ] as const)('requires a packed %s port of the exact advertised shape', (port, format, length) => {
    const mode = port === 'scenario.costs' ? 'costs' : 'demand';
    const wrongFormat = createProps(mode, {
      port,
      format: format === 'float32' ? 'uint32' : 'float32',
      length
    }).props;
    const wrongLength = createProps(mode, {port, format, length: length + 1}).props;
    expect(() => new GPUFacilityScenarioEvaluation(wrongFormat)).toThrow(
      `${CONTRIBUTOR_ID} ${port} must be packed, uint32-aligned ${format} GPU data`
    );
    expect(() => new GPUFacilityScenarioEvaluation(wrongLength)).toThrow(
      `${CONTRIBUTOR_ID} ${port} must have ${length} rows`
    );
  });

  it('rejects unsupported status writers, aliasing, foreign views and demand scratch beyond limits', () => {
    const {graph, props, costsSource} = createProps();
    const {output} = props;
    const status = {...output.status, overflow: output.status.complete};
    expect(
      () => new GPUFacilityScenarioEvaluation({...props, output: {...output, status}})
    ).toThrow(`${CONTRIBUTOR_ID} output.status.overflow has no writer`);
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          scenario: {...costsSource, costs: output.costs}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} outputs must not share buffers with inputs: output.costs conflicts with scenario.costs`
    );
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          output: {...output, selectedDecisionIds: output.selectedDecisions}
        })
    ).toThrow(/facility-scenario-evaluation .*aligned binding byte ranges must not overlap/);

    const selectionStorage = createTransientView(graph, 'selection-storage', 'uint32', 67);
    const selectedDecisions = graph.createDataView(selectionStorage.buffer, {
      format: 'uint32',
      length: 3
    });
    const selectedDecisionIds = graph.createDataView(selectionStorage.buffer, {
      format: 'uint32',
      byteOffset: 256,
      length: 3
    });
    expect(
      () =>
        new GPUFacilityScenarioEvaluation({
          ...props,
          output: {...output, selectedDecisions, selectedDecisionIds}
        })
    ).toThrow(
      `${CONTRIBUTOR_ID} output.selectedDecisionIds must not share a buffer with read-only output.selectedDecisions`
    );

    const foreign = createProps().props.candidateIds;
    const foreignContributor = new GPUFacilityScenarioEvaluation({...props, candidateIds: foreign});
    expect(() => foreignContributor.getCommandNodes(graph)).toThrow(
      `${CONTRIBUTOR_ID} views must belong to the target graph`
    );
    Object.defineProperty(graph.device.limits, 'maxStorageBufferBindingSize', {value: 128});
    const contributor = new GPUFacilityScenarioEvaluation(props);
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${CONTRIBUTOR_ID} decisionCount * scenarioCount * scenario.demandCount scratch needs 192 bytes`
    );
    const bufferLimited = createProps();
    Object.defineProperty(bufferLimited.graph.device.limits, 'maxBufferSize', {value: 128});
    const bufferLimitedContributor = new GPUFacilityScenarioEvaluation(bufferLimited.props);
    expect(() => bufferLimitedContributor.getCommandNodes(bufferLimited.graph)).toThrow(
      `${CONTRIBUTOR_ID} decisionCount * scenarioCount * scenario.demandCount scratch byteLength must be at most 128`
    );
  });

  it('snapshots shapes, port identities and the bounded schedule for both source kinds', () => {
    const {graph, props, demandSource, costsSource} = createProps();
    const contributor = new GPUFacilityScenarioEvaluation(props);
    const originalTravelCosts = demandSource.travelCosts;
    const originalIncomplete = props.output.status.inputIncomplete;
    demandSource.demandCount = 1;
    demandSource.travelCosts = costsSource.costs;
    props.output.status.inputIncomplete = props.output.status.complete;
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes).toHaveLength(21);
    expect(nodes[0].id).toBe(`${CONTRIBUTOR_ID}-score-demand`);
    expect(nodes[0].resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: originalTravelCosts})])
    );
    expect(nodes[3].id).toBe(`${CONTRIBUTOR_ID}-publish-costs`);
    expect(nodes[3].resources).toEqual(
      expect.arrayContaining([expect.objectContaining({buffer: originalIncomplete})])
    );
    expect(nodes[4].id).toBe(`${CONTRIBUTOR_ID}-choice-offsets`);
    expect(nodes.at(-1)?.id).toBe(`${CONTRIBUTOR_ID}-publish-identities`);

    const kernels = getParsedKernelSources(nodes);
    expect(kernels.constantsById.get(`${CONTRIBUTOR_ID}-score-demand`)).toMatchObject({
      SELECT_COUNT: 2,
      DEMAND_COUNT: 4,
      SCENARIO_COUNT: 4,
      CELL_COUNT: 12,
      INVOCATION_COUNT: 48
    });
    expect(kernels.get(`${CONTRIBUTOR_ID}-score-demand`)).toContain('slot < SELECT_COUNT');
    const publishSource = kernels.get(`${CONTRIBUTOR_ID}-publish-costs`) ?? '';
    expect(getStorageBindingCount(publishSource)).toBe(8);
    expect(publishSource).toContain('demandComplete[demandCompleteOffset] == 1u');

    const supplied = createProps('costs');
    const scenario = {
      ...supplied.costsSource,
      demandComplete: supplied.demandSource.demandComplete
    };
    const suppliedChoice = new GPUFacilityScenarioEvaluation({...supplied.props, scenario});
    const suppliedNodes = suppliedChoice.getCommandNodes(supplied.graph);
    expect(suppliedNodes).toHaveLength(suppliedChoice.estimatedCommandNodeCount);
    expect(suppliedNodes).toHaveLength(16);
    const suppliedKernels = getParsedKernelSources(suppliedNodes);
    expect(suppliedKernels.has(`${CONTRIBUTOR_ID}-score-demand`)).toBe(false);
    expect(suppliedKernels.get(`${CONTRIBUTOR_ID}-publish-costs`)).toContain(
      'costBits[costBitsOffset + index] = bits;'
    );
    expect(suppliedKernels.get(`${CONTRIBUTOR_ID}-publish-costs`)).toContain(
      'demandComplete[demandCompleteOffset] == 1u'
    );
  });

  it('retries the same contributor ID after a selector scratch preflight refusal', () => {
    const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'facility-scenario-retry'});
    Object.defineProperty(graph.device.limits, 'maxStorageBufferBindingSize', {value: 128});
    function makeContributor(decisionCount: number) {
      const view = <Kind extends Format>(name: string, format: Kind, length: number) =>
        createTransientView(graph, `${name}-${decisionCount}`, format, length);
      return new GPUFacilityScenarioEvaluation({
        decisionCount,
        scenarioCount: 1,
        candidateIds: view('candidate-ids', 'uint32', decisionCount),
        parameters: view('alpha', 'float32', 1),
        scenario: {kind: 'costs', costs: view('supplied-costs', 'float32', decisionCount)},
        output: {
          costs: view('output-costs', 'float32', decisionCount),
          scenarioMinimum: view('minimum', 'float32', 1),
          regrets: view('regrets', 'float32', decisionCount),
          maximumRegret: view('maximum-regret', 'float32', decisionCount),
          conditionalValueAtRisk: view('tail-risk', 'float32', decisionCount),
          expectedCost: view('expected-cost', 'float32', decisionCount),
          selectedDecisions: view('selected-decisions', 'uint32', 3),
          selectedDecisionIds: view('selected-ids', 'uint32', 3),
          status: {
            complete: view('complete', 'uint32', 1),
            invalidCount: view('invalid-count', 'uint32', 1),
            inputIncomplete: view('input-incomplete', 'uint32', 1)
          }
        }
      });
    }
    const rejected = makeContributor(12);
    expect(() => graph.add(rejected)).toThrow(
      `${CONTRIBUTOR_ID}-choice decisionCount and scenarioCount scratch needs 144 bytes`
    );
    expect(() => graph.add(makeContributor(8))).not.toThrow();
  });

  it('validates and snapshots the supplied-cost infeasibility policy', () => {
    const {graph, props, costsSource} = createProps('costs');
    const invalid = {...props, scenario: {...costsSource, allowInfeasibleCosts: 1}};
    expect(
      () =>
        new GPUFacilityScenarioEvaluation(invalid as unknown as GPUFacilityScenarioEvaluationProps)
    ).toThrow(`${CONTRIBUTOR_ID} scenario.allowInfeasibleCosts must be a boolean`);

    const scenario = {...costsSource, allowInfeasibleCosts: true};
    const contributor = new GPUFacilityScenarioEvaluation({...props, scenario});
    scenario.allowInfeasibleCosts = false;
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.estimatedCommandNodeCount).toBe(18);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id === `${CONTRIBUTOR_ID}-choice-mark-infeasible`)).toBe(true);
  });

  it('requires a boolean when enabling the selector infeasibility policy', () => {
    const {props, costsSource} = createProps('costs');
    const {complete, invalidCount} = props.output.status;
    const selectorProps = {
      ...props,
      costs: costsSource.costs,
      output: {...props.output, status: {complete, invalidCount}}
    };
    expect(
      () =>
        new GPURobustFacilityChoice({
          ...selectorProps,
          allowInfeasibleCosts: 1
        } as unknown as GPURobustFacilityChoiceProps)
    ).toThrow('robust-facility-choice allowInfeasibleCosts must be a boolean');
  });
});

describe('Facility scenario exhaustive reference', () => {
  it('has three different winners among every two-facility subset', () => {
    const result = evaluateFacilityScenarioReference(
      FACILITY_SCENARIO_SELECTED_FACILITIES,
      FACILITY_SCENARIO_TRAVEL_COSTS,
      FACILITY_SCENARIO_DEMAND,
      FACILITY_SCENARIO_CANDIDATE_IDS,
      FACILITY_SCENARIO_ALPHA
    );
    // The common fourth demand contributes twice its weight. A site omitted by the decision
    // contributes its own weight at unit distance, while the two included sites cost zero.
    expect(result.costs).toEqual([
      [2, 12, 24, 20],
      [8, 8, 21, 17],
      [9, 11, 20, 16]
    ]);
    expect(result.scenarioMinimum).toEqual([2, 8, 20, 16]);
    expect(result.maximumRegret).toEqual([4, 6, 7]);
    expect(result.expectedCost).toEqual([14.5, 13.5, 14]);
    expect(result.conditionalValueAtRisk).toEqual([68 / 3, 59 / 3, 56 / 3].map(Math.fround));
    expect(result.selectedDecisions).toEqual([0, 2, 1]);
    expect(result.selectedDecisionIds).toEqual([91, 43, 12]);
  });

  it('ranks only plans feasible in every scenario and keeps their original decision rows', () => {
    const result = evaluateFacilityScenarioReference(
      [[0], [1]],
      [[Infinity], [5]],
      [[1]],
      [17, 42],
      0.5
    );
    expect(result.costs).toEqual([[Infinity], [5]]);
    expect(result.scenarioMinimum).toEqual([5]);
    expect(result.regrets).toEqual([NaN, 0]);
    expect(result.maximumRegret).toEqual([NaN, 0]);
    expect(result.expectedCost).toEqual([NaN, 5]);
    expect(result.conditionalValueAtRisk).toEqual([NaN, 5]);
    expect(result.selectedDecisions).toEqual([1, 1, 1]);
    expect(result.selectedDecisionIds).toEqual([42, 42, 42]);
    expect(result.invalidCount).toBe(0);
    expect(result.complete).toBe(1);
  });

  it('counts malformed cells independently of infeasibility and input loss', () => {
    const result = evaluateFacilityScenarioReference(
      [[0], [1]],
      [
        [Infinity, 2],
        [4, NaN]
      ],
      [
        [0, 1],
        [1, 2]
      ],
      [28, 77],
      0.5,
      [0]
    );
    expect(result.costs).toEqual([
      [2, Infinity],
      [NaN, NaN]
    ]);
    expect(result.invalidCount).toBe(2);
    expect(result.inputIncomplete).toBe(1);
    expect(result.complete).toBe(0);
    expect(result.selectedDecisionIds).toEqual([0xffffffff, 0xffffffff, 0xffffffff]);
  });
});
