// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUCapacitatedPMedian,
  type GPUCapacitatedPMedianOutput
} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createOptimizationHarness} from '../optimization-test-harness';
import {
  enumerateTinyPMedian,
  JOINT_PROBLEM,
  type TinyPMedianProblem
} from './capacitated-p-median-oracle';
import {createPMedianOutput} from './capacitated-p-median.test-utils';
import {
  BACKTRACK_PROBLEM,
  enumerateTinyWholeAssignments,
  INTEGER_INFEASIBLE,
  OTHER_FACILITY_SET,
  POSITIVE_GAP_PROBLEM,
  scoreTinyWholeAssignment
} from './unsplit-p-median-oracle';
import {createUnsplitPMedianOutput} from './unsplit-p-median.test-utils';

const MISSING = 0xffffffff;

async function createFixture(problem: TinyPMedianProblem, seed?: number[]) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const input = (values: number[]) => harness.input('uint32', Uint32Array.from(values));
  const output = createUnsplitPMedianOutput(
    harness.output,
    problem.demand.length,
    problem.capacities.length
  );
  const props = {
    costs: input(problem.costs),
    demand: input(problem.demand),
    capacities: input(problem.capacities),
    selectCount: problem.selectCount,
    fixedFacilities: problem.fixedFacilities && input(problem.fixedFacilities),
    unsplitAssignments: seed && input(seed),
    maximumIterations: 1,
    output
  };
  return {harness, props, output};
}

type Read = (view: GraphDataView) => number[];
type UnsplitOutput = ReturnType<typeof createUnsplitPMedianOutput>['unsplit'];

function readStatus(read: Read, status: Record<string, GraphDataView<'uint32'>>) {
  return Object.fromEntries(Object.entries(status).map(([name, view]) => [name, read(view)[0]]));
}

function readFractional(read: Read, output: GPUCapacitatedPMedianOutput) {
  return {
    allocation: read(output.allocation),
    selectedFacilities: read(output.selectedFacilities),
    objective: read(output.objective),
    lowerBound: read(output.lowerBound),
    optimalityGap: read(output.optimalityGap),
    status: readStatus(read, output.status)
  };
}

function expectMissingWitness(read: Read, output: UnsplitOutput, problem: TinyPMedianProblem) {
  expect(read(output.objective)).toEqual([MISSING]);
  expect(read(output.optimalityGap)).toEqual([MISSING]);
  expect(read(output.search.assignments)).toEqual(problem.demand.map(() => MISSING));
  expect(read(output.search.selectedFacilities)).toEqual(problem.capacities.map(() => 0));
}

function expectOptimalWitness(read: Read, output: UnsplitOutput, problem: TinyPMedianProblem) {
  const optimum = enumerateTinyWholeAssignments(problem);
  const assignments = read(output.search.assignments);
  const selectedFacilities = read(output.search.selectedFacilities);
  expect(Number.isFinite(optimum)).toBe(true);
  expect(scoreTinyWholeAssignment(problem, assignments, selectedFacilities)).toBe(optimum);
  expect(read(output.objective)).toEqual([optimum]);
}

it.each([0, 44, 45])(
  'separates a search budget of %s from proved joint integer infeasibility',
  async maximumIterations => {
    const {harness, props, output} = await createFixture(INTEGER_INFEASIBLE);
    const read = await harness.run(
      new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations}})
    );
    // Each of the three sets can transport six units, but can pack only two whole rows.
    // Its DFS takes 15 steps, including the move to the next set or the exhaustion check.
    const proved = Number(maximumIterations === 45);
    expect(read(output.objective)).toEqual([enumerateTinyPMedian(INTEGER_INFEASIBLE)]);
    expect(enumerateTinyWholeAssignments(INTEGER_INFEASIBLE)).toBe(Infinity);
    expectMissingWitness(read, output.unsplit, INTEGER_INFEASIBLE);
    expect(readStatus(read, output.unsplit.search.status)).toEqual({
      complete: proved,
      converged: proved,
      iterationCount: maximumIterations,
      iterationLimitReached: 1 - proved,
      approximation: 0
    });
  }
);

it('finds the only reachable pair at the end of the four-facility search', async () => {
  const problem = {
    demand: [1, 1],
    capacities: [1, 1, 1, 1],
    costs: [MISSING, MISSING, 2, MISSING, MISSING, MISSING, MISSING, 3],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem);
  const read = await harness.run(new GPUCapacitatedPMedian({...props, unsplitSearch: {}}));
  // The one fractional round prefers {0,1} on a capacity tie. The first five sets take
  // 3, 6, 6, 3 and 3 steps respectively. The sixth finds the only witness in three steps.
  expect(read(output.status.iterationCount)).toEqual([1]);
  expect(read(output.objective)).toEqual([MISSING]);
  expect(read(output.lowerBound)).toEqual([5]);
  expectOptimalWitness(read, output.unsplit, problem);
  expect(read(output.unsplit.search.assignments)).toEqual([2, 3]);
  expect(read(output.unsplit.search.selectedFacilities)).toEqual([0, 0, 1, 1]);
  expect(readStatus(read, output.unsplit.search.status)).toEqual({
    complete: 1,
    converged: 1,
    iterationCount: 24,
    iterationLimitReached: 0,
    approximation: 0
  });
});

it('backtracks off a cheap dead end and skips zero demand and a closed facility', async () => {
  const {harness, props, output} = await createFixture(BACKTRACK_PROBLEM, [0, 1000, 0]);
  const read = await harness.run(
    new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations: 6}})
  );
  expectOptimalWitness(read, output.unsplit, BACKTRACK_PROBLEM);
  expect(read(output.unsplit.search.assignments)).toEqual([2, MISSING, 0]);
  expect(read(output.unsplit.search.selectedFacilities)).toEqual([1, 0, 1]);
  expect(read(output.unsplit.optimalityGap)).toEqual([0]);
  expect(readStatus(read, output.unsplit.search.status)).toEqual({
    complete: 1,
    converged: 1,
    iterationCount: 6,
    iterationLimitReached: 0,
    approximation: 0
  });
});

it.each([3, 6])(
  'publishes a whole incumbent and its integrality gap after %s steps',
  async maximumIterations => {
    const {harness, props, output} = await createFixture(POSITIVE_GAP_PROBLEM);
    const read = await harness.run(
      new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations}})
    );
    const proved = Number(maximumIterations === 6);
    const fractionalOptimum = enumerateTinyPMedian(POSITIVE_GAP_PROBLEM);
    expect(read(output.objective)).toEqual([fractionalOptimum]);
    expect(read(output.lowerBound)).toEqual([fractionalOptimum]);
    expectOptimalWitness(read, output.unsplit, POSITIVE_GAP_PROBLEM);
    expect(read(output.unsplit.optimalityGap)).toEqual([10 - fractionalOptimum]);
    expect(readStatus(read, output.unsplit.search.status)).toEqual({
      complete: proved,
      converged: proved,
      iterationCount: maximumIterations,
      iterationLimitReached: 1 - proved,
      approximation: 1 - proved
    });
  }
);

it.each([
  {maximumIterations: 3, assignments: [0, 1], objective: 10, complete: 0},
  {maximumIterations: 6, assignments: [1, 0], objective: 0, complete: 1}
])(
  'improves the first generated witness when the budget is $maximumIterations steps',
  async ({maximumIterations, assignments, objective, complete}) => {
    const problem = {
      demand: [1, 1],
      capacities: [1, 1],
      costs: [5, 0, 0, 5],
      selectCount: 2
    };
    const {harness, props, output} = await createFixture(problem);
    const read = await harness.run(
      new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations}})
    );
    const selectedFacilities = read(output.unsplit.search.selectedFacilities);
    const actualAssignments = read(output.unsplit.search.assignments);
    expect(enumerateTinyWholeAssignments(problem)).toBe(0);
    expect(actualAssignments).toEqual(assignments);
    expect(selectedFacilities).toEqual([1, 1]);
    expect(scoreTinyWholeAssignment(problem, actualAssignments, selectedFacilities)).toBe(
      objective
    );
    expect(read(output.unsplit.objective)).toEqual([objective]);
    expect(readStatus(read, output.unsplit.search.status)).toEqual({
      complete,
      converged: complete,
      iterationCount: maximumIterations,
      iterationLimitReached: 1 - complete,
      approximation: 1 - complete
    });
  }
);

it('finds a different facility set while preserving the fractional optimum and tie order', async () => {
  const {harness, props, output} = await createFixture(OTHER_FACILITY_SET);
  const read = await harness.run(new GPUCapacitatedPMedian({...props, unsplitSearch: {}}));
  expectOptimalWitness(read, output.unsplit, OTHER_FACILITY_SET);
  expect(read(output.unsplit.search.assignments)).toEqual([0, 2, 2]);
  expect(read(output.unsplit.search.selectedFacilities)).toEqual([1, 0, 1]);
  expect(read(output.unsplit.search.status.complete)).toEqual([1]);
  expect(read(output.selectedFacilities)).toEqual([1, 1, 0]);
  expect(read(output.allocation)).toEqual([1, 2, 0, 2, 0, 0, 0, 1, 0]);
  expect(read(output.objective)).toEqual([0]);
});

it('improves the supplied assignment without changing the legacy fractional incumbent or gap', async () => {
  const seed = [1, 1];
  const baseline = await createFixture(JOINT_PROBLEM, seed);
  const legacyOutput = createPMedianOutput(baseline.harness.output, 2, 3, true);
  const legacyRead = await baseline.harness.run(new GPUCapacitatedPMedian({
    ...baseline.props,
    output: legacyOutput
  }));
  const {harness, props, output} = await createFixture(JOINT_PROBLEM, seed);
  const read = await harness.run(new GPUCapacitatedPMedian({...props, unsplitSearch: {}}));
  expect(readFractional(read, output)).toEqual(readFractional(legacyRead, legacyOutput));
  expect(read(output.objective)).toEqual([8]);
  expect(read(output.optimalityGap)).toEqual([8]);
  expectOptimalWitness(read, output.unsplit, JOINT_PROBLEM);
  expect(read(output.unsplit.search.assignments)).toEqual([2, 2]);
  expect(read(output.unsplit.search.status.complete)).toEqual([1]);
  expect(legacyRead(legacyOutput.unsplit!.objective)).toEqual([8]);
});

it('keeps a verified tied incumbent and its padding with zero search steps', async () => {
  const problem = {
    demand: [1, 0],
    capacities: [1, 1, 1],
    costs: [1, 1, 1, MISSING, MISSING, MISSING],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem, [2, 2000]);
  const read = await harness.run(
    new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations: 0}})
  );
  expectOptimalWitness(read, output.unsplit, problem);
  expect(read(output.unsplit.search.assignments)).toEqual([2, MISSING]);
  expect(read(output.unsplit.search.selectedFacilities)).toEqual([1, 0, 1]);
  expect(read(output.selectedFacilities)).toEqual([1, 0, 1]);
  expect(readStatus(read, output.unsplit.search.status)).toEqual({
    complete: 1,
    converged: 1,
    iterationCount: 0,
    iterationLimitReached: 0,
    approximation: 0
  });
});

it.each([3, 12])(
  'preserves a supplied witness across a competing tie with a budget of %s steps',
  async maximumIterations => {
    const problem = {
      demand: [3, 1],
      capacities: [2, 3, 3],
      costs: [1, 3, 3, 1, 2, 2],
      selectCount: 3
    };
    const {harness, props, output} = await createFixture(problem, [2, 0]);
    const read = await harness.run(
      new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations}})
    );
    // Step three visits [1,0]. At that point the DFS has yet to revisit the supplied [2,0].
    const complete = Number(maximumIterations === 12);
    expect(scoreTinyWholeAssignment(problem, [1, 0])).toBe(10);
    expect(read(output.lowerBound)).toEqual([7]);
    expectOptimalWitness(read, output.unsplit, problem);
    expect(read(output.unsplit.search.assignments)).toEqual([2, 0]);
    expect(read(output.unsplit.optimalityGap)).toEqual([3]);
    expect(readStatus(read, output.unsplit.search.status)).toEqual({
      complete,
      converged: complete,
      iterationCount: maximumIterations,
      iterationLimitReached: 1 - complete,
      approximation: 1 - complete
    });
  }
);

it('constructs an empty whole assignment with exactly the required facility count', async () => {
  const problem = {
    demand: [0],
    capacities: [0, 0, 0],
    costs: [MISSING, MISSING, MISSING],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem);
  const read = await harness.run(
    new GPUCapacitatedPMedian({...props, unsplitSearch: {maximumIterations: 1}})
  );
  expectOptimalWitness(read, output.unsplit, problem);
  expect(read(output.unsplit.search.assignments)).toEqual([MISSING]);
  expect(read(output.unsplit.search.selectedFacilities)).toEqual([1, 1, 0]);
  expect(read(output.unsplit.search.status.complete)).toEqual([1]);
});

it('proves an exact encoded objective even when transportation returns only a lower bound', async () => {
  const problem = {
    demand: [32767],
    capacities: [MISSING, 0],
    costs: [32767, MISSING],
    selectCount: 1,
    fixedFacilities: [1, 0]
  };
  const {harness, props, output} = await createFixture(problem);
  const read = await harness.run(
    new GPUCapacitatedPMedian({
      ...props,
      transport: {maximumIterations: 0},
      unsplitSearch: {maximumIterations: 1}
    })
  );
  expect(read(output.objective)).toEqual([MISSING]);
  expect(read(output.lowerBound)).toEqual([32767 * 32767]);
  expect(read(output.status.iterationLimitReached)).toEqual([1]);
  expectOptimalWitness(read, output.unsplit, problem);
  expect(read(output.unsplit.search.assignments)).toEqual([0]);
  expect(read(output.unsplit.optimalityGap)).toEqual([0]);
  expect(read(output.unsplit.search.status.complete)).toEqual([1]);
});

it('rewrites every status word when replay loses a budget-limited witness or proof', async () => {
  const problem = POSITIVE_GAP_PROBLEM;
  const optimalProblem = {...problem, capacities: [3, 3], costs: [1, 3, 3, 1]};
  const invalidProblem = {...optimalProblem, costs: [32768, 3, 3, 1]};
  const infeasibleProblem = {...problem, capacities: [2, 2]};
  const budgetLimitedStatus = {
    complete: 0,
    converged: 0,
    iterationCount: 3,
    iterationLimitReached: 1,
    approximation: 1
  };
  const provedStatus = {
    complete: 1,
    converged: 1,
    iterationCount: 3,
    iterationLimitReached: 0,
    approximation: 0
  };
  const suppressedStatus = {
    complete: 0,
    converged: 0,
    iterationCount: 0,
    iterationLimitReached: 0,
    approximation: 0
  };
  const encodings = [
    {problem, objective: 10, status: budgetLimitedStatus},
    {problem, objective: MISSING, status: suppressedStatus, inputIncomplete: 1},
    {problem: optimalProblem, objective: 4, status: provedStatus},
    {problem: invalidProblem, objective: MISSING, status: suppressedStatus, invalidCount: 1},
    {problem: infeasibleProblem, objective: MISSING, status: provedStatus},
    {problem: infeasibleProblem, objective: MISSING, status: suppressedStatus, inputIncomplete: 1},
    {problem: optimalProblem, objective: 4, status: provedStatus}
  ];
  const {harness, props, output} = await createFixture(problem);
  const costsComplete = harness.input('uint32', Uint32Array.of(1));
  const contributor = new GPUCapacitatedPMedian({
    ...props,
    costsComplete,
    unsplitSearch: {maximumIterations: 3}
  });
  const checkEncoding = (read: Read, index: number) => {
    const expected = encodings[index];
    expect(readStatus(read, output.unsplit.search.status), 'encoding ' + index).toEqual(
      expected.status
    );
    expect(read(output.status.inputIncomplete)).toEqual([expected.inputIncomplete ?? 0]);
    expect(read(output.status.invalidCount)).toEqual([expected.invalidCount ?? 0]);
    expect(read(output.unsplit.objective)).toEqual([expected.objective]);
    if (expected.objective === MISSING) {
      expectMissingWitness(read, output.unsplit, expected.problem);
    } else {
      expectOptimalWitness(read, output.unsplit, expected.problem);
    }
  };
  expect(enumerateTinyWholeAssignments(infeasibleProblem)).toBe(Infinity);
  const read = await harness.run(
    contributor,
    (readEncoding, index) => {
      checkEncoding(readEncoding, index);
      const next = encodings[index + 1];
      harness.rewrite(props.capacities, Uint32Array.from(next.problem.capacities));
      harness.rewrite(props.costs, Uint32Array.from(next.problem.costs));
      harness.rewrite(costsComplete, Uint32Array.of(next.inputIncomplete ? 0 : 1));
    },
    encodings.length
  );
  checkEncoding(read, encodings.length - 1);
});
