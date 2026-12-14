// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUCapacitatedPMedian} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/gpu-capacitated-p-median';
import {GPU_CAPACITATED_P_MEDIAN_MISSING as MISSING} from '../../../../src/gpu-network/network-optimization/capacitated-p-median/capacitated-p-median-parameters';
import {requireTestDevice} from '../../../utils/require-test-device';
import {createOptimizationHarness} from '../optimization-test-harness';
import {
  CAPACITY_BOUND_PROBLEM,
  enumerateTinyPMedian,
  enumerateTinyPMedianDual,
  JOINT_PROBLEM,
  REROUTE_PROBLEM,
  SPLIT_PROBLEM,
  type TinyPMedianProblem
} from './capacitated-p-median-oracle';
import {createPMedianOutput} from './capacitated-p-median.test-utils';

async function createFixture(problem: TinyPMedianProblem, unsplitAssignments?: number[]) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = createOptimizationHarness(device);
  const input = (values: number[]) => harness.input('uint32', Uint32Array.from(values));
  const output = createPMedianOutput(
    harness.output,
    problem.demand.length,
    problem.capacities.length,
    unsplitAssignments !== undefined
  );
  const props = {
    demand: input(problem.demand),
    capacities: input(problem.capacities),
    costs: input(problem.costs),
    selectCount: problem.selectCount,
    fixedFacilities: problem.fixedFacilities && input(problem.fixedFacilities),
    unsplitAssignments: unsplitAssignments && input(unsplitAssignments),
    output
  };
  return {harness, props, output};
}

function readStatus(
  read: (view: GraphDataView) => number[],
  status: ReturnType<typeof createPMedianOutput>['status']
) {
  return Object.fromEntries(Object.entries(status).map(([name, view]) => [name, read(view)[0]]));
}

it('solves a fixed transportation LP by splitting one row and excluding a closed cheaper site', async () => {
  const {harness, props, output} = await createFixture(SPLIT_PROBLEM, [0, 2]);
  const result = await harness.run(new GPUCapacitatedPMedian(props));
  expect(result(output.selectedFacilities)).toEqual([1, 0, 1]);
  expect(result(output.allocation)).toEqual([2, 0, 1, 0, 0, 1]);
  expect(result(output.objective)).toEqual([enumerateTinyPMedian(SPLIT_PROBLEM)]);
  expect(result(output.lowerBound)).toEqual([6]);
  expect(result(output.optimalityGap)).toEqual([0]);
  expect(result(output.unsplit!.objective)).toEqual([MISSING]);
  expect(result(output.unsplit!.optimalityGap)).toEqual([MISSING]);
  expect(readStatus(result, output.status)).toEqual({
    complete: 1,
    invalidCount: 0,
    iterationCount: 1,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 0,
    inputIncomplete: 0
  });
});

it('keeps a separate certified gap for an unsplit incumbent on the same fixed sites', async () => {
  const problem = {
    demand: [3, 1],
    capacities: [2, 3],
    costs: [1, 3, 1, 2],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem, [1, 0]);
  const result = await harness.run(new GPUCapacitatedPMedian(props));
  const splitOptimum = enumerateTinyPMedian(problem);
  const unsplitOptimum = enumerateTinyPMedian(problem, 'unsplit');
  expect(splitOptimum).toBe(7);
  expect(unsplitOptimum).toBe(10);
  expect(result(output.allocation)).toEqual([2, 1, 0, 1]);
  expect(result(output.objective)).toEqual([splitOptimum]);
  expect(result(output.lowerBound)).toEqual([splitOptimum]);
  expect(result(output.optimalityGap)).toEqual([0]);
  expect(result(output.unsplit!.objective)).toEqual([unsplitOptimum]);
  expect(result(output.unsplit!.optimalityGap)).toEqual([unsplitOptimum - splitOptimum]);
});

it.each([
  1, 4
])('publishes the incumbent and tightens the joint bound within %s allowed rounds', async maximumIterations => {
  const {harness, props, output} = await createFixture(JOINT_PROBLEM, [1, 1]);
  const result = await harness.run(new GPUCapacitatedPMedian({...props, maximumIterations}));
  const stopsEarly = maximumIterations === 1;
  const optimum = enumerateTinyPMedian(JOINT_PROBLEM);
  const bound = enumerateTinyPMedianDual(JOINT_PROBLEM, stopsEarly ? [0, 0] : [10, 10]);
  expect(optimum).toBe(7);
  expect(result(output.lowerBound)).toEqual([bound]);
  expect(bound).toBeLessThanOrEqual(optimum);
  expect(result(output.objective)).toEqual([stopsEarly ? 8 : optimum]);
  expect(result(output.selectedFacilities)).toEqual(stopsEarly ? [0, 1, 0] : [0, 0, 1]);
  expect(result(output.allocation)).toEqual(stopsEarly ? [0, 1, 0, 0, 1, 0] : [0, 0, 1, 0, 0, 1]);
  expect(result(output.optimalityGap)).toEqual([stopsEarly ? 8 : 0]);
  expect(result(output.unsplit!.objective)).toEqual([8]);
  expect(result(output.unsplit!.optimalityGap)).toEqual([8 - bound]);
  expect(readStatus(result, output.status)).toEqual({
    complete: Number(!stopsEarly),
    invalidCount: 0,
    iterationCount: stopsEarly ? 1 : 2,
    converged: Number(!stopsEarly),
    iterationLimitReached: Number(stopsEarly),
    approximation: Number(stopsEarly),
    inputIncomplete: 0
  });
});

it('publishes the demand-balanced relaxed optimum with zero transport augmentations', async () => {
  const problem = {demand: [1], capacities: [1, 1], costs: [0, 1], selectCount: 1};
  const {harness, props, output} = await createFixture(problem);
  const result = await harness.run(
    new GPUCapacitatedPMedian({
      ...props,
      maximumIterations: 3,
      transport: {maximumIterations: 0}
    })
  );
  expect(result(output.allocation)).toEqual([1, 0]);
  expect(result(output.selectedFacilities)).toEqual([1, 0]);
  expect(result(output.objective)).toEqual([enumerateTinyPMedian(problem)]);
  expect(result(output.lowerBound)).toEqual([enumerateTinyPMedianDual(problem, [2])]);
  expect(result(output.optimalityGap)).toEqual([0]);
  expect(readStatus(result, output.status)).toEqual({
    complete: 1,
    invalidCount: 0,
    iterationCount: 2,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 0,
    inputIncomplete: 0
  });
});

it.each([
  {facility: 0, objective: 2, gap: 1, flags: [1, 1, 0], allocation: [1, 0, 0]},
  {facility: 2, objective: 1, gap: 0, flags: [1, 0, 1], allocation: [0, 0, 1]}
])('uses the verified unsplit assignment to facility $facility as a fractional incumbent', async ({
  facility,
  objective,
  gap,
  flags,
  allocation
}) => {
  const problem = {demand: [1], capacities: [1, 1, 1], costs: [2, 5, 1], selectCount: 2};
  const {harness, props, output} = await createFixture(problem, [facility]);
  const result = await harness.run(
    new GPUCapacitatedPMedian({
      ...props,
      maximumIterations: 1,
      transport: {maximumIterations: 0}
    })
  );
  expect(result(output.allocation)).toEqual(allocation);
  expect(result(output.selectedFacilities)).toEqual(flags);
  expect(result(output.objective)).toEqual([objective]);
  expect(result(output.lowerBound)).toEqual([enumerateTinyPMedian(problem)]);
  expect(result(output.optimalityGap)).toEqual([gap]);
  expect(result(output.unsplit!.objective)).toEqual([objective]);
  expect(result(output.unsplit!.optimalityGap)).toEqual([gap]);
  expect(result(output.status.complete)).toEqual([Number(gap === 0)]);
  expect(result(output.status.iterationCount)).toEqual([1]);
  expect(result(output.status.iterationLimitReached)).toEqual([Number(gap !== 0)]);
});

it('retains the strongest dual value when the latest bound drops to zero', async () => {
  const problem = {
    demand: [1, 1],
    capacities: [2, 2, 2],
    costs: [1, 1, 11, 9, 10, 1],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem);
  const result = await harness.run(new GPUCapacitatedPMedian({...props, maximumIterations: 2}));
  const firstBound = enumerateTinyPMedianDual(problem, [1, 1]);
  const lastBound = enumerateTinyPMedianDual(problem, [13, 13]);
  expect(firstBound).toBe(2);
  expect(lastBound).toBe(0);
  expect(result(output.lowerBound)).toEqual([firstBound]);
  expect(result(output.objective)).toEqual([10]);
  expect(result(output.optimalityGap)).toEqual([8]);
  expect(result(output.status.iterationCount)).toEqual([2]);
  expect(result(output.status.iterationLimitReached)).toEqual([1]);
});

it('retains facility capacities and the p constraint in the joint dual', async () => {
  const {harness, props, output} = await createFixture(CAPACITY_BOUND_PROBLEM);
  const result = await harness.run(new GPUCapacitatedPMedian({...props, maximumIterations: 2}));
  expect(result(output.lowerBound)).toEqual([
    enumerateTinyPMedianDual(CAPACITY_BOUND_PROBLEM, [6, 6])
  ]);
  expect(result(output.objective)).toEqual([enumerateTinyPMedian(CAPACITY_BOUND_PROBLEM)]);
  expect(result(output.allocation)).toEqual([0, 2, 0, 2, 0, 0]);
  expect(result(output.selectedFacilities)).toEqual([1, 1, 0]);
  expect(result(output.optimalityGap)).toEqual([0]);
  expect(result(output.status.complete)).toEqual([1]);
});

it('keeps an earlier feasible incumbent when the best relaxed facility is infeasible', async () => {
  const problem = {
    demand: [1, 1],
    capacities: [2, 1, 1],
    costs: [8, 0, 10, 8, 10, 0],
    selectCount: 1
  };
  const {harness, props, output} = await createFixture(problem);
  const result = await harness.run(new GPUCapacitatedPMedian({...props, maximumIterations: 2}));
  // At [11, 11], either small facility saves 11 in the relaxation. Neither can serve both rows.
  expect(result(output.lowerBound)).toEqual([enumerateTinyPMedianDual(problem, [11, 11])]);
  expect(result(output.objective)).toEqual([enumerateTinyPMedian(problem)]);
  expect(result(output.selectedFacilities)).toEqual([1, 0, 0]);
  expect(result(output.allocation)).toEqual([1, 0, 0, 1, 0, 0]);
  expect(result(output.optimalityGap)).toEqual([5]);
  expect(result(output.status.iterationLimitReached)).toEqual([1]);
});

it('subtracts the subgradient for overserved rows and eventually changes the facility set', async () => {
  const problem = {
    demand: [1, 1],
    capacities: [2, 2, 2],
    costs: [0, 0, 10, 8, 9, 0],
    selectCount: 2
  };
  const {harness, props, output} = await createFixture(problem);
  const result = await harness.run(new GPUCapacitatedPMedian({...props, maximumIterations: 6}));
  // Prices move [0,0] -> [11,11] -> [6,6] -> [3,9]. Both rows are overserved at [11,11].
  expect(result(output.status.iterationCount)).toEqual([4]);
  expect(result(output.status.complete)).toEqual([1]);
  expect(result(output.selectedFacilities)).toEqual([1, 0, 1]);
  expect(result(output.allocation)).toEqual([1, 0, 0, 0, 0, 1]);
  expect(result(output.objective)).toEqual([enumerateTinyPMedian(problem)]);
  expect(result(output.lowerBound)).toEqual([enumerateTinyPMedianDual(problem, [3, 9])]);
});

it.each([
  0, 1, 2
])('uses reverse residual arcs and separates an inner budget of %s from infeasibility', async maximumIterations => {
  const {harness, props, output} = await createFixture(REROUTE_PROBLEM);
  const result = await harness.run(
    new GPUCapacitatedPMedian({...props, transport: {maximumIterations}})
  );
  const served = maximumIterations === 2;
  expect(result(output.allocation)).toEqual(served ? [0, 2, 2, 0] : [0, 0, 0, 0]);
  expect(result(output.objective)).toEqual([
    served ? enumerateTinyPMedian(REROUTE_PROBLEM) : MISSING
  ]);
  expect(result(output.lowerBound)).toEqual([served ? 4 : 0]);
  expect(result(output.optimalityGap)).toEqual([served ? 0 : MISSING]);
  expect(result(output.status.complete)).toEqual([Number(served)]);
  expect(result(output.status.iterationLimitReached)).toEqual([Number(!served)]);
  expect(result(output.status.invalidCount)).toEqual([0]);
});

it('certifies an infeasible fixed LP without publishing a partial plan', async () => {
  const problem = {...REROUTE_PROBLEM, capacities: [1, 2]};
  expect(enumerateTinyPMedian(problem)).toBe(Infinity);
  const {harness, props, output} = await createFixture(problem);
  const result = await harness.run(new GPUCapacitatedPMedian(props));
  expect(result(output.allocation)).toEqual([0, 0, 0, 0]);
  expect(result(output.selectedFacilities)).toEqual([0, 0]);
  expect(result(output.objective)).toEqual([MISSING]);
  expect(result(output.optimalityGap)).toEqual([MISSING]);
  expect(result(output.status.complete)).toEqual([1]);
  expect(result(output.status.converged)).toEqual([1]);
  expect(result(output.status.iterationLimitReached)).toEqual([0]);
});

it('keeps objective quanta exact beyond float32 integer precision', async () => {
  const {harness, props, output} = await createFixture({
    demand: [32767],
    capacities: [0xffffffff, 0],
    costs: [32767, MISSING],
    selectCount: 1,
    fixedFacilities: [1, 0]
  });
  const result = await harness.run(new GPUCapacitatedPMedian(props));
  expect(result(output.allocation)).toEqual([32767, 0]);
  expect(result(output.objective)).toEqual([32767 * 32767]);
  expect(result(output.lowerBound)).toEqual([32767 * 32767]);
  expect(result(output.optimalityGap)).toEqual([0]);
});

it('clears evidence on both incomplete cost routes and invalid input, then recovers on replay', async () => {
  const problem = {...SPLIT_PROBLEM, capacities: [2, 50, 3]};
  const {harness, props, output} = await createFixture(problem, [2, 0]);
  const costsComplete = harness.input('uint32', Uint32Array.of(1));
  const costLimit = harness.input('float32', Float32Array.of(Infinity));
  const contributor = new GPUCapacitatedPMedian({...props, costsComplete, costLimit});
  const stages = [
    {
      kind: 'valid',
      advance: () => harness.rewrite(costsComplete, Uint32Array.of(0))
    },
    {
      kind: 'incomplete',
      advance: () => harness.rewrite(costsComplete, Uint32Array.of(1))
    },
    {
      kind: 'valid',
      advance: () => harness.rewrite(costLimit, Float32Array.of(10))
    },
    {
      kind: 'incomplete',
      advance() {
        harness.rewrite(costLimit, Float32Array.of(Infinity));
        harness.rewrite(props.costs, Uint32Array.of(32768, 0, 3, 7, 0, 1));
      }
    },
    {
      kind: 'invalid',
      advance() {
        harness.rewrite(props.costs, Uint32Array.from(problem.costs));
        harness.rewrite(props.demand, Uint32Array.of(32767, 1));
      }
    },
    {
      kind: 'invalid',
      advance() {
        harness.rewrite(props.demand, Uint32Array.of(3, 1));
        harness.rewrite(props.fixedFacilities!, Uint32Array.of(0, 0, 1));
      }
    },
    {
      kind: 'invalid',
      advance() {
        harness.rewrite(props.fixedFacilities!, Uint32Array.of(1, 0, 1));
        harness.rewrite(props.demand, Uint32Array.of(0, 0));
      }
    }
  ] as const;
  const result = await harness.run(
    contributor,
    (read, encoding) => {
      const stage = stages[encoding];
      if (stage.kind === 'valid') {
        expect(read(output.objective)).toEqual([6]);
        expect(read(output.status.complete)).toEqual([1]);
        expect(read(output.unsplit!.objective)).toEqual([16]);
        expect(read(output.unsplit!.optimalityGap)).toEqual([10]);
      } else {
        expect(read(output.selectedFacilities)).toEqual([0, 0, 0]);
        expect(read(output.allocation)).toEqual([0, 0, 0, 0, 0, 0]);
        for (const view of [
          output.objective,
          output.lowerBound,
          output.optimalityGap,
          output.unsplit!.objective,
          output.unsplit!.optimalityGap
        ]) {
          expect(read(view)).toEqual([MISSING]);
        }
        expect(readStatus(read, output.status)).toEqual({
          complete: 0,
          invalidCount: Number(stage.kind === 'invalid'),
          iterationCount: 0,
          converged: 0,
          iterationLimitReached: 0,
          approximation: 0,
          inputIncomplete: Number(stage.kind === 'incomplete')
        });
      }
      stage.advance();
    },
    stages.length + 1
  );
  expect(result(output.selectedFacilities)).toEqual([1, 0, 1]);
  expect(result(output.allocation)).toEqual([0, 0, 0, 0, 0, 0]);
  for (const view of [
    output.objective,
    output.lowerBound,
    output.optimalityGap,
    output.unsplit!.objective,
    output.unsplit!.optimalityGap
  ]) {
    expect(result(view)).toEqual([0]);
  }
  expect(readStatus(result, output.status)).toEqual({
    complete: 1,
    invalidCount: 0,
    iterationCount: 1,
    converged: 1,
    iterationLimitReached: 0,
    approximation: 0,
    inputIncomplete: 0
  });
});
