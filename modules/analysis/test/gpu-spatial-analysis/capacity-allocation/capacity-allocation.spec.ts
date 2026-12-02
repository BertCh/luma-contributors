// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUCapacityConstrainedAllocation,
  getGPUCapacityConstrainedAllocationParameterValues,
  type GPUCapacityConstrainedAllocationOutput
} from '../../../src/gpu-spatial-analysis/capacity-allocation';
import {submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {AnalysisRig} from '../catchment-accessibility/rig';
import {
  CANCELLING_POWER_COST_FIXTURE,
  evaluatePowerDiagram,
  INDIVISIBLE_FIXTURE,
  OUTLYING_PERPENDICULAR_FIXTURE,
  QUANTILE_FIXTURE,
  solveCapacityAllocationOnCPU,
  SYMMETRIC_FIXTURE,
  WEIGHTED_FIXTURE,
  type AllocationFixture
} from './capacity-allocation-oracle';

function createFixture(rig: AnalysisRig, fixture: AllocationFixture) {
  const output: GPUCapacityConstrainedAllocationOutput = {
    facilityIds: rig.output('uint32', fixture.demandPositions.length),
    achievedMass: rig.output('float32', fixture.facilityPositions.length),
    weights: rig.output('float32', fixture.facilityPositions.length),
    maximumRelativeCapacityError: rig.output('float32', 1),
    status: {
      iterationCount: rig.output('uint32', 1),
      converged: rig.output('uint32', 1),
      iterationLimitReached: rig.output('uint32', 1),
      approximation: rig.output('uint32', 1),
      validity: rig.output('uint32', 1)
    }
  };
  return {
    demandPositions: rig.input(
      Float32Array.from(fixture.demandPositions.flat()),
      'float32x2',
      fixture.demandPositions.length
    ),
    demandMass: rig.input(Float32Array.from(fixture.demandMass), 'float32'),
    facilityPositions: rig.input(
      Float32Array.from(fixture.facilityPositions.flat()),
      'float32x2',
      fixture.facilityPositions.length
    ),
    capacities: rig.input(Float32Array.from(fixture.capacities), 'float32'),
    maximumIterations: fixture.maximumIterations,
    output
  };
}

async function expectValidSolution(
  rig: AnalysisRig,
  output: GPUCapacityConstrainedAllocationOutput,
  fixture: AllocationFixture
) {
  const expected = solveCapacityAllocationOnCPU(fixture);
  const {status} = output;
  expect(await rig.readUint(status.validity)).toEqual([1]);
  expect(await rig.readUint(status.approximation)).toEqual([1]);
  expect(await rig.readUint(status.iterationCount)).toEqual([expected.iterationCount]);
  expect(await rig.readUint(status.converged)).toEqual([expected.converged]);
  expect(await rig.readUint(status.iterationLimitReached)).toEqual([
    expected.iterationLimitReached
  ]);
  const [maximumError] = await rig.readFloat(output.maximumRelativeCapacityError);
  expect(maximumError).toBeCloseTo(expected.maximumRelativeCapacityError, 6);
  const actualIds = await rig.readUint(output.facilityIds);
  const actualMass = await rig.readFloat(output.achievedMass);
  const actualWeights = await rig.readFloat(output.weights);
  expect(actualIds).toEqual(expected.facilityIds);
  expect(actualMass).toEqual(expected.achievedMass);
  for (const [facility, weight] of expected.weights.entries()) {
    if (weight === -Infinity) {
      expect(actualWeights[facility]).toBe(-Infinity);
    } else {
      expect(actualWeights[facility]).toBeCloseTo(weight, 5);
    }
  }
  // Independently reconstruct the assignment from the published weights, including at exhaustion.
  expect(evaluatePowerDiagram(fixture, actualWeights)).toEqual({
    facilityIds: actualIds,
    achievedMass: actualMass
  });
}

async function expectInvalidSolution(
  rig: AnalysisRig,
  output: GPUCapacityConstrainedAllocationOutput
) {
  const {status} = output;
  expect(await rig.readUint(status.validity)).toEqual([0]);
  expect(await rig.readUint(status.approximation)).toEqual([0]);
  expect(await rig.readUint(status.iterationCount)).toEqual([0]);
  expect(await rig.readUint(status.converged)).toEqual([0]);
  expect(await rig.readUint(status.iterationLimitReached)).toEqual([0]);
  expect(await rig.readFloat(output.maximumRelativeCapacityError)).toEqual([Infinity]);
  expect(await rig.readUint(output.facilityIds)).toEqual(
    Array(output.facilityIds.length).fill(0xffffffff)
  );
  expect(await rig.readFloat(output.achievedMass)).toEqual(
    Array(output.achievedMass.length).fill(0)
  );
  expect((await rig.readFloat(output.weights)).every(Number.isNaN)).toBe(true);
}

const TIE_FIXTURE: AllocationFixture = {
  demandPositions: [
    [0, 0],
    [0, 1],
    [1, 1]
  ],
  demandMass: [1, 2, 3],
  facilityPositions: [
    [0, 0],
    [-1, 1],
    [1, 1]
  ],
  capacities: [0, 3, 3],
  stepSize: 4,
  relativeTolerance: 0,
  maximumIterations: 4
};
const MULTI_BLOCK_FIXTURE: AllocationFixture = {
  demandPositions: Array.from({length: 8194}, (_, point) => [0, point % 2 === 0 ? -1 : 1]),
  demandMass: Array.from({length: 8194}, (_, point) => (point % 2 === 0 ? 0.5 : 2)),
  facilityPositions: [
    [0, -1],
    [0, 1]
  ],
  capacities: [2048.5, 8194],
  stepSize: 4,
  relativeTolerance: 0,
  maximumIterations: 2
};

it.each([
  ['symmetric uniform density', SYMMETRIC_FIXTURE],
  ['unequal one-dimensional quantiles', QUANTILE_FIXTURE],
  ['three sites with weighted demand', WEIGHTED_FIXTURE],
  ['indivisible mass and a final update', INDIVISIBLE_FIXTURE],
  ['initial diagram with zero updates', {...QUANTILE_FIXTURE, maximumIterations: 0}],
  ['initial relative error exactly at tolerance', {...QUANTILE_FIXTURE, relativeTolerance: 1}],
  ['disabled closest site and ties', TIE_FIXTURE],
  ['multiple reduction blocks and a partial tile', MULTI_BLOCK_FIXTURE]
] as const)('agrees with the allocation oracle for %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    const props = createFixture(rig, fixture);
    const parameters = rig.input(
      getGPUCapacityConstrainedAllocationParameterValues(
        fixture.stepSize,
        fixture.relativeTolerance
      ),
      'float32'
    );
    rig.run(new GPUCapacityConstrainedAllocation({...props, parameters}));
    await expectValidSolution(rig, props.output, fixture);
  } finally {
    rig.destroy();
  }
});

it.each([
  [
    'nonfinite demand position',
    {
      ...QUANTILE_FIXTURE,
      demandPositions: [[Infinity, 0], ...QUANTILE_FIXTURE.demandPositions.slice(1)]
    }
  ],
  [
    'negative demand mass',
    {...QUANTILE_FIXTURE, demandMass: [-1, ...QUANTILE_FIXTURE.demandMass.slice(1)]}
  ],
  [
    'invalid facility location',
    {
      ...QUANTILE_FIXTURE,
      facilityPositions: [
        [NaN, 0],
        [7, 0]
      ]
    }
  ],
  ['negative capacity', {...QUANTILE_FIXTURE, capacities: [-1, 9]}],
  ['unbalanced totals', {...QUANTILE_FIXTURE, capacities: [2, 7]}],
  ['zero total capacity', {...QUANTILE_FIXTURE, capacities: [0, 0]}]
] satisfies [
  string,
  AllocationFixture
][])('publishes invalid output for %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    const props = createFixture(rig, fixture);
    const parameters = rig.input(
      getGPUCapacityConstrainedAllocationParameterValues(
        fixture.stepSize,
        fixture.relativeTolerance
      ),
      'float32'
    );
    rig.run(new GPUCapacityConstrainedAllocation({...props, parameters}));
    await expectInvalidSolution(rig, props.output);
  } finally {
    rig.destroy();
  }
});

it('replays the compiled graph after convergence, changed damping and invalid parameters', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  const fixture = {...QUANTILE_FIXTURE, maximumIterations: 3};
  const values = getGPUCapacityConstrainedAllocationParameterValues(fixture.stepSize, 0);
  const parameterBuffer = new GPUParameterBuffer(device, {
    id: 'allocation-parameters',
    format: 'float32',
    length: values.length,
    values
  });
  try {
    const props = createFixture(rig, fixture);
    rig.graph.add(
      new GPUCapacityConstrainedAllocation({
        ...props,
        parameters: parameterBuffer.importToGraph(rig.graph)
      })
    );
    const compiled = rig.graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      await expectValidSolution(rig, props.output, fixture);
      parameterBuffer.write(getGPUCapacityConstrainedAllocationParameterValues(2, 0));
      submitGraph(device, compiled, undefined);
      await expectValidSolution(rig, props.output, {...fixture, stepSize: 2});
      parameterBuffer.write(new Float32Array([NaN, 0]));
      submitGraph(device, compiled, undefined);
      await expectInvalidSolution(rig, props.output);
      parameterBuffer.write(values);
      submitGraph(device, compiled, undefined);
      await expectValidSolution(rig, props.output, fixture);
    } finally {
      compiled.destroy();
    }
  } finally {
    parameterBuffer.destroy();
    rig.destroy();
  }
});

const LARGE_EXACT_CAPACITY = 2 ** 26;
const BALANCE_BOUNDARY_MASS = 2 ** 24;
const LARGE_DAMPING_MASS = 2 ** 80;
const SMALL_DAMPING_MASS = 2 ** -80;
const SMALL_SITE_SEPARATION = 2 ** -40;
const TINY_CAPACITY = 3 * 2 ** -126;

type NumericalRegression = {
  name: string;
  fixture: AllocationFixture;
  expected: {
    facilityIds: number[];
    achievedMass: number[];
    iterationCount: number;
    converged: number;
    iterationLimitReached: number;
    maximumRelativeCapacityErrorBits: number;
  };
  checkWeights?: (weights: number[]) => void;
};

const roundedMassFixture: AllocationFixture = {
  demandPositions: [
    [0, 0],
    [0, 0],
    [2, 0],
    [2, 0]
  ],
  demandMass: [LARGE_EXACT_CAPACITY, 1, LARGE_EXACT_CAPACITY - 4, 3],
  facilityPositions: [
    [0, 0],
    [2, 0]
  ],
  capacities: [LARGE_EXACT_CAPACITY, LARGE_EXACT_CAPACITY],
  stepSize: 1,
  relativeTolerance: 0,
  maximumIterations: 0
};
const roundedMassExpected = {
  facilityIds: [0, 0, 1, 1],
  achievedMass: [LARGE_EXACT_CAPACITY, LARGE_EXACT_CAPACITY],
  iterationCount: 0,
  converged: 0,
  iterationLimitReached: 1,
  maximumRelativeCapacityErrorBits: 0x32800000 // 2^-26
};

const NUMERICAL_REGRESSIONS: NumericalRegression[] = [
  {
    name: 'checks exact residuals even when both published masses round to their targets',
    fixture: roundedMassFixture,
    expected: roundedMassExpected
  },
  {
    name: 'accepts an exact nonzero tolerance inclusively',
    fixture: {...roundedMassFixture, relativeTolerance: 2 ** -26},
    expected: {...roundedMassExpected, converged: 1, iterationLimitReached: 0}
  },
  {
    name: 'rejects the preceding representable tolerance',
    fixture: {...roundedMassFixture, relativeTolerance: 2 ** -26 - 2 ** -50},
    expected: roundedMassExpected
  },
  {
    name: 'preserves the perpendicular site separation far from both sites',
    fixture: OUTLYING_PERPENDICULAR_FIXTURE,
    expected: {
      facilityIds: [0, 1],
      achievedMass: [1, 1],
      iterationCount: 0,
      converged: 1,
      iterationLimitReached: 0,
      maximumRelativeCapacityErrorBits: 0
    }
  },
  {
    name: 'resolves opposite power-cost signs after a squared distance cancels its weight',
    fixture: CANCELLING_POWER_COST_FIXTURE,
    expected: {
      facilityIds: [0, 1],
      achievedMass: [1, 1],
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      maximumRelativeCapacityErrorBits: 0
    },
    checkWeights(weights) {
      expect(weights).toEqual([0, 2 ** 60]);
    }
  },
  {
    name: 'keeps the valid input balance when a midpoint changes facility',
    fixture: {
      demandPositions: [
        [0, 0],
        [1, 0],
        [2, 0]
      ],
      demandMass: [BALANCE_BOUNDARY_MASS, 0.75, 0.75],
      facilityPositions: [
        [0, 0],
        [2, 0]
      ],
      capacities: [BALANCE_BOUNDARY_MASS - 338, 4],
      stepSize: 1,
      relativeTolerance: 0,
      maximumIterations: 1
    },
    expected: {
      facilityIds: [0, 1, 1],
      achievedMass: [BALANCE_BOUNDARY_MASS, 1.5],
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1,
      maximumRelativeCapacityErrorBits: 0x3f200000 // 0.625
    }
  },
  {
    name: 'preserves small updates when the normalized deficit would underflow',
    fixture: {
      demandPositions: [
        [2, 0],
        [0, 0],
        [SMALL_SITE_SEPARATION / 2, 0]
      ],
      demandMass: [LARGE_DAMPING_MASS, SMALL_DAMPING_MASS, SMALL_DAMPING_MASS],
      facilityPositions: [
        [2, 0],
        [0, 0],
        [SMALL_SITE_SEPARATION, 0]
      ],
      capacities: [LARGE_DAMPING_MASS, SMALL_DAMPING_MASS, SMALL_DAMPING_MASS],
      stepSize: LARGE_DAMPING_MASS / 4,
      relativeTolerance: 0,
      maximumIterations: 1
    },
    expected: {
      facilityIds: [0, 1, 2],
      achievedMass: [LARGE_DAMPING_MASS, SMALL_DAMPING_MASS, SMALL_DAMPING_MASS],
      iterationCount: 1,
      converged: 1,
      iterationLimitReached: 0,
      maximumRelativeCapacityErrorBits: 0
    },
    checkWeights(weights) {
      expect(weights[0]).toBe(0);
      expect(weights[1] / SMALL_DAMPING_MASS).toBeCloseTo(-0.25, 6);
      expect(weights[2] / SMALL_DAMPING_MASS).toBeCloseTo(0.25, 6);
    }
  },
  {
    name: 'rounds the exact residual ratio to the largest finite float32',
    fixture: {
      demandPositions: [
        [0, 0],
        [0, 0],
        [2, 0],
        [2, 0]
      ],
      demandMass: [12 - 2 ** -20, 9 * 2 ** -24, 7 * 2 ** -24, TINY_CAPACITY],
      facilityPositions: [
        [0, 0],
        [2, 0]
      ],
      capacities: [TINY_CAPACITY, 12],
      stepSize: 1,
      relativeTolerance: 0,
      maximumIterations: 0
    },
    expected: {
      facilityIds: [0, 0, 1, 1],
      achievedMass: [12, 7 * 2 ** -24],
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      maximumRelativeCapacityErrorBits: 0x7f7fffff
    }
  },
  ...[0, 2].map(bits => ({
    name: `rounds the halfway subnormal diagnostic to even bits ${bits}`,
    fixture: {
      ...roundedMassFixture,
      capacities: [2 ** 100, 2 ** 100],
      demandMass: [2 ** 100, (bits + 1) * 2 ** -50, 2 ** 100, 0]
    },
    expected: {
      ...roundedMassExpected,
      achievedMass: [2 ** 100, 2 ** 100],
      maximumRelativeCapacityErrorBits: bits
    }
  })),
  {
    name: 'publishes infinity for the overflowing ratio on valid balanced input',
    fixture: {
      demandPositions: [
        [0, 0],
        [2, 0]
      ],
      demandMass: [2 ** 100, 2 ** -126],
      facilityPositions: [
        [0, 0],
        [2, 0]
      ],
      capacities: [2 ** -126, 2 ** 100],
      stepSize: 1,
      relativeTolerance: 1,
      maximumIterations: 0
    },
    expected: {
      facilityIds: [0, 1],
      achievedMass: [2 ** 100, 2 ** -126],
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      maximumRelativeCapacityErrorBits: 0x7f800000 // Infinity
    }
  }
];

it.each(NUMERICAL_REGRESSIONS)('$name', async ({fixture, expected, checkWeights}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const rig = new AnalysisRig(device);
  try {
    const props = createFixture(rig, fixture);
    const parameters = rig.input(
      getGPUCapacityConstrainedAllocationParameterValues(
        fixture.stepSize,
        fixture.relativeTolerance
      ),
      'float32'
    );
    rig.run(new GPUCapacityConstrainedAllocation({...props, parameters}));
    const {output} = props;
    expect(await rig.readUint(output.status.validity)).toEqual([1]);
    expect(await rig.readUint(output.status.approximation)).toEqual([1]);
    expect(await rig.readUint(output.status.iterationCount)).toEqual([expected.iterationCount]);
    expect(await rig.readUint(output.status.converged)).toEqual([expected.converged]);
    expect(await rig.readUint(output.status.iterationLimitReached)).toEqual([
      expected.iterationLimitReached
    ]);
    expect(await rig.readUint(output.facilityIds)).toEqual(expected.facilityIds);
    expect(await rig.readFloat(output.achievedMass)).toEqual(expected.achievedMass);
    const [error] = await rig.readFloat(output.maximumRelativeCapacityError);
    const [errorBits] = new Uint32Array(Float32Array.of(error).buffer);
    expect(errorBits).toBe(expected.maximumRelativeCapacityErrorBits);
    if (checkWeights) checkWeights(await rig.readFloat(output.weights));
  } finally {
    rig.destroy();
  }
});
