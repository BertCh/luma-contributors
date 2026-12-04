// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {
  GPUVehicleRelocation,
  GPUVehicleRelocationCode,
  type GPUVehicleRelocationOutput
} from '../../../src/gpu-network/vehicle-relocation/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {createOracleContext} from '../adjacency-matrix/network-output-oracle-test-utils';
import {
  DIRECTED_FLEET,
  MISSING_MOVE,
  TIED_FLEET,
  enumerateRelocations,
  getExactFleetCost,
  getFleetLoads,
  getTourOffsets,
  getWideFleet,
  type FleetFixture
} from './vehicle-relocation-oracle';

type OracleContext = ReturnType<typeof createOracleContext>;

function createDestinations(
  context: OracleContext,
  fixture: FleetFixture
): GPUVehicleRelocationOutput {
  const {output} = context;
  const customerCount = fixture.demands.length;
  const vehicleCount = fixture.capacities.length;
  const candidateCount = customerCount * (customerCount + vehicleCount);
  return {
    customerRows: output('out-customers', 'uint32', customerCount),
    routeOffsets: output('out-offsets', 'uint32', vehicleCount + 1),
    routeLoads: output('out-loads', 'uint32', vehicleCount),
    cost: output('out-cost', 'float32'),
    selectedMove: output('out-move', 'uint32'),
    validity: output('out-validity', 'uint32'),
    candidateDelta: output('out-delta', 'float32', candidateCount),
    candidateValidity: output('out-candidate-validity', 'uint32', candidateCount),
    status: {complete: output('out-complete', 'uint32'), code: output('out-code', 'uint32')}
  };
}

function createFleetInputs({input}: OracleContext, fixture: FleetFixture) {
  return {
    customerRows: input('customers', 'uint32', fixture.tours.flat()),
    routeOffsets: input('route-offsets', 'uint32', getTourOffsets(fixture.tours)),
    vehicleCapacities: input('capacities', 'uint32', [...fixture.capacities]),
    customerDemands: input('demands', 'uint32', [...fixture.demands])
  };
}

function addCompactFleet(context: OracleContext, fixture: FleetFixture, transpose = false) {
  const {graph, input} = context;
  const stopCount = fixture.demands.length + 1;
  const nodes = Array.from({length: stopCount}, (_, row) => 3 * row + 11);
  const values = transpose
    ? fixture.costs.map(
        (_, key) => fixture.costs[(key % stopCount) * stopCount + Math.floor(key / stopCount)]
      )
    : [...fixture.costs];
  const matrix = {
    values: input('costs', 'float32', values),
    startNodes: input('start-nodes', 'uint32', nodes),
    targetNodes: input('target-nodes', 'uint32', nodes),
    converged: input('matrix-converged', 'uint32', [1]),
    sourceComplete: input('source-complete', 'uint32', [1]),
    rowCount: stopCount,
    columnCount: stopCount,
    startsPerRow: 1,
    direction: transpose ? ('target-to-start' as const) : ('start-to-target' as const)
  };
  const output = createDestinations(context, fixture);
  const inputs = createFleetInputs(context, fixture);
  graph.add(new GPUVehicleRelocation({...inputs, matrix, output}));
  return {matrix, inputs, output};
}

async function expectFleet(
  context: OracleContext,
  output: GPUVehicleRelocationOutput,
  fixture: FleetFixture,
  expected = enumerateRelocations(fixture)
) {
  const {read} = context;
  expect([...(await read(output.candidateValidity))]).toEqual(expected.candidateValidity);
  // Compare the published diagnostics after one float32 rounding.
  expect([...(await read(output.candidateDelta))]).toEqual(
    expected.candidateDelta.map(Math.fround)
  );
  expect((await read(output.selectedMove))[0]).toBe(expected.selectedMove);
  expect((await read(output.cost))[0]).toBe(Math.fround(expected.cost));
  expect([...(await read(output.customerRows))]).toEqual(expected.tours.flat());
  expect([...(await read(output.routeOffsets))]).toEqual(getTourOffsets(expected.tours));
  const loads = [...(await read(output.routeLoads))];
  expect(loads).toEqual(getFleetLoads(expected.tours, fixture.demands));
  expect(loads.reduce((sum, value) => sum + value, 0)).toBe(
    fixture.demands.reduce((sum, value) => sum + value, 0)
  );
  expect((await read(output.validity))[0]).toBe(1);
  expect((await read(output.status.complete))[0]).toBe(1);
  expect((await read(output.status.code))[0]).toBe(GPUVehicleRelocationCode.Success);
}

async function expectUnusableFleet(
  context: OracleContext,
  output: GPUVehicleRelocationOutput,
  code: number
) {
  const {read} = context;
  expect((await read(output.status.code))[0]).toBe(code);
  expect((await read(output.status.complete))[0]).toBe(0);
  expect((await read(output.validity))[0]).toBe(0);
  expect((await read(output.selectedMove))[0]).toBe(MISSING_MOVE);
  expect((await read(output.cost))[0]).toBe(Infinity);
  for (const view of [output.customerRows, output.routeOffsets, output.routeLoads]) {
    expect([...(await read(view))]).toEqual(Array(view.length).fill(MISSING_MOVE));
  }
  expect([...(await read(output.candidateDelta))]).toEqual(
    Array(output.candidateDelta.length).fill(Infinity)
  );
  expect([...(await read(output.candidateValidity))]).toEqual(
    Array(output.candidateValidity.length).fill(0)
  );
}

it('scores all directional gaps, preserves loads, and compares the result with the exact fleet optimum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const full = {
    ...DIRECTED_FLEET,
    tours: [
      [1, 3],
      [2, 4]
    ],
    capacities: [2, 2]
  };
  const reversedVehicles = {...DIRECTED_FLEET, tours: [[4], [1, 2, 3]], capacities: [2, 3]};
  for (const [fixture, transpose, cost, move] of [
    [DIRECTED_FLEET, false, 21, 17],
    [DIRECTED_FLEET, true, 21, 17],
    [reversedVehicles, false, 21, 19],
    [full, false, 35, MISSING_MOVE]
  ] as const) {
    const context = createOracleContext(device);
    try {
      const {output} = addCompactFleet(context, fixture, transpose);
      context.run();
      await expectFleet(context, output, fixture);
      expect((await context.read(output.cost))[0]).toBe(cost);
      expect((await context.read(output.selectedMove))[0]).toBe(move);
      expect(getExactFleetCost(fixture)).toBe(21);
    } finally {
      context.destroy();
    }
  }
});

it('inserts into an interior gap between two destination customers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: FleetFixture = {
    costs: [0, 5, 1, 30, 5, 0, 30, 1, 30, 1, 0, 9, 1, 30, 30, 0],
    tours: [[1], [2, 3]],
    demands: [1, 1, 1],
    capacities: [1, 3]
  };
  const context = createOracleContext(device);
  try {
    const {output} = addCompactFleet(context, fixture);
    context.run();
    await expectFleet(context, output, fixture);
    expect((await context.read(output.selectedMove))[0]).toBe(3);
    expect((await context.read(output.candidateDelta))[3]).toBe(-17);
    expect((await context.read(output.cost))[0]).toBe(4);
    expect([...(await context.read(output.customerRows))]).toEqual([2, 1, 3]);
    expect([...(await context.read(output.routeOffsets))]).toEqual([0, 0, 3]);
    expect([...(await context.read(output.routeLoads))]).toEqual([0, 3]);
  } finally {
    context.destroy();
  }
});

it('uses virtual depot arcs for empty routes and leaves a zero-delta seed unchanged', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const intoEmpty = {
    ...TIED_FLEET,
    tours: [[1, 2], []],
    costs: [NaN, 3, 3, 3, 0, 9, 3, 9, 0]
  };
  const emptyEnds = {...intoEmpty, tours: [[], [1, 2], []], capacities: [1, 2, 1]};
  const equal = {...TIED_FLEET, costs: [NaN, 1, 1, 1, 0, 2, 1, 2, 0]};
  const fullWithZeroDemand = {...TIED_FLEET, demands: [0, 0xffffffff], capacities: [0, 0xffffffff]};
  for (const [fixture, move, offsets, rows] of [
    [TIED_FLEET, 2, [0, 0, 2], [1, 2]],
    [intoEmpty, 3, [0, 1, 2], [2, 1]],
    [emptyEnds, 0, [0, 1, 2, 2], [1, 2]],
    [equal, MISSING_MOVE, [0, 1, 2], [1, 2]],
    [fullWithZeroDemand, 2, [0, 0, 2], [1, 2]]
  ] as const) {
    const context = createOracleContext(device);
    try {
      const {output} = addCompactFleet(context, fixture);
      context.run();
      await expectFleet(context, output, fixture);
      expect((await context.read(output.selectedMove))[0]).toBe(move);
      expect([...(await context.read(output.routeOffsets))]).toEqual(offsets);
      expect([...(await context.read(output.customerRows))]).toEqual(rows);
    } finally {
      context.destroy();
    }
  }
});

it('distinguishes infeasible moves from feasible overflow and compares improvements before rounding', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const large = 2 ** 30;
  const maximum = Math.fround(3.4028234663852886e38);
  const tinyImprovement = {...TIED_FLEET, costs: [0, large, large, 1, 0, large, 1, large, 0]};
  const roundedTie = {...TIED_FLEET, costs: [0, large, large, 1, 0, 2, 0, 0, 0]};
  const negativeOverflow = {
    ...TIED_FLEET,
    costs: [0, maximum, maximum, maximum, 0, 0, maximum, 0, 0]
  };
  const positiveOverflow = {
    ...TIED_FLEET,
    tours: [[1, 2], []],
    costs: [0, 0, maximum, maximum, 0, 0, 0, 0, 0]
  };
  for (const [fixture, move, key, delta] of [
    [tinyImprovement, 2, 2, -1],
    [roundedTie, 3, 2, -large],
    [negativeOverflow, 2, 2, -Infinity],
    [positiveOverflow, MISSING_MOVE, 3, Infinity],
    [getWideFleet(), 416, 416, -8]
  ] as const) {
    const context = createOracleContext(device);
    try {
      const {output} = addCompactFleet(context, fixture);
      context.run();
      await expectFleet(context, output, fixture);
      expect((await context.read(output.selectedMove))[0]).toBe(move);
      expect((await context.read(output.candidateValidity))[key]).toBe(1);
      expect((await context.read(output.candidateDelta))[key]).toBe(delta);
    } finally {
      context.destroy();
    }
  }
});

it('applies a one-unit improvement lost by binary64 fleet totals', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const large = 2 ** 54;
  const fixture = {...TIED_FLEET, costs: [0, large, large, 1, 0, large, 1, large, 0]};
  const context = createOracleContext(device);
  try {
    const {output} = addCompactFleet(context, fixture);
    context.run();
    // The singleton tours each cost large + 1. Either joined order costs 2 * large + 1,
    // a one-unit improvement. Both totals round to 2 * large, even in binary64.
    await expectFleet(context, output, fixture, {
      selectedMove: 2,
      cost: 2 * large,
      tours: [[], [1, 2]],
      candidateDelta: [Infinity, Infinity, -1, -1, -1, -1, Infinity, Infinity],
      candidateValidity: [0, 0, 1, 1, 1, 1, 0, 0]
    });
  } finally {
    context.destroy();
  }
});

it('rounds unsigned fleet costs and signed deltas at binary32 boundaries', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  try {
    const {matrix, output} = addCompactFleet(context, TIED_FLEET);
    const large = 2 ** 24;
    const maximum = (2 - 2 ** -23) * 2 ** 127;
    const overflowMidpointOffset = 2 ** 103;
    for (const [departure, arrival, connector, expectedCost, expectedDelta] of [
      [large, 1, 0, large, -large],
      [large, 3, 0, large + 4, -(large + 4)],
      [large, 1, 2 ** -149, large + 2, -large],
      [maximum, overflowMidpointOffset - 2 ** 79, 0, maximum, -maximum],
      [maximum, overflowMidpointOffset, 0, Infinity, -Infinity]
    ]) {
      // Initially each vehicle costs departure + arrival. Joining costs that amount plus
      // connector. Hence the new cost is departure + arrival + connector and the signed
      // delta is connector - departure - arrival. A subnormal connector puts the positive
      // cost just above the midpoint and the delta magnitude just below it.
      context.write(matrix.values, [
        0,
        departure,
        departure,
        arrival,
        0,
        connector,
        arrival,
        connector,
        0
      ]);
      context.run();
      await expectFleet(context, output, TIED_FLEET, {
        selectedMove: 2,
        cost: expectedCost,
        tours: [[], [1, 2]],
        candidateDelta: [
          Infinity,
          Infinity,
          expectedDelta,
          expectedDelta,
          expectedDelta,
          expectedDelta,
          Infinity,
          Infinity
        ],
        candidateValidity: [0, 0, 1, 1, 1, 1, 0, 0]
      });
    }
  } finally {
    context.destroy();
  }
});

it('rejects impassable new arcs and overwrites every result on invalid replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {write} = context;
  try {
    const {matrix, inputs, output} = addCompactFleet(context, DIRECTED_FLEET);
    const sparse = [...DIRECTED_FLEET.costs];
    sparse[2] = Infinity; // Moving customer 1 would require depot -> 2 in its old tour.
    sparse[8] = NaN; // Moving customer 2 would require 1 -> 3.
    sparse[19] = -1; // Placing customer 3 ahead of customer 4 would require 3 -> 4.
    write(matrix.values, sparse);
    context.run();
    await expectFleet(context, output, {...DIRECTED_FLEET, costs: sparse});
    expect(
      [...(await context.read(output.candidateValidity))].flatMap((valid, key) =>
        valid ? [key] : []
      )
    ).toEqual([17]);
    write(matrix.values, [...DIRECTED_FLEET.costs]);
    context.run();
    await expectFleet(context, output, DIRECTED_FLEET);

    for (const [view, unusable, restored, code] of [
      [matrix.converged, [0], [1], GPUVehicleRelocationCode.MatrixIncomplete],
      [matrix.sourceComplete, [0], [1], GPUVehicleRelocationCode.MatrixIncomplete],
      [
        matrix.targetNodes,
        [11, 14, 20, 20, 23],
        [11, 14, 17, 20, 23],
        GPUVehicleRelocationCode.InvalidMatrixAxes
      ],
      [inputs.customerRows, [1, 2, 2, 4], [1, 2, 3, 4], GPUVehicleRelocationCode.InvalidTours],
      [inputs.customerRows, [1, 2, 5, 4], [1, 2, 3, 4], GPUVehicleRelocationCode.InvalidTours],
      [inputs.routeOffsets, [0, 5, 4], [0, 3, 4], GPUVehicleRelocationCode.InvalidTours],
      [inputs.vehicleCapacities, [2, 2], [3, 2], GPUVehicleRelocationCode.CapacityExceeded]
    ] as const) {
      write(view, [...unusable]);
      context.run();
      await expectUnusableFleet(context, output, code);
      write(view, [...restored]);
    }

    write(inputs.vehicleCapacities, [0xffffffff, 2]);
    write(inputs.customerDemands, [0xffffffff, 1, 1, 1]);
    context.run();
    await expectUnusableFleet(context, output, GPUVehicleRelocationCode.CapacityExceeded);
    write(inputs.vehicleCapacities, [3, 2]);
    write(inputs.customerDemands, [1, 1, 1, 1]);

    const missingReturn = [...DIRECTED_FLEET.costs];
    missingReturn[15] = Infinity;
    write(matrix.values, missingReturn);
    context.run();
    await expectUnusableFleet(context, output, GPUVehicleRelocationCode.UnreachableTour);
    write(matrix.values, [...DIRECTED_FLEET.costs]);
    context.run();
    await expectFleet(context, output, DIRECTED_FLEET);
  } finally {
    context.destroy();
  }
});

it('uses physical trip direction when consuming a resident reverse-CSR GPUNetworkCostMatrix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const context = createOracleContext(device);
  const {graph, input, output} = context;
  try {
    // Reverse CSR for the physical unit-cost cycle 0 -> 1 -> 2 -> 0.
    const topology = {
      offsets: input('csr-offsets', 'uint32', [0, 1, 2, 3]),
      neighbors: input('csr-neighbors', 'uint32', [2, 0, 1]),
      weights: input('csr-reverse-weights', 'float32', [1, 1, 1])
    };
    const stops = input('matrix-stops', 'uint32', [0, 1, 2]);
    const matrix = new GPUNetworkCostMatrix({
      topology,
      direction: 'target-to-start',
      startNodes: stops,
      targetNodes: stops,
      laneCount: 3,
      maximumIterations: 12,
      localIterations: 4,
      output: {
        costs: output('matrix-costs', 'float32', 9),
        status: {converged: output('matrix-converged', 'uint32')}
      }
    });
    const fixture = {...TIED_FLEET, costs: [0, 1, 2, 2, 0, 1, 1, 2, 0]};
    const destinations = createDestinations(context, fixture);
    graph.add(matrix);
    graph.add(
      new GPUVehicleRelocation({
        ...createFleetInputs(context, fixture),
        matrix: matrix.result,
        output: destinations
      })
    );
    context.run();
    expect((await context.read(matrix.result.converged!))[0]).toBe(1);
    expect([...(await context.read(matrix.result.values))]).toEqual([0, 2, 1, 1, 0, 2, 2, 1, 0]);
    await expectFleet(context, destinations, fixture);
    // The reverse interpretation exchanges the costs of keys 2 and 3 and would pick key 3.
    expect((await context.read(destinations.selectedMove))[0]).toBe(2);
    expect((await context.read(destinations.cost))[0]).toBe(3);
  } finally {
    context.destroy();
  }
});
