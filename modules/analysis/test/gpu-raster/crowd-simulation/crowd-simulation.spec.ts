// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {getCrowdGridAffine} from '../../../src/raster-analysis/crowd-simulation/crowd-simulation-parameters';
import {
  getGPUCrowdSimulationParameterValues,
  GPU_CROWD_SIMULATION_PARAMETER_LENGTH,
  GPUCrowdSimulation,
  GPUCrowdSimulationOperation,
  type GPUCrowdSimulationProps
} from '../../../src/raster-analysis/crowd-simulation/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {runOperationGraph} from '../../utils/mixed-execution-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {getPreDestinationCrowdSimulationNodes} from './crowd-simulation-before-destinations';
import {
  CAPPED_COINCIDENT_DESTINATIONS_FIXTURE,
  DESTINATION_VALIDITY_FIXTURE,
  FLOW_FIXTURE,
  GOAL_FIXTURE,
  HALO_FIXTURE,
  INTERSECTING_DESTINATIONS_FIXTURE,
  JAM_FIXTURE,
  OVERFLOW_FIXTURE,
  POINT_GRID_FIXTURE,
  REPRESENTABLE_POSITION_FIXTURE,
  SEPARATE_EXITS_FIXTURE,
  SPEED_CAP_FIXTURE,
  THREE_DESTINATIONS_FIXTURE,
  WALL_FIXTURE
} from './crowd-simulation-fixtures';
import {simulateCrowdOnCPU, type CrowdFixture} from './crowd-simulation-oracle';

type CrowdResult = ReturnType<typeof simulateCrowdOnCPU>;
const FLOAT32_ABSOLUTE_TOLERANCE = 1e-5;

function expectCrowd(actual: CrowdResult, expected: CrowdResult): void {
  const {positions, velocities, density, ...integers} = actual;
  const {
    positions: expectedPositions,
    velocities: expectedVelocities,
    density: expectedDensity,
    ...expectedIntegers
  } = expected;
  expect(integers).toEqual(expectedIntegers);
  for (const [name, values, reference] of [
    ['positions', positions, expectedPositions],
    ['velocities', velocities, expectedVelocities],
    ['density', density, expectedDensity]
  ] as const) {
    expect(values).toHaveLength(reference.length);
    for (const [index, value] of values.entries()) {
      if (Number.isNaN(reference[index])) {
        expect(value, `${name}[${index}]`).toBeNaN();
      } else {
        expect(Number.isFinite(value), `${name}[${index}] is finite`).toBe(true);
        expect(
          Math.abs(value - reference[index]),
          `${name}[${index}] absolute error`
        ).toBeLessThanOrEqual(FLOAT32_ABSOLUTE_TOLERANCE);
      }
    }
  }
}

function setupSimulation(
  device: Device,
  fixture: CrowdFixture,
  prefixLength = 0,
  implementation: 'current' | 'pre-destination' = 'current'
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const cellCount = fixture.grid.width * fixture.grid.height;
  const agentCount = fixture.positions.length;
  function makeInput<Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length: number
  ) {
    const packed =
      format === 'uint32'
        ? new Uint32Array(prefixLength + values.length)
        : new Float32Array(prefixLength + values.length);
    packed.set(values, prefixLength);
    const buffer =
      packed.length > 0 ? createInputBuffer(device, packed) : createOutputBuffer(device, 2);
    buffers.push(buffer);
    return {view: makeView(name, buffer, format, length), buffer};
  }
  function input<Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    length: number
  ) {
    return makeInput(name, format, values, length).view;
  }
  function output<Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) {
    const wordCount = length * (format === 'float32x2' ? 2 : 1);
    const buffer = createOutputBuffer(device, prefixLength + wordCount);
    buffers.push(buffer);
    return {
      view: makeView(name, buffer, format, length),
      read: async () =>
        wordCount === 0
          ? []
          : (await (format === 'uint32' ? readUint32(buffer) : readFloat32(buffer))).slice(
              prefixLength
            ),
      readWords: async () => (wordCount === 0 ? [] : (await readUint32(buffer)).slice(prefixLength))
    };
  }
  function makeView<Format extends 'float32x2' | 'float32' | 'uint32'>(
    name: string,
    buffer: Buffer,
    format: Format,
    length: number
  ) {
    if (prefixLength === 0) return importGraphBuffer(graph, name, buffer, format, length);
    const handle = graph.importBuffer(
      {id: name, byteLength: buffer.byteLength, usage: buffer.usage},
      buffer
    );
    return graph.createDataView(handle, {format, length, byteOffset: prefixLength * 4});
  }
  try {
    const parameters = new GPUParameterBuffer(device, {
      id: 'parameters',
      format: 'float32',
      length: GPU_CROWD_SIMULATION_PARAMETER_LENGTH,
      values: getGPUCrowdSimulationParameterValues(fixture.options, fixture.grid)
    });
    buffers.push(parameters.buffer);
    const positions = output('position-output', 'float32x2', agentCount);
    const velocities = output('velocity-output', 'float32x2', agentCount);
    const validity = output('validity', 'uint32', agentCount);
    const arrived = output('arrived', 'uint32', agentCount);
    const arrivalCount = output('arrival-count', 'uint32', 1);
    const density = output('density', 'float32', cellCount);
    const densityValidity = output('density-validity', 'uint32', cellCount);
    const stepCount = output('step-count', 'uint32', 1);
    const invalidCount = output('invalid-count', 'uint32', 1);
    const unresolvedCount = output('unresolved-count', 'uint32', 1);
    const candidateOverflow = output('candidate-overflow', 'uint32', 1);
    const complete = output('complete', 'uint32', 1);
    const approximation = output('approximation', 'uint32', 1);
    const destinations = fixture.destinations;
    const destinationRows = destinations && {
      count: destinations.count,
      ...makeInput(
        'destination-rows',
        'uint32',
        Uint32Array.from(destinations.agentDestinationRows),
        agentCount
      )
    };
    const navigationCellCount = cellCount * (destinationRows?.count ?? 1);
    const navigationValues = input(
      'cost',
      'float32',
      Float32Array.from(fixture.navigation),
      navigationCellCount
    );
    const navigationValidity =
      fixture.navigationValidity === undefined
        ? undefined
        : input(
            'cost-validity',
            'uint32',
            Uint32Array.from(fixture.navigationValidity),
            navigationCellCount
          );
    const navigation: GPUCrowdSimulationProps['navigation'] = destinationRows
      ? {
          kind: 'destination-stack',
          count: destinationRows.count,
          agentDestinationRows: destinationRows.view,
          values: navigationValues,
          validity: navigationValidity
        }
      : {
          id: 'cost',
          format: 'float32',
          storage: {kind: 'buffer', values: navigationValues},
          validity: navigationValidity
        };
    const props: GPUCrowdSimulationProps = {
      grid: fixture.grid,
      parameters: parameters.importToGraph(graph),
      maximumSteps: fixture.maximumSteps,
      positions: input(
        'positions',
        'float32x2',
        Float32Array.from(fixture.positions.flat()),
        agentCount
      ),
      velocities: input(
        'velocities',
        'float32x2',
        Float32Array.from(fixture.velocities.flat()),
        agentCount
      ),
      goals: input('goals', 'float32x2', Float32Array.from(fixture.goals.flat()), agentCount),
      navigation,
      passability: {
        id: 'walls',
        format: 'uint32',
        storage: {
          kind: 'buffer',
          values: input('walls', 'uint32', Uint32Array.from(fixture.passability), cellCount)
        },
        validity:
          fixture.passabilityValidity === undefined
            ? undefined
            : input(
                'wall-validity',
                'uint32',
                Uint32Array.from(fixture.passabilityValidity),
                cellCount
              )
      },
      output: {
        positions: positions.view,
        velocities: velocities.view,
        validity: validity.view,
        arrived: arrived.view,
        arrivalCount: arrivalCount.view,
        density: {values: density.view, validity: densityValidity.view},
        status: {
          stepCount: stepCount.view,
          invalidCount: invalidCount.view,
          unresolvedCount: unresolvedCount.view,
          candidateOverflow: candidateOverflow.view,
          complete: complete.view,
          approximation: approximation.view
        }
      }
    };
    if (implementation === 'pre-destination') {
      if ('kind' in navigation) throw new Error('The historical fixture requires a shared field');
      const id = 'crowd-simulation-before-destinations';
      graph.add(
        getPreDestinationCrowdSimulationNodes(
          graph,
          id,
          {...props, navigation},
          getCrowdGridAffine(id, fixture.grid)
        )
      );
    } else {
      graph.add(new GPUCrowdSimulation(props));
    }
    const compiled = graph.compile();
    return {
      parameters,
      writeDestinationRows(values: Uint32Array) {
        if (!destinationRows) throw new Error('The test fixture has no destination mapping');
        destinationRows.buffer.write(values, prefixLength * Uint32Array.BYTES_PER_ELEMENT);
      },
      async runWords(): Promise<number[][]> {
        submitGraph(device, compiled);
        return Promise.all(
          [
            positions,
            velocities,
            validity,
            arrived,
            arrivalCount,
            density,
            densityValidity,
            stepCount,
            invalidCount,
            unresolvedCount,
            candidateOverflow,
            complete,
            approximation
          ].map(port => port.readWords())
        );
      },
      async run(): Promise<CrowdResult> {
        submitGraph(device, compiled);
        const [
          positionValues,
          velocityValues,
          validityValues,
          arrivedValues,
          [arrivals],
          densityValues,
          densityValidityValues,
          [steps],
          [invalid],
          [unresolved],
          [overflow],
          [isComplete],
          [isApproximate]
        ] = await Promise.all([
          positions.read(),
          velocities.read(),
          validity.read(),
          arrived.read(),
          arrivalCount.read(),
          density.read(),
          densityValidity.read(),
          stepCount.read(),
          invalidCount.read(),
          unresolvedCount.read(),
          candidateOverflow.read(),
          complete.read(),
          approximation.read()
        ]);
        return {
          positions: positionValues,
          velocities: velocityValues,
          validity: validityValues,
          arrived: arrivedValues,
          arrivalCount: arrivals,
          density: densityValues,
          densityValidity: densityValidityValues,
          stepCount: steps,
          invalidCount: invalid,
          unresolvedCount: unresolved,
          candidateOverflow: overflow,
          complete: isComplete,
          approximation: isApproximate
        };
      },
      destroy() {
        compiled.destroy();
        for (const buffer of buffers) buffer.destroy();
      }
    };
  } catch (error) {
    for (const buffer of buffers) buffer.destroy();
    throw error;
  }
}

it.each([
  ['signed rows and invalid raster cells', FLOW_FIXTURE],
  ['point pixels and decreasing world columns', POINT_GRID_FIXTURE],
  ['neighbors across bucket edges', HALO_FIXTURE],
  ['a diagonal wall crossing with an open endpoint', WALL_FIXTURE],
  ['one and two agents at different densities', JAM_FIXTURE],
  ['zero agents', {...HALO_FIXTURE, positions: [], velocities: [], goals: []}]
] as const)('matches the independent trajectory and density reference for %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = setupSimulation(device, fixture);
  try {
    expectCrowd(await simulation.run(), simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it.each([
  ['intersecting streams', INTERSECTING_DESTINATIONS_FIXTURE],
  ['separate exits', SEPARATE_EXITS_FIXTURE],
  ['destination walls and invalid destination rows', DESTINATION_VALIDITY_FIXTURE],
  [
    'overflow shared across groups of 17 agents',
    {
      ...OVERFLOW_FIXTURE,
      navigation: [...OVERFLOW_FIXTURE.navigation, ...OVERFLOW_FIXTURE.navigation],
      destinations: {
        count: 2,
        agentDestinationRows: OVERFLOW_FIXTURE.positions.map((_, agentRow) => agentRow % 2)
      }
    }
  ],
  [
    'no agents',
    {
      ...INTERSECTING_DESTINATIONS_FIXTURE,
      positions: [],
      velocities: [],
      goals: [],
      destinations: {count: 2, agentDestinationRows: []}
    }
  ]
] as const)('matches CPU stepping for %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = setupSimulation(device, fixture, 2);
  try {
    expectCrowd(await simulation.run(), simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it('rechecks destination indices on replay and restores previously invalid rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = INTERSECTING_DESTINATIONS_FIXTURE;
  const simulation = setupSimulation(device, fixture, 2);
  try {
    const expected = simulateCrowdOnCPU(fixture);
    expectCrowd(await simulation.run(), expected);
    const changedRows = [0xffffffff, 0];
    simulation.writeDestinationRows(Uint32Array.from(changedRows));
    const changed = simulateCrowdOnCPU({
      ...fixture,
      destinations: {count: 2, agentDestinationRows: changedRows}
    });
    expectCrowd(await simulation.run(), changed);
    const invalidRows = [2, 0xffffffff];
    simulation.writeDestinationRows(Uint32Array.from(invalidRows));
    expectCrowd(
      await simulation.run(),
      simulateCrowdOnCPU({...fixture, destinations: {count: 2, agentDestinationRows: invalidRows}})
    );
    simulation.writeDestinationRows(Uint32Array.of(1, 0));
    expectCrowd(await simulation.run(), expected);
  } finally {
    simulation.destroy();
  }
});

it('changes direction when a live agent selects the third field on the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = THREE_DESTINATIONS_FIXTURE;
  const simulation = setupSimulation(device, fixture, 2);
  try {
    const eastbound = await simulation.run();
    expect(eastbound.positions).toEqual([1.875, 1.5]);
    expectCrowd(eastbound, simulateCrowdOnCPU(fixture));

    simulation.writeDestinationRows(Uint32Array.of(2));
    const northbound = await simulation.run();
    expect(northbound.positions).toEqual([1.5, 1.875]);
    expectCrowd(
      northbound,
      simulateCrowdOnCPU({...fixture, destinations: {count: 3, agentDestinationRows: [2]}})
    );
  } finally {
    simulation.destroy();
  }
});

it('rejects destination row one in an explicit single-field stack', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: CrowdFixture = {
    ...THREE_DESTINATIONS_FIXTURE,
    navigation: THREE_DESTINATIONS_FIXTURE.navigation.slice(0, 9),
    destinations: {count: 1, agentDestinationRows: [1]}
  };
  const simulation = setupSimulation(device, fixture);
  try {
    const rejected = await simulation.run();
    expect(rejected.validity).toEqual([0]);
    expect(rejected.invalidCount).toBe(1);
    expect(rejected.stepCount).toBe(0);
    expect(rejected.complete).toBe(0);
    expectCrowd(rejected, simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it('counts both capped coincident agents in cell one', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = CAPPED_COINCIDENT_DESTINATIONS_FIXTURE;
  const simulation = setupSimulation(device, fixture);
  try {
    const result = await simulation.run();
    expect(result.positions).toEqual([1 + 2 ** -23, 0.5, 2 - 2 ** -23, 0.5]);
    expect(result.density).toEqual([0, 2, 0, 0]);
    expectCrowd(result, simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it.each([
  {...FLOW_FIXTURE, maximumSteps: 0},
  {...FLOW_FIXTURE, maximumSteps: 1},
  FLOW_FIXTURE,
  OVERFLOW_FIXTURE
])('matches pre-destination GPU words at horizon $maximumSteps', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const historical = setupSimulation(device, fixture, 0, 'pre-destination');
  try {
    const expectedWords = await historical.runWords();
    const sharedField = setupSimulation(device, fixture);
    try {
      expect(await sharedField.runWords()).toEqual(expectedWords);
    } finally {
      sharedField.destroy();
    }
    const singleDestination = setupSimulation(device, {
      ...fixture,
      destinations: {
        count: 1,
        agentDestinationRows: Array<number>(fixture.positions.length).fill(0)
      }
    });
    try {
      expect(await singleDestination.runWords()).toEqual(expectedWords);
    } finally {
      singleDestination.destroy();
    }
  } finally {
    historical.destroy();
  }
});

it.each([
  1, 3
])('reaches a goal before the raster edge and stops after one of %i budgeted steps', async maximumSteps => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = {...GOAL_FIXTURE, maximumSteps};
  const simulation = setupSimulation(device, fixture);
  try {
    const actual = await simulation.run();
    expect(actual.arrived).toEqual([1]);
    expect(actual.arrivalCount).toBe(1);
    expect(actual.density).toEqual([0]);
    expect(actual.stepCount).toBe(1);
    expectCrowd(actual, simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it('keeps live initial positions at zero steps and skips every step for an already arrived crowd', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const live: CrowdFixture = {...GOAL_FIXTURE, maximumSteps: 0, velocities: [[0.125, 0]]};
  const arrived = {...GOAL_FIXTURE, maximumSteps: 3, positions: GOAL_FIXTURE.goals};
  const zero = setupSimulation(device, live);
  try {
    const actual = await zero.run();
    expect(actual.positions).toEqual([0.625, 0.5]);
    expect(actual.velocities).toEqual([0.125, 0]);
    expect(actual.stepCount).toBe(0);
    expect(actual.arrived).toEqual([0]);
    expect(actual.density).toEqual([1]);
    expectCrowd(actual, simulateCrowdOnCPU(live));
  } finally {
    zero.destroy();
  }
  const finished = setupSimulation(device, arrived);
  try {
    const actual = await finished.run();
    expect(actual.stepCount).toBe(0);
    expect(actual.arrivalCount).toBe(1);
    expect(actual.density).toEqual([0]);
    expectCrowd(actual, simulateCrowdOnCPU(arrived));
  } finally {
    finished.destroy();
  }
});

it('preserves the hard speed cap when float32 rounds the displacement up', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = SPEED_CAP_FIXTURE;
  const simulation = setupSimulation(device, fixture);
  try {
    const actual = await simulation.run();
    expect(actual.positions[0]).toBe(2048.5 + 1 / 4096);
    expect(Math.hypot(...actual.velocities)).toBeLessThanOrEqual(fixture.options.freeSpeed);
    expect(actual.velocities).toEqual([0.65625, 0]);
    expectCrowd(actual, simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it('bins the published live positions and preserves density in a zero-step replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = REPRESENTABLE_POSITION_FIXTURE;
  const simulation = setupSimulation(device, fixture);
  try {
    const actual = await simulation.run();
    expectCrowd(actual, simulateCrowdOnCPU(fixture));
    const reconstructed = [0, 0];
    for (const [row, valid] of actual.validity.entries()) {
      if (valid !== 0 && actual.arrived[row] === 0) {
        const column = Math.floor(actual.positions[2 * row] - 500_000);
        reconstructed[column]++;
      }
    }
    expect(actual.positions).toEqual([500_001, 0.5]);
    expect(actual.density).toEqual(reconstructed);
    const replay = setupSimulation(device, {
      ...fixture,
      maximumSteps: 0,
      positions: [[actual.positions[0], actual.positions[1]]],
      velocities: [[actual.velocities[0], actual.velocities[1]]]
    });
    try {
      expect((await replay.run()).density).toEqual(actual.density);
    } finally {
      replay.destroy();
    }
  } finally {
    simulation.destroy();
  }
});

it('rejects a valid parameter record for a same-sized raster with reversed columns', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture: CrowdFixture = {
    ...REPRESENTABLE_POSITION_FIXTURE,
    grid: {...REPRESENTABLE_POSITION_FIXTURE.grid, affine: [1, 0, 0, 0, 1, 0]},
    positions: [[0.25, 0.5]],
    goals: [[1.75, 0.5]],
    maximumSteps: 0
  };
  const simulation = setupSimulation(device, fixture);
  try {
    expect((await simulation.run()).density).toEqual([1, 0]);
    simulation.parameters.write(
      getGPUCrowdSimulationParameterValues(fixture.options, {
        ...fixture.grid,
        affine: [-1, 0, 2, 0, 1, 0]
      })
    );
    const rejected = await simulation.run();
    expect(rejected.complete).toBe(0);
    expect(rejected.invalidCount).toBe(1);
    expect(rejected.validity).toEqual([0]);
    expect(rejected.positions).toEqual([NaN, NaN]);
    expect(rejected.densityValidity).toEqual([0, 0]);
    expect(rejected.density).toEqual([NaN, NaN]);
    simulation.parameters.write(
      getGPUCrowdSimulationParameterValues(fixture.options, fixture.grid)
    );
    expectCrowd(await simulation.run(), simulateCrowdOnCPU(fixture));
  } finally {
    simulation.destroy();
  }
});

it('respects packed view offsets for vector, raster and scalar views', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const simulation = setupSimulation(device, FLOW_FIXTURE, 2);
  try {
    expectCrowd(await simulation.run(), simulateCrowdOnCPU(FLOW_FIXTURE));
  } finally {
    simulation.destroy();
  }
});

it('uses stable bounded neighbors and overwrites all results on invalid and recovered replays', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = OVERFLOW_FIXTURE;
  const simulation = setupSimulation(device, fixture);
  try {
    const first = await simulation.run();
    expectCrowd(first, simulateCrowdOnCPU(fixture));
    expect(await simulation.run()).toEqual(first);

    const bad = getGPUCrowdSimulationParameterValues(fixture.options, fixture.grid);
    bad[4] = NaN;
    simulation.parameters.write(bad);
    expectCrowd(await simulation.run(), {
      positions: first.positions.map(() => NaN),
      velocities: first.velocities.map(() => NaN),
      validity: first.validity.map(() => 0),
      arrived: first.arrived.map(() => 0),
      density: first.density.map(() => NaN),
      densityValidity: first.densityValidity.map(() => 0),
      arrivalCount: 0,
      stepCount: 0,
      invalidCount: 34,
      unresolvedCount: 0,
      candidateOverflow: 0,
      complete: 0,
      approximation: 0
    });

    const options = {...fixture.options, avoidanceStrength: 0};
    simulation.parameters.write(getGPUCrowdSimulationParameterValues(options, fixture.grid));
    expectCrowd(await simulation.run(), simulateCrowdOnCPU({...fixture, options}));
  } finally {
    simulation.destroy();
  }
});

it.each([
  ['shared field', FLOW_FIXTURE],
  ['different exits', SEPARATE_EXITS_FIXTURE]
] as const)('runs through GPUGraph operation lowering with %s', async (_name, fixture) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const operation = new GPUCrowdSimulationOperation({
    agentCount: fixture.positions.length,
    grid: fixture.grid,
    maximumSteps: fixture.maximumSteps,
    positions: 'initialPositions',
    velocities: 'initialVelocities',
    goals: 'goals',
    navigation: fixture.destinations
      ? {
          kind: 'destination-stack',
          count: fixture.destinations.count,
          agentDestinationRows: 'destinationRows',
          values: 'cost',
          validity: fixture.navigationValidity === undefined ? undefined : 'costValidity'
        }
      : {
          id: 'cost',
          format: 'float32',
          storage: {kind: 'buffer', values: 'cost'},
          validity: fixture.navigationValidity === undefined ? undefined : 'costValidity'
        },
    passability: {
      id: 'walls',
      format: 'uint32',
      storage: {kind: 'buffer', values: 'walls'},
      validity: fixture.passabilityValidity === undefined ? undefined : 'wallValidity'
    },
    parameters: 'controls',
    output: {
      positions: 'positions',
      velocities: 'velocities',
      validity: 'validity',
      arrived: 'arrived',
      arrivalCount: 'arrivalCount',
      density: {values: 'density', validity: 'densityValidity'},
      status: {
        stepCount: 'stepCount',
        invalidCount: 'invalidCount',
        unresolvedCount: 'unresolvedCount',
        candidateOverflow: 'candidateOverflow',
        complete: 'complete',
        approximation: 'approximation'
      }
    }
  });
  const expected = simulateCrowdOnCPU(fixture);
  const result = await runOperationGraph(device, {
    inputs: {
      initialPositions: {format: 'float32x2', values: Float32Array.from(fixture.positions.flat())},
      initialVelocities: {
        format: 'float32x2',
        values: Float32Array.from(fixture.velocities.flat())
      },
      goals: {format: 'float32x2', values: Float32Array.from(fixture.goals.flat())},
      cost: {format: 'float32', values: Float32Array.from(fixture.navigation)},
      ...(fixture.navigationValidity === undefined
        ? {}
        : {
            costValidity: {
              format: 'uint32' as const,
              values: Uint32Array.from(fixture.navigationValidity)
            }
          }),
      walls: {format: 'uint32', values: Uint32Array.from(fixture.passability)},
      ...(fixture.passabilityValidity === undefined
        ? {}
        : {
            wallValidity: {
              format: 'uint32' as const,
              values: Uint32Array.from(fixture.passabilityValidity)
            }
          }),
      ...(fixture.destinations === undefined
        ? {}
        : {
            destinationRows: {
              format: 'uint32' as const,
              values: Uint32Array.from(fixture.destinations.agentDestinationRows)
            }
          }),
      controls: {
        format: 'float32',
        values: getGPUCrowdSimulationParameterValues(fixture.options, fixture.grid)
      }
    },
    operations: [operation],
    outputs: Object.keys(expected)
  });
  const at = (name: keyof CrowdResult) => Array.from(result[name]);
  expectCrowd(
    {
      positions: at('positions'),
      velocities: at('velocities'),
      validity: at('validity'),
      arrived: at('arrived'),
      arrivalCount: at('arrivalCount')[0],
      density: at('density'),
      densityValidity: at('densityValidity'),
      stepCount: at('stepCount')[0],
      invalidCount: at('invalidCount')[0],
      unresolvedCount: at('unresolvedCount')[0],
      candidateOverflow: at('candidateOverflow')[0],
      complete: at('complete')[0],
      approximation: at('approximation')[0]
    },
    expected
  );
});
