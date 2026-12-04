// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {GPURaster} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT,
  GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT
} from '../../../src/raster-analysis/crowd-simulation/crowd-simulation-parameters';
import {GPUCrowdSimulationOperation} from '../../../src/raster-analysis/crowd-simulation/gpu-crowd-simulation-operation';
import {
  getGPUCrowdSimulationParameterValues,
  GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT,
  GPU_CROWD_SIMULATION_MAXIMUM_STEPS,
  GPUCrowdSimulation,
  type GPUCrowdSimulationProps
} from '../../../src/raster-analysis/crowd-simulation/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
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
import {makeCrowdSimulationProps} from './crowd-simulation-kernel-audit';
import {simulateCrowdOnCPU} from './crowd-simulation-oracle';

function makeConstructionFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let sequence = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `view-${sequence++}`, format, length);
  const props = makeCrowdSimulationProps(view, FLOW_FIXTURE.grid, 3, 2);
  return {device, graph, props, view};
}

it('refuses unsupported geometry, packing, capacities and output aliases during construction', () => {
  const {device, props, view} = makeConstructionFixture();
  const {grid, output, navigation, passability} = props;
  const refusals: [Partial<GPUCrowdSimulationProps>, RegExp][] = [
    [{maximumSteps: -1}, /^crowd-simulation maximumSteps.*0.*16/],
    [{maximumSteps: GPU_CROWD_SIMULATION_MAXIMUM_STEPS + 1}, /^crowd-simulation maximumSteps.*16/],
    [{grid: undefined}, /^crowd-simulation grid must supply raster metadata/],
    [{grid: {...grid, width: 0}}, /^crowd-simulation grid dimensions must be positive integers/],
    [{grid: {...grid, width: 4097}}, /^crowd-simulation grid.width.*4096/],
    [{grid: {...grid, width: 1024, height: 1025}}, /^crowd-simulation grid cell count.*1048576/],
    [
      {grid: {...grid, affine: [2, 0, Infinity, 0, -2, 0]}},
      /^crowd-simulation grid affine.*finite/
    ],
    [
      {grid: {...grid, affine: [2, 1, 0, 0, -2, 0]}},
      /^crowd-simulation grid.affine.*axis-aligned square/
    ],
    [{grid: {...grid, affine: [0, 0, 0, 0, 0, 0]}}, /^crowd-simulation grid.affine cell size/],
    [
      {grid: {...grid, affine: [2, 0, 1e9, 0, -2, 0]}},
      /^crowd-simulation grid.affine corners.*cell widths/
    ],
    [
      {grid: {...grid, pixelInterpretation: 'invalid' as 'area'}},
      /^crowd-simulation grid.pixelInterpretation/
    ],
    [
      {
        grid: {...grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}}
      },
      /^crowd-simulation grid.coordinateReferenceSystem.*planar/
    ],
    [{cellSizeMode: 'geographic' as 'uniform'}, /^crowd-simulation cellSizeMode.*uniform/],
    [
      {
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      },
      /^crowd-simulation spatialContext.*longitude-latitude/
    ],
    [
      {positions: view('float32', 3) as unknown as typeof props.positions},
      /^crowd-simulation positions.*float32x2/
    ],
    [
      {
        positions: view('float32x2', GPU_CROWD_SIMULATION_MAXIMUM_AGENT_COUNT + 1)
      },
      /^crowd-simulation agent count.*65535/
    ],
    [{velocities: view('float32x2', 1)}, /^crowd-simulation velocities must have 3 rows/],
    [{goals: view('float32x2', 4)}, /^crowd-simulation goals must have 3 rows/],
    [{parameters: view('float32', 10)}, /^crowd-simulation parameters must have 11 rows/],
    [{navigation: undefined}, /^crowd-simulation navigation must supply a float32 buffer band/],
    [{navigation: {...navigation, id: ''}}, /^crowd-simulation navigation.id.*nonempty/],
    [
      {
        navigation: {...navigation, format: 'uint32' as 'float32'}
      },
      /^crowd-simulation navigation.format must be float32/
    ],
    [{navigation: {...navigation, scale: 2}}, /^crowd-simulation navigation.*identity calibration/],
    [
      {navigation: {...navigation, noDataValue: 0}},
      /^crowd-simulation navigation.noDataValue.*NaN/
    ],
    [
      {
        passability: {...passability, noDataValue: 4}
      },
      /^crowd-simulation passability.noDataValue.*zero/
    ],
    [
      {
        navigation: {...navigation, storage: {...navigation.storage, kind: 'texture' as 'buffer'}}
      },
      /^crowd-simulation navigation.storage must use float32 buffer storage/
    ],
    [
      {
        navigation: {...navigation, storage: {kind: 'buffer', values: view('float32', 10)}}
      },
      /^crowd-simulation navigation.storage.values must have 12 rows/
    ],
    [
      {
        passability: {...passability, validity: view('uint32', 10)}
      },
      /^crowd-simulation passability.validity must have 12 rows/
    ],
    [{output: undefined}, /^crowd-simulation output must supply/],
    [{output: {...output, density: undefined!}}, /^crowd-simulation output.density must supply/],
    [{output: {...output, status: undefined!}}, /^crowd-simulation output.status must supply/],
    [
      {
        output: {
          ...output,
          status: {...output.status, overflow: view('uint32', 1)} as typeof output.status
        }
      },
      /^crowd-simulation output.status accepts only/
    ],
    [
      {
        output: {...output, status: {...output.status, complete: view('uint32', 2)}}
      },
      /^crowd-simulation output.status.complete must have 1 rows/
    ],
    [
      {
        output: {...output, density: {...output.density, values: view('float32', 11)}}
      },
      /^crowd-simulation output.density.values must have 12 rows/
    ],
    [
      {
        output: {...output, positions: props.positions}
      },
      /^crowd-simulation output.positions must use a distinct buffer from an input/
    ],
    [
      {
        output: {...output, arrived: output.validity}
      },
      /^crowd-simulation output.arrived must use a distinct buffer from output.validity/
    ]
  ];
  try {
    expect(() => new GPUCrowdSimulation(props)).not.toThrow();
    for (const [replacement, message] of refusals) {
      expect(() => new GPUCrowdSimulation({...props, ...replacement})).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('packs signed area and point affines and validates the movement and interaction envelope', () => {
  const {grid} = FLOW_FIXTURE;
  const options = {timeStep: 0.5, freeSpeed: 2, interactionRadius: 1, avoidanceStrength: 0};
  expect(Array.from(getGPUCrowdSimulationParameterValues(options, grid))).toEqual([
    10, 40, 2, -2, 0.5, 2, 0.5, 1, 0, 1, 0.5
  ]);
  expect(
    Array.from(
      getGPUCrowdSimulationParameterValues(options, {
        ...grid,
        pixelInterpretation: 'point'
      })
    ).slice(0, 4)
  ).toEqual([9, 41, 2, -2]);
  const refusals: [Partial<typeof FLOW_FIXTURE.options>, RegExp][] = [
    [{timeStep: NaN}, /^crowd-simulation timeStep/],
    [{freeSpeed: -1}, /^crowd-simulation freeSpeed/],
    [{freeSpeed: 2.1}, /^crowd-simulation freeSpeed \* timeStep \/ cellSize.*0.5/],
    [{relaxationTime: 0}, /^crowd-simulation relaxationTime/],
    [{interactionRadius: 2.01}, /^crowd-simulation interactionRadius/],
    [{avoidanceStrength: Infinity}, /^crowd-simulation avoidanceStrength/],
    [{jamDensity: 0}, /^crowd-simulation jamDensity/],
    [{arrivalTolerance: -1}, /^crowd-simulation arrivalTolerance/]
  ];
  for (const [replacement, message] of refusals) {
    expect(() => getGPUCrowdSimulationParameterValues({...options, ...replacement}, grid)).toThrow(
      message
    );
  }
});

it('rejects geographic CRS encodings and checks normalized projected frame agreement', () => {
  const {device, props} = makeConstructionFixture();
  const wgs84 =
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563]],' +
    'PRIMEM["Greenwich",0],UNIT["degree",0.0174532925199433],AUTHORITY["EPSG","4326"]]';
  try {
    for (const coordinateReferenceSystem of [
      {authority: 'urn:ogc:def:crs:EPSG::4326'},
      {authority: 'EPSG:4269'},
      {wellKnownText: wgs84},
      {projectionJson: {type: 'GeographicCRS'}}
    ]) {
      expect(
        () =>
          new GPUCrowdSimulation({
            ...props,
            grid: {...props.grid, coordinateReferenceSystem}
          })
      ).toThrow(/^crowd-simulation grid.coordinateReferenceSystem must describe planar/);
    }
    const grid = {
      ...props.grid,
      coordinateReferenceSystem: {authority: 'urn:ogc:def:crs:EPSG::32631'}
    };
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'native',
      frame: {id: 'agent-crs', kind: 'crs', crs: 'EPSG:32631'}
    } as const;
    expect(() => new GPUCrowdSimulation({...props, grid, spatialContext})).not.toThrow();
    expect(
      () =>
        new GPUCrowdSimulation({
          ...props,
          grid,
          spatialContext: {...spatialContext, frame: {...spatialContext.frame, crs: 'EPSG:32632'}}
        })
    ).toThrow(/^crowd-simulation grid.coordinateReferenceSystem authority must match/);
  } finally {
    device.destroy();
  }
});

it('captures a getter-backed band discriminator once before rejecting output aliasing', () => {
  const {device, props} = makeConstructionFixture();
  let kindReadCount = 0;
  const values = props.navigation.storage.values;
  const storage = {
    get kind(): 'buffer' {
      return ++kindReadCount === 1 ? 'buffer' : ('texture' as 'buffer');
    },
    values
  };
  try {
    expect(
      () =>
        new GPUCrowdSimulation({
          ...props,
          navigation: {...props.navigation, storage},
          output: {...props.output, density: {...props.output.density, values}}
        })
    ).toThrow(/^crowd-simulation output.density.values must use a distinct buffer from an input/);
    expect(kindReadCount).toBe(1);
  } finally {
    device.destroy();
  }
});

it('declares two gated sweeps from captured options and stays within its node and binding envelopes', () => {
  const {device, graph, props, view} = makeConstructionFixture();
  try {
    const contributor = new GPUCrowdSimulation(props);
    const originalCost = props.navigation.storage.values;
    const originalComplete = props.output.status.complete;
    props.maximumSteps = 0;
    props.output.status.complete = view('uint32', 1);
    props.navigation.storage.values = view('float32', 12);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sweeps = nodes.filter(node => node.id.endsWith('-advance'));
    expect(sweeps).toHaveLength(2);
    for (const step of [0, 1]) {
      const round = nodes.filter(node => node.id.startsWith(`crowd-simulation-step-${step}-`));
      const work = round.filter(node => !node.id.endsWith('-gate-update'));
      expect(work.some(node => node.id.includes('-grid-'))).toBe(true);
      expect(work.some(node => node.id.endsWith('-order-neighbors'))).toBe(true);
      expect(work.some(node => node.id.endsWith('-commit'))).toBe(true);
      expect(work.every(node => node.condition?.source === 'gpu')).toBe(true);
    }
    const hasBuffer = (nodeId: string, view: typeof originalCost | typeof originalComplete) =>
      nodes
        .find(node => node.id === nodeId)
        ?.resources?.some(resource => 'buffer' in resource && resource.buffer === view);
    expect(hasBuffer('crowd-simulation-field', originalCost)).toBe(true);
    expect(hasBuffer('crowd-simulation-field', props.navigation.storage.values)).toBe(false);
    expect(hasBuffer('crowd-simulation-status', originalComplete)).toBe(true);
    expect(hasBuffer('crowd-simulation-status', props.output.status.complete)).toBe(false);
    const sources = getParsedKernelSources(nodes);
    const advance = sources.get('crowd-simulation-step-0-advance')!;
    expect(advance).toContain('const MAXIMUM_NEIGHBORS_PER_CELL: u32 = 32u');
    expect(advance).toContain('sortedRows[sortedRowsOffset + start + slot]');
    expect(advance).toContain('firstWallContact(start, proposed)');
    expect(sources.get('crowd-simulation-step-0-order-neighbors')).toContain(
      'atomicMin(&sortedRows'
    );
    expect(sources.get('crowd-simulation-step-0-gate-update')).toContain('LIVE_COUNT] != 0u');
    expect(sources.get('crowd-simulation-count')).toContain('atomicAdd(&occupancy');
    expect(Math.max(...Array.from(sources.values(), getStorageBindingCount))).toBeLessThanOrEqual(
      8
    );
  } finally {
    device.destroy();
  }
});

it('derives signed-row flow, missing cells, and density per square unit', () => {
  const result = simulateCrowdOnCPU(FLOW_FIXTURE);
  // Each one-second move at 0.7 units/s advances along negative world y.
  // The first rounded position is the starting point for the second step.
  const firstWorldY = Math.fround(38.5 - 0.7);
  const secondWorldY = Math.fround(firstWorldY - 0.7);
  expect(result.positions[0]).toBe(11);
  expect(result.positions[1]).toBe(secondWorldY);
  expect(result.arrived).toEqual([1, 0, 0]);
  expect(result.validity).toEqual([1, 0, 1]);
  expect(result.density.slice(8)).toEqual([0.25, NaN, NaN, NaN]);
  expect(result.arrivalCount).toBe(1);
  expect(result.invalidCount).toBe(1);
  expect(result.unresolvedCount).toBe(1);
  expect(result.complete).toBe(0);
  // On the point grid 10 is the first column's center. Its outside edge is at 11.
  const point = simulateCrowdOnCPU(POINT_GRID_FIXTURE);
  expect(point.positions).toEqual([10.25, 20.25]);
  expect(point.density[0]).toBe(0.25);
});

it('uses a published raster band for the shared route and a separate packed stack for destinations', () => {
  const {device, props, view} = makeConstructionFixture();
  try {
    const raster = new GPURaster({metadata: props.grid, bands: [props.navigation]});
    expect(raster.getBand(props.navigation.id).storage.kind).toBe('buffer');
    expect(() => new GPUCrowdSimulation({...props, grid: raster.metadata})).not.toThrow();

    const navigation = {
      kind: 'destination-stack' as const,
      count: 2,
      agentDestinationRows: view('uint32', 3),
      values: view('float32', 24),
      validity: view('uint32', 24)
    };
    expect(() => new GPUCrowdSimulation({...props, navigation})).not.toThrow();
    expect(
      () =>
        new GPUCrowdSimulation({
          ...props,
          navigation: {...props.navigation, storage: {kind: 'buffer', values: navigation.values}}
        })
    ).toThrow(/^crowd-simulation navigation\.storage\.values must have 12 rows/);
  } finally {
    device.destroy();
  }
});

it('validates destination count, packed fields, mapping shape and output aliases', () => {
  const {device, props, view} = makeConstructionFixture();
  try {
    const navigation = {
      kind: 'destination-stack' as const,
      count: 2,
      agentDestinationRows: view('uint32', 3),
      values: view('float32', 24),
      validity: view('uint32', 24)
    };
    const maximumDestinations = GPU_CROWD_SIMULATION_MAXIMUM_DESTINATION_COUNT;
    const maximumNavigationCells = GPU_CROWD_SIMULATION_MAXIMUM_NAVIGATION_CELL_COUNT;
    const build = (overrides: Partial<typeof navigation>) =>
      new GPUCrowdSimulation({...props, navigation: {...navigation, ...overrides}});
    expect(() => build({kind: 'unknown' as typeof navigation.kind})).toThrow(
      /^crowd-simulation navigation\.kind must be 'destination-stack'/
    );
    for (const count of [0, 1.5, maximumDestinations + 1]) {
      expect(() => build({count})).toThrow(
        /^crowd-simulation navigation\.count must be an integer in \[1, 16\]/
      );
    }
    expect(() => build({count: maximumDestinations + 1})).toThrow(
      expect.objectContaining({
        code: 'INTEGER_RANGE',
        path: 'navigation.count',
        received: 17,
        expected: {minimum: 1, maximum: maximumDestinations}
      })
    );
    const buildOversizedStack = () =>
      new GPUCrowdSimulation({
        ...props,
        grid: {...props.grid, width: 1024, height: 257},
        navigation: {...navigation, count: maximumDestinations}
      });
    expect(buildOversizedStack).toThrow(
      `crowd-simulation navigation.count * grid cell count must be at most ${maximumNavigationCells}`
    );
    expect(buildOversizedStack).toThrow(
      expect.objectContaining({
        code: 'INTEGER_RANGE',
        path: 'navigation.count * grid cell count',
        received: 4_210_688,
        expected: {maximum: maximumNavigationCells}
      })
    );
    expect(() => build({agentDestinationRows: undefined!})).toThrow(
      /^crowd-simulation navigation\.agentDestinationRows must be one packed view/
    );
    expect(() =>
      build({
        agentDestinationRows: view(
          'float32',
          3
        ) as unknown as typeof navigation.agentDestinationRows
      })
    ).toThrow(
      /^crowd-simulation navigation\.agentDestinationRows must be packed, uint32-aligned uint32/
    );
    expect(() => build({agentDestinationRows: view('uint32', 2)})).toThrow(
      /^crowd-simulation navigation\.agentDestinationRows must have 3 rows/
    );
    expect(() => build({values: view('float32', 12)})).toThrow(
      /^crowd-simulation navigation\.values must have 24 rows/
    );
    expect(() => build({validity: view('uint32', 12)})).toThrow(
      /^crowd-simulation navigation\.validity must have 24 rows/
    );
    expect(
      () =>
        new GPUCrowdSimulation({
          ...props,
          navigation,
          output: {...props.output, arrived: navigation.agentDestinationRows}
        })
    ).toThrow(/^crowd-simulation output\.arrived must use a distinct buffer from an input/);
  } finally {
    device.destroy();
  }
});

it('captures destination mapping and emits checked field addressing with a shared neighbor index', () => {
  const {device, graph, props, view} = makeConstructionFixture();
  try {
    const originalMapping = view('uint32', 3);
    const navigation = {
      kind: 'destination-stack' as const,
      count: 2,
      agentDestinationRows: originalMapping,
      values: view('float32', 24),
      validity: view('uint32', 24)
    };
    const contributor = new GPUCrowdSimulation({...props, navigation});
    navigation.count = 1;
    navigation.agentDestinationRows = view('uint32', 3);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const initialization = nodes.find(node => node.id.endsWith('-initial-agents'))!;
    const bindings = initialization.resources?.flatMap(resource =>
      'buffer' in resource ? [resource.buffer] : []
    );
    expect(bindings).toContain(originalMapping);
    expect(bindings).not.toContain(navigation.agentDestinationRows);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get('crowd-simulation-field')).toContain('index % 12u');
    expect(sources.get(initialization.id)).toContain('destinationRow < 2u');
    expect(sources.get(initialization.id)).toContain('const AGENT_STATE_STRIDE: u32 = 8u');
    expect(sources.get('crowd-simulation-step-0-advance')).toContain(
      'fieldOffset + destinationFieldOffset + rasterIndex(cell)'
    );
    expect(sources.get('crowd-simulation-density')).toContain('destinationRow < 2u');
    expect(nodes.filter(node => node.id.endsWith('-index-positions'))).toHaveLength(2);
    expect(nodes.filter(node => node.id.endsWith('-order-neighbors'))).toHaveLength(2);
  } finally {
    device.destroy();
  }
});

it('validates destination options on the logical operation before lowering', () => {
  const navigation = {
    kind: 'destination-stack' as const,
    count: 2,
    agentDestinationRows: 'destinationRows',
    values: 'cost'
  };
  const options: ConstructorParameters<typeof GPUCrowdSimulationOperation>[0] = {
    grid: FLOW_FIXTURE.grid,
    maximumSteps: 1,
    agentCount: 3,
    positions: 'initialPositions',
    velocities: 'initialVelocities',
    goals: 'goals',
    parameters: 'parameters',
    navigation,
    passability: {id: 'walls', format: 'uint32', storage: {kind: 'buffer', values: 'walls'}},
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
  };
  expect(
    () =>
      new GPUCrowdSimulationOperation({
        ...options,
        navigation: {...navigation, kind: 'unknown' as typeof navigation.kind}
      })
  ).toThrow(/^crowd-simulation navigation\.kind must be 'destination-stack'/);
  expect(
    () =>
      new GPUCrowdSimulationOperation({
        ...options,
        navigation: {...navigation, count: 0}
      })
  ).toThrow(/^crowd-simulation navigation\.count must be an integer in \[1, 16\]/);
  expect(
    () =>
      new GPUCrowdSimulationOperation({
        ...options,
        navigation: {...navigation, agentDestinationRows: ''}
      })
  ).toThrow(/^crowd-simulation inputs\.agentDestinationRows must be a non-empty graph value name/);
});

it('shares density feedback and repulsion across intersecting routes', () => {
  const crossing = simulateCrowdOnCPU(INTERSECTING_DESTINATIONS_FIXTURE);
  // Two agents in one cell halve the preferred 0.5 speed. Separation of 0.5 at radius 1
  // adds opposite row-axis corrections of 0.125 * (1 - 0.5).
  expect(crossing.velocities).toEqual([0.25, 0.0625, 0, 0.1875]);
  expect(crossing.positions).toEqual([1.5, 1.6875, 1.25, 1.3125]);
  expect(crossing.density[4]).toBe(2);
  expect(crossing.unresolvedCount).toBe(2);
  expect(crossing.complete).toBe(1);
});

it('reaches separate exits and stops after the last arrival', () => {
  const result = simulateCrowdOnCPU(SEPARATE_EXITS_FIXTURE);
  // Each route covers 1.75: 0.375 alone, four moves of 0.25 in the shared cell, then 0.375 alone.
  expect(result.positions).toEqual([2.5, 1.5, 1.5, 2.5]);
  expect(result.velocities).toEqual([0, 0, 0, 0]);
  expect(result.arrived).toEqual([1, 1]);
  expect(result.stepCount).toBe(6);
  expect(result.arrivalCount).toBe(2);
  expect(result.unresolvedCount).toBe(0);
  expect(result.density).toEqual(Array<number>(9).fill(0));
});

it('bins both capped coincident agents below the next cell boundary', () => {
  const result = simulateCrowdOnCPU(CAPPED_COINCIDENT_DESTINATIONS_FIXTURE);
  // Opposite corrections of 0.75 are capped at 0.5 - 2^-23 in the axial directions.
  expect(result.positions).toEqual([1 + 2 ** -23, 0.5, 2 - 2 ** -23, 0.5]);
  expect(result.density).toEqual([0, 2, 0, 0]);
});

it('predicts the direction of the second and third packed fields independently', () => {
  const fixture = THREE_DESTINATIONS_FIXTURE;
  // Each axis-aligned route advances 0.5 * (1 - 1/4) = 0.375 in one step.
  expect(simulateCrowdOnCPU(fixture).positions).toEqual([1.875, 1.5]);
  expect(
    simulateCrowdOnCPU({
      ...fixture,
      destinations: {count: 3, agentDestinationRows: [2]}
    }).positions
  ).toEqual([1.5, 1.875]);
});

it('respects selected costs for walls, initial and goal cells, and rejects missing destination rows', () => {
  const result = simulateCrowdOnCPU(DESTINATION_VALIDITY_FIXTURE);
  // Relaxation halves 0.25 velocity on the flat field. Only field 1 lets the agent enter cell 1.
  expect(result.positions.slice(0, 2)).toEqual([1, 0.5]);
  expect(result.positions[2]).toBeLessThan(1);
  expect(result.positions[2]).toBeGreaterThan(0.99999);
  expect(result.velocities.slice(0, 4)).toEqual([0.125, 0, 0, 0]);
  expect(result.validity).toEqual([1, 1, 0, 0, 0, 0]);
  expect(result.arrived).toEqual([0, 0, 0, 0, 0, 0]);
  expect(result.densityValidity).toEqual([1, 1, 1, 0]);
  expect(result.density).toEqual([1, 1, 0, NaN]);
  expect(result.invalidCount).toBe(4);
  expect(result.complete).toBe(0);
});

it('derives force across the bucket halo and an exact stop at jam density', () => {
  const halo = simulateCrowdOnCPU(HALO_FIXTURE);
  // Separation 0.5 at radius 1 gives equal outward corrections of magnitude 0.5 * 0.5.
  expect(halo.positions).toEqual([0.5, 1.5, 1.5, 1.5]);
  expect(halo.velocities).toEqual([-0.25, 0, 0.25, 0]);
  const jam = simulateCrowdOnCPU(JAM_FIXTURE);
  // Two in one cell stop. One at half jam speed advances 0.25 along the downhill axis.
  expect(jam.positions).toEqual([0.25, 0.5, 0.5, 0.5, 0.5, 2.5]);
  expect(jam.density[0]).toBe(2);
});

it('slides along a wall when the diagonal endpoint is open and detects a swept goal', () => {
  const wall = simulateCrowdOnCPU(WALL_FIXTURE);
  expect(wall.positions[0]).toBeLessThan(1);
  expect(wall.positions[0]).toBeGreaterThan(0.99999);
  expect(wall.positions[1]).toBe(1);
  expect(wall.velocities).toEqual([0, 0.125]);
  expect(wall.density[1]).toBeNaN();
  expect(wall.density[4]).toBe(1);
  const goal = simulateCrowdOnCPU(GOAL_FIXTURE);
  // The preferred displacement is 0.375. The goal at 0.75 precedes the blocking edge at 1.
  expect(goal.positions).toEqual([0.75, 0.5]);
  expect(goal.arrived).toEqual([1]);
  expect(goal.arrivalCount).toBe(1);
  expect(goal.density).toEqual([0]);
});

it('distinguishes rounded position increments from velocity and bins representable positions', () => {
  const speed = simulateCrowdOnCPU(SPEED_CAP_FIXTURE);
  expect(speed.positions[0]).toBe(2048.5 + 1 / 4096);
  expect(speed.velocities).toEqual([0.65625, 0]);
  const represented = simulateCrowdOnCPU(REPRESENTABLE_POSITION_FIXTURE);
  expect(represented.positions).toEqual([500_001, 0.5]);
  expect(represented.density).toEqual([0, 1]);
});

it('retains the lowest row IDs for repulsion while counting every live agent', () => {
  const crowd = simulateCrowdOnCPU(OVERFLOW_FIXTURE);
  expect(crowd.candidateOverflow).toBe(1);
  expect(crowd.complete).toBe(0);
  expect(crowd.density[5]).toBe(34);
  expect(crowd.positions.slice(0, 2)).toEqual([1.25, 1.5]);
  // Row 16 sees 16 lower IDs and 15 higher IDs among the first 32 IDs, including itself.
  expect(crowd.positions.slice(32, 34)).toEqual([1.75, 1.5]);
  expect(crowd.positions.slice(64, 68)).toEqual([1.75, 1.5, 1.75, 1.5]);
});
