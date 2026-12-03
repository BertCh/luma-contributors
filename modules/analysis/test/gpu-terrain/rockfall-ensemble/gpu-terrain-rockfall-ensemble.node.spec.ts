// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {describe, expect, it} from 'vitest';
import {createTransientView} from '@luma.gl/graph/gpu-core';
import {GPUTerrainRockfallEnsemble} from '../../../src/gpu-terrain/rockfall-ensemble/gpu-terrain-rockfall-ensemble';
import {
  ROCKFALL_SAMPLE_BODY,
  ROCKFALL_STATUS_BODY
} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-kernels';
import {ROCKFALL_SEGMENT_WGSL} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-segments';
import {
  captureRockfallReleaseZones,
  captureRockfallSettings,
  cookRockfallDem,
  getRockfallBasis,
  getRockfallLaunchState,
  getRockfallParameterValues,
  ROCKFALL_ENSEMBLE_ID
} from '../../../src/gpu-terrain/rockfall-ensemble/terrain-rockfall-ensemble-parameters';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {makeRockfallFixture, ROCKFALL_TEST_GRID} from './rockfall-ensemble-fixture';
import {
  computeRockfallRasterReference,
  getBallisticRockfallSamples,
  getRockfallReferenceWorldPosition
} from './rockfall-ensemble-oracle';

type Fixture = ReturnType<typeof makeRockfallFixture>;

describe('GPUTerrainRockfallEnsemble construction', () => {
  const refusals: [string, (fixture: Fixture) => void][] = [
    [
      'id must be nonempty',
      ({props}) => {
        props.id = '';
      }
    ],
    [
      'grid.width',
      ({props}) => {
        props.grid.width = 1;
      }
    ],
    [
      'grid.height',
      ({props}) => {
        props.grid.height = 1;
      }
    ],
    [
      'grid affine',
      ({props}) => {
        props.grid.affine = [1, 0, NaN, 0, 1, 0];
      }
    ],
    [
      'grid.affine column spacing',
      ({props}) => {
        props.grid.affine = [0, 1, 0, 0, 1, 0];
      }
    ],
    [
      'grid.affine row spacing',
      ({props}) => {
        props.grid.affine = [1, 0, 0, 0, 0, 0];
      }
    ],
    [
      'grid.affine axis sine',
      ({props}) => {
        props.grid.affine = [1, 2, 0, 0, 0, 0];
      }
    ],
    [
      'cellSizeMode must be uniform',
      ({props}) => {
        props.cellSizeMode = 'geographic';
      }
    ],
    [
      'does not support longitude-latitude coordinates',
      ({props}) => {
        props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'};
      }
    ],
    [
      'maximumIterations',
      ({props}) => {
        props.maximumIterations = 513;
      }
    ],
    [
      'settings.radius',
      ({props}) => {
        props.settings.radius = 1.5;
      }
    ],
    [
      'settings.mass',
      ({props}) => {
        props.settings.mass = 0;
      }
    ],
    [
      'settings.releaseHeight',
      ({props}) => {
        props.settings.releaseHeight = -1;
      }
    ],
    [
      'settings.initialVelocity[1]',
      ({props}) => {
        props.settings.initialVelocity = [0, Infinity, 0];
      }
    ],
    [
      'settings.velocityJitter',
      ({props}) => {
        props.settings.velocityJitter = -1;
      }
    ],
    [
      'settings.seed',
      ({props}) => {
        props.settings.seed = 2 ** 32;
      }
    ],
    [
      'settings.gravity',
      ({props}) => {
        props.settings.gravity = -1;
      }
    ],
    [
      'settings.timeStep',
      ({props}) => {
        props.settings.timeStep = 0;
      }
    ],
    [
      'settings.restitution',
      ({props}) => {
        props.settings.restitution = 1.5;
      }
    ],
    [
      'settings.friction',
      ({props}) => {
        props.settings.friction = -0.5;
      }
    ],
    [
      'settings.damping',
      ({props}) => {
        props.settings.damping = -1;
      }
    ],
    [
      'settings.sleepAfter',
      ({props}) => {
        props.settings.sleepAfter = -1;
      }
    ],
    [
      'settings.maximumTerrainTestsPerPair',
      ({props}) => {
        props.settings.maximumTerrainTestsPerPair = 0;
      }
    ],
    [
      'releaseZones length',
      ({props}) => {
        props.releaseZones = [];
      }
    ],
    [
      'releaseZones[0].cells length',
      ({props}) => {
        props.releaseZones = [{cells: [], realizationCount: 1}];
      }
    ],
    [
      'releaseZones[0].cells[0]',
      ({props}) => {
        props.releaseZones = [{cells: [-1], realizationCount: 1}];
      }
    ],
    [
      'releaseZones[0].realizationCount',
      ({props}) => {
        props.releaseZones = [{cells: [0], realizationCount: 0}];
      }
    ],
    [
      'releaseZones total realizationCount',
      ({props}) => {
        props.releaseZones = [
          {cells: [0], realizationCount: 32767},
          {cells: [1], realizationCount: 1}
        ];
      }
    ],
    [
      'must be unique across releaseZones',
      ({props}) => {
        props.releaseZones = [
          {cells: [1], realizationCount: 1},
          {cells: [1], realizationCount: 1}
        ];
      }
    ],
    [
      'elevation.scale and elevation.offset',
      ({props}) => {
        props.elevation.scale = 2;
      }
    ],
    [
      'elevation.id must be nonempty',
      ({props}) => {
        props.elevation.id = '';
      }
    ],
    [
      'elevation.noDataValue',
      ({props}) => {
        props.elevation.noDataValue = Infinity;
      }
    ],
    [
      'elevation.storage.values must be a fixed readable buffer import',
      ({graph, props}) => {
        props.elevation.storage.values = createTransientView(graph, 'unreadable', 'float32', 28);
      }
    ],
    [
      'output.reachProbability must have 28 rows',
      ({props, graph}) => {
        props.output.reachProbability = createTransientView(graph, 'short-output', 'float32', 27);
      }
    ],
    [
      'output.stoppingCounts must use a distinct buffer',
      ({props}) => {
        props.output.stoppingCounts = props.output.passageCounts;
      }
    ],
    [
      'output.status.complete must have 1 rows',
      ({props, graph}) => {
        props.output.status.complete = createTransientView(graph, 'two-status-rows', 'uint32', 2);
      }
    ],
    [
      'output.status.overflow is unsupported',
      ({props}) => {
        Object.assign(props.output.status, {overflow: props.output.status.complete});
      }
    ],
    [
      'maximumResidentBytes',
      ({props}) => {
        props.maximumResidentBytes = 1;
      }
    ]
  ];

  it.each(refusals)('refuses %s before cooking or compiling', async (message, alter) => {
    const fixture = makeRockfallFixture(createNullWebGPUDevice());
    try {
      alter(fixture);
      const expected = new RegExp(
        `^${ROCKFALL_ENSEMBLE_ID} .*${message.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}`
      );
      await expect(GPUTerrainRockfallEnsemble.create(fixture.graph, fixture.props)).rejects.toThrow(
        expected
      );
    } finally {
      fixture.destroy();
    }
  });

  it('refuses packed input with the wrong numeric format even if its size is correct', async () => {
    const fixture = makeRockfallFixture(createNullWebGPUDevice());
    try {
      fixture.props.elevation.storage.values = fixture.mask
        .view as unknown as typeof fixture.elevation.view;
      await expect(GPUTerrainRockfallEnsemble.create(fixture.graph, fixture.props)).rejects.toThrow(
        /GPUTerrainRockfallEnsemble elevation\.storage\.values.*float32/
      );
    } finally {
      fixture.destroy();
    }
  });

  it('bounds the exact visitation table independently of the allowed individual dimensions', async () => {
    const grid = {...ROCKFALL_TEST_GRID, width: 96, height: 96};
    const fixture = makeRockfallFixture(createNullWebGPUDevice(), grid);
    try {
      fixture.props.releaseZones = [{cells: [100], realizationCount: 32767}];
      await expect(GPUTerrainRockfallEnsemble.create(fixture.graph, fixture.props)).rejects.toThrow(
        'GPUTerrainRockfallEnsemble grid cell count × releaseZones visitation bytes must be an integer in [4, 33554432]'
      );
    } finally {
      fixture.destroy();
    }
  });

  it('sizes the sphere above affine-transformed incident planes and uses a repeatable seed', () => {
    const grid = {...ROCKFALL_TEST_GRID, width: 3, height: 3};
    const basis = getRockfallBasis(ROCKFALL_ENSEMBLE_ID, grid);
    const settings = captureRockfallSettings(
      ROCKFALL_ENSEMBLE_ID,
      {
        radius: 0.125,
        mass: 2,
        releaseHeight: 0,
        seed: 54321,
        velocityJitter: 5
      },
      basis
    );
    // Local world x is 0.5 * column + 2 * row, and z = 2x. Plane normal length is sqrt(5).
    const dem = cookRockfallDem(
      ROCKFALL_ENSEMBLE_ID,
      grid,
      basis,
      Float32Array.of(100, 101, 102, 104, 105, 106, 108, 109, 110),
      undefined,
      undefined
    );
    const {zones, realizationCount} = captureRockfallReleaseZones(
      ROCKFALL_ENSEMBLE_ID,
      [{cells: [4], realizationCount: 3}],
      9
    );
    const launch = getRockfallLaunchState(
      ROCKFALL_ENSEMBLE_ID,
      dem,
      basis,
      zones,
      realizationCount,
      settings
    );
    expect(Array.from(launch.position.slice(0, 2))).toEqual([2.5, 1]);
    expect(launch.position[2]).toBeCloseTo(5 + Math.sqrt(5) / 8, 5);
    expect(Array.from(launch.position.slice(3, 8))).toEqual([0.125, 0, 0, 0, 0]);
    expect(launch.velocity[3]).toBe(0.5);
    expect(Math.abs(launch.velocity[0])).toBeLessThanOrEqual(5);
    expect(
      getRockfallLaunchState(ROCKFALL_ENSEMBLE_ID, dem, basis, zones, realizationCount, settings)
    ).toEqual(launch);
    const differentLaunch = getRockfallLaunchState(
      ROCKFALL_ENSEMBLE_ID,
      dem,
      basis,
      zones,
      realizationCount,
      {...settings, seed: 54322}
    );
    expect(differentLaunch.velocity).not.toEqual(launch.velocity);
    expect(
      Array.from(getRockfallParameterValues(basis, settings, dem, 0.0125).slice(0, 6))
    ).toEqual([-0, 1, 0.5, -0.25, 2, Math.fround(0.0125)]);
  });

  it('launches a sphere directly above a finite summit without adding an artificial drop', () => {
    const grid = {...ROCKFALL_TEST_GRID, width: 3, height: 3, affine: [1, 0, 0, 0, 1, 0] as const};
    const basis = getRockfallBasis(ROCKFALL_ENSEMBLE_ID, grid);
    const settings = captureRockfallSettings(
      ROCKFALL_ENSEMBLE_ID,
      {mass: 2, radius: 0.25, releaseHeight: 0},
      basis
    );
    const dem = cookRockfallDem(
      ROCKFALL_ENSEMBLE_ID,
      grid,
      basis,
      Float32Array.of(0, 0, 0, 0, 10, 0, 0, 0, 0),
      undefined,
      undefined
    );
    const launch = getRockfallLaunchState(
      ROCKFALL_ENSEMBLE_ID,
      dem,
      basis,
      [{cells: [4], realizationCount: 1}],
      1,
      settings
    );
    // All actual terrain is at or below 10 m. The sphere's lowest point touches the summit.
    expect(launch.position[2]).toBeCloseTo(10.25, 5);
  });

  it('rejects releases over no-data or isolated vertices without incident surface', () => {
    const grid = {...ROCKFALL_TEST_GRID, width: 2, height: 2};
    const basis = getRockfallBasis(ROCKFALL_ENSEMBLE_ID, grid);
    const settings = captureRockfallSettings(ROCKFALL_ENSEMBLE_ID, {radius: 0.125, mass: 1}, basis);
    const dem = cookRockfallDem(
      ROCKFALL_ENSEMBLE_ID,
      grid,
      basis,
      Float32Array.of(2, 2, 2, 2),
      Uint32Array.of(1, 0, 0, 0),
      undefined
    );
    expect(() =>
      getRockfallLaunchState(
        ROCKFALL_ENSEMBLE_ID,
        dem,
        basis,
        [{cells: [1], realizationCount: 1}],
        1,
        settings
      )
    ).toThrow('GPUTerrainRockfallEnsemble releaseZones cell 1 must have a valid elevation sample');
    expect(() =>
      getRockfallLaunchState(
        ROCKFALL_ENSEMBLE_ID,
        dem,
        basis,
        [{cells: [0], realizationCount: 1}],
        1,
        settings
      )
    ).toThrow(
      'GPUTerrainRockfallEnsemble releaseZones cell 0 must belong to at least one valid terrain triangle'
    );
  });

  it('keeps the per-trajectory step parallel and uses an atomic test-and-set before incrementing reach', () => {
    expect(ROCKFALL_SEGMENT_WGSL).toMatch(/atomicOr\(&visitation\[visitationWord\], bit\)/);
    expect(ROCKFALL_SEGMENT_WGSL).toMatch(/\(previouslyVisited & bit\) == 0u/);
    expect(ROCKFALL_SEGMENT_WGSL).toMatch(/atomicMax\(&cellLedger\[cellWord \+ 2u\]/);
    expect(ROCKFALL_SEGMENT_WGSL).toContain('interval < 256u');
    expect(ROCKFALL_SAMPLE_BODY).not.toMatch(/\b(?:for\s*\(|while\s*\(|loop\s*\{)/);
    expect(ROCKFALL_STATUS_BODY).toContain('activeCount == 0u && terminalUnresolved == 0u');
  });
});

describe('rockfall CPU oracle', () => {
  it('counts release, dwell, re-entry and rotational energy while preserving no-data uncertainty', () => {
    const grid = {...ROCKFALL_TEST_GRID, width: 3, height: 2};
    const atColumn = (column: number) => getRockfallReferenceWorldPosition(grid, column, 0);
    const result = computeRockfallRasterReference(
      grid,
      [1, 1, 0, 1, 1, 1],
      [
        [
          {position: atColumn(0), velocity: [2, 0, 0]},
          {position: atColumn(1), velocity: [0, 0, 0], spin: [0, 10, 0]},
          {position: atColumn(0), velocity: [3, 0, 0]},
          {position: atColumn(0), velocity: [0, 0, 0], supportedRest: true}
        ],
        [
          {position: atColumn(1), velocity: [0, 0, 0]},
          {position: atColumn(2), velocity: [0, 0, 0]}
        ]
      ],
      6,
      2,
      0.5
    );
    expect(result.reachProbability).toEqual([0.5, 1, NaN, 0, 0, 0]);
    expect(result.passageCounts).toEqual([2, 2, 0, 0, 0, 0]);
    expect(result.stoppingCounts).toEqual([1, 0, 0, 0, 0, 0]);
    // The return enters cell zero halfway from 10 J to 9 J, at its 9.5 J peak.
    expect(result.maximumKineticEnergy).toEqual([9.5, 10, NaN, 0, 0, 0]);
    expect(result.status).toEqual({
      complete: 0,
      converged: 0,
      iterationCount: 3,
      iterationLimitReached: 0,
      unresolvedCount: 1,
      invalidCount: 0,
      approximation: 1
    });
  });

  it('publishes partial coverage when a ballistic path is still in the domain at its budget', () => {
    const start = getRockfallReferenceWorldPosition(ROCKFALL_TEST_GRID, 1, 1);
    const path = getBallisticRockfallSamples(start, [1.25, 2.5, 0], 0.25, 3);
    const result = computeRockfallRasterReference(
      ROCKFALL_TEST_GRID,
      Array<number>(28).fill(1),
      [path],
      3,
      2,
      0.125
    );
    expect(result.passageCounts.slice(7, 14)).toEqual([0, 1, 1, 1, 0, 0, 0]);
    expect(result.status).toMatchObject({
      complete: 0,
      iterationCount: 3,
      iterationLimitReached: 1,
      unresolvedCount: 1
    });
  });

  it('uses the release pose and launch energy when the step budget is zero', () => {
    const start = getRockfallReferenceWorldPosition(ROCKFALL_TEST_GRID, 1, 1);
    const path = getBallisticRockfallSamples(start, [2, 0, 0], 0.25, 3);
    const result = computeRockfallRasterReference(
      ROCKFALL_TEST_GRID,
      Array<number>(28).fill(1),
      [path],
      0,
      2,
      0.125
    );
    expect(result.passageCounts[8]).toBe(1);
    expect(result.passageCounts.reduce((total, count) => total + count, 0)).toBe(1);
    expect(result.maximumKineticEnergy[8]).toBe(4);
    expect(result.status).toMatchObject({
      complete: 0,
      iterationCount: 0,
      iterationLimitReached: 1,
      unresolvedCount: 1
    });
  });
});
