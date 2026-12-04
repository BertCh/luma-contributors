// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPUTrajectoryClosestApproach,
  GPUTrajectoryRecursions
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {getLensScenario} from '../../src/computation-lenses/index';
import '../../src/computation-lenses/scenarios/index';
import {evaluateGuards} from '../../src/computation-views/guards/guards';
import {
  getSpatialGuardMetadata,
  SPATIAL_GUARDS
} from '../../src/gpu-spatial-analysis/computation-pack/guards';
import {declareLensScenario} from '../computation-lenses/scenario-declaration.test-utils';
import {runExample as runEncounterExample} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/crossing-encounters.example';
import {runExample as runRecursionExample} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/crossing-recursions.example';
import {
  ENCOUNTER_SETTINGS,
  PAIR_CAPACITY,
  RECURSION_SETTINGS,
  TEMPORAL_CONTEXT
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/crossing-fixture';
import {
  CROSSING_ENCOUNTER_SCENARIO,
  CROSSING_RECURSION_SCENARIO
} from '../../src/computation-lenses/scenarios/gpu-spatial-analysis/trajectory-intervals/trajectory-intervals-scenarios';
import {
  referenceCrossing,
  referenceOffsetCrossing,
  referenceRecursions
} from './trajectory-intervals-reference';

test('the public scenario index discovers both trajectory interval examples', () => {
  // Descriptor imports are side-effect free. Only the public scenario index can register them here.
  for (const scenario of [CROSSING_ENCOUNTER_SCENARIO, CROSSING_RECURSION_SCENARIO]) {
    expect(getLensScenario(scenario.id), scenario.id).toBe(scenario);
  }
});

test('the analytic crossing distinguishes total time, earliest closest time and track IDs', () => {
  expect(referenceCrossing()).toMatchObject({
    intervals: [
      [12, 16],
      [20, 24]
    ],
    pairTracks: [1],
    pairPartners: [2],
    firstTimes: [2],
    closestTimes: [4],
    durations: [8]
  });
  expect(referenceOffsetCrossing()).toMatchObject({
    intervals: [
      [13, 15],
      [21, 23]
    ],
    firstTimes: [3],
    minimumDistances: [0.75],
    durations: [4]
  });
  expect(referenceRecursions()).toEqual({
    revisits: [0, 0, 1, 0, 1, 0, 0],
    residenceTimes: [24, 24, 4, 4, 4, 12, 12],
    firstPassageTimes: [24, 0, 2, 2, 0, 12, 0],
    firstPassageCensored: [1, 1, 0, 0, 1, 1, 1],
    candidateOverflow: [0]
  });
});

test('the encounter and recursion outputs retain the existing construction limits', async () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const tracks = {
      positions: createTransientView(graph, 'positions', 'float32x2', 7),
      timestamps: createTransientView(graph, 'timestamps', 'uint32x2', 7),
      trackOffsets: createTransientView(graph, 'trackOffsets', 'uint32', 4),
      temporalContext: TEMPORAL_CONTEXT
    };
    const distance = createTransientView(graph, 'distance', 'float32', 1);
    const output = await runEncounterExample(graph, tracks, distance, {
      ...ENCOUNTER_SETTINGS,
      pairCapacity: PAIR_CAPACITY
    });
    const props = {...tracks, ...ENCOUNTER_SETTINGS, distance, output};
    const wrongLengthTime = createTransientView(graph, 'wrongLengthTime', 'float32', 2);
    const wrongLengthStatus = createTransientView(graph, 'wrongLengthStatus', 'uint32', 2);
    expect(() => new GPUTrajectoryClosestApproach({...props, timeCellSize: 0})).toThrow(
      'trajectory-closest-approach timeCellSize must be a positive finite number'
    );
    expect(
      () =>
        new GPUTrajectoryClosestApproach({
          ...props,
          output: {...output, pairs: {...output.pairs, firstTimes: wrongLengthTime}}
        })
    ).toThrow('trajectory-closest-approach pairs.firstTimes length must equal the capacity');
    expect(
      () =>
        new GPUTrajectoryClosestApproach({
          ...props,
          output: {...output, status: {...output.status, entryOverflow: wrongLengthStatus}}
        })
    ).toThrow(
      'trajectory-closest-approach output.status.entryOverflow must contain exactly one uint32 row'
    );

    const recursionGraph = new GPUCommandGraph(device);
    const recursionTracks = {
      positions: createTransientView(recursionGraph, 'positions', 'float32x2', 7),
      timestamps: createTransientView(recursionGraph, 'timestamps', 'uint32x2', 7),
      trackOffsets: createTransientView(recursionGraph, 'trackOffsets', 'uint32', 4),
      temporalContext: TEMPORAL_CONTEXT
    };
    const radii = createTransientView(recursionGraph, 'radii', 'float32', 1);
    const recursionOutput = await runRecursionExample(
      recursionGraph,
      recursionTracks,
      radii,
      RECURSION_SETTINGS.maximumTrackSegments
    );
    expect(
      () =>
        new GPUTrajectoryRecursions({
          ...recursionTracks,
          radii,
          output: {...recursionOutput, firstPassageTimes: undefined}
        })
    ).toThrow(
      'trajectory-recursions output.firstPassageCensored requires output.firstPassageTimes'
    );
  } finally {
    device.destroy();
  }
});

test.each([
  {
    scenario: CROSSING_ENCOUNTER_SCENARIO,
    element: 'GPUTrajectoryClosestApproach',
    formula: 's3.trajectory-closest-approach',
    outputs: [
      'pairTracks',
      'pairPartners',
      'firstTimes',
      'closestTimes',
      'durations',
      'minimumDistances'
    ],
    status: {
      pairCount: 'trajectory-closest-approach-publish',
      pairRequiredCount: 'trajectory-closest-approach-publish',
      pairOverflow: 'trajectory-closest-approach-publish',
      entryOverflow: 'trajectory-closest-approach-status',
      hitOverflow: 'trajectory-closest-approach-status',
      candidateOverflow: 'trajectory-closest-approach-status'
    },
    parameter: 'distance'
  },
  {
    scenario: CROSSING_RECURSION_SCENARIO,
    element: 'GPUTrajectoryRecursions',
    formula: 's3.trajectory-recursions',
    outputs: ['revisits', 'firstPassageTimes', 'firstPassageCensored', 'residenceTimes'],
    status: {candidateOverflow: 'trajectory-recursions-candidate-overflow'},
    parameter: 'radius'
  }
])('$scenario.id declares the formula and reads named GPU outputs through a snapshot tap', async ({
  scenario,
  element,
  formula,
  outputs,
  status,
  parameter
}) => {
  expect(scenario.element).toBe(element);
  expect(scenario.rungs).toEqual(['result', 'datum', 'formula', 'kernel', 'graph']);
  expect((await scenario.load()).describeStructure).toBeTypeOf('function');
  const {record, captureNames, missingChoices} = await declareLensScenario(scenario);
  expect(missingChoices).toEqual([]);
  expect(record.refs.formulas.map(reference => reference.id)).toContain(formula);
  expect(record.choices).toContainEqual(expect.objectContaining({name: parameter, value: 2}));
  expect(getSpatialGuardMetadata(record)).toMatchObject({
    coordinateModel: 'projected',
    coordinateFrame: 'synthetic local Cartesian metres'
  });
  expect(evaluateGuards([SPATIAL_GUARDS['coordinate-model']], {metadata: {}, record})).toEqual([
    expect.objectContaining({guardId: 'coordinate-model', status: 'pass'})
  ]);
  const names = [
    'positions',
    'timestamps',
    'trackOffsets',
    parameter,
    ...outputs,
    ...Object.keys(status)
  ];
  expect(captureNames).toEqual(names.sort());
  const {nodes} = record.graphs[0];
  const snapshot = nodes.find(node => node.id === `${scenario.id}-snapshot-tap`);
  expect(snapshot?.reads).toEqual(expect.arrayContaining(names));
  for (const name of [...outputs, ...Object.keys(status)]) {
    const writers = nodes.filter(node => node.writes?.includes(name));
    const finalWriter = writers.at(-1);
    expect(finalWriter, name).toBeDefined();
    const expectedWriter = Object.entries(status).find(([statusName]) => statusName === name)?.[1];
    if (expectedWriter) expect(finalWriter?.id, name).toBe(expectedWriter);
    expect(nodes.indexOf(finalWriter!), name).toBeLessThan(nodes.indexOf(snapshot!));
  }
});
