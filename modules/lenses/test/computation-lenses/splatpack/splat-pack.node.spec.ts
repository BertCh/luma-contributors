// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatCollisionQuery,
  GPUSplatRelight,
  GPUSplatTrainingStep,
  GPUSplatWalkableSurface
} from '@luma-contributors/analysis/splat-analysis';
import {createNullWebGPUDevice} from '@luma-contributors/analysis/testing';
import {expect, it} from 'vitest';
import {getLensScenario} from '../../../src/computation-lenses/registry-implementation';
import {
  getSplatViewPack,
  SPLAT_COLLISION_QUERY_SCENARIO_ID,
  SPLAT_RELIGHT_SCENARIO_ID,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID,
  SPLAT_WALKABLE_SURFACE_SCENARIO_ID
} from '../../../src/computation-lenses/scenarios/splat-analysis/index';
import {SplatLensSession} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-lens-session';
import {createSplatCollisionFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-collision-query.run';
import {createSplatRelightFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-relight.run';
import {createSplatTrainingFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-training-step.run';
import {createSplatWalkableFixture} from '../../../src/computation-lenses/scenarios/splat-analysis/splat-walkable-surface.run';
import {declareLensScenario} from '../scenario-declaration.test-utils';
import {
  getCollisionOracle,
  getRelightOracle,
  getTrainingOracle,
  getTrainingStateBefore,
  getWalkableOracle
} from './splat-pack-oracle';

it('registers five additive scenarios in a single splat view pack', () => {
  const pack = getSplatViewPack();
  expect(pack.id).toBe('splat-analysis');
  expect(Object.keys(pack.operators!)).toEqual([
    'GPUSplatRelight',
    'GPUSplatWalkableSurface',
    'GPUSplatTrainingStep',
    'GPUSplatCollisionQuery'
  ]);
  const ids = [
    SPLAT_RELIGHT_SCENARIO_ID,
    SPLAT_WALKABLE_SURFACE_SCENARIO_ID,
    SPLAT_TRAINING_STEP_SCENARIO_ID,
    SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
    SPLAT_COLLISION_QUERY_SCENARIO_ID
  ];
  expect(ids).toEqual([
    'splat-analysis.splat-relight',
    'splat-analysis.splat-walkable-surface',
    'splat-analysis.splat-training-step',
    'splat-analysis.splat-training-step.candidate-overflow',
    'splat-analysis.splat-collision-query'
  ]);
  for (const id of ids) {
    const scenario = getLensScenario(id)!;
    expect(scenario.entry).toBe(pack.id);
    expect(scenario.dataset?.licence).toBe('MIT');
    expect(scenario.rungs).toEqual(['result', 'datum', 'formula', 'kernel', 'graph', 'table']);
    expect(pack.formulas?.[scenario.element]).toMatchObject({derivation: 'curated'});
  }
});

it('declares the relighting kernels and observation fields before GPU execution', async () => {
  const scenario = getLensScenario(SPLAT_RELIGHT_SCENARIO_ID)!;
  const {record, captureNames} = await declareLensScenario(scenario);
  const shade = record.graphs[0].nodes.find(node => node.id === 'gpu-splat-relight-shade');
  expect(shade?.source).toBeDefined();
  expect(shade?.bindings?.map(binding => binding.name)).toEqual(
    expect.arrayContaining(['preparedRows', 'normals', 'sourceColors'])
  );
  expect(captureNames).toEqual(
    expect.arrayContaining(['relitColors', 'solarValidity', 'inputIncomplete', 'candidateOverflow'])
  );
});

it('records the collision kernels under their public operation name', async () => {
  const scenario = getLensScenario(SPLAT_COLLISION_QUERY_SCENARIO_ID)!;
  const {record} = await declareLensScenario(scenario);
  const prepare = record.graphs[0].nodes.find(
    node => node.id === 'GPUSplatCollisionQuery-prepare-scene'
  );
  expect(prepare?.op ?? prepare?.workload?.operation).toBe('GPUSplatCollisionQuery');
});

it('distinguishes lighting, headroom, depth order, refusal and contact analytically', () => {
  const relight = getRelightOracle();
  expect(relight.relitColors[0]).toBeGreaterThan(relight.relitColors[4]);
  expect(relight.relitColors[4]).toBeCloseTo((relight.relitColors[0] + 0.77 / 4) / 2, 12);
  expect(relight.relitColors.slice(8)).toEqual([
    0.77 / 4,
    0.65 / 4,
    0.44 / 4,
    0.97,
    NaN,
    NaN,
    NaN,
    0
  ]);
  const walkable = getWalkableOracle();
  expect(walkable.validity).toEqual([1, 1, 0]);
  expect(walkable.elevation).toEqual([0.75, 0.75, NaN]);
  expect(walkable.regionLabels).toEqual([0, 0, 0xffffffff]);

  const training = getTrainingOracle(false);
  const refused = getTrainingOracle(true);
  expect(training.renderedColors).toEqual([0.5, 0, 0.25]);
  expect(training.loss).toEqual([0.25]);
  expect(training.weights[0]).toBeGreaterThan(0);
  expect(training.weights[2]).toBeLessThan(1);
  expect(training.weights[12]).toBeGreaterThan(0);
  expect(refused.weights[12]).toBe(0);
  expect(refused.renderedColors).toEqual([0.5, 0, 0]);
  expect(refused.loss).toEqual([NaN]);
  expect(refused.optimizerInvalidCount).toEqual([1]);
  const resumedState = getTrainingStateBefore(true);
  expect(refused.firstMoment.slice(0, 3)).toEqual([1 / 64, -2 / 64, 3 / 64]);
  expect(refused.secondMoment.slice(0, 3)).toEqual([1 / 128, 2 / 128, 3 / 128]);
  expect(refused.lossHistory).toEqual([0.375, NaN, NaN]);
  expect(refused.iterationCount).toEqual(resumedState.iterationCount);
  expect(resumedState.optimizerInvalidCount).toEqual([0]);

  const collision = getCollisionOracle();
  expect(collision.nearestMargin).toEqual([-1, 0, 2 ** -15 + 2 ** -32, 1.25, NaN]);
  expect(collision.collides).toEqual([1, 1, 1, 0, 0]);
  expect(collision.collisionCount).toEqual([1, 1, 1, 0, 0]);
  expect(collision.overflow).toEqual([1]);
});

it('accepts the fixture contracts and preserves each operator’s named construction refusal', () => {
  const device = createNullWebGPUDevice();
  const sessions = Array.from(
    {length: 4},
    () => new SplatLensSession(new GPUCommandGraph<undefined>(device))
  );
  try {
    const relight = createSplatRelightFixture(sessions[0]);
    expect(new GPUSplatRelight(relight).id).toBe('gpu-splat-relight');
    expect(
      () =>
        new GPUSplatRelight({
          ...relight,
          parameters: createTransientView(sessions[0].graph, 'short-light', 'float32', 12)
        })
    ).toThrow(/^gpu-splat-relight parameters must have 13 rows/);

    const walkable = createSplatWalkableFixture(sessions[1]);
    expect(new GPUSplatWalkableSurface(walkable).id).toBe('gpu-splat-walkable-surface');
    expect(() => new GPUSplatWalkableSurface({...walkable, layerCount: 65})).toThrow(
      /^gpu-splat-walkable-surface layerCount must be an integer in \[1, 64\]/
    );

    const training = createSplatTrainingFixture(sessions[2], 2);
    expect(new GPUSplatTrainingStep(training).id).toBe('gpu-splat-training-step');
    expect(() => new GPUSplatTrainingStep({...training, maximumTileSplats: 0})).toThrow(
      /^gpu-splat-training-step maximumTileSplats must be an integer in \[1, 64\]/
    );

    const collision = createSplatCollisionFixture(sessions[3]);
    expect(new GPUSplatCollisionQuery(collision).id).toBe('gpu-splat-collision-query');
    expect(
      () => new GPUSplatCollisionQuery({...collision, search: 'grid' as 'exhaustive'})
    ).toThrow(/^gpu-splat-collision-query search must be 'exhaustive'/);
  } finally {
    for (const session of sessions) session.destroy();
    device.destroy();
  }
});
