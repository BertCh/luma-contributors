// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  getGPUSplatCollisionQueryParameterValues,
  GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
  type GPUSplatCollisionQueryProps
} from '@luma-contributors/analysis/splat-analysis';
import type {LensScenarioRunOptions} from '../../types';
import {SPLAT_COLLISION_DATASET, SPLAT_COLLISION_QUERY_SCENARIO_ID} from './scenario-ids';
import {runSplatLens, type SplatLensSession} from './splat-lens-session';
import {runExample} from './splat-collision-query.example';

const SCENE_COUNT = 2;
const QUERY_COUNT = 5;
const SETTINGS = {sigmaLevel: 2, maximumCollisionCount: 1};
const POSES = {
  id: 'poses',
  label: 'Overlap, exact touch, within tolerance, separated and invalid poses',
  size: QUERY_COUNT,
  indexSpace: '1d'
} as const;

export function createSplatCollisionFixture(
  columns: SplatLensSession
): GPUSplatCollisionQueryProps {
  const splats = {keySpace: 'splats'};
  const poses = {keySpace: POSES.id};
  const status = {keySpace: 'status'};
  return {
    search: 'exhaustive',
    scene: {
      positions: columns.input('positions', 'float32x3', Float32Array.of(0, 0, 0, 2, 0, 0), splats),
      scales: columns.input('scales', 'float32x3', new Float32Array(SCENE_COUNT * 3).fill(0.5), {
        ...splats,
        meaning: 'One-sigma radii. The occupied radius is one metre at two sigma'
      }),
      rotations: columns.input(
        'rotations',
        'float32x4',
        Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0),
        splats
      ),
      opacities: columns.input('opacities', 'float32', Float32Array.of(1, 1), splats)
    },
    queries: {
      positions: columns.input(
        'queryPositions',
        'float32x3',
        Float32Array.of(0, 0, 0, -2, 0, 0, -2 - 2 ** -15, 0, 0, 5, 0, 0, 0, 0, 0),
        poses
      ),
      radii: columns.input(
        'queryRadii',
        'float32x3',
        Float32Array.of(1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1),
        {...poses, meaning: 'Pose semi-axes in metres. The last pose has an invalid zero axis'}
      ),
      rotations: columns.input(
        'queryRotations',
        'float32x4',
        Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0),
        poses
      )
    },
    parameters: columns.input(
      'collisionParameters',
      'float32',
      getGPUSplatCollisionQueryParameterValues(SETTINGS),
      {keySpace: 'settings'}
    ),
    output: {
      collides: columns.output('collides', 'uint32', QUERY_COUNT, {
        ...poses,
        meaning: 'At least one resolved contact at dimensionless margin ≤ 1e-4'
      }),
      collisionCount: columns.output('collisionCount', 'uint32', QUERY_COUNT, {
        ...poses,
        meaning: 'Resolved contact count capped at one per pose'
      }),
      nearestMargin: columns.output('nearestMargin', 'float32', QUERY_COUNT, {
        ...poses,
        meaning: 'Minimum signed dimensionless margin. Zero is geometric tangency'
      }),
      validity: columns.output('validity', 'uint32', QUERY_COUNT, {
        ...poses,
        meaning: 'One for a usable pose with resolved pairs'
      }),
      status: {
        invalidCount: columns.output('invalidCount', 'uint32', 1, {
          ...status,
          meaning: 'Invalid scene rows plus invalid pose rows'
        }),
        unresolvedCount: columns.output('unresolvedCount', 'uint32', 1, {
          ...status,
          meaning: 'Eligible pairs whose contact decision could not be certified'
        }),
        overflow: columns.output('overflow', 'uint32', 1, {
          ...status,
          meaning: 'A pose had more resolved contacts than the count cap'
        })
      }
    }
  };
}

export async function run(device: Device, options?: LensScenarioRunOptions) {
  return runSplatLens(
    device,
    {
      id: SPLAT_COLLISION_QUERY_SCENARIO_ID,
      operator: 'GPUSplatCollisionQuery',
      datasetVersion: `${SPLAT_COLLISION_DATASET.id}:2`
    },
    async session => {
      await runExample(session.graph, createSplatCollisionFixture(session));
      return {
        keySpaces: [
          POSES,
          {id: 'splats', label: 'Scene Gaussian row', size: SCENE_COUNT, indexSpace: '1d'},
          {
            id: 'settings',
            label: 'Sigma multiplier and collision count cap',
            size: GPU_SPLAT_COLLISION_QUERY_PARAMETER_LENGTH,
            indexSpace: '1d'
          },
          {id: 'status', label: 'Collision batch status', size: 1, indexSpace: '1d'}
        ],
        datum: POSES,
        choices: [
          {stage: 'operator', name: 'search', value: 'exhaustive', sweepable: false},
          {stage: 'operator', name: 'sigmaLevel', value: SETTINGS.sigmaLevel, sweepable: true},
          {
            stage: 'operator',
            name: 'maximumCollisionCount',
            value: SETTINGS.maximumCollisionCount,
            sweepable: true
          }
        ]
      };
    },
    options
  );
}
