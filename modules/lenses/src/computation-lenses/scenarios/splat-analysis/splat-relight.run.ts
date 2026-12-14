// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {
  getGPUSplatRelightParameterValues,
  GPU_SPLAT_RELIGHT_PARAMETER_LENGTH,
  type GPUSplatRelightProps
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUComputationKeySpace} from '@luma-contributors/analysis/computation-record';
import type {LensScenarioRunOptions} from '../../types';
import {SPLAT_MAST_DATASET, SPLAT_RELIGHT_SCENARIO_ID} from './scenario-ids';
import {runSplatLens, type SplatLensSession} from './splat-lens-session';
import {runExample} from './splat-relight.example';

const ROW_COUNT = 4;
const LIGHTING = {sunIrradiance: 2, skyRadiance: 0.25, cameraPosition: [0, 0, 4]} as const;
const SPLATS = {
  id: 'splats',
  label: 'Mast strut from bottom to top',
  size: ROW_COUNT,
  indexSpace: '1d'
} as const;
const STATUS = {id: 'status', label: 'Relight batch status', size: 1, indexSpace: '1d'} as const;
const keySpaces: GPUComputationKeySpace[] = [
  SPLATS,
  STATUS,
  {id: 'visibility-status', label: 'Supplied visibility batch status', size: 1, indexSpace: '1d'},
  {
    id: 'light-words',
    label: 'Packed sun, sky, eye and original-light parameters',
    size: GPU_SPLAT_RELIGHT_PARAMETER_LENGTH,
    indexSpace: '1d'
  }
];

export function createSplatRelightFixture(columns: SplatLensSession): GPUSplatRelightProps {
  // Analytic slice of createSplatSceneData's summit mast (website splat-analysis/_lib/scene.ts).
  // Keep the (-0.65, -0.65) strut at levels 0–3, translate its foot to the origin.
  // Its RGB comes from SPLAT_CLASS_COLORS.mast. Synthetic alpha uses the strut's opacity (0.97).
  const albedo = new Float32Array(ROW_COUNT * 4);
  const positions = new Float32Array(ROW_COUNT * 3);
  const normals = new Float32Array(ROW_COUNT * 3);
  for (let row = 0; row < ROW_COUNT; row++) {
    positions[row * 3 + 2] = row * 0.5;
    normals[row * 3 + 2] = 1;
    albedo.set([0.77, 0.65, 0.44, 0.97], row * 4);
  }
  const splat = {keySpace: SPLATS.id};
  const visibilityStatus = {keySpace: 'visibility-status'};
  const status = {keySpace: STATUS.id};
  return {
    positions: columns.input('positions', 'float32x3', positions, {
      ...splat,
      meaning: 'Centre in metres relative to the strut foot'
    }),
    normals: columns.input('normals', 'float32x3', normals, {
      ...splat,
      meaning: 'Supplied +Z material normal'
    }),
    albedo: columns.input('albedo', 'float32x4', albedo, {
      ...splat,
      meaning: 'Linear RGB from the mast palette, with alpha supplied from scene opacity'
    }),
    roughness: columns.input('roughness', 'float32', new Float32Array(ROW_COUNT).fill(1), splat),
    parameters: columns.input('lighting', 'float32', getGPUSplatRelightParameterValues(LIGHTING), {
      keySpace: 'light-words'
    }),
    solarExposure: {
      exposures: columns.input('solarExposure', 'float32', Float32Array.of(1, 0.5, 0, 1), {
        ...splat,
        meaning: 'Supplied clear, half-lit, shaded and unavailable direct visibility'
      }),
      validity: columns.input('solarValidity', 'uint32', Uint32Array.of(1, 1, 1, 0), splat),
      status: {
        candidateOverflow: columns.input(
          'solarCandidateOverflow',
          'uint32',
          Uint32Array.of(1),
          visibilityStatus
        ),
        complete: columns.input('solarComplete', 'uint32', Uint32Array.of(0), visibilityStatus)
      }
    },
    output: {
      colors: columns.output('relitColors', 'float32x4', ROW_COUNT, {
        ...splat,
        meaning: 'Linear RGBA, missing RGB and zero alpha on an unavailable row'
      }),
      validity: columns.output('validity', 'uint32', ROW_COUNT, {
        ...splat,
        meaning: 'One when this row could be shaded'
      }),
      status: {
        candidateOverflow: columns.output('candidateOverflow', 'uint32', 1, {
          ...status,
          meaning: 'The input visibility fixture reports candidate loss'
        }),
        inputIncomplete: columns.output('inputIncomplete', 'uint32', 1, {
          ...status,
          meaning: 'The input visibility fixture does not certify completeness'
        }),
        invalidCount: columns.output('invalidCount', 'uint32', 1, {
          ...status,
          meaning: 'Number of rows with unusable data or visibility'
        }),
        approximation: columns.output('approximation', 'uint32', 1, {
          ...status,
          meaning: 'Ratio mode, sampled sky, or an upstream approximation was used'
        })
      }
    }
  };
}

export async function run(device: Device, options?: LensScenarioRunOptions) {
  return runSplatLens(
    device,
    {
      id: SPLAT_RELIGHT_SCENARIO_ID,
      operator: 'GPUSplatRelight',
      datasetVersion: `${SPLAT_MAST_DATASET.id}:1`
    },
    async session => {
      await runExample(session.graph, createSplatRelightFixture(session));
      return {
        keySpaces,
        datum: SPLATS,
        choices: [
          {stage: 'operator', name: 'mode', value: 'material', sweepable: false},
          {
            stage: 'operator',
            name: 'sunIrradiance',
            value: LIGHTING.sunIrradiance,
            sweepable: true
          },
          {stage: 'operator', name: 'skyRadiance', value: LIGHTING.skyRadiance, sweepable: true}
        ]
      };
    },
    options
  );
}
