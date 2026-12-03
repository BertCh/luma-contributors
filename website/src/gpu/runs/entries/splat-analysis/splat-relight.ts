// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUSplatRelightParameterValues,
  GPU_SPLAT_RELIGHT_PARAMETER_LENGTH,
  GPUSplatRelight,
  GPUSplatSkyViewFactor,
  GPUSplatSolarExposure
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {allocateSplatStatus} from './_lib/graph';
import {SPLAT_CLASS, SPLAT_CLASS_COLORS} from './_lib/scene';
import {
  addSplatSurveyRayGrid,
  createSplatGroundTargets,
  SPLAT_SURVEY_WALK_LIMITS
} from './_lib/splat-sky-view-factor-support';
import {parameters} from './splat-relight.parameters';

const SUN_REST = [0.23, 0.28] as const;
const SUN_UP = 0.42;

function getSunOffset(aspect: number, unitX: number, unitY: number): [number, number] {
  return [2 * aspect * (unitX - 0.5), 2 * (0.5 - unitY)];
}

export default defineOperationRun({
  parameters,
  caption:
    'Relight synthetic terrain materials. The ridge and canopy block direct sun and sampled sky.',
  createInputs: ({aspect}) => {
    const ground = createSplatGroundTargets(aspect, 44);
    const {data, positions, targetCount} = ground;
    const normals = new Float32Array(targetCount * 3);
    const albedo = new Float32Array(targetCount * 4);
    const roughness = new Float32Array(targetCount);
    const elevation = data.getGroundElevation;
    for (let row = 0; row < targetCount; row++) {
      const [east, north, up] = positions.subarray(row * 3, row * 3 + 3);
      const eastSlope = (elevation(east + 1, north) - elevation(east - 1, north)) / 2;
      const northSlope = (elevation(east, north + 1) - elevation(east, north - 1)) / 2;
      normals.set([-eastSlope, -northSlope, 1], row * 3);
      const lake = Math.hypot((east - data.lake[0]) / 186, (north - data.lake[1]) / 118);
      const water = lake < 0.88;
      const alpine = clamp((up - 110) / 230, 0, 1);
      const meadow = SPLAT_CLASS_COLORS[SPLAT_CLASS.meadow];
      const snow = SPLAT_CLASS_COLORS[SPLAT_CLASS.snow];
      const color = water
        ? SPLAT_CLASS_COLORS[SPLAT_CLASS.water]
        : meadow.map((channel, index) => channel + (snow[index] - channel) * alpine);
      albedo.set([...color, 1], row * 4);
      roughness[row] = water ? 0.32 : 0.75;
    }
    return {...ground, normals, albedo, roughness, sunOffset: getSunOffset(aspect, ...SUN_REST)};
  },
  build(builder, inputs) {
    const {targetCount} = inputs;
    const scene = addSplatSurveyRayGrid(builder, inputs.data);
    const positions = builder.upload('terrain-positions', 'float32x3', inputs.positions);
    const normals = builder.upload('terrain-normals', 'float32x3', inputs.normals);
    const albedo = builder.upload('terrain-albedo', 'float32x4', inputs.albedo);
    const roughness = builder.upload('terrain-roughness', 'float32', inputs.roughness);
    const sunDirections = builder.allocate('sun-directions', 'float32x4', 1);
    const solarExposure = {
      exposures: builder.allocate('solar-exposures', 'float32', targetCount).view,
      sunlitWeights: builder.allocate('sunlit-weights', 'float32', targetCount).view,
      validity: builder.allocate('solar-validity', 'uint32', targetCount).view,
      targetStatus: builder.allocate('solar-target-status', 'uint32', targetCount).view,
      status: allocateSplatStatus(builder, 'solar', ['candidateOverflow', 'invalidCount']).views
    };
    builder.graph.add(
      new GPUSplatSolarExposure({
        ...scene,
        ...SPLAT_SURVEY_WALK_LIMITS,
        targets: positions.view,
        sunDirections: sunDirections.view,
        directionCount: 1,
        incidence: 'none',
        maximumDistance: 800,
        output: solarExposure
      })
    );
    const skyView = {
      skyViewFactors: builder.allocate('sky-view-factors', 'float32', targetCount).view,
      validity: builder.allocate('sky-validity', 'uint32', targetCount).view,
      targetStatus: builder.allocate('sky-target-status', 'uint32', targetCount).view,
      status: allocateSplatStatus(builder, 'sky', [
        'candidateOverflow',
        'invalidCount',
        'approximation'
      ]).views
    };
    builder.graph.add(
      new GPUSplatSkyViewFactor({
        ...scene,
        ...SPLAT_SURVEY_WALK_LIMITS,
        targets: positions.view,
        normals: normals.view,
        directionCount: 12,
        weighting: 'cosine',
        maximumDistance: 800,
        output: skyView
      })
    );
    const settings = builder.allocate(
      'relight-settings',
      'float32',
      GPU_SPLAT_RELIGHT_PARAMETER_LENGTH
    );
    const colors = builder.allocate('relit-colors', 'float32x4', targetCount);
    const validity = builder.allocate('relight-validity', 'uint32', targetCount);
    const status = allocateSplatStatus(builder, 'relight', [
      'candidateOverflow',
      'inputIncomplete',
      'invalidCount',
      'approximation'
    ]);
    builder.graph.add(
      new GPUSplatRelight({
        positions: positions.view,
        normals: normals.view,
        albedo: albedo.view,
        roughness: roughness.view,
        solarExposure,
        skyView,
        parameters: settings.view,
        output: {colors: colors.view, validity: validity.view, status: status.views}
      })
    );
    return {
      outputs: {albedo, colors},
      update: values => {
        const lighting = getGPUSplatRelightParameterValues({
          sunDirection: [...inputs.sunOffset, SUN_UP],
          sunIrradiance: values.sunIrradiance,
          skyRadiance: values.skyRadiance,
          cameraPosition: [0, 0, 2400]
        });
        settings.write(lighting);
        sunDirections.write(Float32Array.of(lighting[0], lighting[1], lighting[2], 1));
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the sun',
    rest: SUN_REST,
    resolve(pointer, {inputs, world}) {
      const [east, north] = getSunOffset(world.width / world.height, pointer.unitX, pointer.unitY);
      const changed = east !== inputs.sunOffset[0] || north !== inputs.sunOffset[1];
      inputs.sunOffset = [east, north];
      const bearing = (Math.round((Math.atan2(east, north) * 180) / Math.PI) + 360) % 360;
      const altitude = Math.round((Math.atan2(SUN_UP, Math.hypot(east, north)) * 180) / Math.PI);
      return {
        rerun: changed,
        glyphs: [
          {
            shape: 'arrow',
            from: [world.width * 0.5, world.height * 0.5],
            to: [pointer.x, pointer.y]
          }
        ],
        readout: `Sun ${bearing}° / ${altitude}° up`
      };
    }
  },
  draw: ({inputs: {grid}, outputs}) => [
    {layer: 'image', colors: outputs.albedo, columns: grid.width, rows: grid.height, context: true},
    {
      layer: 'image',
      colors: outputs.colors,
      columns: grid.width,
      rows: grid.height,
      smoothing: true
    }
  ]
});
