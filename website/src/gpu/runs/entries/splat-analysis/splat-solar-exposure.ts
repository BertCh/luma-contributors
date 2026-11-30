// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// GPUSplatSolarExposure over the mountain survey. Turning the sun sweeps the direct shadows
// of the ridge and the canopy. The three weighted directions move together as one schedule.

import {
  getGPUSplatSolarExposureParameterValues,
  GPUSplatSolarExposure,
  GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import {defineOperationRun} from '../../define-run';
import {clamp} from '../../interaction';
import {addSplatMaskedRaster, getSplatCellCentre, getSplatPixel} from './_lib/display';
import {allocateSplatStatus} from './_lib/graph';
import {
  addSplatSurveyRayGrid,
  createSplatGroundTargets,
  SPLAT_SURVEY_WALK_LIMITS
} from './_lib/splat-sky-view-factor-support';
import {parameters} from './splat-solar-exposure.parameters';

const DEFAULT_SUN = {azimuth: 330, altitude: 21};
const MINIMUM_ALTITUDE = 7;
const MAXIMUM_ALTITUDE = 66;
const RADIANS_PER_DEGREE = Math.PI / 180;
const SUN_SAMPLES = [
  {azimuthOffset: -8, altitudeOffset: -2, weight: 0.25},
  {azimuthOffset: 0, altitudeOffset: 0, weight: 0.5},
  {azimuthOffset: 8, altitudeOffset: 2, weight: 0.25}
];

/** Fraction of the distance from the anchor to the canvas edge along this bearing. */
function getAimFraction(
  world: {width: number; height: number},
  anchor: readonly [number, number],
  east: number,
  north: number
): number {
  const eastEdge = east < 0 ? -anchor[0] : world.width - anchor[0];
  const northEdge = north < 0 ? -anchor[1] : world.height - anchor[1];
  return Math.max(east / eastEdge, north / northEdge);
}

function packSunDirections(azimuth: number, altitude: number): Float32Array {
  return Float32Array.from(
    SUN_SAMPLES.flatMap(({azimuthOffset, altitudeOffset, weight}) => {
      const bearing = (azimuth + azimuthOffset) * RADIANS_PER_DEGREE;
      const height = (altitude + altitudeOffset) * RADIANS_PER_DEGREE;
      const horizontal = Math.cos(height);
      return [
        horizontal * Math.sin(bearing),
        horizontal * Math.cos(bearing),
        Math.sin(height),
        weight
      ];
    })
  );
}

export default defineOperationRun({
  parameters,
  caption:
    'Direct sun over one hour, 4 m above the synthetic survey, from dark to light over relief. ' +
    'After azimuth and altitude, the readout gives hours of exposure at the arrow base and ' +
    'the share of time there with at least 50% transmittance.',
  createInputs: ({aspect, world}) => {
    const ground = createSplatGroundTargets(aspect, 36);
    const {grid} = ground;
    const cell = getSplatPixel(grid, world, world.width * 0.5, world.height * 0.44);
    return {
      ...ground,
      anchor: getSplatCellCentre(grid, world, cell.column, cell.row),
      anchorIndex: cell.index,
      sun: {...DEFAULT_SUN}
    };
  },
  build(builder, inputs) {
    const {data, positions, targetCount, sun} = inputs;
    const scene = addSplatSurveyRayGrid(builder, data);
    const targets = builder.upload('solar-targets', 'float32x3', positions);
    const sunDirections = builder.allocate('sun-directions', 'float32x4', SUN_SAMPLES.length);
    const settings = builder.allocate(
      'solar-settings',
      'float32',
      GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH
    );
    const exposures = builder.allocate('solar-exposures', 'float32', targetCount);
    const sunlitWeights = builder.allocate('solar-sunlit-weights', 'float32', targetCount);
    const validity = builder.allocate('solar-validity', 'uint32', targetCount);
    const targetStatus = builder.allocate('solar-target-status', 'uint32', targetCount);
    const status = allocateSplatStatus(builder, 'solar', ['candidateOverflow', 'invalidCount']);
    builder.graph.add(
      new GPUSplatSolarExposure({
        ...scene,
        ...SPLAT_SURVEY_WALK_LIMITS,
        targets: targets.view,
        sunDirections: sunDirections.view,
        directionCount: SUN_SAMPLES.length,
        incidence: 'none',
        parameters: settings.view,
        output: {
          exposures: exposures.view,
          sunlitWeights: sunlitWeights.view,
          validity: validity.view,
          targetStatus: targetStatus.view,
          status: status.views
        }
      })
    );
    return {
      outputs: {
        targetElevations: builder.upload(
          'solar-target-elevations',
          'float32',
          positions.filter((_, component) => component % 3 === 2)
        ),
        exposures: addSplatMaskedRaster(builder, 'solar-display', exposures, validity),
        sunlitWeights: addSplatMaskedRaster(builder, 'sunlit-display', sunlitWeights, validity),
        candidateOverflow: status.buffers.candidateOverflow
      },
      update: current => {
        sunDirections.write(packSunDirections(sun.azimuth, sun.altitude));
        settings.write(
          getGPUSplatSolarExposureParameterValues({
            startOffset: current.startOffset,
            maximumDistance: current.maximumDistance
          })
        );
      }
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the sun',
    rest: ({inputs, toUnit, world}) => {
      const {anchor} = inputs;
      const {azimuth, altitude} = DEFAULT_SUN;
      const bearing = azimuth * RADIANS_PER_DEGREE;
      const east = Math.sin(bearing);
      const north = Math.cos(bearing);
      const fraction = (MAXIMUM_ALTITUDE - altitude) / (MAXIMUM_ALTITUDE - MINIMUM_ALTITUDE);
      const length = fraction / getAimFraction(world, anchor, east, north);
      return toUnit([anchor[0] + east * length, anchor[1] + north * length]);
    },
    resolve(pointer, {inputs, outputs, pixelSize, peek, world}) {
      const {anchor, anchorIndex, sun} = inputs;
      const east = pointer.x - anchor[0];
      const north = pointer.y - anchor[1];
      const length = Math.hypot(east, north);
      const azimuth =
        length <= pixelSize * 4
          ? sun.azimuth
          : (Math.round(Math.atan2(east, north) / RADIANS_PER_DEGREE) + 360) % 360;
      const altitude = Math.round(
        MAXIMUM_ALTITUDE -
          clamp(getAimFraction(world, anchor, east, north), 0, 1) *
            (MAXIMUM_ALTITUDE - MINIMUM_ALTITUDE)
      );
      const changed = sun.azimuth !== azimuth || sun.altitude !== altitude;
      sun.azimuth = azimuth;
      sun.altitude = altitude;
      const exposureHours = peek(outputs.exposures)?.[anchorIndex];
      const sunlitHours = peek(outputs.sunlitWeights)?.[anchorIndex];
      const exposure =
        changed || exposureHours === undefined
          ? '…'
          : Number.isFinite(exposureHours)
            ? exposureHours.toFixed(2)
            : '—';
      const lit =
        changed || sunlitHours === undefined
          ? '…'
          : Number.isFinite(sunlitHours)
            ? `${Math.round(sunlitHours * 100)}%`
            : '—';
      const loss = peek(outputs.candidateOverflow)?.[0] ? ' (overflow)' : '';
      return {
        rerun: changed,
        glyphs: [
          {shape: 'dot', at: anchor},
          {shape: 'arrow', from: anchor, to: [pointer.x, pointer.y]}
        ],
        readout: `${azimuth}°/${altitude}° · ${exposure} h · ${lit} lit${loss}`
      };
    }
  },
  draw: ({inputs, outputs}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.targetElevations,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      range: [0, 480],
      hillshade: 0.6,
      elevation: 0.025,
      smoothing: true
    },
    {
      layer: 'raster',
      values: outputs.exposures,
      columns: inputs.grid.width,
      rows: inputs.grid.height,
      ramp: 'grey',
      range: [0, 1],
      smoothing: true,
      alpha: 0.78
    }
  ]
});
