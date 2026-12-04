// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  COURTYARD_RECEIVERS,
  COURTYARD_WEATHER
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/courtyard-inputs';
import {
  computeDirectionalTemperatureOracle,
  type DirectionalSurfaceCell
} from '../../../analysis/test/gpu-terrain/mean-radiant-temperature/directional-surface-oracle';
import {computeRadiantTemperatureOracle} from '../../../analysis/test/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-oracle';

// At 30°, the ray to the west wall rises 2 / sqrt(3) m from the shaded receiver
// and 6 / sqrt(3) m from the sunlit receiver. Only the latter clears the 3 m wall.
export const EXPECTED_SUN_VISIBILITY = [0, 1] as const;

export function getCourtyardTemperatureReference(): number[] {
  return COURTYARD_RECEIVERS.map((receiver, index) =>
    computeDirectionalTemperatureOracle(
      COURTYARD_WEATHER,
      receiver.surfaces,
      EXPECTED_SUN_VISIBILITY[index]
    )
  );
}

/** Independently integrate the fixed skyline in compass azimuth and elevation. */
export function getCourtyardSkylineReference(eastMeters: number) {
  // Distances and extents from the two receiver positions in the 8 × 6 m courtyard.
  // In compass order, the left extent is counterclockwise from the face normal.
  const faces = [
    [3, eastMeters, 8 - eastMeters, 'terrain', 296],
    [8 - eastMeters, 3, 3, 'building', 319],
    [3, 8 - eastMeters, eastMeters, 'terrain', 306],
    [eastMeters, 3, 3, 'building', 305]
  ] as const;
  const panels = Array.from({length: 5}, () => ({
    terrain: {fraction: 0, thermalMoment: 0},
    building: {fraction: 0, thermalMoment: 0}
  }));
  const azimuthSampleCount = 1024;
  for (const [faceIndex, face] of faces.entries()) {
    const [distance, leftExtent, rightExtent, material, temperatureKelvin] = face;
    const start = -Math.atan(leftExtent / distance);
    const stop = Math.atan(rightExtent / distance);
    const step = (stop - start) / azimuthSampleCount;
    for (let index = 0; index < azimuthSampleCount; index++) {
      const offset = start + (index + 0.5) * step;
      const bearing = faceIndex * (Math.PI / 2) + offset;
      const elevation = Math.atan((1.5 * Math.cos(offset)) / distance);
      // Integrate the panel cosine times the solid-angle Jacobian over elevation.
      const upwardIntegral = Math.sin(elevation) ** 2 / 2;
      const cardinalIntegral = elevation / 2 + Math.sin(2 * elevation) / 4;
      for (const [panelIndex, panel] of panels.entries()) {
        const integral =
          panelIndex === 0
            ? upwardIntegral
            : cardinalIntegral * Math.max(0, Math.cos(bearing - (panelIndex - 1) * (Math.PI / 2)));
        const fraction = (integral * step) / Math.PI;
        panel[material].fraction += fraction;
        panel[material].thermalMoment += fraction * (temperatureKelvin / 300) ** 4;
      }
    }
  }
  return panels;
}

/** An equivalent uniform horizon of π/4 and a single obstruction material. */
export function getUniformPanelReduction() {
  const skyFraction = 0.5; // cos²(π/4)
  const cardinalObstruction = 0.25 + 1 / (2 * Math.PI);
  const {groundTemperatureKelvin, wallTemperatureKelvin} = COURTYARD_WEATHER;
  const side = [0, cardinalObstruction, Number.NaN, wallTemperatureKelvin] as const;
  const cell: DirectionalSurfaceCell = {
    up: [0, 1 - skyFraction, Number.NaN, wallTemperatureKelvin],
    north: side,
    east: side,
    south: side,
    west: side,
    groundTemperatureKelvin
  };
  const temperature = EXPECTED_SUN_VISIBILITY.map(sunVisibility =>
    computeRadiantTemperatureOracle(COURTYARD_WEATHER, {skyFraction, sunVisibility})
  );
  return {skyFraction, cell, temperature};
}
