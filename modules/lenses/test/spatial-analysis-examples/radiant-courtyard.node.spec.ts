// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  COURTYARD_RECEIVERS,
  COURTYARD_WEATHER,
  getCourtyardPanelSkyFraction,
  getCourtyardSunVisibility,
  packCourtyardDirectionalSurfaces,
  RECEIVER_PLANE_SHADOW_LENGTH_METERS,
  UPPER_PANEL_DIRECTIONS
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/courtyard-inputs';
import {
  GPUMeanRadiantTemperature,
  type GPUMeanRadiantTemperatureProps
} from '../../../analysis/src/gpu-terrain/mean-radiant-temperature/gpu-mean-radiant-temperature';
import {makeGPURasterMetadata} from '../../../analysis/src/raster-analysis/raster-grid/gpu-raster-grid';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {
  computeDirectionalTemperatureOracle,
  packDirectionalSurfaceCells
} from '../../../analysis/test/gpu-terrain/mean-radiant-temperature/directional-surface-oracle';
import {
  EXPECTED_SUN_VISIBILITY,
  getCourtyardSkylineReference,
  getCourtyardTemperatureReference,
  getUniformPanelReduction
} from './radiant-courtyard-oracle';

it('packs the two courtyard cells in west-to-east order, with the down temperature in X', () => {
  const cells = COURTYARD_RECEIVERS.map(receiver => receiver.surfaces);
  const packed = packCourtyardDirectionalSurfaces(cells);
  expect(packed).toEqual(packDirectionalSurfaceCells(cells).slice(4));
  expect(packed).toHaveLength(48);
  expect(packed.slice(0, 4)).toEqual(Float32Array.of(...cells[0].up));
  expect(packed.slice(20, 24)).toEqual(Float32Array.of(297, NaN, NaN, NaN));
  expect(packed.slice(24, 28)).toEqual(Float32Array.of(...cells[1].up));
  expect(packed.slice(44, 48)).toEqual(Float32Array.of(318, NaN, NaN, NaN));
});

it('shades the western receiver for the fixed 270-degree sun', () => {
  expect(COURTYARD_WEATHER.azimuthDegrees).toBe(270);
  expect(COURTYARD_WEATHER.altitudeDegrees).toBe(30);
  expect(COURTYARD_RECEIVERS.map(receiver => receiver.eastMeters)).toEqual([2, 6]);
  expect(RECEIVER_PLANE_SHADOW_LENGTH_METERS).toBeCloseTo(1.5 * Math.sqrt(3), 12);
  expect(
    COURTYARD_RECEIVERS.map(receiver => getCourtyardSunVisibility(receiver.eastMeters))
  ).toEqual(EXPECTED_SUN_VISIBILITY);
});

it('projects one skyline onto all five upper panels at each receiver', () => {
  // The area-midpoint and angular references have different quadrature errors.
  const projectionTolerance = 0.0002;
  for (const receiver of COURTYARD_RECEIVERS) {
    const reference = getCourtyardSkylineReference(receiver.eastMeters);
    for (const [index, direction] of UPPER_PANEL_DIRECTIONS.entries()) {
      const [terrainFraction, buildingFraction, terrainTemperature, buildingTemperature] =
        receiver.surfaces[direction];
      const {terrain, building} = reference[index];
      const label = `${receiver.label}, ${direction}`;
      expect(terrainFraction, label).toBeGreaterThan(0);
      expect(buildingFraction, label).toBeGreaterThan(0);
      expect(getCourtyardPanelSkyFraction(receiver.surfaces, direction), label).toBeGreaterThan(0);
      expect(Math.abs(terrainFraction - terrain.fraction), label).toBeLessThan(projectionTolerance);
      expect(Math.abs(buildingFraction - building.fraction), label).toBeLessThan(
        projectionTolerance
      );
      expect(
        Math.abs(terrainFraction * (terrainTemperature / 300) ** 4 - terrain.thermalMoment),
        label
      ).toBeLessThan(projectionTolerance);
      expect(
        Math.abs(buildingFraction * (buildingTemperature / 300) ** 4 - building.thermalMoment),
        label
      ).toBeLessThan(projectionTolerance);
    }
  }
});

it('checks the shaded longwave fourth-power sum against the angular skyline', () => {
  const [shaded] = COURTYARD_RECEIVERS;
  const blackbodyNight = {
    ...COURTYARD_WEATHER,
    altitudeDegrees: -30,
    directNormalIrradiance: 0,
    diffuseHorizontalIrradiance: 0,
    groundEmissivity: 1,
    wallEmissivity: 1
  };
  const expectedFourthPower = getCourtyardSkylineReference(2).reduce(
    (sum, panel, index) => {
      const upward = index === 0;
      const skyFraction = (upward ? 1 : 0.5) - panel.terrain.fraction - panel.building.fraction;
      const skyFourthPower = skyFraction * 276 ** 4;
      const surfaceFourthPower =
        (panel.terrain.thermalMoment + panel.building.thermalMoment) * 300 ** 4;
      return sum + (upward ? 0.06 : 0.22) * (skyFourthPower + surfaceFourthPower);
    },
    0.5 * 297 ** 4
  );
  const expectedCelsius = expectedFourthPower ** 0.25 - 273.15;
  const actual = computeDirectionalTemperatureOracle(blackbodyNight, shaded.surfaces, 0);
  expect(Math.abs(actual - expectedCelsius)).toBeLessThan(0.02);
});

it('isolates the direct-beam contribution with both receivers in the same weather', () => {
  const [, sunlit] = COURTYARD_RECEIVERS;
  const [shadedTemperature, sunlitTemperature] = getCourtyardTemperatureReference();
  const beamBlocked = computeDirectionalTemperatureOracle(COURTYARD_WEATHER, sunlit.surfaces, 0);
  // A due-west beam hits one cardinal panel and the up panel. Ground reflects
  // 20% of the extra horizontal irradiance into a total body weight of 0.5.
  const weightedBeam = 720 * (0.22 * (Math.sqrt(3) / 2) + (0.06 + 0.5 * 0.2) * 0.5);
  const expectedDifference = (0.7 * weightedBeam) / (0.97 * 5.670374419e-8);
  const actualDifference = (sunlitTemperature + 273.15) ** 4 - (beamBlocked + 273.15) ** 4;
  expect(actualDifference / expectedDifference).toBeCloseTo(1, 10);
  expect(sunlitTemperature - shadedTemperature).toBeGreaterThan(10);
});

it('reduces to the uniform-panel reference at a 45-degree equivalent horizon', () => {
  const {cell, temperature} = getUniformPanelReduction();
  for (const [index, sunVisibility] of EXPECTED_SUN_VISIBILITY.entries()) {
    expect(computeDirectionalTemperatureOracle(COURTYARD_WEATHER, cell, sunVisibility)).toBeCloseTo(
      temperature[index],
      10
    );
  }
});

it('requires twelve packed float32x4 panel rows in urban mode for a two-cell strip', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props: GPUMeanRadiantTemperatureProps = {
      grid: makeGPURasterMetadata({width: 2, height: 1}),
      buildingMask: {
        id: 'buildings',
        format: 'uint32',
        storage: {kind: 'buffer', values: createTransientView(graph, 'buildings', 'uint32', 2)}
      },
      directionalSurfaces: createTransientView(graph, 'panels', 'float32x4', 12),
      irradianceSkyViewFactor: createTransientView(graph, 'sky', 'float32', 2),
      sunVisibility: createTransientView(graph, 'sun', 'float32', 2),
      parameters: createTransientView(graph, 'weather', 'float32', 12),
      output: {
        temperature: createTransientView(graph, 'temperature', 'float32', 2),
        validity: createTransientView(graph, 'validity', 'uint32', 2),
        status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
      }
    };
    expect(() => new GPUMeanRadiantTemperature(props)).not.toThrow();
    expect(
      () =>
        new GPUMeanRadiantTemperature({
          ...props,
          directionalSurfaces: createTransientView(graph, 'short-panels', 'float32x4', 11)
        })
    ).toThrow(/^mean-radiant-temperature directionalSurfaces must have 12 rows$/);
    const scalarPanels = createTransientView(graph, 'scalar-panels', 'float32', 12);
    expect(
      () =>
        new GPUMeanRadiantTemperature({
          ...props,
          directionalSurfaces: scalarPanels as unknown as GraphDataView<'float32x4'>
        })
    ).toThrow(
      /^mean-radiant-temperature directionalSurfaces must be packed, uint32-aligned float32x4/
    );
    expect(
      () => new GPUMeanRadiantTemperature({...props, obstructionModel: 'terrain-only'})
    ).toThrow(
      /^mean-radiant-temperature directionalSurfaces requires obstructionModel to be 'urban' or omitted$/
    );
  } finally {
    device.destroy();
  }
});
