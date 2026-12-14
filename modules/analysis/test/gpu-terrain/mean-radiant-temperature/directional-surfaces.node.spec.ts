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
  GPUMeanRadiantTemperature,
  type GPUMeanRadiantTemperatureProps
} from '../../../src/gpu-terrain/mean-radiant-temperature/gpu-mean-radiant-temperature';
import {addMeanRadiantTemperatureRecipe} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-recipe';
import {
  createNullWebGPUDevice,
  getStorageBindingCount,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  computeDirectionalTemperatureOracle,
  ENCLOSURE,
  OPEN_SKY,
  WALLED_ENCLOSURE,
  WARM_EAST,
  type DirectionalSurfaceCell
} from './directional-surface-oracle';
import {createMeanRadiantTemperatureRecipeProps} from './mean-radiant-temperature-fixture';
import {BLACK_SURROUNDINGS_WEATHER} from './mean-radiant-temperature-oracle';

it('matches fourth-power sums for a blackbody enclosure, open sky and one warmer wall', () => {
  const weather = {...BLACK_SURROUNDINGS_WEATHER, skyTemperatureKelvin: 240};
  // Half of the body-weighted view sees the lower hemisphere. The east wall occupies
  // half of one cardinal panel, replacing 0.22 * 0.5 = 0.11 of the total view at 300 K.
  expect(computeDirectionalTemperatureOracle(weather, ENCLOSURE, 0)).toBeCloseTo(26.85, 10);
  expect(computeDirectionalTemperatureOracle(weather, OPEN_SKY, 0)).toBeCloseTo(
    (0.5 * 240 ** 4 + 0.5 * 300 ** 4) ** 0.25 - 273.15,
    10
  );
  expect(computeDirectionalTemperatureOracle(weather, WARM_EAST, 0)).toBeCloseTo(
    (0.89 * 300 ** 4 + 0.11 * 340 ** 4) ** 0.25 - 273.15,
    10
  );
});

it('models open-sky longwave reflected by nonblack walls even without a direct sky view', () => {
  const weather = {...BLACK_SURROUNDINGS_WEATHER, wallEmissivity: 0.5, skyTemperatureKelvin: 240};
  // Black ground accounts for half of the view. Walls in the other half emit and
  // reflect equally, giving the modeled sky a quarter of the fourth-power sum.
  const expected = (0.75 * 300 ** 4 + 0.25 * 240 ** 4) ** 0.25 - 273.15;
  expect(computeDirectionalTemperatureOracle(weather, WALLED_ENCLOSURE, 0)).toBeCloseTo(
    expected,
    10
  );
});

it('checks the material-specific daylight reflection and its second bounce from the ground', () => {
  const cell: DirectionalSurfaceCell = {
    ...OPEN_SKY,
    up: [0.25, 0.5, 300, 300],
    north: [0.25, 0.25, 300, 300]
  };
  const weather = {
    ...BLACK_SURROUNDINGS_WEATHER,
    altitudeDegrees: 30,
    diffuseHorizontalIrradiance: 100,
    groundAlbedo: 0.25,
    wallAlbedo: 0.75
  };
  // The obstruction receives 50 W/m². The up panel sees 25 W/m² from sky plus
  // 0.25 * 12.5 and 0.5 * 37.5 from terrain and building: 46.875 W/m² in total.
  // Ground reflects 11.71875. The four upper sides see 12.5, 50, 50 and 50 W/m².
  const bodyWeightedShortwave = 0.06 * 46.875 + 0.5 * 11.71875 + 0.22 * 162.5;
  const expectedKelvin =
    (300 ** 4 + (0.7 * bodyWeightedShortwave) / (0.97 * 5.670374419e-8)) ** 0.25;
  expect(computeDirectionalTemperatureOracle(weather, cell, 0)).toBeCloseTo(
    expectedKelvin - 273.15,
    10
  );
});

function createFixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const recipe = createMeanRadiantTemperatureRecipeProps(graph);
  const directionalBuffer = createTransientView(graph, 'directional-buffer', 'float32x4', 97);
  const directionalSurfaces = graph.createDataView(directionalBuffer.buffer, {
    format: 'float32x4',
    length: 96,
    byteOffset: 16
  });
  const props: GPUMeanRadiantTemperatureProps = {
    ...recipe,
    buildingMask: {
      ...recipe.buildingMask,
      validity: createTransientView(graph, 'mask-validity', 'uint32', 16)
    },
    directionalSurfaces,
    irradianceSkyViewFactor: createTransientView(graph, 'sky', 'float32', 16),
    sunVisibility: createTransientView(graph, 'sun', 'float32', 16)
  };
  return {graph, props, recipe, directionalSurfaces};
}

it('refuses malformed directional views, conflicting modes, uint32 overflow and output aliasing', () => {
  const {graph, props, recipe, directionalSurfaces} = createFixture();
  const construct = (overrides: Partial<GPUMeanRadiantTemperatureProps>) =>
    new GPUMeanRadiantTemperature({...props, ...overrides});
  expect(() =>
    construct({
      directionalSurfaces: createTransientView(
        graph,
        'wrong-format',
        'float32',
        96
      ) as unknown as GraphDataView<'float32x4'>
    })
  ).toThrow(
    /^mean-radiant-temperature directionalSurfaces must be packed, uint32-aligned float32x4/
  );
  const short = graph.createDataView(directionalSurfaces.buffer, {format: 'float32x4', length: 95});
  expect(() => construct({directionalSurfaces: short})).toThrow(
    /^mean-radiant-temperature directionalSurfaces must have 96 rows$/
  );
  expect(() =>
    addMeanRadiantTemperatureRecipe(graph, {...recipe, directionalSurfaces: short})
  ).toThrow(/^mean-radiant-temperature-recipe-exchange directionalSurfaces must have 96 rows$/);
  expect(() => construct({obstructionModel: 'terrain-only'})).toThrow(
    /^mean-radiant-temperature directionalSurfaces requires obstructionModel to be 'urban' or omitted$/
  );
  expect(() => construct({grid: {...props.grid, width: 178956971, height: 1}})).toThrow(
    /^mean-radiant-temperature directionalSurfaces binding word count must be at most 4294967295$/
  );
  const temperature = graph.createDataView(directionalSurfaces.buffer, {
    format: 'float32',
    length: 16
  });
  expect(() => construct({output: {...props.output, temperature}})).toThrow(
    /^mean-radiant-temperature outputs must not share buffers with inputs: output.temperature conflicts with directionalSurfaces$/
  );
});

it('preflights the directional binding and counts all simultaneously bound input views', () => {
  const {graph, props} = createFixture();
  const horizontalIrradiance = createTransientView(graph, 'horizontal', 'float32', 16);
  const nineBindings = new GPUMeanRadiantTemperature({...props, horizontalIrradiance});
  expect(() => nineBindings.getCommandNodes(graph)).toThrow(
    /^mean-radiant-temperature directionalSurfaces dispatch storage binding count must be at most 8$/
  );
  const withHorizontalIrradiance = new GPUMeanRadiantTemperature({
    ...props,
    buildingMask: {...props.buildingMask, validity: undefined},
    horizontalIrradiance
  });
  const [horizontalKernel] = recordComputePipelines(
    withHorizontalIrradiance.getCommandNodes(graph)
  );
  expect(getStorageBindingCount(horizontalKernel.source)).toBe(8);
  expect(horizontalKernel.source).toContain('horizontalValues[horizontalValuesOffset + index]');

  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 1536});
  const contributor = new GPUMeanRadiantTemperature(props);
  // The rows use 1536 bytes, but the binding includes the 16-byte prefix as well.
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^mean-radiant-temperature .*directionalSurfaces.*1552.*1536/
  );
});

it('snapshots the input layout and emits one offset-aware pass and one status writer', () => {
  const {graph, props} = createFixture();
  const contributor = new GPUMeanRadiantTemperature(props);
  props.directionalSurfaces = undefined;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([
    'mean-radiant-temperature-temperature',
    'mean-radiant-temperature-approximation'
  ]);
  const [kernel] = recordComputePipelines(nodes);
  expect(getStorageBindingCount(kernel.source)).toBe(8);
  expect(kernel.constants['INVOCATION_COUNT']).toBe(16);
  expect(kernel.source).toContain('const directionalValuesOffset: u32 = 4u;');
  expect(kernel.source).toContain('index * 24u');
  expect(kernel.source).toContain('directionalValues[firstPanelWord + 20u]');
  expect(kernel.source).toContain('panel < 5u');
  expect(kernel.source).toContain('upperHemisphereFraction - largerObstructionFraction');
  expect(kernel.source).toContain('smallerObstructionFraction > remainingPanelFraction');
  expect(kernel.source).toContain('diffuseHorizontalIrradiance * upwardSkyFraction');
  expect(kernel.source).not.toMatch(/let (ground|wall)TemperatureKelvin = settings/);
});
