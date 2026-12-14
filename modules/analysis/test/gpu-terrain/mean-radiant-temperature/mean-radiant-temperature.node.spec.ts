// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  addMeanRadiantTemperatureRecipe,
  getGPUMeanRadiantTemperatureParameterValues,
  getGPUMeanRadiantTemperatureRecipeParameterValues,
  GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH,
  GPUMeanRadiantTemperature,
  type GPUMeanRadiantTemperatureProps,
  type GPUMeanRadiantTemperatureRecipeProps
} from '../../../src/gpu-terrain/mean-radiant-temperature/index';
import {
  getMeanRadiantTemperatureBody,
  MEAN_RADIANT_TEMPERATURE_DECLARATIONS
} from '../../../src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-kernels';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  getStorageBindingCount,
  recordComputePipelines
} from '../../utils/gpu-contributor-test-utils';
import {
  BLACK_SURROUNDINGS_WEATHER,
  computeRadiantTemperatureOracle
} from './mean-radiant-temperature-oracle';

const STEFAN_BOLTZMANN = 5.670374419e-8;

it('recovers isothermal black surroundings and the closed-form night sky and wall exchange', () => {
  const weather = BLACK_SURROUNDINGS_WEATHER;
  expect(
    computeRadiantTemperatureOracle(weather, {skyFraction: 0.25, sunVisibility: 0})
  ).toBeCloseTo(26.85, 10);
  const coolerSky = {...weather, skyTemperatureKelvin: 270, groundTemperatureKelvin: 280};
  expect(
    computeRadiantTemperatureOracle(coolerSky, {skyFraction: 1, sunVisibility: 0})
  ).toBeCloseTo(((270 ** 4 + 280 ** 4) / 2) ** 0.25 - 273.15, 10);
  expect(
    computeRadiantTemperatureOracle(coolerSky, {skyFraction: 0, sunVisibility: 0})
  ).toBeCloseTo(((300 ** 4 + 280 ** 4) / 2) ** 0.25 - 273.15, 10);
  const skyOnly = {...weather, groundTemperatureKelvin: 0, wallTemperatureKelvin: 0};
  // At a 45° equivalent horizon, the quarter-sphere integral leaves 1/4 - 1/(2π)
  // of the full side panel exposed to sky, with half of the horizontal panel exposed.
  const skyWeight = 0.06 / 2 + 0.88 * (0.25 - 0.5 / Math.PI);
  expect(
    computeRadiantTemperatureOracle(skyOnly, {skyFraction: 0.5, sunVisibility: 0})
  ).toBeCloseTo(300 * skyWeight ** 0.25 - 273.15, 10);
});

it('uses vertical and cardinal weights, compass projections and wall-to-ground reflection', () => {
  const weather = {...BLACK_SURROUNDINGS_WEATHER, directNormalIrradiance: 600};
  const cell = {skyFraction: 1, sunVisibility: 0.5};
  const fromWeightedShortwave = (flux: number) =>
    (300 ** 4 + (0.7 * flux) / (0.97 * STEFAN_BOLTZMANN)) ** 0.25 - 273.15;
  expect(computeRadiantTemperatureOracle({...weather, altitudeDegrees: 90}, cell)).toBeCloseTo(
    fromWeightedShortwave(600 * 0.5 * 0.06),
    10
  );
  expect(
    computeRadiantTemperatureOracle({...weather, azimuthDegrees: 45, altitudeDegrees: 30}, cell)
  ).toBeCloseTo(fromWeightedShortwave(300 * (0.06 / 2 + 0.22 * Math.sqrt(1.5))), 10);
  // The wall receives half of 100 W/m² of diffuse sky radiation. At 0.4 albedo,
  // 20 arrives from above. A second reflection off ground at 0.5 gives 10 from below
  // and makes the combined flux 15 on each side.
  expect(
    computeRadiantTemperatureOracle(
      {
        ...weather,
        altitudeDegrees: 30,
        directNormalIrradiance: 0,
        diffuseHorizontalIrradiance: 100,
        wallAlbedo: 0.4,
        groundAlbedo: 0.5
      },
      {skyFraction: 0, sunVisibility: 0}
    )
  ).toBeCloseTo(fromWeightedShortwave(15), 10);
  expect(computeRadiantTemperatureOracle(weather, {...cell, building: 1})).toBeNaN();
  expect(computeRadiantTemperatureOracle(weather, {...cell, maskValid: false})).toBeNaN();
  expect(computeRadiantTemperatureOracle(weather, {...cell, skyFraction: Number.NaN})).toBeNaN();
  expect(computeRadiantTemperatureOracle(weather, {...cell, sunVisibility: 1.01})).toBeNaN();
});

it('gives the visible half solar disk a 66 W/m² body-weighted contribution at sunrise', () => {
  const weather = {
    ...BLACK_SURROUNDINGS_WEATHER,
    altitudeDegrees: 0,
    directNormalIrradiance: 600
  };
  // North-facing panel only: 600 × half the disk × 0.22; no horizontal direct projection.
  const expected = (300 ** 4 + (0.7 * 66) / (0.97 * STEFAN_BOLTZMANN)) ** 0.25 - 273.15;
  expect(
    computeRadiantTemperatureOracle(weather, {skyFraction: 1, sunVisibility: 0.5})
  ).toBeCloseTo(expected, 10);
});

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const grid = makeGPURasterMetadata({width: 3, height: 2, cellSize: 10});
  const props: GPUMeanRadiantTemperatureProps = {
    grid,
    buildingMask: {
      id: 'buildings',
      format: 'uint32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'buildings', 'uint32', 6)},
      validity: createTransientView(graph, 'building-validity', 'uint32', 6)
    },
    irradianceSkyViewFactor: createTransientView(graph, 'sky', 'float32', 6),
    sunVisibility: createTransientView(graph, 'visibility', 'float32', 6),
    horizontalIrradiance: createTransientView(graph, 'horizontal', 'float32', 6),
    parameters: createTransientView(graph, 'settings', 'float32', 12),
    output: {
      temperature: createTransientView(graph, 'temperature', 'float32', 6),
      validity: createTransientView(graph, 'temperature-validity', 'uint32', 6),
      status: {approximation: createTransientView(graph, 'approximation', 'uint32', 1)}
    }
  };
  return {graph, props};
}

it('validates input and output layouts, mask metadata, and named status before graph declaration', () => {
  const {graph, props} = makeFixture();
  const construct = (overrides: Partial<GPUMeanRadiantTemperatureProps>) =>
    new GPUMeanRadiantTemperature({...props, ...overrides});
  expect(() => construct({grid: {...props.grid, height: 0}})).toThrow(
    /^mean-radiant-temperature grid dimensions must be positive integers/
  );
  expect(() => construct({grid: {...props.grid, affine: [1, 0, Number.NaN, 0, -1, 0]}})).toThrow(
    /^mean-radiant-temperature grid affine must be six finite values/
  );
  expect(() => construct({grid: {...props.grid, affine: [0, 0, 0, 0, 0, 0]}})).toThrow(
    /^mean-radiant-temperature .*affine must be invertible/
  );
  expect(() => construct({buildingMask: {...props.buildingMask, id: ''}})).toThrow(
    /^mean-radiant-temperature .*band requires an identifier/
  );
  expect(() => construct({obstructionModel: 'other' as unknown as 'terrain-only'})).toThrow(
    /^mean-radiant-temperature obstructionModel must be urban or terrain-only/
  );
  expect(() =>
    construct({buildingMask: {...props.buildingMask, format: 'float32' as unknown as 'uint32'}})
  ).toThrow(/^mean-radiant-temperature buildingMask must be a packed uint32 buffer band/);
  expect(() => construct({buildingMask: {...props.buildingMask, scale: 2}})).toThrow(
    /^mean-radiant-temperature buildingMask scale and offset must be 1 and 0/
  );
  expect(() => construct({buildingMask: {...props.buildingMask, noDataValue: -1}})).toThrow(
    /^mean-radiant-temperature buildingMask.noDataValue must be an integer in \[0, 4294967295\]/
  );
  expect(() =>
    construct({
      sunVisibility: props.buildingMask.storage.values as unknown as GraphDataView<'float32'>
    })
  ).toThrow(/^mean-radiant-temperature sunVisibility .*float32/);
  expect(() =>
    construct({horizontalIrradiance: createTransientView(graph, 'short-irradiance', 'float32', 5)})
  ).toThrow(/^mean-radiant-temperature horizontalIrradiance must have 6 rows/);
  expect(() =>
    construct({
      buildingMask: {
        ...props.buildingMask,
        validity: createTransientView(graph, 'short-mask-validity', 'uint32', 5)
      }
    })
  ).toThrow(/^mean-radiant-temperature buildingMask.validity must have 6 rows/);
  expect(() =>
    construct({parameters: createTransientView(graph, 'short-settings', 'float32', 11)})
  ).toThrow(/^mean-radiant-temperature parameters must contain at least 12 values/);
  expect(() =>
    construct({
      output: {
        ...props.output,
        temperature: createTransientView(graph, 'short-output', 'float32', 5)
      }
    })
  ).toThrow(/^mean-radiant-temperature output.temperature must have 6 rows/);
  const outputWithComplete = {
    ...props.output,
    status: {...props.output.status, complete: createTransientView(graph, 'complete', 'uint32', 1)}
  };
  expect(() => construct({output: outputWithComplete})).toThrow(
    /mean-radiant-temperature.*complete/
  );
  expect(() =>
    construct({
      output: {
        ...props.output,
        status: {approximation: createTransientView(graph, 'long-status', 'uint32', 2)}
      }
    })
  ).toThrow(/^mean-radiant-temperature output.status.approximation must have 1 rows/);
  expect(() => construct({output: {...props.output, temperature: props.sunVisibility}})).toThrow(
    /mean-radiant-temperature.*output.temperature conflicts with sunVisibility/
  );
  const overlappingStatus = graph.createDataView(props.output.validity.buffer, {
    format: 'uint32',
    length: 1
  });
  expect(() =>
    construct({output: {...props.output, status: {approximation: overlappingStatus}}})
  ).toThrow(/mean-radiant-temperature.*output\.(validity|status.approximation)/);
  const foreignGraph = new GPUCommandGraph(graph.device);
  const foreignVisibility = createTransientView(foreignGraph, 'foreign-visibility', 'float32', 6);
  const invalidGraph = construct({sunVisibility: foreignVisibility});
  expect(() => invalidGraph.getCommandNodes(graph)).toThrow(
    /^mean-radiant-temperature views must belong to the target graph/
  );
});

it('permits adjacent validity and approximation words written by separate dispatches', () => {
  const {graph, props} = makeFixture();
  const shared = createTransientView(graph, 'shared-destinations', 'uint32', 2).buffer;
  const validity = graph.createDataView(shared, {format: 'uint32', length: 1});
  const approximation = graph.createDataView(shared, {format: 'uint32', length: 1, byteOffset: 4});
  const singleCell = {
    ...props,
    grid: makeGPURasterMetadata({width: 1, height: 1}),
    buildingMask: {
      id: 'building-mask',
      format: 'uint32' as const,
      storage: {
        kind: 'buffer' as const,
        values: createTransientView(graph, 'single-building', 'uint32', 1)
      }
    },
    irradianceSkyViewFactor: createTransientView(graph, 'single-sky', 'float32', 1),
    sunVisibility: createTransientView(graph, 'single-visibility', 'float32', 1),
    horizontalIrradiance: undefined,
    output: {
      temperature: createTransientView(graph, 'single-temperature', 'float32', 1),
      validity,
      status: {approximation}
    }
  };
  expect(new GPUMeanRadiantTemperature(singleCell).getCommandNodes(graph)).toHaveLength(2);

  const coBound = createTransientView(graph, 'co-bound-destinations', 'float32', 2).buffer;
  expect(
    () =>
      new GPUMeanRadiantTemperature({
        ...singleCell,
        output: {
          ...singleCell.output,
          temperature: graph.createDataView(coBound, {format: 'float32', length: 1}),
          validity: graph.createDataView(coBound, {format: 'uint32', length: 1, byteOffset: 4})
        }
      })
  ).toThrow(/mean-radiant-temperature.*aligned binding byte ranges must not overlap/);
});

it('snapshots declared shapes and keeps both the maximal and minimal kernel contracts bounded', () => {
  const {graph, props} = makeFixture();
  const sourceOutput = props.output.temperature;
  const contributor = new GPUMeanRadiantTemperature(props);
  props.grid.height = 100;
  props.output.temperature = props.sunVisibility;
  props.horizontalIrradiance = undefined;
  props.buildingMask.validity = undefined;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.map(node => node.id)).toEqual([
    'mean-radiant-temperature-temperature',
    'mean-radiant-temperature-approximation'
  ]);
  expect(contributor.output.temperature).toBe(sourceOutput);
  const [kernel] = recordComputePipelines(nodes);
  expect(getStorageBindingCount(kernel.source)).toBe(8);
  expect(kernel.constants['INVOCATION_COUNT']).toBe(6);
  const maximalBody = getMeanRadiantTemperatureBody(true, true, 0, false);
  const minimalBody = getMeanRadiantTemperatureBody(false, false, undefined, true);
  expect(maximalBody).toContain('horizontalValues[horizontalValuesOffset + index]');
  expect(maximalBody).toContain('buildingValidity[buildingValidityOffset + index]');
  expect(maximalBody).toContain('building == 0u');
  expect(minimalBody).not.toMatch(/horizontalValues|buildingValidity|building ==/);
  expect(minimalBody).not.toMatch(/wallTemperatureKelvin|wallEmissivity|wallAlbedo/);
  expect(minimalBody).toContain('let obstructionLongwave = groundLongwave');
  expect(minimalBody).toContain('let obstructionShortwave = groundAlbedo');
  expect(MEAN_RADIANT_TEMPERATURE_DECLARATIONS).toContain('CARDINAL_WEIGHT: f32 = 0.22');
  expect(MEAN_RADIANT_TEMPERATURE_DECLARATIONS).toContain('VERTICAL_WEIGHT: f32 = 0.06');
  expect(maximalBody).not.toMatch(/\b(for|while|loop)\s*[(\{]/);
});

it('validates weather ranges and packs synchronized solar buffers for graph replay', () => {
  const weather = {...BLACK_SURROUNDINGS_WEATHER, altitudeDegrees: 30, azimuthDegrees: 45};
  const {grid} = makeFixture().props;
  const target = new Float32Array(GPU_MEAN_RADIANT_TEMPERATURE_PARAMETER_LENGTH + 1).fill(-9);
  expect(getGPUMeanRadiantTemperatureParameterValues(weather, target)).toBe(target);
  expect(Array.from(target)).toEqual([45, 30, 0, 0, 300, 300, 300, 1, 1, 1, 0, 0, -9]);
  expect(() => getGPUMeanRadiantTemperatureParameterValues(weather, new Float32Array(11))).toThrow(
    /^mean-radiant-temperature target must hold 12 values/
  );
  const invalidFields = [
    ['azimuthDegrees', 361],
    ['altitudeDegrees', -91],
    ['directNormalIrradiance', Number.POSITIVE_INFINITY],
    ['diffuseHorizontalIrradiance', -1],
    ['skyTemperatureKelvin', -1],
    ['groundTemperatureKelvin', 1001],
    ['wallTemperatureKelvin', Number.NaN],
    ['skyEmissivity', 2],
    ['groundEmissivity', -1],
    ['wallEmissivity', 2],
    ['groundAlbedo', 2],
    ['wallAlbedo', -1]
  ] as const;
  for (const [field, value] of invalidFields) {
    expect(() => getGPUMeanRadiantTemperatureParameterValues({...weather, [field]: value})).toThrow(
      new RegExp(`^mean-radiant-temperature ${field} must be finite and in`)
    );
  }
  const packed = getGPUMeanRadiantTemperatureRecipeParameterValues(
    {...weather, directNormalIrradiance: 800, diffuseHorizontalIrradiance: 100},
    grid,
    {angularRadiusDegrees: 0}
  );
  expect(packed.solar.source).toBe('solar-irradiance');
  if (packed.solar.source === 'solar-irradiance') {
    expect(Array.from(packed.solar.sunTable)).toEqual([45, 30, 1, 800]);
    expect(Array.from(packed.solar.parameters.slice(0, 3))).toEqual([1, 0, 100]);
  }
  expect(() =>
    getGPUMeanRadiantTemperatureRecipeParameterValues(weather, grid, {angularRadiusDegrees: -1})
  ).toThrow(/^mean-radiant-temperature-recipe angularRadiusDegrees must be finite and in/);
  for (const [field, value] of [
    ['maximumDistance', Number.NaN],
    ['maximumDistance', Number.MAX_VALUE],
    ['zFactor', Number.POSITIVE_INFINITY],
    ['zFactor', Number.MAX_VALUE],
    ['curvatureCoefficient', Number.NaN],
    ['curvatureCoefficient', -Number.MAX_VALUE]
  ] as const) {
    expect(() =>
      getGPUMeanRadiantTemperatureRecipeParameterValues(weather, grid, {[field]: value})
    ).toThrow(new RegExp(`^mean-radiant-temperature-recipe ${field} must be a finite number`));
  }
  for (const maximumDistance of [0, -20]) {
    const unlimited = getGPUMeanRadiantTemperatureRecipeParameterValues(weather, grid, {
      solarSource: 'terrain-cast-shadow',
      maximumDistance
    });
    expect(unlimited.horizonParameters[6]).toBe(maximumDistance);
    expect(unlimited.solar.parameters[6]).toBe(maximumDistance);
  }
});

it('refuses an unsupported solar route, compass affine, horizon count or swapped texture extent', () => {
  const {graph, props} = makeFixture();
  const recipe: GPUMeanRadiantTemperatureRecipeProps = {
    ...props,
    elevation: {
      id: 'elevation',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'elevation', 'float32', 6)}
    },
    horizonParameters: createTransientView(graph, 'horizon-settings', 'float32', 8),
    maximumRadius: 1,
    solar: {
      source: 'solar-shadow-mask',
      parameters: createTransientView(graph, 'shadow-settings', 'float32', 8)
    }
  };
  expect(() =>
    addMeanRadiantTemperatureRecipe(graph, {
      ...recipe,
      solar: {...recipe.solar, source: 'other' as 'solar-shadow-mask'}
    })
  ).toThrow(/^mean-radiant-temperature-recipe solar source must be solar-irradiance/);
  expect(() =>
    addMeanRadiantTemperatureRecipe(graph, {
      ...recipe,
      grid: {...props.grid, affine: [-10, 0, 0, 0, -10, 0]}
    })
  ).toThrow(/^mean-radiant-temperature-recipe grid.affine must have eastward columns/);
  expect(() => addMeanRadiantTemperatureRecipe(graph, {...recipe, directionCount: 3})).toThrow(
    /^mean-radiant-temperature-recipe directionCount must be an integer in \[4, 64\]/
  );
  const swapped = graph.importFrameTexture({
    id: 'swapped-elevation',
    format: 'r32float',
    width: 2,
    height: 3,
    usage: Texture.SAMPLE
  });
  expect(() =>
    addMeanRadiantTemperatureRecipe(graph, {
      ...recipe,
      elevation: {
        id: 'dsm',
        format: 'float32',
        storage: {kind: 'texture', view: graph.createTextureView(swapped)}
      }
    })
  ).toThrow(
    /^mean-radiant-temperature-recipe elevation .*texture extent must match the raster grid/
  );
});
