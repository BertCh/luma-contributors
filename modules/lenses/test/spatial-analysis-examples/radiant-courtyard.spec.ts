// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {runRadiantCourtyard} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/courtyard-graph';
import {COURTYARD_WEATHER} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/radiant-courtyard/courtyard-inputs';
import {
  createGraphBufferImporter,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-shared/resources';
import {GPUMeanRadiantTemperature} from '../../../analysis/src/gpu-terrain/mean-radiant-temperature/gpu-mean-radiant-temperature';
import {getGPUMeanRadiantTemperatureParameterValues} from '../../../analysis/src/gpu-terrain/mean-radiant-temperature/mean-radiant-temperature-parameters';
import {makeGPURasterMetadata} from '../../../analysis/src/raster-analysis/raster-grid/gpu-raster-grid';
import {readFloat32, readUint32} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {packDirectionalSurfaceCells} from '../../../analysis/test/gpu-terrain/mean-radiant-temperature/directional-surface-oracle';
import {
  getCourtyardTemperatureReference,
  getUniformPanelReduction
} from './radiant-courtyard-oracle';

/** Absolute tolerance in °C for float32 panel sums and the fourth root. */
const TEMPERATURE_TOLERANCE = 0.002;

it('runs the same two courtyard cells as the example and matches the six-face reference', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runRadiantCourtyard(device);
  expect(result.validity).toEqual(Uint32Array.of(1, 1));
  expect(result.status).toEqual({approximation: 1});
  expect(result.temperature).toHaveLength(2);
  for (const [index, expected] of getCourtyardTemperatureReference().entries()) {
    const actual = result.temperature[index];
    expect(Number.isFinite(actual)).toBe(true);
    expect(Math.abs(actual - expected)).toBeLessThan(TEMPERATURE_TOLERANCE);
  }
  expect(result.temperature[1] - result.temperature[0]).toBeGreaterThan(10);
});

it('matches the nontrivial uniform-panel reduction with and without direct sun', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph<undefined>(device);
  const resources = new SpatialAnalysisResources(device, 'courtyard-uniform-reduction');
  const borrow = createGraphBufferImporter(graph);
  const reference = getUniformPanelReduction();
  try {
    const mask = resources.createBuffer('mask', Uint32Array.of(0, 0));
    const uniformSky = resources.createBuffer(
      'uniform-sky',
      Float32Array.of(reference.skyFraction, reference.skyFraction)
    );
    // Directional mode uses its 0.5 packed upward sky fraction for diffuse irradiance.
    // A missing panel binding would instead use the scalar 0.25 and change the result.
    const directionalSky = resources.createBuffer('directional-sky', Float32Array.of(0.25, 0.25));
    const sun = resources.createBuffer('sun', Float32Array.of(0, 1));
    const weather = resources.createBuffer(
      'weather',
      getGPUMeanRadiantTemperatureParameterValues(COURTYARD_WEATHER)
    );
    const panels = resources.createBuffer(
      'panels',
      packDirectionalSurfaceCells([reference.cell, reference.cell]).slice(4)
    );
    const grid = makeGPURasterMetadata({width: 2, height: 1});
    const outputBuffers = ['uniform', 'directional'].map(mode => {
      const temperature = resources.createBuffer(`${mode}-temperature`, 8);
      const validity = resources.createBuffer(`${mode}-validity`, 8);
      const approximation = resources.createBuffer(`${mode}-approximation`, 4);
      graph.add(
        new GPUMeanRadiantTemperature({
          id: `mean-radiant-temperature-${mode}`,
          grid,
          buildingMask: {
            id: 'buildings',
            format: 'uint32',
            storage: {kind: 'buffer', values: borrow(mask, 'uint32')}
          },
          irradianceSkyViewFactor: borrow(
            mode === 'uniform' ? uniformSky : directionalSky,
            'float32'
          ),
          sunVisibility: borrow(sun, 'float32'),
          parameters: borrow(weather, 'float32'),
          directionalSurfaces: mode === 'directional' ? borrow(panels, 'float32x4') : undefined,
          output: {
            temperature: borrow(temperature, 'float32'),
            validity: borrow(validity, 'uint32'),
            status: {approximation: borrow(approximation, 'uint32')}
          }
        })
      );
      return {temperature, validity, approximation};
    });
    const compiled = resources.track(await graph.compileAsync());
    submitGraph(device, compiled);

    const actualTemperatures: number[][] = [];
    for (const output of outputBuffers) {
      expect(await readUint32(output.validity)).toEqual([1, 1]);
      expect(await readUint32(output.approximation)).toEqual([1]);
      const temperature = await readFloat32(output.temperature);
      for (const [index, expected] of reference.temperature.entries()) {
        expect(Number.isFinite(temperature[index])).toBe(true);
        expect(Math.abs(temperature[index] - expected)).toBeLessThan(TEMPERATURE_TOLERANCE);
      }
      actualTemperatures.push(temperature);
    }
    const [uniform, directional] = actualTemperatures;
    for (const [index, temperature] of uniform.entries()) {
      expect(Math.abs(temperature - directional[index])).toBeLessThan(TEMPERATURE_TOLERANCE);
    }
  } finally {
    resources.destroy();
  }
});
