// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUMeanRadiantTemperatureParameterValues,
  GPUMeanRadiantTemperature
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterMetadata} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  createGraphBufferImporter,
  submitGraph
} from '../../../../spatial-analysis-shared/graph-buffers';
import {SpatialAnalysisResources} from '../../../../spatial-analysis-shared/resources';
import {
  COURTYARD,
  COURTYARD_RECEIVERS,
  COURTYARD_WEATHER,
  getCourtyardPanelSkyFraction,
  getCourtyardSunVisibility,
  packCourtyardDirectionalSurfaces
} from './courtyard-inputs';

/** Runs the two outdoor receiver cells. The caller owns the device. */
export async function runRadiantCourtyard(device: Device) {
  const graph = new GPUCommandGraph<undefined>(device);
  const resources = new SpatialAnalysisResources(device, 'radiant-courtyard');
  const borrow = createGraphBufferImporter(graph);
  const cellCount = COURTYARD_RECEIVERS.length;
  const grid = makeGPURasterMetadata({
    width: cellCount,
    height: 1,
    cellSize: [COURTYARD.widthMeters / cellCount, COURTYARD.depthMeters],
    origin: [0, COURTYARD.depthMeters]
  });

  try {
    const buildingMask = resources.createBuffer('outdoor-mask', new Uint32Array(cellCount));
    const directionalSurfaces = resources.createBuffer(
      'directional-surfaces',
      packCourtyardDirectionalSurfaces(COURTYARD_RECEIVERS.map(receiver => receiver.surfaces))
    );
    const irradianceSkyViewFactor = resources.createBuffer(
      'irradiance-sky-view-factor',
      Float32Array.from(COURTYARD_RECEIVERS, receiver =>
        getCourtyardPanelSkyFraction(receiver.surfaces, 'up')
      )
    );
    const sunVisibility = resources.createBuffer(
      'sun-visibility',
      Float32Array.from(COURTYARD_RECEIVERS, receiver =>
        getCourtyardSunVisibility(receiver.eastMeters)
      )
    );
    const parameters = resources.createBuffer(
      'parameters',
      getGPUMeanRadiantTemperatureParameterValues(COURTYARD_WEATHER)
    );
    const temperature = resources.createBuffer(
      'temperature',
      cellCount * Float32Array.BYTES_PER_ELEMENT
    );
    const validity = resources.createBuffer('validity', cellCount * Uint32Array.BYTES_PER_ELEMENT);
    const approximation = resources.createBuffer('approximation', Uint32Array.BYTES_PER_ELEMENT);

    graph.add(
      new GPUMeanRadiantTemperature({
        grid,
        buildingMask: {
          id: 'outdoor-receivers',
          format: 'uint32',
          storage: {kind: 'buffer', values: borrow(buildingMask, 'uint32')}
        },
        directionalSurfaces: borrow(directionalSurfaces, 'float32x4'),
        irradianceSkyViewFactor: borrow(irradianceSkyViewFactor, 'float32'),
        sunVisibility: borrow(sunVisibility, 'float32'),
        parameters: borrow(parameters, 'float32'),
        output: {
          temperature: borrow(temperature, 'float32'),
          validity: borrow(validity, 'uint32'),
          status: {approximation: borrow(approximation, 'uint32')}
        }
      })
    );
    const compiled = resources.track(await graph.compileAsync());
    submitGraph(device, compiled);

    const temperatureBytes = await temperature.readAsync();
    const validityBytes = await validity.readAsync();
    const approximationBytes = await approximation.readAsync();
    return {
      temperature: new Float32Array(
        temperatureBytes.buffer,
        temperatureBytes.byteOffset,
        cellCount
      ),
      validity: new Uint32Array(validityBytes.buffer, validityBytes.byteOffset, cellCount),
      status: {
        approximation: new Uint32Array(
          approximationBytes.buffer,
          approximationBytes.byteOffset,
          1
        )[0]
      }
    };
  } finally {
    resources.destroy();
  }
}
