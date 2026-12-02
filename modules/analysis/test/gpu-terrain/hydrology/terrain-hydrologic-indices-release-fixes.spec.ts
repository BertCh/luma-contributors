// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {makeGPURasterBand} from '../../../src/analysis-core/contracts/raster-band';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUTerrainHydrologicIndicesParameterValues,
  GPUTerrainHydrologicIndices
} from '../../../src/gpu-terrain/hydrology/gpu-terrain-hydrologic-indices';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {computeHydrologicIndices} from './terrain-hydrologic-indices-oracle';

type IndexCase = {
  columnWidth: number;
  rowHeight: number;
  area: number;
  minimumSlope: number;
};

async function computeOneCell(device: Device, fixture: IndexCase, compareLegacy = false) {
  const {columnWidth, rowHeight, area, minimumSlope} = fixture;
  const grid: GPURasterMetadata = {
    width: 1,
    height: 1,
    affine: [columnWidth, 0, 0, 0, -rowHeight, 0],
    pixelInterpretation: 'area'
  };
  const elevation = Float32Array.of(0);
  const accumulation = Float32Array.of(area);
  const settings = {minimumSlope};
  const parameters = getGPUTerrainHydrologicIndicesParameterValues(settings, grid);
  const graph = new GPUCommandGraph(device);
  const elevationBuffer = createInputBuffer(device, elevation);
  const areaBuffer = createInputBuffer(device, accumulation);
  const parametersBuffer = createInputBuffer(device, parameters);
  const catchmentBuffer = createOutputBuffer(device, 1);
  const wetnessBuffer = createOutputBuffer(device, 1);
  const streamPowerBuffer = createOutputBuffer(device, 1);
  const legacyBuffer = compareLegacy ? createOutputBuffer(device, 3) : undefined;
  try {
    const accumulationView = importGraphBuffer(graph, 'area', areaBuffer, 'float32', 1);
    const parametersView = importGraphBuffer(graph, 'settings', parametersBuffer, 'float32', 8);
    graph.add(
      new GPUTerrainHydrologicIndices({
        grid,
        elevation: makeGPURasterBand(
          importGraphBuffer(graph, 'elevation', elevationBuffer, 'float32', 1),
          grid
        ),
        accumulation: accumulationView,
        parameters: parametersView,
        output: {
          specificCatchmentArea: importGraphBuffer(
            graph,
            'catchment',
            catchmentBuffer,
            'float32',
            1
          ),
          wetnessIndex: importGraphBuffer(graph, 'wetness', wetnessBuffer, 'float32', 1),
          streamPowerIndex: importGraphBuffer(
            graph,
            'stream-power',
            streamPowerBuffer,
            'float32',
            1
          )
        }
      })
    );
    if (legacyBuffer) {
      const legacy = importGraphBuffer(graph, 'legacy-results', legacyBuffer, 'float32', 3);
      // A flat one-cell tile measures zero descent before clamping. Evaluate the original
      // arithmetic on the same device to avoid assuming its log rounds like Math.log.
      graph.add(
        createWGSLKernelNode(graph, {
          id: 'legacy-hydrologic-indices',
          operation: 'legacy-hydrologic-indices',
          invocationCount: 1,
          bindings: [
            {name: 'area', view: accumulationView, type: 'f32', access: 'read'},
            {name: 'settings', view: parametersView, type: 'f32', access: 'read'},
            {name: 'legacy', view: legacy, type: 'f32', access: 'read_write'}
          ],
          body: `let catchment = area[areaOffset] / sqrt(settings[settingsOffset] * settings[settingsOffset + 1u]);
let tangent = max(0.0, settings[settingsOffset + 4u]);
legacy[legacyOffset] = catchment;
legacy[legacyOffset + 1u] = log(catchment / tangent);
legacy[legacyOffset + 2u] = catchment * tangent;`
        })
      );
    }
    const compiled = graph.compile();
    try {
      submitGraph(device, compiled, undefined);
      const [catchment] = await readFloat32(catchmentBuffer, 1);
      const [wetness] = await readFloat32(wetnessBuffer, 1);
      const [streamPower] = await readFloat32(streamPowerBuffer, 1);
      return {
        catchment,
        wetness,
        streamPower,
        legacy: legacyBuffer ? await readFloat32(legacyBuffer, 3) : undefined,
        oracle: computeHydrologicIndices({grid, elevation, accumulation, settings})
      };
    } finally {
      compiled.destroy();
    }
  } finally {
    for (const buffer of [
      elevationBuffer,
      areaBuffer,
      parametersBuffer,
      catchmentBuffer,
      wetnessBuffer,
      streamPowerBuffer
    ])
      buffer.destroy();
    legacyBuffer?.destroy();
  }
}

it.each([
  {columnWidth: 1e20, rowHeight: 1e20, area: 1e20, minimumSlope: 1},
  {columnWidth: 1e18, rowHeight: 1e22, area: 1e20, minimumSlope: 1},
  {columnWidth: 1e-25, rowHeight: 1e-25, area: 1e-25, minimumSlope: 1}
])('preserves unit catchment and zero wetness for extreme cell sizes %o', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {catchment, wetness} = await computeOneCell(device, fixture);
  expect(catchment).toBeCloseTo(1, 6);
  expect(wetness).toBeCloseTo(0, 6);
});

it.each([
  {width: 2 ** -20, area: 2 ** 120, minimumSlope: 2 ** 20, expectedCatchment: Infinity},
  {width: 2 ** 20, area: 2 ** -120, minimumSlope: 2 ** -20, expectedCatchment: 0},
  {width: 2 ** 40, area: 2 ** -120, minimumSlope: 2 ** 40, expectedCatchment: 0},
  {width: 2 ** -40, area: 2 ** 120, minimumSlope: 2 ** -40, expectedCatchment: Infinity}
])('preserves wetness and stream power when specific catchment area cannot fit in float32 %o', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, area, minimumSlope, expectedCatchment} = fixture;
  const {catchment, wetness, streamPower, oracle} = await computeOneCell(device, {
    columnWidth: width,
    rowHeight: width,
    area,
    minimumSlope
  });
  expect(catchment).toBe(expectedCatchment);
  expect(wetness).toBeCloseTo(oracle.wetnessIndex[0], 4);
  expect(streamPower).toBe(Math.fround(oracle.streamPowerIndex[0]));
});

it.each([
  {width: 1, area: 1e20, minimumSlope: 1e-20},
  {width: 1, area: 1e-25, minimumSlope: 1e25},
  {width: 1, area: 0, minimumSlope: 0},
  {width: 1, area: 1, minimumSlope: 0},
  {width: 2 ** 40, area: 2 ** -120, minimumSlope: 0},
  {width: 2 ** -40, area: 2 ** 120, minimumSlope: 0}
])('evaluates wetness at extreme quotient and zero limits %o', async fixture => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {width, area, minimumSlope} = fixture;
  const {wetness, streamPower, oracle} = await computeOneCell(device, {
    columnWidth: width,
    rowHeight: width,
    area,
    minimumSlope
  });
  const expected = oracle.wetnessIndex[0];
  if (Number.isFinite(expected)) expect(wetness).toBeCloseTo(expected, 4);
  else expect(wetness).toBe(expected);
  if (minimumSlope === 0) expect(streamPower).toBe(0);
});

it('preserves ordinary catchment, wetness and stream power words from the original arithmetic', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {catchment, wetness, streamPower, legacy} = await computeOneCell(
    device,
    {columnWidth: 3.4, rowHeight: 6.7, area: 102.3, minimumSlope: 0.035},
    true
  );
  expect(new Uint32Array(Float32Array.of(catchment, wetness, streamPower).buffer)).toEqual(
    new Uint32Array(Float32Array.from(legacy ?? []).buffer)
  );
});
