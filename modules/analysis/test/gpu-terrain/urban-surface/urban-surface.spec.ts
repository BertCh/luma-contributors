// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUElementwise} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUSkyVisibilityDilutionParameterValues,
  GPUSkyVisibilityDilution
} from '../../../src/gpu-terrain/sky-visibility/index';
import {
  getGPUSolarIrradianceParameterValues,
  GPUSolarIrradiance
} from '../../../src/gpu-terrain/terrain-illumination/gpu-solar-irradiance';
import {
  getGPUTerrainCastShadowParameterValues,
  GPUTerrainCastShadow
} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-cast-shadow';
import {
  getGPUTerrainHorizonParameterValues,
  GPUTerrainHorizon
} from '../../../src/gpu-terrain/terrain-illumination/gpu-terrain-horizon';
import {addUrbanSurfaceRecipe} from '../../../src/gpu-terrain/urban-surface/index';
import {getGPUPolygonRasterizationParameterValues} from '../../../src/raster-analysis/polygon-rasterization/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ABSOLUTE_ROOFS,
  CANOPY_NODATA,
  CANOPY_RAW,
  CANOPY_SCALE,
  CANOPY_VALIDITY,
  computeUrbanSurfaceReference,
  createFootprintGeometry,
  EDGE_GRID,
  EDGE_ROOF,
  ELEVATION,
  ELEVATION_VALIDITY,
  FOOTPRINT_MASK,
  GDAL_EDGE_SUPPORT,
  GRID,
  MAXIMUM_FLOAT32,
  RELATIVE_ROOFS
} from './urban-surface-oracle';

type Frame = {
  values: number[];
  validity: number[];
  complete: number[];
  candidateOverflow: number[];
  burnValues: number[];
  burnValidity: number[];
  illumination?: {
    sunVisibility: number[];
    skyViewFactor: number[];
    sunHours: number[];
    insolation: number[];
    visibleSatelliteCount: number[];
  };
};

async function withScene(
  heightReference: 'ground' | 'absolute',
  options: {
    crossingCapacity?: number;
    canopy?: boolean;
    illumination?: boolean;
    exactEdge?: boolean;
  },
  verify: (scene: {
    run(): Promise<Frame>;
    writeElevation(values: Float32Array): void;
    writeHeights(values: Float32Array): void;
    writePlacement(values: Float32Array): void;
    writeRingOffsets(values: Uint32Array): void;
  }) => Promise<void>
): Promise<void> {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const allocated: Buffer[] = [];
  let compiled: ReturnType<GPUCommandGraph['compile']> | undefined;
  try {
    const input = <Format extends 'float32' | 'float32x2' | 'uint32' | 'sint32'>(
      name: string,
      format: Format,
      data: Float32Array | Uint32Array | Int32Array
    ) => {
      const buffer = createInputBuffer(device, data);
      allocated.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
    };
    const destination = <Format extends 'float32' | 'float32x4' | 'uint32'>(
      name: string,
      format: Format,
      length: number
    ) => {
      const buffer = createOutputBuffer(device, format === 'float32x4' ? length * 4 : length);
      allocated.push(buffer);
      return {buffer, view: importGraphBuffer(graph, name, buffer, format)};
    };
    const grid = options.exactEdge ? EDGE_GRID : GRID;
    const cellCount = grid.width * grid.height;
    const dem = input('dem', 'float32', options.exactEdge ? new Float32Array([10, 10]) : ELEVATION);
    const elevation = {
      id: 'dem',
      format: 'float32' as const,
      storage: {kind: 'buffer' as const, values: dem.view},
      validity: options.exactEdge
        ? undefined
        : input('dem-validity', 'uint32', ELEVATION_VALIDITY).view
    };
    const canopyHeight =
      options.canopy === false || options.exactEdge
        ? undefined
        : {
            id: 'canopy',
            format: 'sint32' as const,
            storage: {kind: 'buffer' as const, values: input('canopy', 'sint32', CANOPY_RAW).view},
            validity: input('canopy-validity', 'uint32', CANOPY_VALIDITY).view,
            noDataValue: CANOPY_NODATA,
            scale: CANOPY_SCALE
          };
    const roofHeights = options.exactEdge
      ? new Float32Array([20])
      : heightReference === 'ground'
        ? RELATIVE_ROOFS
        : ABSOLUTE_ROOFS;
    const heights = input('heights', 'float32', roofHeights);
    const parameters = input(
      'placement',
      'float32',
      getGPUPolygonRasterizationParameterValues(grid)
    );
    const geometry = createFootprintGeometry(options.exactEdge ? [[EDGE_ROOF]] : undefined);
    const ringOffsets = input('ring-offsets', 'uint32', geometry.ringOffsets);
    const values = destination('surface', 'float32', cellCount);
    const validity = destination('surface-validity', 'uint32', cellCount);
    const complete = destination('surface-complete', 'uint32', 1);
    const candidateOverflow = destination('surface-overflow', 'uint32', 1);
    const surface = addUrbanSurfaceRecipe(graph, {
      grid,
      elevation,
      canopyHeight,
      footprints: {
        heightReference,
        heights: heights.view,
        mask: options.exactEdge ? undefined : input('keep-features', 'uint32', FOOTPRINT_MASK).view,
        parameters: parameters.view,
        crossingCapacity: options.crossingCapacity ?? 64,
        polygons: {
          positions: input('positions', 'float32x2', geometry.positions).view,
          featureOffsets: input('feature-offsets', 'uint32', geometry.featureOffsets).view,
          polygonOffsets: input('polygon-offsets', 'uint32', geometry.polygonOffsets).view,
          ringOffsets: ringOffsets.view
        }
      },
      output: {
        values: values.view,
        validity: validity.view,
        status: {complete: complete.view, candidateOverflow: candidateOverflow.view}
      }
    });
    const burnValues = destination('readback-footprint-heights', 'float32', cellCount);
    const burnValidity = destination('readback-footprint-validity', 'uint32', cellCount);
    graph.add(
      new GPUElementwise({
        id: 'copy-footprint-heights',
        operation: 'copy',
        input: surface.intermediates.footprintHeights.storage.values,
        output: burnValues.view
      })
    );
    const footprintValidity = surface.intermediates.footprintHeights.validity;
    if (!footprintValidity) throw new Error('urban surface footprint burn requires validity');
    graph.add(
      new GPUElementwise({
        id: 'copy-footprint-validity',
        operation: 'copy',
        input: footprintValidity,
        output: burnValidity.view
      })
    );
    const illumination = options.illumination
      ? {
          sunVisibility: destination('sun-visibility', 'float32', cellCount),
          skyViewFactor: destination('sky-view-factor', 'float32', cellCount),
          sunHours: destination('sun-hours', 'float32', cellCount),
          insolation: destination('insolation', 'float32', cellCount),
          visibleSatelliteCount: destination('visible-satellites', 'uint32', cellCount)
        }
      : undefined;
    if (illumination) {
      const directionCount = 4;
      const horizon = destination('horizon', 'float32', cellCount * directionCount);
      const horizonParameters = input(
        'horizon-parameters',
        'float32',
        getGPUTerrainHorizonParameterValues({}, surface.grid)
      );
      graph.add(
        new GPUTerrainCastShadow({
          grid: surface.grid,
          elevation: surface.outputs.band,
          maximumRadius: 4,
          parameters: input(
            'sun-parameters',
            'float32',
            getGPUTerrainCastShadowParameterValues(
              {
                azimuthDegrees: 90,
                altitudeDegrees: 60,
                angularRadiusDegrees: 0
              },
              surface.grid
            )
          ).view,
          output: {sunVisibility: illumination.sunVisibility.view}
        })
      );
      graph.add(
        new GPUTerrainHorizon({
          grid: surface.grid,
          elevation: surface.outputs.band,
          maximumRadius: 4,
          directionCount,
          parameters: horizonParameters.view,
          output: {horizon: horizon.view, skyViewFactor: illumination.skyViewFactor.view}
        })
      );
      graph.add(
        new GPUSolarIrradiance({
          grid: surface.grid,
          horizon: horizon.view,
          directionCount,
          sampleCapacity: 1,
          sunTable: input('sun-table', 'float32', new Float32Array([90, 60, 1.25, 800])).view,
          parameters: input(
            'irradiance-parameters',
            'float32',
            getGPUSolarIrradianceParameterValues({
              sampleCount: 1,
              angularRadiusDegrees: 0
            })
          ).view,
          output: {sunHours: illumination.sunHours.view, insolation: illumination.insolation.view}
        })
      );
      graph.add(
        new GPUSkyVisibilityDilution({
          grid: surface.grid,
          terrain: {
            kind: 'dem',
            directionCount,
            maximumRadius: 4,
            elevation: surface.outputs.band,
            horizon: destination('satellite-horizon', 'float32', cellCount * directionCount).view,
            parameters: horizonParameters.view
          },
          satelliteDirections: input(
            'satellite-directions',
            'float32x2',
            new Float32Array([270, 60])
          ).view,
          parameters: input(
            'satellite-mask',
            'float32',
            getGPUSkyVisibilityDilutionParameterValues({
              elevationMaskDegrees: 0
            })
          ).view,
          output: {
            visibleSatelliteCount: illumination.visibleSatelliteCount.view,
            dilution: destination('satellite-dilution', 'float32x4', cellCount).view,
            validity: destination('satellite-validity', 'uint32', cellCount).view,
            cellFlags: destination('satellite-flags', 'uint32', cellCount).view,
            status: {approximation: destination('satellite-approximation', 'uint32', 1).view}
          }
        })
      );
    }
    const execution = graph.compile();
    compiled = execution;
    await verify({
      writeElevation: data => dem.buffer.write(data),
      writeHeights: data => heights.buffer.write(data),
      writePlacement: data => parameters.buffer.write(data),
      writeRingOffsets: data => ringOffsets.buffer.write(data),
      async run() {
        submitGraph(device, execution);
        return {
          values: await readFloat32(values.buffer),
          validity: await readUint32(validity.buffer),
          complete: await readUint32(complete.buffer),
          candidateOverflow: await readUint32(candidateOverflow.buffer),
          burnValues: await readFloat32(burnValues.buffer),
          burnValidity: await readUint32(burnValidity.buffer),
          illumination: illumination && {
            sunVisibility: await readFloat32(illumination.sunVisibility.buffer),
            skyViewFactor: await readFloat32(illumination.skyViewFactor.buffer),
            sunHours: await readFloat32(illumination.sunHours.buffer),
            insolation: await readFloat32(illumination.insolation.buffer),
            visibleSatelliteCount: await readUint32(illumination.visibleSatelliteCount.buffer)
          }
        };
      }
    });
  } finally {
    try {
      compiled?.destroy();
    } finally {
      for (const buffer of allocated) buffer.destroy();
    }
  }
}

function expectReference(frame: Frame, reference: ReturnType<typeof computeUrbanSurfaceReference>) {
  // All usable scene values are exact binary32 quarter-metres. Exact equality also checks NaN locations.
  expect(frame.values).toEqual(reference.values);
  expect(frame.validity).toEqual(reference.validity);
  expect(frame.burnValues).toEqual(reference.burnValues);
  expect(frame.burnValidity).toEqual(reference.burnValidity);
  expect(frame.complete).toEqual([1]);
  expect(frame.candidateOverflow).toEqual([0]);
}

it('composes relative roofs and calibrated canopy for cast shadow, sky view and solar irradiance', async () => {
  await withScene('ground', {illumination: true}, async scene => {
    const frame = await scene.run();
    expectReference(frame, computeUrbanSurfaceReference('ground'));
    // At (1,2) the DSM in (2,2) rises 5 m across 1 m and blocks the 60° eastern sun.
    expect(frame.illumination?.sunVisibility[13]).toBe(0);
    expect(frame.illumination?.sunHours[13]).toBe(0);
    expect(frame.illumination?.insolation[13]).toBe(0);
    // At (1,2) the max slopes north, east, south and west are 0, 11.25/2, 19.25 and 8.25.
    const courtyardSlopes = [0, 11.25 / 2, 19.25, 8.25];
    const courtyardSkyView =
      1 - courtyardSlopes.reduce((sum, slope) => sum + slope / Math.hypot(1, slope), 0) / 4;
    expect(frame.illumination?.skyViewFactor[13]).toBeCloseTo(courtyardSkyView, 5);
    // The western roof occludes the 60° satellite at (1,2), where bare ground falls westward.
    expect(frame.illumination?.visibleSatelliteCount[13]).toBe(0);
    expect(frame.illumination?.visibleSatelliteCount[18]).toBe(1);
    // At (0,3) no eastern roof or canopy rises faster than 1 m per metre.
    expect(frame.illumination?.sunVisibility[18]).toBe(1);
    expect(frame.illumination?.sunHours[18]).toBe(1.25);
    expect(frame.illumination?.insolation[18]).toBeCloseTo(800 * Math.sin(Math.PI / 3) * 1.25, 3);
    // Only the east sector has a positive horizon at this border cell (45°).
    expect(frame.illumination?.skyViewFactor[18]).toBeCloseTo(1 - Math.SQRT1_2 / 4, 5);
    const reordered = new Float32Array([23, 6, NaN, 0, 100]);
    scene.writeHeights(reordered);
    expectReference(await scene.run(), computeUrbanSurfaceReference('ground', reordered));
  });
});

it('uses absolute roofs without adding ground and invalidates stale data on a misaligned submission', async () => {
  await withScene('absolute', {}, async scene => {
    const reference = computeUrbanSurfaceReference('absolute');
    expectReference(await scene.run(), reference);
    scene.writePlacement(new Float32Array([11, 20, 1, -1]));
    const misaligned = await scene.run();
    expect(misaligned.complete).toEqual([0]);
    expect(misaligned.candidateOverflow).toEqual([0]);
    expect(misaligned.values).toEqual(new Array(24).fill(NaN));
    expect(misaligned.validity).toEqual(new Array(24).fill(0));
    scene.writePlacement(getGPUPolygonRasterizationParameterValues(GRID));
    expectReference(await scene.run(), reference);
  });
});

it('allows canopy omission and withholds the DSM on crossing overflow', async () => {
  await withScene('absolute', {canopy: false}, async scene => {
    expectReference(
      await scene.run(),
      computeUrbanSurfaceReference('absolute', ABSOLUTE_ROOFS, false)
    );
  });
  await withScene('ground', {canopy: false, crossingCapacity: 2}, async scene => {
    const overflow = await scene.run();
    expect(overflow.complete).toEqual([0]);
    expect(overflow.candidateOverflow).toEqual([1]);
    expect(overflow.values).toEqual(new Array(24).fill(NaN));
    expect(overflow.validity).toEqual(new Array(24).fill(0));
  });
});

it('clears all cells when aligned geometry fails the terminal-offset check and recovers on replay', async () => {
  await withScene('ground', {}, async scene => {
    const reference = computeUrbanSurfaceReference('ground');
    expectReference(await scene.run(), reference);
    const offsets = createFootprintGeometry().ringOffsets;
    const corrupt = offsets.slice();
    corrupt[corrupt.length - 1]--;
    scene.writeRingOffsets(corrupt);
    const incomplete = await scene.run();
    expect(incomplete.complete).toEqual([0]);
    expect(incomplete.candidateOverflow).toEqual([0]);
    expect(incomplete.values).toEqual(new Array(24).fill(NaN));
    expect(incomplete.validity).toEqual(new Array(24).fill(0));
    scene.writeRingOffsets(offsets);
    expectReference(await scene.run(), reference);
  });
});

it('documents GPU and GDAL ownership of opposite center cells on exact footprint edges', async () => {
  await withScene('absolute', {exactEdge: true}, async scene => {
    const frame = await scene.run();
    expect(GDAL_EDGE_SUPPORT).toEqual([0, 1]);
    expect(frame.burnValidity).toEqual([1, 0]);
    expect(frame.values).toEqual([20, 10]);
    expect(frame.validity).toEqual([1, 1]);
    expect(frame.complete).toEqual([1]);
  });
});

it('publishes cell no-data for an excessive elevation while retaining in-range neighbors', async () => {
  await withScene('ground', {canopy: false}, async scene => {
    const elevation = ELEVATION.slice();
    elevation[0] = 2e38;
    elevation[1] = 1e38;
    elevation[4] = MAXIMUM_FLOAT32;
    elevation[5] = MAXIMUM_FLOAT32;
    const roofs = new Float32Array([2e38, 19.5, NaN, 0, 100]);
    scene.writeElevation(elevation);
    scene.writeHeights(roofs);
    const frame = await scene.run();
    const reference = computeUrbanSurfaceReference('ground', roofs, false, elevation);
    expect(frame.values).toEqual(reference.values.map(value => Math.fround(value)));
    expect(frame.validity).toEqual(reference.validity);
    expect(frame.complete).toEqual([1]);
    expect(frame.candidateOverflow).toEqual([0]);
  });
});
