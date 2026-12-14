// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer, validateRequirement} from '@luma-contributors/analysis/analysis-core';
import {
  gpuUrbanSunJourneyRecipe,
  gpuUrbanSurfaceRecipe,
  type UrbanSunStep
} from '@luma-contributors/analysis/gpu-terrain';
import {
  getGPUPolygonRasterizationParameterValues,
  GPURasterZonalStatistics
} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core/api';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {createGraphBufferImporter, submitGraph} from '../../engine/graph-buffers';
import {SpatialAnalysisResources} from '../../engine/resources';
import {
  createUrbanSunInputs,
  URBAN_SUN_CELL_COUNT,
  URBAN_SUN_DIFFUSE_IRRADIANCE,
  URBAN_SUN_GRID,
  URBAN_SUN_JOURNEY_ID,
  URBAN_SUN_STEPS,
  URBAN_SUN_ROOFS,
  type UrbanSunFixture
} from './urban-sun-data';
import {createUrbanSunPlan} from './urban-sun-plan';
import {
  getUrbanSunRoofZones,
  materializeUrbanSunRoofs,
  materializeUrbanSunStreets
} from './urban-sun-summaries';

export type UrbanSunJourneyOptions = {
  fixture?: UrbanSunFixture;
  steps?: readonly UrbanSunStep[];
  /** Open horizontal diffuse irradiance, in W/m², applied to daylight intervals. */
  diffuseIrradiance?: number;
  signal?: AbortSignal;
};

// Two crossings on each of 5 hall rows and 2 workshop rows, rounded up to a power of two.
const FOOTPRINT_CROSSING_CAPACITY = 16;

/** Compute the fixed synthetic scene in one submission and return owned drawable host columns. */
export async function runUrbanSunJourney(device: Device, options: UrbanSunJourneyOptions = {}) {
  const {
    fixture = 'block',
    steps = URBAN_SUN_STEPS,
    diffuseIrradiance = URBAN_SUN_DIFFUSE_IRRADIANCE,
    signal
  } = options;
  signal?.throwIfAborted();
  const id = URBAN_SUN_JOURNEY_ID;
  validateRequirement(
    id,
    fixture === 'block' || fixture === 'flat',
    'fixture must be block or flat'
  );
  createUrbanSunPlan(steps, diffuseIrradiance);
  const input = createUrbanSunInputs(fixture);
  const cellCount = URBAN_SUN_CELL_COUNT;
  const grid = URBAN_SUN_GRID;
  const resources = new SpatialAnalysisResources(device, id);
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id});
    const borrow = createGraphBufferImporter(graph);
    const upload = <Format extends 'float32' | 'float32x2' | 'uint32'>(
      name: string,
      format: Format,
      values: Float32Array | Uint32Array
    ) => borrow(resources.createBuffer(name, values), format);
    const destination = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length = cellCount
    ) => {
      const buffer = resources.createBuffer(name, length * 4);
      return {
        view: borrow(buffer, format),
        read: () => readPackedBuffer(buffer, 0, format, length)
      };
    };
    const elevation = destination('surface-elevation', 'float32');
    const surfaceValidity = destination('surface-validity', 'uint32');
    const complete = destination('surface-complete', 'uint32', 1);
    const candidateOverflow = destination('surface-candidate-overflow', 'uint32', 1);
    const surfaceId = `${id}-surface`;
    graph.add(gpuUrbanSurfaceRecipe, {
      id: surfaceId,
      grid,
      elevation: {
        id: 'bare-earth',
        format: 'float32',
        storage: {kind: 'buffer', values: upload('bare-earth', 'float32', input.elevations)}
      },
      canopyHeight: {
        id: 'canopy-height',
        format: 'float32',
        storage: {kind: 'buffer', values: upload('canopy-height', 'float32', input.canopy)}
      },
      footprints: {
        heightReference: 'ground',
        heights: upload('roof-heights', 'float32', input.heights),
        parameters: upload('placement', 'float32', getGPUPolygonRasterizationParameterValues(grid)),
        crossingCapacity: FOOTPRINT_CROSSING_CAPACITY,
        spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'},
        polygons: {
          positions: upload('footprint-positions', 'float32x2', input.positions),
          featureOffsets: upload('feature-offsets', 'uint32', input.featureOffsets),
          polygonOffsets: upload('polygon-offsets', 'uint32', input.polygonOffsets),
          ringOffsets: upload('ring-offsets', 'uint32', input.ringOffsets)
        }
      },
      output: {
        values: elevation.view,
        validity: surfaceValidity.view,
        status: {complete: complete.view, candidateOverflow: candidateOverflow.view}
      }
    });
    const surface = graph.getContribution(surfaceId, gpuUrbanSurfaceRecipe);

    const firstSunVisibility = destination('first-sun-visibility', 'float32');
    const skyViewFactor = destination('sky-view-factor', 'float32');
    const irradianceSkyViewFactor = destination('irradiance-sky-view-factor', 'float32');
    const sunHours = destination('sun-hours', 'float32');
    const shadowHours = destination('shadow-hours', 'float32');
    const insolation = destination('insolation', 'float32');
    const validity = destination('solar-validity', 'uint32');
    graph.add(gpuUrbanSunJourneyRecipe, {
      id: 'urban-sun-journey',
      steps,
      diffuseIrradiance,
      surface: {grid: surface.grid, band: surface.outputs.band, status: surface.outputs.status},
      output: {
        firstSunVisibility: firstSunVisibility.view,
        skyViewFactor: skyViewFactor.view,
        irradianceSkyViewFactor: irradianceSkyViewFactor.view,
        sunHours: sunHours.view,
        shadowHours: shadowHours.view,
        insolation: insolation.view,
        validity: validity.view
      }
    });
    const journey = graph.getContribution('urban-sun-journey', gpuUrbanSunJourneyRecipe);

    const roofCount = URBAN_SUN_ROOFS.length;
    const roofZones = upload('roof-zones', 'uint32', getUrbanSunRoofZones());
    const roofValidCount = destination('roof-valid-count', 'uint32', roofCount);
    const roofShadowSum = destination('roof-shadow-sum', 'float32', roofCount);
    const roofInsolationSum = destination('roof-insolation-sum', 'float32', roofCount);
    const roofSkyViewMean = destination('roof-sky-view-mean', 'float32', roofCount);
    const roofStatistics = [
      ['shadow', shadowHours.view, {validCount: roofValidCount.view, sum: roofShadowSum.view}],
      ['insolation', insolation.view, {sum: roofInsolationSum.view}],
      ['sky-view', skyViewFactor.view, {mean: roofSkyViewMean.view}]
    ] as const;
    for (const [name, values, output] of roofStatistics) {
      graph.add(
        new GPURasterZonalStatistics({
          id: `${id}-roof-${name}`,
          grid,
          zones: roofZones,
          zoneCapacity: roofCount,
          values: {
            id: name,
            format: 'float32',
            storage: {kind: 'buffer', values},
            validity: validity.view
          },
          output
        })
      );
    }

    const compiled = resources.track(await graph.compileAsync());
    signal?.throwIfAborted();
    submitGraph(device, compiled);
    const [surfaceComplete] = await complete.read();
    const [surfaceCandidateOverflow] = await candidateOverflow.read();
    validateRequirement(
      id,
      surfaceComplete === 1 && surfaceCandidateOverflow === 0,
      'surface status requires complete = 1 and candidateOverflow = 0 before publishing exposure'
    );
    const raster = {
      elevation: await elevation.read(),
      firstSunVisibility: await firstSunVisibility.read(),
      skyViewFactor: await skyViewFactor.read(),
      irradianceSkyViewFactor: await irradianceSkyViewFactor.read(),
      sunHours: await sunHours.read(),
      shadowHours: await shadowHours.read(),
      insolation: await insolation.read(),
      validity: await validity.read()
    };
    const roofs = materializeUrbanSunRoofs(
      input.heights,
      await roofValidCount.read(),
      await roofShadowSum.read(),
      await roofInsolationSum.read(),
      await roofSkyViewMean.read()
    );
    signal?.throwIfAborted();
    return {
      grid: surface.grid,
      daylightHours: journey.daylightHours,
      raster,
      roofs,
      streets: materializeUrbanSunStreets(raster),
      status: {
        approximation: 1,
        stages: [
          {
            stage: 'urban-surface',
            status: {complete: surfaceComplete, candidateOverflow: surfaceCandidateOverflow}
          }
        ]
      }
    };
  } finally {
    resources.destroy();
  }
}
