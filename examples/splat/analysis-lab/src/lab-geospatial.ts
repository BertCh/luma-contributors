// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GraphDataView} from '@luma.gl/graph/gpu-core';
import {
  getGPUTerrainDerivativesParameterValues,
  GPUTerrainDerivatives
} from '@luma-contributors/analysis/gpu-terrain';
import {makeGPURasterBand} from '@luma-contributors/analysis/raster-analysis';
import {
  getGPUSplatCrossSectionParameterValues,
  getGPUSplatElevationProfileGridBounds,
  getGPUSplatElevationProfileParameterValues,
  getGPUSplatLiDARRayCount,
  getGPUSplatRayGridParameterValues,
  getGPUSplatSimulateLiDARParameterValues,
  getGPUSplatToDSMParameterValues,
  getGPUSplatViewshedParameterValues,
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  getSplatProfileStations,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT,
  GPUSplatCrossSection,
  GPUSplatElevationProfile,
  GPUSplatRayGrid,
  GPUSplatSimulateLiDAR,
  GPUSplatToDSM,
  GPUSplatViewshed,
  type GPUSplatLiDARPatternProps,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import {labParameter} from './lab-buffers';
import {getLabMapGrid, getLabObserverCamera, getLabSection} from './lab-camera';
import type {LabGraphContext, LabPoints, LabRaster, LabSettings} from './lab-pipeline';

const PROFILE_STATION_COUNT = 96;
const RAY_GRID_PAIRS_PER_ROW_BUDGET = {default: 24, small: 72, worked: 96} as const;
const RAY_GRID_MAXIMUM_ROW_CELLS = 256;
const LIDAR_MAXIMUM_CELL_SPLATS = 1024;
const LIDAR_MAXIMUM_CELL_RESPONSES = 128;
// The right pane is at most half the stage at the default split.
const LIDAR_RELIEF_MAXIMUM_AXIS = 448;
const LIDAR_PATTERN = {
  pattern: 'spinning',
  channelCount: 12,
  azimuthStepCount: 180
} satisfies GPUSplatLiDARPatternProps;

export type LabProfile = {
  elevations: GraphDataView<'float32'>;
  rowStatus: GraphDataView<'uint32'>;
  distance: number;
  elevationRange: readonly [number, number];
};

function addNadir(context: LabGraphContext) {
  const {host, size} = context;
  const grid = getLabMapGrid(host, size);
  const {top, bottom} = host.extent;
  const frame = context.addFrame('nadir-frame', grid, () =>
    getSplatNadirCamera(grid, {
      topElevation: top,
      bottomElevation: bottom
    })
  );
  return {grid, frame};
}

export function addElevation(context: LabGraphContext): {
  raster: LabRaster;
  grid: GPUSplatRasterGrid;
} {
  const {buffers, host, scene, initial, status} = context;
  const {grid, frame} = addNadir(context);
  const {width, height} = grid;
  const pixels = width * height;
  const surface = {
    elevations: buffers.view('float32', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('validCount', 'candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatToDSM({
      frame,
      scene,
      splatDepth: 'ray-maximum',
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      parameters: labParameter(buffers, initial, getGPUSplatToDSMParameterValues),
      output: surface
    })
  );
  status['DSM'] = surface.status;
  const terrainGrid = getRasterGridAffineFromSplatGrid(grid);
  const elevation = makeGPURasterBand(surface.elevations, terrainGrid, {
    id: 'lab-elevation',
    validity: surface.validity
  });
  const hillshade = buffers.view('float32', pixels);
  const hillshadeValidity = buffers.view('uint32', pixels);
  buffers.graph.add(
    new GPUTerrainDerivatives({
      grid: terrainGrid,
      elevation,
      borderMode: 'clamp',
      parameters: labParameter(buffers, initial, settings =>
        getGPUTerrainDerivativesParameterValues(
          {azimuthDegrees: settings.sunAzimuth, altitudeDegrees: settings.sunAltitude},
          terrainGrid
        )
      ),
      output: {hillshade, outputValidity: hillshadeValidity}
    })
  );
  return {
    grid,
    raster: {
      width,
      height,
      kind: 'raster',
      mode: 'hillshade',
      values: surface.elevations,
      validity: surface.validity,
      secondary: hillshade,
      secondaryValidity: hillshadeValidity,
      range: [host.extent.bottom, host.extent.top],
      units: 'm elevation',
      map: true
    }
  };
}

export function addSection(context: LabGraphContext): {image: LabRaster; profile: LabProfile} {
  const {buffers, host, scene, size, initial, status} = context;
  const sectionFor = (settings: LabSettings) =>
    getLabSection(host, size.width, settings.sectionPosition, settings.sectionAzimuth);
  const {width, height} = sectionFor(initial);
  const slice = context.addFrame(
    'slice-frame',
    {width, height},
    settings => sectionFor(settings).camera
  );
  const pixels = width * height;
  const crossSection = {
    fieldDensity: buffers.view('float32', pixels),
    occupancy: buffers.view('float32', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatCrossSection({
      frame: slice,
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      output: crossSection,
      parameters: labParameter(buffers, initial, getGPUSplatCrossSectionParameterValues)
    })
  );
  status['Section'] = crossSection.status;
  const {grid, frame} = addNadir(context);
  const stationPositions = (settings: LabSettings) => {
    const {start, end} = sectionFor(settings);
    return getSplatProfileStations([...start, ...end], {stationCount: PROFILE_STATION_COUNT})
      .positions;
  };
  const stations = buffers.view('float32x2', PROFILE_STATION_COUNT, stationPositions(initial));
  buffers.onFrame(settings => buffers.buffer(stations).write(stationPositions(settings)));
  const profile = {
    elevations: buffers.view('float32', PROFILE_STATION_COUNT),
    opacity: buffers.view('float32', PROFILE_STATION_COUNT),
    dispersion: buffers.view('float32', PROFILE_STATION_COUNT),
    rowStatus: buffers.view('uint32', PROFILE_STATION_COUNT),
    status: buffers.status('validCount', 'candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatElevationProfile({
      frame,
      scene,
      stations,
      splatDepth: 'ray-maximum',
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      parameters: labParameter(buffers, initial, getGPUSplatElevationProfileParameterValues),
      gridBounds: labParameter(buffers, initial, () => getGPUSplatElevationProfileGridBounds(grid)),
      output: profile
    })
  );
  status['Profile'] = profile.status;
  return {
    image: {
      width,
      height,
      kind: 'raster',
      mode: 'scalar',
      values: crossSection.occupancy,
      validity: crossSection.validity,
      range: [0, 1],
      units: 'occupancy',
      map: true
    },
    profile: {
      ...profile,
      distance: 2 * host.extent.halfWidth,
      elevationRange: [host.extent.bottom, host.extent.top]
    }
  };
}

export function addViewshed(context: LabGraphContext): LabRaster {
  const {buffers, host, size, initial, status} = context;
  const grid = getLabMapGrid(host, size);
  const {width, height, westEdge, northEdge, cellSize} = grid;
  // The query evaluates at exact target positions. Screen-space antialiasing would spread
  // the nearby tower's opacity across the wide field of view at coarse map resolutions.
  const frame = context.addFrame(
    'observer-frame',
    grid,
    settings => getLabObserverCamera(host, grid, settings.observer),
    {lowPassVariance: 0}
  );
  const pixelCount = width * height;
  const targetValues = new Float32Array(3 * pixelCount);
  const eyeOffset = host.kind === 'worked' ? 0.08 : 1.5;
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const east = westEdge + (column + 0.5) * cellSize;
      const north = northEdge - (row + 0.5) * cellSize;
      targetValues.set(
        [east, north, host.groundElevation(east, north) + eyeOffset],
        3 * (row * width + column)
      );
    }
  }
  const targets = buffers.view('float32x3', pixelCount, targetValues);
  const output = {
    transmittance: buffers.view('float32', pixelCount),
    targetStatus: buffers.view('uint32', pixelCount),
    status: buffers.status('visibleCount', 'candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatViewshed({
      frame,
      targets,
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      output,
      parameters: labParameter(buffers, initial, () =>
        getGPUSplatViewshedParameterValues({
          depthBias: eyeOffset * 0.6,
          visibilityThreshold: 0.5
        })
      )
    })
  );
  status['Viewshed'] = output.status;
  return {
    width,
    height,
    kind: 'raster',
    mode: 'viewshed',
    values: output.targetStatus,
    secondary: output.transmittance,
    candidateOverflow: output.status.candidateOverflow,
    range: [0, 1],
    units: 'visibility',
    map: true
  };
}

export function addLiDAR(context: LabGraphContext): LabPoints {
  const {buffers, host, scene, size, initial, status, capacities} = context;
  const reliefSide = Math.min(size.width, size.height, LIDAR_RELIEF_MAXIMUM_AXIS);
  const relief = addElevation({...context, size: {width: reliefSide, height: reliefSide}});
  const {east, north, halfWidth, bottom, top} = host.extent;
  const cellSize = host.kind === 'worked' ? 1.8 : 10;
  const padding = 4 * cellSize;
  const origin = [
    east - halfWidth - padding,
    north - halfWidth - padding,
    bottom - padding
  ] as const;
  const axis = Math.ceil((2 * halfWidth + 2 * padding) / cellSize);
  const dimensions = [axis, axis, Math.ceil((top - bottom + 2 * padding) / cellSize)] as const;
  const cellCount = dimensions[0] * dimensions[1] * dimensions[2];
  const pairCapacity = Math.min(
    scene.positions.length * RAY_GRID_PAIRS_PER_ROW_BUDGET[host.kind],
    GPU_SPLAT_RAY_GRID_MAXIMUM_PAIR_COUNT
  );
  const gridOutput = {
    cellOffsets: buffers.view('uint32', cellCount + 1),
    pairRows: buffers.view('uint32', pairCapacity),
    status: buffers.status(
      'count',
      'requiredCount',
      'overflow',
      'candidateOverflow',
      'unresolvedCount',
      'invalidCount',
      'complete'
    )
  };
  const grid = new GPUSplatRayGrid({
    scene,
    dimensions,
    maximumRowCells: RAY_GRID_MAXIMUM_ROW_CELLS,
    output: gridOutput,
    parameters: labParameter(buffers, initial, () =>
      getGPUSplatRayGridParameterValues({origin, cellSize})
    )
  });
  buffers.graph.add(grid);
  status['Ray grid'] = gridOutput.status;
  capacities['Ray grid'] = pairCapacity;

  const count = getGPUSplatLiDARRayCount(LIDAR_PATTERN);
  const maximumRange = halfWidth * 3.8;
  const output = {
    positions: buffers.view('float32x3', count),
    ranges: buffers.view('float32', count),
    intensities: buffers.view('float32', count),
    returnCounts: buffers.view('uint32', count),
    validity: buffers.view('uint32', count),
    status: buffers.status('firstReturnCount', 'candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatSimulateLiDAR({
      ...LIDAR_PATTERN,
      scene,
      rayGrid: grid.port,
      output,
      maximumCellSplats: LIDAR_MAXIMUM_CELL_SPLATS,
      maximumCellResponses: LIDAR_MAXIMUM_CELL_RESPONSES,
      parameters: labParameter(buffers, initial, settings => {
        const yaw = (settings.lidarYaw * Math.PI) / 180;
        const pitch = (settings.lidarPitch * Math.PI) / 180;
        const cosineYaw = Math.cos(yaw);
        const sineYaw = Math.sin(yaw);
        const cosinePitch = Math.cos(pitch);
        const sinePitch = Math.sin(pitch);
        return getGPUSplatSimulateLiDARParameterValues({
          pattern: 'spinning',
          minimumElevationDegrees: -64,
          maximumElevationDegrees: 12,
          azimuthStartDegrees: 0,
          azimuthEndDegrees: 360,
          minimumRange: settings.lidarMinimumRange,
          maximumRange,
          firstSurfaceOpacity: settings.firstSurfaceOpacity,
          sensorToSceneMatrix: [
            cosineYaw * cosinePitch,
            sineYaw * cosinePitch,
            sinePitch,
            0,
            -sineYaw,
            cosineYaw,
            0,
            0,
            -cosineYaw * sinePitch,
            -sineYaw * sinePitch,
            cosinePitch,
            0,
            ...settings.lidarPosition,
            1
          ]
        });
      })
    })
  );
  status['LiDAR'] = output.status;
  capacities['LiDAR'] = count;
  return {
    kind: 'points',
    mode: 'range',
    positions: output.positions,
    validity: output.validity,
    values: output.ranges,
    range: [initial.lidarMinimumRange, halfWidth * 1.8],
    units: 'm range',
    background: {...relief, raster: {...relief.raster, mode: 'relief'}}
  };
}
