// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUPhotoTerrainDrapeParameterValues,
  getGPUTerrainCameraRangeImageParameterValues,
  GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH,
  GPUPhotoTerrainDrape,
  type GPUTerrainCameraRangeImageSettings
} from '@luma-contributors/analysis/gpu-terrain';
import {
  makeGPURasterBand,
  makeGPURasterMetadata
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import {parameters} from './photo-terrain-drape.parameters';

const IMAGE_WIDTH = 60;
const IMAGE_HEIGHT = 48;
const RANGE_STRIDE = 2;
const FOCAL_LENGTH = 35;
const EAST_SLOPE = 0.025;
const NORTH_SLOPE = 0.04;

function terrainHeight(east: number, north: number): number {
  return EAST_SLOPE * east + NORTH_SLOPE * north;
}

function terrainColor(east: number, north: number): [number, number, number] {
  const riverDistance = Math.abs(east - 31 - 7 * Math.sin(north * 0.16));
  if (riverDistance < 2.6) return [0.035, 0.22, 0.29];
  if (riverDistance < 3.4) return [0.42, 0.33, 0.16];
  const field = Math.sin(east * 0.32 + north * 0.12) * Math.cos(north * 0.35);
  const furrow = 0.02 * Math.sin(east * 3 - north * 0.7);
  return field > 0.05 ? [0.35 + furrow, 0.32 + furrow, 0.1] : [0.11, 0.25 + furrow, 0.14];
}

function createPhoto(eyeEast: number, colorCast: readonly number[], occluded: boolean) {
  const eyeNorth = 18;
  const heightAboveTerrain = 26;
  const camera: GPUTerrainCameraRangeImageSettings = {
    eye: [eyeEast, eyeNorth, heightAboveTerrain + terrainHeight(eyeEast, eyeNorth)],
    cameraToEnu: [1, 0, 0, 0, -1, 0, 0, 0, -1],
    intrinsics: [FOCAL_LENGTH, 0, IMAGE_WIDTH / 2, 0, FOCAL_LENGTH, IMAGE_HEIGHT / 2, 0, 0, 1],
    earthCurvature: false
  };
  const pixels = new Float32Array(4 * IMAGE_WIDTH * IMAGE_HEIGHT);
  const rangeWidth = IMAGE_WIDTH / RANGE_STRIDE;
  const range = new Float32Array(rangeWidth * (IMAGE_HEIGHT / RANGE_STRIDE));
  const strideCenter = Math.floor(RANGE_STRIDE / 2);
  for (let row = 0; row < IMAGE_HEIGHT; row++) {
    for (let column = 0; column < IMAGE_WIDTH; column++) {
      const eastRay = (column + 0.5 - IMAGE_WIDTH / 2) / FOCAL_LENGTH;
      const northRay = (IMAGE_HEIGHT / 2 - row - 0.5) / FOCAL_LENGTH;
      const depth = heightAboveTerrain / (1 + EAST_SLOPE * eastRay + NORTH_SLOPE * northRay);
      const east = eyeEast + eastRay * depth;
      const north = eyeNorth + northRay * depth;
      const [red, green, blue] = terrainColor(east, north);
      pixels.set(
        [red * colorCast[0], green * colorCast[1], blue * colorCast[2], 1],
        4 * (row * IMAGE_WIDTH + column)
      );
      if (row % RANGE_STRIDE === strideCenter && column % RANGE_STRIDE === strideCenter) {
        // A nearer foreground patch shortens the measured range in one photo.
        const patch = ((east - 17) / 8) ** 2 + ((north - 22) / 6) ** 2;
        const foreground = occluded ? 2.2 * Math.max(0, 1 - patch) : 0;
        const rangeRow = Math.floor(row / RANGE_STRIDE);
        const rangeColumn = Math.floor(column / RANGE_STRIDE);
        range[rangeRow * rangeWidth + rangeColumn] =
          depth * Math.hypot(eastRay, northRay, 1) - foreground;
      }
    }
  }
  return {camera, pixels, range};
}

export default defineOperationRun({
  parameters,
  createInputs() {
    const width = 64;
    const height = 36;
    const grid = makeGPURasterMetadata({width, height, cellSize: 1, origin: [0, height]});
    const elevation = Float32Array.from({length: width * height}, (_, index) =>
      terrainHeight((index % width) + 0.5, height - Math.floor(index / width) - 0.5)
    );
    // Adapt the headless gain fixture to two shifted cameras with different RGB responses.
    const photos = [
      createPhoto(20, [1.42, 1.02, 0.72], true),
      createPhoto(44, [0.69, 0.86, 1.35], false)
    ];
    return {grid, elevation, photos};
  },
  build(builder, {grid, elevation, photos}) {
    const terrain = builder.upload('terrain', 'float32', elevation);
    const color = builder.allocate('color', 'float32x4', elevation.length);
    const settings = builder.allocate(
      'settings',
      'float32',
      GPU_PHOTO_TERRAIN_DRAPE_PARAMETER_LENGTH
    );
    builder.graph.add(
      new GPUPhotoTerrainDrape(builder.graph, {
        grid,
        elevation: makeGPURasterBand(terrain.view, grid),
        photos: photos.map(({camera, pixels, range}, index) => ({
          imageWidth: IMAGE_WIDTH,
          imageHeight: IMAGE_HEIGHT,
          rangeStride: RANGE_STRIDE,
          cameraParameters: builder.upload(
            `camera-${index}`,
            'float32',
            getGPUTerrainCameraRangeImageParameterValues(camera, grid)
          ).view,
          pixels: builder.upload(`pixels-${index}`, 'float32x4', pixels).view,
          range: builder.upload(`range-${index}`, 'float32', range).view
        })),
        overlapPairs: [[0, 1]],
        visibility: 'percentage-closer',
        parameters: settings.view,
        output: {
          color: color.view,
          photoIndex: builder.allocate('photo-index', 'uint32', elevation.length).view,
          viewAngle: builder.allocate('view-angle', 'float32', elevation.length).view,
          groundSamplingDistance: builder.allocate('pixel-size', 'float32', elevation.length).view,
          validity: builder.allocate('validity', 'uint32', elevation.length).view,
          exposureGain: builder.allocate('exposure', 'float32', photos.length).view,
          whiteBalanceGain: builder.allocate('white-balance', 'float32x3', photos.length).view,
          status: {
            complete: builder.allocate('complete', 'uint32', 1).view,
            approximation: builder.allocate('approximation', 'uint32', 1).view
          }
        }
      })
    );
    return {
      outputs: {terrain, color},
      update({depthBias, minimumVisibility, gainRegularization}) {
        settings.write(
          getGPUPhotoTerrainDrapeParameterValues(
            {depthBias, minimumVisibility, gainRegularization},
            grid
          )
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'tune photo drape',
    x: 'depthBias',
    y: 'gainRegularization',
    decorate: ({depthBias, gainRegularization}, pointer) => ({
      glyphs: [{shape: 'crosshair', at: [pointer.x, pointer.y]}],
      readout: `Depth bias ${depthBias.toFixed(2)} m · gain penalty ${gainRegularization.toFixed(2)}`
    })
  }),
  draw: ({inputs: {grid}, outputs}) => [
    {
      layer: 'raster',
      values: outputs.terrain,
      columns: grid.width,
      rows: grid.height,
      context: true,
      range: [0, 3]
    },
    {layer: 'image', colors: outputs.color, columns: grid.width, rows: grid.height, smoothing: true}
  ]
});
