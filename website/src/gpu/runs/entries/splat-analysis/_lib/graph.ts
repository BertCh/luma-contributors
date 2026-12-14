// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Graph plumbing shared by the splat runs: the scene columns as a GPUSplatScene, a GPUSplatFrame
// with its caller-owned outputs and per-frame camera buffer, status scalars, and the cameras and
// grids the pictures use. Everything here calls the public splat-analysis API; nothing is a
// stand-in for an operation.

import {
  getGPUSplatCameraParameterValues,
  getGPUSplatFrameParameterValues,
  getSplatLookAtCamera,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPUSplatFrame,
  type GPUSplatCamera,
  type GPUSplatFramePort,
  type GPUSplatFrameSettings,
  type GPUSplatPerspectiveCamera,
  type GPUSplatRasterGrid,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {RunBuffer, RunBuilder} from '../../../define-run';
import type {SplatPosition, SplatSceneData} from './scene';

/** Pixel rows of a camera image or a north-up map in a run; the width follows the canvas. */
export const SPLAT_IMAGE_ROWS = 160;
/** Tile edge of run frames: small tiles keep each pixel's candidate list short. */
export const SPLAT_TILE_SIZE = 8;
/** Tile and splat pairs a run frame has room for, per scene row. */
export const SPLAT_PAIRS_PER_ROW = 16;

export type SplatImageSize = {width: number; height: number};

/** Image size for a canvas of this aspect ratio, `rows` pixels tall. */
export function getSplatImageSize(aspect: number, rows: number = SPLAT_IMAGE_ROWS): SplatImageSize {
  return {width: Math.max(1, Math.round(rows * aspect)), height: rows};
}

export type UploadedSplatScene = {
  /** Pass to a contributor's `scene` prop. Colors and classes are always present. */
  scene: GPUSplatScene & {
    colors: GraphDataView<'float32x4'>;
    semanticIds: GraphDataView<'uint32'>;
  };
  positions: RunBuffer<'float32x3'>;
  scales: RunBuffer<'float32x3'>;
  rotations: RunBuffer<'float32x4'>;
  opacities: RunBuffer<'float32'>;
  colors: RunBuffer<'float32x4'>;
  semanticIds: RunBuffer<'uint32'>;
};

/** Uploads the six scene columns; `id` prefixes the buffer ids when a run holds two scenes. */
export function uploadSplatScene(
  builder: RunBuilder,
  data: SplatSceneData,
  id = 'scene'
): UploadedSplatScene {
  const positions = builder.upload(`${id}-positions`, 'float32x3', data.positions);
  const scales = builder.upload(`${id}-scales`, 'float32x3', data.scales);
  const rotations = builder.upload(`${id}-rotations`, 'float32x4', data.rotations);
  const opacities = builder.upload(`${id}-opacities`, 'float32', data.opacities);
  const colors = builder.upload(`${id}-colors`, 'float32x4', data.colors);
  const semanticIds = builder.upload(`${id}-classes`, 'uint32', data.semanticIds);
  return {
    scene: {
      positions: positions.view,
      scales: scales.view,
      rotations: rotations.view,
      opacities: opacities.view,
      colors: colors.view,
      semanticIds: semanticIds.view
    },
    positions,
    scales,
    rotations,
    opacities,
    colors,
    semanticIds
  };
}

/** One-row uint32 buffers for a contributor's `output.status`, and their views by name. */
export function allocateSplatStatus<const Name extends string>(
  builder: RunBuilder,
  id: string,
  names: readonly Name[]
): {
  views: Record<Name, GraphDataView<'uint32'>>;
  buffers: Record<Name, RunBuffer<'uint32'>>;
} {
  const buffers = {} as Record<Name, RunBuffer<'uint32'>>;
  const views = {} as Record<Name, GraphDataView<'uint32'>>;
  for (const name of names) {
    buffers[name] = builder.allocate(`${id}-status-${name}`, 'uint32', 1);
    views[name] = buffers[name].view;
  }
  return {views, buffers};
}

export type SplatRunFrame = {
  /** Pass to a consumer's `frame` prop. */
  port: GPUSplatFramePort;
  /** The 24-word camera buffer; `writeCamera` fills it. */
  cameraParameters: RunBuffer<'float32'>;
  /** Low-pass variance and support sigma, the frame's two per-frame settings. */
  settings: RunBuffer<'float32'>;
  records: RunBuffer<'float32'>;
  tileOffsets: RunBuffer<'uint32'>;
  sceneRows: RunBuffer<'uint32'>;
  status: Record<
    'count' | 'requiredCount' | 'overflow' | 'invalidCount' | 'precisionCullCount',
    RunBuffer<'uint32'>
  >;
  pairCapacity: number;
  tileSize: number;
  tileColumns: number;
  tileRows: number;
  /** Call from `update`: writes the camera of this run into the per-frame buffer. */
  writeCamera(camera: GPUSplatCamera): void;
  /** Call from `update` when a slider is bound to `lowPassVariance` or `supportSigma`. */
  writeSettings(settings?: GPUSplatFrameSettings): void;
};

/**
 * Adds a GPUSplatFrame with outputs sized for the run scene. The camera kind is compile-time;
 * every camera number is per-frame, so a pointer may move the camera without a rebuild.
 */
export function addSplatFrame(
  builder: RunBuilder,
  props: {
    id: string;
    scene: GPUSplatScene;
    cameraKind: GPUSplatCamera['kind'];
    width: number;
    height: number;
    tileSize?: number;
    /** Pair capacity per scene row. Raise it for close views where one splat covers many tiles. */
    pairsPerRow?: number;
  }
): SplatRunFrame {
  const {id, scene, cameraKind, width, height} = props;
  const tileSize = props.tileSize ?? SPLAT_TILE_SIZE;
  const rowCount = scene.positions.length;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const pairCapacity = rowCount * (props.pairsPerRow ?? SPLAT_PAIRS_PER_ROW);
  const cameraParameters = builder.allocate(
    `${id}-camera`,
    'float32',
    GPU_SPLAT_CAMERA_PARAMETER_LENGTH
  );
  const settings = builder.upload(`${id}-settings`, 'float32', getGPUSplatFrameParameterValues());
  if (settings.length !== GPU_SPLAT_FRAME_PARAMETER_LENGTH) {
    throw new Error('splat run frame: unexpected frame parameter length');
  }
  const records = builder.allocate(
    `${id}-records`,
    'float32',
    rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE
  );
  const tileOffsets = builder.allocate(`${id}-tile-offsets`, 'uint32', tileCount + 1);
  const sceneRows = builder.allocate(`${id}-scene-rows`, 'uint32', pairCapacity);
  const status = allocateSplatStatus(builder, id, [
    'count',
    'requiredCount',
    'overflow',
    'invalidCount',
    'precisionCullCount'
  ]);
  const frame = new GPUSplatFrame({
    id,
    scene,
    cameraKind,
    cameraParameters: cameraParameters.view,
    parameters: settings.view,
    width,
    height,
    tileSize,
    output: {
      records: records.view,
      tileOffsets: tileOffsets.view,
      sceneRows: sceneRows.view,
      status: status.views
    }
  });
  builder.graph.add(frame);
  return {
    port: frame.port,
    cameraParameters,
    settings,
    records,
    tileOffsets,
    sceneRows,
    status: status.buffers,
    pairCapacity,
    tileSize,
    tileColumns: Math.ceil(width / tileSize),
    tileRows: Math.ceil(height / tileSize),
    writeCamera(camera) {
      if (camera.kind !== cameraKind) {
        throw new Error(`splat run frame ${id}: camera kind is compile-time (${cameraKind})`);
      }
      cameraParameters.write(getGPUSplatCameraParameterValues(camera));
    },
    writeSettings(frameSettings) {
      settings.write(getGPUSplatFrameParameterValues(frameSettings));
    }
  };
}

/** A camera on a circle around the mountain, looking at the middle of the relief. */
export type SplatOrbit = {
  /** Compass bearing of the camera from the target, in degrees clockwise from north. */
  bearing: number;
  /** Angle of the camera above the horizon, in degrees. */
  elevation: number;
  /** Distance from the target in metres. Default: far enough to hold the whole map. */
  distance?: number;
};

export const SPLAT_DEFAULT_ORBIT = {bearing: 205, elevation: 28} as const;

export function getSplatOrbitTarget(data: SplatSceneData): SplatPosition {
  return [0, 0, data.extent.top * 0.26];
}

export function getSplatOrbitDistance(data: SplatSceneData): number {
  return data.extent.halfNorth * 2.95;
}

/** Perspective camera of an orbit position, with square pixels and a 42 degree vertical view. */
export function getSplatOrbitCamera(
  data: SplatSceneData,
  size: SplatImageSize,
  orbit: SplatOrbit = SPLAT_DEFAULT_ORBIT
): GPUSplatPerspectiveCamera {
  const target = getSplatOrbitTarget(data);
  const distance = orbit.distance ?? getSplatOrbitDistance(data);
  const bearing = (orbit.bearing * Math.PI) / 180;
  const elevation = (orbit.elevation * Math.PI) / 180;
  const horizontal = distance * Math.cos(elevation);
  return getSplatLookAtCamera({
    ...size,
    eye: [
      target[0] + horizontal * Math.sin(bearing),
      target[1] + horizontal * Math.cos(bearing),
      target[2] + distance * Math.sin(elevation)
    ],
    target,
    verticalFieldOfViewDegrees: 42,
    near: 1,
    far: data.extent.halfNorth * 12
  });
}

/**
 * The north-up grid that covers the whole map with `rows` square cells north to south. Cell
 * (column, row) is drawn at the same place by a `raster` or `image` layer of `grid.width` by
 * `grid.height` cells, because the map has the aspect ratio of the canvas.
 */
export function getSplatMapGrid(
  data: SplatSceneData,
  rows: number = SPLAT_IMAGE_ROWS
): GPUSplatRasterGrid {
  const cellSize = (2 * data.extent.halfNorth) / rows;
  return {
    westEdge: -data.extent.halfEast,
    northEdge: data.extent.halfNorth,
    cellSize,
    width: Math.max(1, Math.round((2 * data.extent.halfEast) / cellSize)),
    height: rows
  };
}

/** The nadir camera of a map grid: elevation is `data.extent.top - depth`. */
export function getSplatMapCamera(data: SplatSceneData, grid: GPUSplatRasterGrid) {
  return getSplatNadirCamera(grid, {
    topElevation: data.extent.top,
    bottomElevation: data.extent.bottom
  });
}
