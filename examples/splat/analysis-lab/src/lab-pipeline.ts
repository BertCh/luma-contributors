// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {CompiledGPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUSplatAttributeRasterParameterValues,
  getGPUSplatCameraParameterValues,
  getGPUSplatCoverageParameterValues,
  getGPUSplatDepthParameterValues,
  getGPUSplatDepthVarianceParameterValues,
  getGPUSplatFrameParameterValues,
  getGPUSplatNormalsParameterValues,
  getGPUSplatShapeStatisticsParameterValues,
  getSplatTileLayout,
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS,
  GPUSplatAttributeRaster,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthToPointCloud,
  GPUSplatDepthVariance,
  GPUSplatFrame,
  GPUSplatNormals,
  GPUSplatShapeStatistics,
  type GPUSplatCamera,
  type GPUSplatFramePort,
  type GPUSplatFrameSettings,
  type GPUSplatRasterGrid,
  type GPUSplatScene
} from '@luma-contributors/analysis/splat-analysis';
import {LabBuffers, labParameter, type LabStatus} from './lab-buffers';
import {getDefaultOrbit, getOrbitCamera, type LabOrbit, type LabSize} from './lab-camera';
import {addElevation, addLiDAR, addSection, addViewshed, type LabProfile} from './lab-geospatial';
import type {LabGroup, LabLensId} from './lab-lenses';
import type {LabPosition, LabScene} from './lab-scene';

export const LAB_FALLBACK_RASTER_AXIS = 448;
export const LAB_MAXIMUM_RASTER_AXIS = Math.min(960, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS);
export const LAB_TILE_SIZE = 4;
const FRAME_PAIRS_PER_ROW_BUDGET = {default: 12, small: 24} as const;

/** Keep the desktop CSR no denser than the original four-pixel tiling. */
export function getLabFrameTileSize({width, height}: LabSize): number {
  return Math.min(
    GPU_SPLAT_MAXIMUM_TILE_SIZE,
    Math.max(
      LAB_TILE_SIZE,
      Math.ceil((LAB_TILE_SIZE * Math.max(width, height)) / LAB_FALLBACK_RASTER_AXIS)
    )
  );
}

export type LabSettings = {
  orbit: LabOrbit;
  minimumOpacity: number;
  firstSurfaceOpacity: number;
  sectionPosition: number;
  sectionAzimuth: number;
  observer: LabPosition;
  sunAzimuth: number;
  sunAltitude: number;
  lidarPosition: LabPosition;
  lidarYaw: number;
  lidarPitch: number;
  lidarMinimumRange: number;
};

export function getDefaultLabSettings(scene: LabScene): LabSettings {
  return {
    orbit: getDefaultOrbit(scene),
    minimumOpacity: GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
    firstSurfaceOpacity: GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
    sectionPosition: (scene.station[0] - scene.extent.east) / scene.extent.halfWidth,
    sectionAzimuth: 0,
    observer: scene.station,
    sunAzimuth: 315,
    sunAltitude: 38,
    lidarPosition: scene.station,
    lidarYaw: 0,
    lidarPitch: 0,
    // The mountain station is 29 m above ground. Leave room for the tower's Gaussian support.
    lidarMinimumRange: scene.kind === 'worked' ? 0.05 : 36
  };
}

export type LabRaster = LabSize & {
  kind: 'raster';
  values: GraphDataView<'float32' | 'float32x3' | 'float32x4' | 'uint32'>;
  validity?: GraphDataView<'uint32'>;
  secondary?: GraphDataView<'float32'>;
  secondaryValidity?: GraphDataView<'uint32'>;
  candidateOverflow?: GraphDataView<'uint32'>;
  mode:
    | 'rgb'
    | 'scalar'
    | 'difference'
    | 'normals'
    | 'dispersion'
    | 'linearity'
    | 'hillshade'
    | 'relief'
    | 'viewshed';
  range: readonly [number, number];
  units: string;
  map?: boolean;
};

export type LabPoints = {
  kind: 'points';
  positions: GraphDataView<'float32x3'>;
  validity: GraphDataView<'uint32'>;
  values: GraphDataView<'float32' | 'float32x4'>;
  colorValidity?: GraphDataView<'uint32'>;
  mode: 'rgb' | 'range';
  range: readonly [number, number];
  units: string;
  background?: {raster: LabRaster; grid: GPUSplatRasterGrid};
};

export type LabImage = LabRaster | LabPoints;
export type LabProbeViews = ReturnType<typeof addObservation>['probe'];
export type LabPipeline = ReturnType<typeof createLabPipeline>;

export type LabGraphContext = {
  buffers: LabBuffers;
  host: LabScene;
  scene: GPUSplatScene & {colors: GraphDataView<'float32x4'>};
  size: LabSize;
  initial: LabSettings;
  status: Record<string, LabStatus>;
  capacities: Record<string, number>;
  addFrame: (
    id: string,
    size: LabSize,
    camera: (settings: LabSettings) => GPUSplatCamera,
    frameSettings?: GPUSplatFrameSettings
  ) => GPUSplatFramePort;
};

function addObservation(context: LabGraphContext) {
  const {buffers, size, initial, scene, host, status} = context;
  const {graph} = buffers;
  const pixels = size.width * size.height;
  const frame = context.addFrame('orbit-frame', size, settings =>
    getOrbitCamera(host, size, settings.orbit)
  );
  const maximumTileSplats = GPU_SPLAT_MAXIMUM_TILE_SPLATS;
  const color = {
    values: buffers.view('float32x4', pixels),
    validity: buffers.view('uint32', pixels),
    valueValidity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow')
  };
  graph.add(
    new GPUSplatAttributeRaster({
      frame,
      attribute: scene.colors,
      components: 4,
      maximumTileSplats,
      normalization: 'none',
      output: color,
      parameters: labParameter(buffers, initial, getGPUSplatAttributeRasterParameterValues)
    })
  );
  status['RGB'] = color.status;

  const depthRaster = () => ({
    depth: buffers.view('float32', pixels),
    validity: buffers.view('uint32', pixels)
  });
  const depth = {
    expected: depthRaster(),
    median: depthRaster(),
    firstSurface: depthRaster(),
    status: buffers.status('candidateOverflow', 'invalidCount', 'precisionCullCount')
  };
  const depthContributor = new GPUSplatDepth({
    frame,
    maximumTileSplats,
    output: depth,
    parameters: labParameter(buffers, initial, getGPUSplatDepthParameterValues)
  });
  graph.add(depthContributor);
  status['Depth'] = depth.status;

  const coverage = {
    opacity: buffers.view('float32', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow', 'precisionCullCount')
  };
  graph.add(
    new GPUSplatCoverage({
      frame,
      maximumTileSplats,
      output: coverage,
      parameters: labParameter(buffers, initial, getGPUSplatCoverageParameterValues)
    })
  );
  status['Coverage'] = coverage.status;
  const {median, firstSurface} = depth;

  const variance = {
    standardDeviation: buffers.view('float32', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow', 'ambiguousCount')
  };
  graph.add(
    new GPUSplatDepthVariance({
      frame,
      maximumTileSplats,
      output: variance,
      parameters: labParameter(buffers, initial, getGPUSplatDepthVarianceParameterValues)
    })
  );
  status['Dispersion'] = variance.status;

  const range: readonly [number, number] =
    host.kind === 'worked'
      ? [0, 12]
      : [initial.orbit.distance * 0.6, initial.orbit.distance * 1.36];
  const differenceRange = host.kind === 'worked' ? 3 : 32;
  const raster = (product: typeof depth.expected): LabRaster => ({
    ...size,
    kind: 'raster',
    mode: 'scalar',
    values: product.depth,
    validity: product.validity,
    range,
    units: 'm'
  });
  const rgb: LabRaster = {
    ...size,
    kind: 'raster',
    mode: 'rgb',
    values: color.values,
    validity: color.valueValidity,
    range: [0, 1],
    units: 'linear colour'
  };
  const images = {
    rgb,
    expected: raster(depth.expected),
    median: raster(median),
    'first-surface': raster(firstSurface),
    difference: {
      ...raster(median),
      mode: 'difference',
      secondary: depth.expected.depth,
      secondaryValidity: depth.expected.validity,
      range: [-differenceRange, differenceRange]
    },
    ambiguity: {
      ...size,
      kind: 'raster',
      mode: 'dispersion',
      values: variance.standardDeviation,
      validity: variance.validity,
      secondary: coverage.opacity,
      range: [0, differenceRange],
      units: 'm'
    }
  } satisfies Partial<Record<LabLensId, LabRaster>>;
  const depthPort = depthContributor.port.expected;
  return {
    frame,
    images,
    depthPort,
    color,
    probe: {
      expected: depth.expected,
      median,
      firstSurface,
      opacity: coverage.opacity,
      opacityValidity: coverage.validity,
      dispersion: variance.standardDeviation,
      dispersionValidity: variance.validity
    }
  };
}

function addNormals(context: LabGraphContext, frame: GPUSplatFramePort): LabRaster {
  const {buffers, size, scene, initial, status} = context;
  const pixels = size.width * size.height;
  const output = {
    normals: buffers.view('float32x3', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatNormals({
      frame,
      scene,
      method: 'covariance',
      space: 'scene',
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      parameters: labParameter(buffers, initial, getGPUSplatNormalsParameterValues),
      output
    })
  );
  status['Normals'] = output.status;
  return {
    ...size,
    kind: 'raster',
    mode: 'normals',
    values: output.normals,
    validity: output.validity,
    range: [-1, 1],
    units: 'unit vector'
  };
}

function addAnisotropy(context: LabGraphContext, frame: GPUSplatFramePort): LabRaster {
  const {buffers, size, scene, initial, status} = context;
  const rows = scene.positions.length;
  const pixels = size.width * size.height;
  const shape = {
    shapes: buffers.view('float32x3', rows),
    rowStatus: buffers.view('uint32', rows),
    status: buffers.status('flaggedCount', 'invalidCount')
  };
  buffers.graph.add(
    new GPUSplatShapeStatistics({
      scene,
      output: shape,
      parameters: labParameter(buffers, initial, () => getGPUSplatShapeStatisticsParameterValues())
    })
  );
  status['Shape'] = shape.status;
  const raster = {
    values: buffers.view('float32x3', pixels),
    validity: buffers.view('uint32', pixels),
    valueValidity: buffers.view('uint32', pixels),
    status: buffers.status('candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatAttributeRaster({
      id: 'linearity-raster',
      frame,
      attribute: shape.shapes,
      components: 3,
      output: raster,
      maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS,
      parameters: labParameter(buffers, initial, getGPUSplatAttributeRasterParameterValues)
    })
  );
  status['Linearity raster'] = raster.status;
  return {
    ...size,
    kind: 'raster',
    mode: 'linearity',
    values: raster.values,
    validity: raster.valueValidity,
    range: [0, 1],
    units: 'linearity'
  };
}

function addDepthPoints(
  context: LabGraphContext,
  observation: ReturnType<typeof addObservation>
): LabPoints {
  const {buffers, size, status} = context;
  const pixels = size.width * size.height;
  const output = {
    positions: buffers.view('float32x3', pixels),
    colors: buffers.view('float32x4', pixels),
    colorValidity: buffers.view('uint32', pixels),
    validity: buffers.view('uint32', pixels),
    status: buffers.status('invalidDepthCount', 'candidateOverflow')
  };
  buffers.graph.add(
    new GPUSplatDepthToPointCloud({
      depthRaster: observation.depthPort,
      colors: observation.color.values,
      colorValidity: observation.color.valueValidity,
      // The RGB raster already combines frame capacity, precision and tile walk loss.
      colorStatus: observation.color.status,
      output
    })
  );
  status['Depth to points'] = output.status;
  return {
    kind: 'points',
    mode: 'rgb',
    positions: output.positions,
    validity: output.validity,
    values: output.colors,
    colorValidity: output.colorValidity,
    range: [0, 1],
    units: 'linear colour'
  };
}

/** Owns one active lens group's graph and its buffers, with reusable per-frame settings. */
export function createLabPipeline(device: Device, host: LabScene, size: LabSize, group: LabGroup) {
  const buffers = new LabBuffers(device);
  const {graph} = buffers;
  let compiled: CompiledGPUCommandGraph<void> | undefined;
  try {
    const rows = host.opacities.length;
    const scene = {
      positions: buffers.view('float32x3', rows, host.positions),
      scales: buffers.view('float32x3', rows, host.scales),
      rotations: buffers.view('float32x4', rows, host.rotations),
      opacities: buffers.view('float32', rows, host.opacities),
      colors: buffers.view('float32x4', rows, host.colors),
      semanticIds: buffers.view('uint32', rows, host.semanticIds)
    };
    const initial = getDefaultLabSettings(host);
    const status: Record<string, LabStatus> = {};
    const capacities: Record<string, number> = {};

    function addFrame(
      id: string,
      frameSize: LabSize,
      cameraFor: (settings: LabSettings) => GPUSplatCamera,
      frameSettings?: GPUSplatFrameSettings
    ) {
      const camera = cameraFor(initial);
      const cameraParameters = labParameter(buffers, initial, settings =>
        getGPUSplatCameraParameterValues(cameraFor(settings))
      );
      const {width, height} = frameSize;
      const tileSize = getLabFrameTileSize(frameSize);
      const {tileCount} = getSplatTileLayout(width, height, tileSize);
      // There are only three worked splats, and a close perspective splat can span every tile.
      const pairsPerRow =
        host.kind === 'worked'
          ? tileCount
          : Math.min(FRAME_PAIRS_PER_ROW_BUDGET[host.kind], tileCount);
      const pairCapacity = rows * pairsPerRow;
      const output = {
        records: buffers.view('float32', rows * GPU_SPLAT_FRAME_RECORD_STRIDE),
        tileOffsets: buffers.view('uint32', tileCount + 1),
        sceneRows: buffers.view('uint32', pairCapacity),
        status: buffers.status(
          'count',
          'requiredCount',
          'overflow',
          'invalidCount',
          'precisionCullCount'
        )
      };
      const frame = new GPUSplatFrame({
        id,
        width,
        height,
        scene,
        tileSize,
        cameraKind: camera.kind,
        cameraParameters,
        parameters: labParameter(buffers, initial, () =>
          getGPUSplatFrameParameterValues(frameSettings)
        ),
        output
      });
      graph.add(frame);
      status[id] = output.status;
      capacities[id] = pairCapacity;
      return frame.port;
    }

    const context = {buffers, scene, host, size, status, capacities, initial, addFrame};
    const observation = addObservation(context);
    const images: Partial<Record<LabLensId, LabImage>> = {...observation.images};
    let profile: LabProfile | undefined;
    switch (group) {
      case 'normals':
        images.normals = addNormals(context, observation.frame);
        break;
      case 'anisotropy':
        images.anisotropy = addAnisotropy(context, observation.frame);
        break;
      case 'points':
        images.points = addDepthPoints(context, observation);
        break;
      case 'elevation':
        images.elevation = addElevation(context).raster;
        break;
      case 'section': {
        const section = addSection(context);
        images.section = section.image;
        profile = section.profile;
        break;
      }
      case 'viewshed':
        images.viewshed = addViewshed(context);
        break;
      case 'lidar':
        images.lidar = addLiDAR(context);
        break;
      case 'observation':
        break;
    }

    return {
      group,
      size,
      scene,
      images,
      profile,
      status,
      capacities,
      probe: observation.probe,
      buffer: (view: GraphDataView) => buffers.buffer(view),
      run(settings: LabSettings): void {
        buffers.update(settings);
        compiled ??= graph.compile();
        const encoder = device.createCommandEncoder();
        compiled.encode(encoder, {parameters: undefined});
        device.submit(encoder.finish());
      },
      destroy(): void {
        compiled?.destroy();
        buffers.destroy();
      }
    };
  } catch (error) {
    compiled?.destroy();
    buffers.destroy();
    throw error;
  }
}
