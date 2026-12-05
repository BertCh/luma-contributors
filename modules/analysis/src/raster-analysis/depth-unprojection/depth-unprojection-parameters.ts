// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPU_PINHOLE_RECORD_LAYOUT,
  GPU_POSE_RECORD_LAYOUT,
  validateGPUPoseRecord
} from '../../analysis-core/contracts/camera-geometry';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {getKnownGPUSpatialFrameUnit} from '../../analysis-core/contracts/spatial-frame';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';

export const DEPTH_UNPROJECTION_ID = 'depth-unprojection';
// Keep integer pixel centers exact and all RGBA byte spans within uint32.
export const MAXIMUM_IMAGE_AXIS = 16384;
export const MAXIMUM_PIXEL_COUNT = Math.floor(0xffffffff / 16);
// Bound the number of Brown-Conrady evaluations performed by any sampled pixel.
export const MAXIMUM_DISTORTION_ITERATIONS = 32;
export const MINIMUM_FOCAL_LENGTH = 2 ** -16;
export const MAXIMUM_INTRINSIC_MAGNITUDE = 2 ** 20;
export const MINIMUM_DEPTH = 2 ** -126;
export const MAXIMUM_DEPTH = 2 ** 48;
// The product of the largest relative input and scale stays below 2^121.
export const MAXIMUM_RELATIVE_INPUT_MAGNITUDE = 2 ** 96;
export const MAXIMUM_DEPTH_MAPPING_MAGNITUDE = 2 ** 24;
export const MAXIMUM_TRANSLATION_MAGNITUDE = 2 ** 48;
// Allow float32 rounding of the Gram products and the signed products in the determinant.
export const ROTATION_ROUNDING_MARGIN = 2 ** -17;
export const MAXIMUM_DISTORTION_COEFFICIENT = 4;
export const MINIMUM_DISTORTION_TOLERANCE = 2 ** -20;
export const MAXIMUM_DISTORTION_TOLERANCE = 2 ** -4;
export const MAXIMUM_DISTORTION_COORDINATE = 8;
export const MINIMUM_DISTORTION_RADIAL_FACTOR = 2 ** -12;
export const DEFAULT_DISTORTION_TOLERANCE = 1e-5;

export const GPU_DEPTH_UNPROJECTION_PARAMETER_LENGTH = 25;
export const GPU_DEPTH_UNPROJECTION_OPTIONS_LENGTH = 4;
export const DEPTH_UNPROJECTION_OPTION = {
  skew: 0,
  depthScale: 1,
  depthShift: 2,
  distortionTolerance: 3
} as const;

// Both execution paths use these offsets. The distortion subrecord retains its source order.
export const DEPTH_UNPROJECTION_PARAMETER = {
  focalColumn: 0,
  focalRow: 1,
  principalColumn: 2,
  principalRow: 3,
  skew: 4,
  depthScale: 5,
  depthShift: 6,
  distortionTolerance: 7,
  radial: 8,
  tangential: 11,
  pose: 13
} as const;

export type GPUDepthUnprojectionDepthKind = 'z-depth' | 'ray-distance' | 'relative';

/** Supply one raster source. The port names specify its depth interpretation. */
export type DepthUnprojectionRasterPorts<Band> = {
  /** Camera-frame axial Z in metres. */
  depth?: Band;
  /** Euclidean ray distance from the camera centre in metres. */
  range?: Band;
  /** Relative depth, mapped to axial Z by the supplied scale and shift. */
  relativeDepth?: Band;
  /** Optional explicit mode. It must agree with the supplied raster port. */
  depthKind?: GPUDepthUnprojectionDepthKind;
};

export type DepthUnprojectionRasterPort = 'depth' | 'range' | 'relativeDepth';

/** @internal Resolve the raster and its interpretation for either graph form. */
export function resolveDepthUnprojectionRasterPort(
  id: string,
  props: DepthUnprojectionRasterPorts<unknown>
): {sourcePort: DepthUnprojectionRasterPort; depthKind: GPUDepthUnprojectionDepthKind} {
  const sources = (['depth', 'range', 'relativeDepth'] as const).filter(
    port => props[port] !== undefined
  );
  validateRequirement(
    id,
    sources.length === 1,
    'supply exactly one of depth, range or relativeDepth'
  );
  const [sourcePort] = sources;
  const depthKindByPort = {
    depth: 'z-depth',
    range: 'ray-distance',
    relativeDepth: 'relative'
  } as const;
  validateRequirement(
    id,
    props.depthKind === undefined || props.depthKind === depthKindByPort[sourcePort],
    `depthKind must be ${depthKindByPort[sourcePort]} for the ${sourcePort} port`
  );
  return {sourcePort, depthKind: depthKindByPort[sourcePort]};
}

/** Supply either the legacy parameters or the separate resident camera ports. */
export type DepthUnprojectionCameraPorts<Port> = {
  /** Shared [fx, fy, cx, cy], with the top-left pixel centre at (0, 0). */
  intrinsics?: Port;
  /** Optional shared float32 Brown-Conrady record [k1, k2, p1, p2, k3]. */
  distortion?: Port;
  /** Optional shared row-major camera-to-world [R | t] in metres. Defaults to identity. */
  cameraToWorld?: Port;
  /** Optional float32 [skew, depthScale, depthShift, distortionTolerance]. */
  unprojectionParameters?: Port;
  /** Legacy 25-word calibration from getGPUDepthUnprojectionLegacyParameterValues. */
  parameters?: Port;
};

/** @internal Check the camera port layout before validating individual views or graph names. */
export function validateDepthUnprojectionCameraPorts(
  id: string,
  {
    parameters,
    intrinsics,
    distortion,
    cameraToWorld,
    unprojectionParameters
  }: DepthUnprojectionCameraPorts<unknown>
): void {
  validateRequirement(
    id,
    parameters !== undefined || intrinsics !== undefined,
    'intrinsics or legacy parameters must be supplied'
  );
  validateRequirement(
    id,
    parameters === undefined ||
      (intrinsics === undefined &&
        distortion === undefined &&
        cameraToWorld === undefined &&
        unprojectionParameters === undefined),
    'legacy parameters cannot be combined with intrinsics, distortion, cameraToWorld or unprojectionParameters'
  );
}

/** The optional unprojectionParameters record for the separate resident camera views. */
export type GPUDepthUnprojectionOptions = {
  /** Horizontal skew in pixels. Defaults to zero. */
  skew?: number;
  /** Relative mode only. Finite nonzero scale, default 1. */
  depthScale?: number;
  /** Relative mode only. Added after scaling to obtain axial Z, default 0. */
  depthShift?: number;
  /** Maximum absolute reprojection residual per normalized axis. Defaults to 1e-5. */
  distortionTolerance?: number;
};

export type GPUDepthUnprojectionParameters = {
  /** Shared four-word zero-skew pinhole or row-major 3 by 3 K, in integer-centered pixels. */
  intrinsics: ArrayLike<number>;
  /** Row-major 3 by 4 rigid camera-to-world [R | t]. Defaults to the identity. */
  cameraToWorld?: ArrayLike<number>;
  /** Relative mode only. Finite nonzero scale, default 1. */
  depthScale?: number;
  /** Relative mode only. Added after scaling to obtain camera Z, default 0. */
  depthShift?: number;
  /** Brown-Conrady coefficients in normalized, distorted camera coordinates. */
  distortion?: {
    /** Three radial coefficients, in ascending powers of radius squared. Defaults to zero. */
    radial?: readonly [number, number, number];
    /** Standard Brown-Conrady tangential coefficients in (p1, p2) order. Defaults to zero. */
    tangential?: readonly [number, number];
    /** Maximum absolute reprojection residual per normalized axis. Defaults to 1e-5. */
    tolerance?: number;
  };
};

type DepthUnprojectionShape = {
  id?: string;
  grid: Pick<GPURasterMetadata, 'width' | 'height'>;
  stride?: number;
  maximumIterations?: number;
  spatialContext?: GPUSpatialContext;
};

/** @internal Shared shape validation for command and named-value graph forms. */
export function resolveDepthUnprojectionShape(input: DepthUnprojectionShape) {
  const props = captureConstructionFields(input, [
    'id',
    'grid',
    'stride',
    'maximumIterations',
    'spatialContext'
  ]);
  const {id = DEPTH_UNPROJECTION_ID, stride = 1, maximumIterations = 16} = props;
  validateRequirement(
    id,
    props.grid !== null && typeof props.grid === 'object',
    'grid must contain width and height'
  );
  const {width, height} = captureConstructionFields(props.grid, ['width', 'height']);
  validateCapacity(id, 'grid.width', width, 1, MAXIMUM_IMAGE_AXIS);
  validateCapacity(id, 'grid.height', height, 1, MAXIMUM_IMAGE_AXIS);
  const pixelCount = width * height;
  validateCapacity(id, 'grid pixel count', pixelCount, 1, MAXIMUM_PIXEL_COUNT);
  validateCapacity(id, 'stride', stride, 1, MAXIMUM_IMAGE_AXIS);
  validateCapacity(id, 'maximumIterations', maximumIterations, 0, MAXIMUM_DISTORTION_ITERATIONS);
  const declaredContext = resolveGPUSpatialContext(id, props.spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['none', 'native']
  });
  const frame = declaredContext.frame;
  const registryUnit = frame?.crs
    ? getKnownGPUSpatialFrameUnit(frame.crs.trim().toUpperCase())
    : undefined;
  validateRequirement(
    id,
    frame?.unit?.degreesPerUnit === undefined && registryUnit?.degreesPerUnit === undefined,
    'spatialContext.frame must use linear units for world XYZ'
  );
  const frameScale = frame?.unit?.metersPerUnit ?? registryUnit?.metersPerUnit;
  validateRequirement(
    id,
    (declaredContext.units === undefined ||
      declaredContext.units === 'native' ||
      declaredContext.units === 'meters') &&
      (frameScale === undefined || frameScale === 1),
    'spatialContext must use metres for depth, pose translation and world XYZ'
  );
  const spatialContext = Object.freeze({...declaredContext, units: 'meters' as const});
  const sampledWidth = Math.ceil(width / stride);
  const pointCount = sampledWidth * Math.ceil(height / stride);
  return {
    id,
    width,
    height,
    pixelCount,
    sampledWidth,
    pointCount,
    stride,
    maximumIterations,
    spatialContext
  };
}

/** Pack the optional resident unprojectionParameters extension as four float32 words. */
export function getGPUDepthUnprojectionOptionsValues(
  options: GPUDepthUnprojectionOptions = {}
): Float32Array {
  return packOptions(options, 'skew', 'distortionTolerance');
}

function packOptions(
  {
    skew = 0,
    depthScale = 1,
    depthShift = 0,
    distortionTolerance = DEFAULT_DISTORTION_TOLERANCE
  }: GPUDepthUnprojectionOptions,
  skewPath: string,
  tolerancePath: string
): Float32Array {
  const id = DEPTH_UNPROJECTION_ID;
  validateFiniteNumber(
    id,
    skewPath,
    skew,
    -MAXIMUM_INTRINSIC_MAGNITUDE,
    MAXIMUM_INTRINSIC_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'depthScale',
    depthScale,
    -MAXIMUM_DEPTH_MAPPING_MAGNITUDE,
    MAXIMUM_DEPTH_MAPPING_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'absolute depthScale',
    Math.abs(depthScale),
    MINIMUM_DEPTH,
    MAXIMUM_DEPTH_MAPPING_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    'depthShift',
    depthShift,
    -MAXIMUM_DEPTH_MAPPING_MAGNITUDE,
    MAXIMUM_DEPTH_MAPPING_MAGNITUDE
  );
  validateFiniteNumber(
    id,
    tolerancePath,
    distortionTolerance,
    MINIMUM_DISTORTION_TOLERANCE,
    MAXIMUM_DISTORTION_TOLERANCE
  );
  return Float32Array.of(skew, depthScale, depthShift, distortionTolerance);
}

/** Adapter for the legacy 25-word parameters binding, including row-major K with skew. */
export function getGPUDepthUnprojectionLegacyParameterValues(
  parameters: GPUDepthUnprojectionParameters
): Float32Array {
  const id = DEPTH_UNPROJECTION_ID;
  validateRequirement(
    id,
    parameters !== null && typeof parameters === 'object',
    'parameters must be an object'
  );
  const {
    intrinsics,
    cameraToWorld = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0],
    depthScale = 1,
    depthShift = 0,
    distortion
  } = parameters;
  validateRequirement(
    id,
    intrinsics?.length === GPU_PINHOLE_RECORD_LAYOUT.wordCount || intrinsics?.length === 9,
    'intrinsics must contain four shared pinhole words or nine row-major K values'
  );
  const matrix =
    intrinsics.length === GPU_PINHOLE_RECORD_LAYOUT.wordCount
      ? [
          intrinsics[GPU_PINHOLE_RECORD_LAYOUT.fx],
          0,
          intrinsics[GPU_PINHOLE_RECORD_LAYOUT.cx],
          0,
          intrinsics[GPU_PINHOLE_RECORD_LAYOUT.fy],
          intrinsics[GPU_PINHOLE_RECORD_LAYOUT.cy],
          0,
          0,
          1
        ]
      : Array.from(intrinsics);
  const [
    focalColumn,
    skew,
    principalColumn,
    lowerLeft,
    focalRow,
    principalRow,
    projectiveColumn,
    projectiveRow,
    homogeneousScale
  ] = matrix;
  validateRequirement(
    id,
    lowerLeft === 0 && projectiveColumn === 0 && projectiveRow === 0 && homogeneousScale === 1,
    'intrinsics must be upper triangular with bottom row [0, 0, 1]'
  );
  const intrinsicLimits = [
    ['focal column', focalColumn, MINIMUM_FOCAL_LENGTH],
    ['focal row', focalRow, MINIMUM_FOCAL_LENGTH],
    ['principal column', principalColumn, -MAXIMUM_INTRINSIC_MAGNITUDE],
    ['principal row', principalRow, -MAXIMUM_INTRINSIC_MAGNITUDE],
    ['skew', skew, -MAXIMUM_INTRINSIC_MAGNITUDE]
  ] as const;
  for (const [name, value, minimum] of intrinsicLimits) {
    validateFiniteNumber(id, `intrinsics ${name}`, value, minimum, MAXIMUM_INTRINSIC_MAGNITUDE);
  }

  const {radial = [0, 0, 0], tangential = [0, 0], tolerance} = distortion ?? {};
  const optionWords = packOptions(
    {skew, depthScale, depthShift, distortionTolerance: tolerance},
    'intrinsics skew',
    'distortion.tolerance'
  );
  validateRequirement(
    id,
    radial?.length === 3,
    'distortion.radial must contain three coefficients'
  );
  validateRequirement(
    id,
    tangential?.length === 2,
    'distortion.tangential must contain two coefficients'
  );
  const coefficients = [...Array.from(radial), ...Array.from(tangential)];
  for (const [index, coefficient] of coefficients.entries()) {
    const path = index < 3 ? `radial[${index}]` : `tangential[${index - 3}]`;
    validateFiniteNumber(
      id,
      `distortion.${path}`,
      coefficient,
      -MAXIMUM_DISTORTION_COEFFICIENT,
      MAXIMUM_DISTORTION_COEFFICIENT
    );
  }

  validateRequirement(
    id,
    cameraToWorld?.length === GPU_POSE_RECORD_LAYOUT.wordCount,
    'cameraToWorld must contain twelve row-major values'
  );
  const pose = Array.from(cameraToWorld, (entry, index) => {
    const {rowStride, translationX} = GPU_POSE_RECORD_LAYOUT;
    const limit = index % rowStride === translationX ? MAXIMUM_TRANSLATION_MAGNITUDE : 2;
    validateFiniteNumber(id, `cameraToWorld[${index}]`, entry, -limit, limit);
    return Math.fround(entry);
  });
  validateGPUPoseRecord(id, 'cameraToWorld', pose);
  return Float32Array.of(
    focalColumn,
    focalRow,
    principalColumn,
    principalRow,
    ...optionWords,
    ...coefficients,
    ...pose
  );
}

/** Compatibility name for the legacy packed adapter. */
export const getGPUDepthUnprojectionParameterValues = getGPUDepthUnprojectionLegacyParameterValues;
