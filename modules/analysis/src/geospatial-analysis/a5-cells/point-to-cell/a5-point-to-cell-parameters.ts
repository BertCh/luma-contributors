// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUDatumKey,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
  GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT,
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../../analysis-core/contracts/spatial-context';
import {validateRequirement} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {getA5KeyLayout} from '../a5-key-layout';

const SECTOR_ANGLE = (2 * Math.PI) / 5;
const HALF_SECTOR_ANGLE = SECTOR_ANGLE / 2;
const FACE_EDGE = (Math.sqrt(5) - 1) / 2;
const FACE_CORNER_HEIGHT = FACE_EDGE * Math.tan(HALF_SECTOR_ANGLE);
const MIDPOINT_LENGTH = Math.hypot(FACE_EDGE, 1);

// WGS84 geodetic-to-authalic coefficients, in sin(2n * latitude) order.
// https://github.com/felixpalmer/a5/blob/v0.8.0/modules/projections/authalic.ts
const AUTHALIC_COEFFICIENTS = [
  -0.0022392098386786394, 0.0000021308606513250217, -2.559257686421274e-9, 3.3701965267802837e-12,
  -4.667545312611249e-15, 6.67492870384816e-18
];

function splitLiteral(value: number): string {
  const high = Math.fround(value);
  return `vec2f(${high}, ${Math.fround(value - high)})`;
}

function splitArray(name: string, values: readonly number[]): string {
  return `const ${name} = array<vec2f, ${values.length}>(${values.map(splitLiteral).join(', ')});`;
}

function getFaceFrames(): readonly number[] {
  // The face normals form an icosahedron: each ring has z = ±1/sqrt(5), offset by 36°.
  // A5 0.8 visits the two poles and alternating rings in this serialization order.
  const ringHeight = Math.sqrt(0.2);
  const azimuths = [0, 0, 1, 3, 2, 4, 6, 7, 5, 0, 9, 8];
  const heights = [
    1,
    ringHeight,
    -ringHeight,
    -ringHeight,
    ringHeight,
    ringHeight,
    ringHeight,
    -ringHeight,
    -ringHeight,
    -1,
    -ringHeight,
    ringHeight
  ];
  return heights.flatMap((height, face) => {
    const azimuth = azimuths[face] * HALF_SECTOR_ANGLE;
    const cosine = Math.cos(azimuth);
    const sine = Math.sin(azimuth);
    const radius = Math.sqrt(1 - height * height);
    // Rotate the polar frame about the horizontal axis perpendicular to the normal.
    const tangentX = [
      1 - (1 - height) * cosine * cosine,
      -(1 - height) * sine * cosine,
      -radius * cosine
    ];
    const tangentY = [
      -(1 - height) * sine * cosine,
      1 - (1 - height) * sine * sine,
      -radius * sine
    ];
    // Both poles use zero face rotation. Each ring uses the half-sector rotation.
    const cornerRotation = Math.abs(height) === 1 ? 0 : HALF_SECTOR_ANGLE;
    const basisCosine = Math.cos(cornerRotation);
    const basisSine = Math.sin(cornerRotation);
    return [
      radius * cosine,
      radius * sine,
      height,
      ...tangentX.map((value, axis) => value * basisCosine + tangentY[axis] * basisSine),
      ...tangentY.map((value, axis) => value * basisCosine - tangentX[axis] * basisSine)
    ];
  });
}

const LOOKUP_CONSTANTS = [
  splitArray('A5_FACE_FRAMES', getFaceFrames()),
  splitArray(
    'A5_QUINTANT_COSINES',
    Array.from({length: 5}, (_, i) => Math.cos(i * SECTOR_ANGLE))
  ),
  splitArray(
    'A5_QUINTANT_SINES',
    Array.from({length: 5}, (_, i) => Math.sin(i * SECTOR_ANGLE))
  ),
  splitArray('A5_AUTHALIC_COEFFICIENTS', AUTHALIC_COEFFICIENTS),
  // atan(t) = t · (1 - t²/3 + t⁴/5 - …); here t is bounded by tan(pi / 60).
  splitArray('A5_AREA_COEFFICIENTS', [1, -1 / 3, 1 / 5, -1 / 7, 1 / 9, -1 / 11]),
  `const A5_EDGE = ${splitLiteral(FACE_EDGE)};`,
  `const A5_CORNER_HEIGHT = ${splitLiteral(FACE_CORNER_HEIGHT)};`,
  `const A5_MIDPOINT_X = ${splitLiteral(FACE_EDGE / MIDPOINT_LENGTH)};`,
  `const A5_MIDPOINT_ONE_PLUS_Z = ${splitLiteral(1 + 1 / MIDPOINT_LENGTH)};`,
  `const A5_HALF_TRIANGLE_INV_HALF_AREA = ${splitLiteral(60 / Math.PI)};`
].join('\n');

/** Check the fixed WGS84 coordinate contract shared by both GPU entry points. */
export function resolveA5LookupSpatialContext(
  id: string,
  context: GPUSpatialContext | undefined
): GPUSpatialContext {
  const spatialContext = resolveGPUSpatialContext(
    id,
    context ?? GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT,
    GPU_LONGITUDE_LATITUDE_SPATIAL_CONTEXT_SUPPORT
  );
  const {datum} = spatialContext;
  validateRequirement(
    id,
    datum === undefined || getGPUDatumKey(datum) === 'EPSG:4326',
    'spatialContext.datum must identify WGS84 (EPSG:4326) when supplied'
  );
  return spatialContext;
}

/** Resolution specializes the shader because it sets the number of integer curve digits. */
export function getA5PointToCellParametersWGSL(resolution: number): string {
  const {markerBit} = getA5KeyLayout(resolution);
  return `
const A5_RESOLUTION = ${resolution}u;
const A5_CURVE_LEVELS = ${Math.max(0, resolution - 1)}u;
const A5_MARKER_BIT = ${markerBit}u;
${LOOKUP_CONSTANTS}`;
}
