// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Display steps of the splat runs: one-node kernels that run in the same command graph after the
// operation and turn its output into something a layer draws (a raster with its invalid cells
// blanked, 3D points placed on the map or in a camera image). They only rearrange what the
// operation wrote; a picture never shows a value the operation did not produce.

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import type {GPUSplatCamera, GPUSplatRasterGrid} from '@luma-contributors/analysis/splat-analysis';
import type {RunBuffer, RunBuilder, RunFormat} from '../../../define-run';
import {getMetresPerWorldUnit, type SplatSceneData} from './scene';

type DisplayBinding = {
  buffer: RunBuffer<RunFormat>;
  /** Scalar type of the storage array; rows of a multi-component format are read flat. */
  type: 'f32' | 'u32' | 'i32';
  access: 'read' | 'read_write';
};

/** WGSL for a quiet NaN the shader compiler cannot fold away; layers draw it as no data. */
export const DISPLAY_NO_DATA = 'bitcast<f32>(0x7fc00000u | (index & 0u))';

/**
 * Adds one compute step. `body` runs once per `index` in `[0, count)`; each binding `name` is a
 * flat array with the constant `${name}Offset`, so row `index` of a float32x3 buffer `points` is
 * `points[pointsOffset + index * 3u + component]`.
 */
export function addSplatDisplayKernel(
  builder: RunBuilder,
  props: {
    id: string;
    count: number;
    bindings: Record<string, DisplayBinding>;
    declarations?: string;
    body: string;
  }
): void {
  builder.graph.add({
    getCommandNodes: graph => [
      createWGSLKernelNode(graph, {
        id: props.id,
        operation: 'SplatRunDisplay',
        invocationCount: props.count,
        bindings: Object.entries(props.bindings).map(([name, binding]) => ({
          name,
          view: binding.buffer.view,
          type: binding.type,
          access: binding.access
        })),
        declarations: props.declarations,
        body: props.body
      })
    ]
  });
}

/**
 * A float32 copy of a raster product with its invalid cells blanked, for a `raster` layer:
 * `scale * value + offset` where `validity` is nonzero and no data elsewhere. With
 * `scale: -1, offset: topElevation` a nadir depth becomes an elevation.
 */
export function addSplatMaskedRaster(
  builder: RunBuilder,
  id: string,
  values: RunBuffer<'float32'> | RunBuffer<'uint32'>,
  validity: RunBuffer<'uint32'>,
  options: {scale?: number; offset?: number} = {}
): RunBuffer<'float32'> {
  const display = builder.allocate(id, 'float32', values.length);
  const read =
    values.format === 'uint32'
      ? 'f32(values[valuesOffset + index])'
      : 'values[valuesOffset + index]';
  addSplatDisplayKernel(builder, {
    id: `${id}-mask`,
    count: values.length,
    bindings: {
      values: {buffer: values, type: values.format === 'uint32' ? 'u32' : 'f32', access: 'read'},
      validity: {buffer: validity, type: 'u32', access: 'read'},
      display: {buffer: display, type: 'f32', access: 'read_write'}
    },
    body: `var value = ${DISPLAY_NO_DATA};
if (validity[validityOffset + index] != 0u) {
  value = ${read} * ${formatFloat(options.scale ?? 1)} + ${formatFloat(options.offset ?? 0)};
}
display[displayOffset + index] = value;`
  });
  return display;
}

/** Writes a float literal WGSL accepts for any finite number. */
export function formatFloat(value: number): string {
  if (!Number.isFinite(value)) throw new Error('splat run display: nonfinite constant');
  const text = String(value);
  return /[.e]/.test(text) ? text : `${text}.0`;
}

export type SplatDisplayPoints = {
  /** float32x2 drawing-world positions for a `dots` layer; no data where the point is unusable. */
  positions: RunBuffer<'float32x2'>;
  /** float32 scene z (metres) of each point, or no data. */
  elevations: RunBuffer<'float32'>;
};

/**
 * Places 3D points (float32x3, metres) on the north-up map: east and north become the drawing
 * position, up is kept as a value to color by. A point is blanked when `validity` (optional,
 * uint32 per point) is zero or a coordinate is not finite.
 */
export function addSplatMapPoints(
  builder: RunBuilder,
  id: string,
  data: SplatSceneData,
  points: RunBuffer<'float32x3'>,
  validity?: RunBuffer<'uint32'>
): SplatDisplayPoints {
  const positions = builder.allocate(`${id}-positions`, 'float32x2', points.length);
  const elevations = builder.allocate(`${id}-elevations`, 'float32', points.length);
  const scale = getMetresPerWorldUnit(data);
  addSplatDisplayKernel(builder, {
    id: `${id}-map`,
    count: points.length,
    bindings: {
      points: {buffer: points, type: 'f32', access: 'read'},
      ...(validity
        ? {validity: {buffer: validity, type: 'u32' as const, access: 'read' as const}}
        : {}),
      positions: {buffer: positions, type: 'f32', access: 'read_write'},
      elevations: {buffer: elevations, type: 'f32', access: 'read_write'}
    },
    body: `let point = vec3f(points[pointsOffset + index * 3u], points[pointsOffset + index * 3u + 1u], points[pointsOffset + index * 3u + 2u]);
var usable = all(abs(point) < vec3f(1.0e20));
${validity ? 'usable = usable && validity[validityOffset + index] != 0u;' : ''}
var place = vec2f(${DISPLAY_NO_DATA});
var elevation = ${DISPLAY_NO_DATA};
if (usable) {
  place = (point.xy + vec2f(${formatFloat(data.extent.halfEast)}, ${formatFloat(data.extent.halfNorth)})) / ${formatFloat(scale)};
  elevation = point.z;
}
positions[positionsOffset + index * 2u] = place.x;
positions[positionsOffset + index * 2u + 1u] = place.y;
elevations[elevationsOffset + index] = elevation;`
  });
  return {positions, elevations};
}

/**
 * Places 3D points (float32x3, metres) in a perspective camera image that fills the canvas, using
 * the same 24 camera words the frame reads, so points and rasters of one camera line up and
 * follow the camera when it moves. `values` is each point's camera depth; points behind the
 * camera, outside the image or with zero `validity` are blanked.
 */
export function addSplatViewPoints(
  builder: RunBuilder,
  id: string,
  points: RunBuffer<'float32x3'>,
  cameraParameters: RunBuffer<'float32'>,
  image: {width: number; height: number},
  world: {width: number; height: number},
  validity?: RunBuffer<'uint32'>
): {positions: RunBuffer<'float32x2'>; depths: RunBuffer<'float32'>} {
  const positions = builder.allocate(`${id}-positions`, 'float32x2', points.length);
  const depths = builder.allocate(`${id}-depths`, 'float32', points.length);
  addSplatDisplayKernel(builder, {
    id: `${id}-view`,
    count: points.length,
    bindings: {
      points: {buffer: points, type: 'f32', access: 'read'},
      camera: {buffer: cameraParameters, type: 'f32', access: 'read'},
      ...(validity
        ? {validity: {buffer: validity, type: 'u32' as const, access: 'read' as const}}
        : {}),
      positions: {buffer: positions, type: 'f32', access: 'read_write'},
      depths: {buffer: depths, type: 'f32', access: 'read_write'}
    },
    body: `let point = vec3f(points[pointsOffset + index * 3u], points[pointsOffset + index * 3u + 1u], points[pointsOffset + index * 3u + 2u]);
var usable = all(abs(point) < vec3f(1.0e20));
${validity ? 'usable = usable && validity[validityOffset + index] != 0u;' : ''}
// Column-major view matrix in words 0 to 15: camera = R * point + t.
let view = vec3f(
  camera[cameraOffset] * point.x + camera[cameraOffset + 4u] * point.y + camera[cameraOffset + 8u] * point.z + camera[cameraOffset + 12u],
  camera[cameraOffset + 1u] * point.x + camera[cameraOffset + 5u] * point.y + camera[cameraOffset + 9u] * point.z + camera[cameraOffset + 13u],
  camera[cameraOffset + 2u] * point.x + camera[cameraOffset + 6u] * point.y + camera[cameraOffset + 10u] * point.z + camera[cameraOffset + 14u]
);
var place = vec2f(${DISPLAY_NO_DATA});
var depth = ${DISPLAY_NO_DATA};
if (usable && view.z > 0.0) {
  let pixel = vec2f(
    camera[cameraOffset + 16u] * view.x / view.z + camera[cameraOffset + 18u],
    camera[cameraOffset + 17u] * view.y / view.z + camera[cameraOffset + 19u]
  );
  if (pixel.x >= 0.0 && pixel.y >= 0.0 && pixel.x <= ${formatFloat(image.width)} && pixel.y <= ${formatFloat(image.height)}) {
    place = vec2f(pixel.x / ${formatFloat(image.width)} * ${formatFloat(world.width)}, (1.0 - pixel.y / ${formatFloat(image.height)}) * ${formatFloat(world.height)});
    depth = view.z;
  }
}
positions[positionsOffset + index * 2u] = place.x;
positions[positionsOffset + index * 2u + 1u] = place.y;
depths[depthsOffset + index] = depth;`
  });
  return {positions, depths};
}

/** Pixel (column, row, index) of an image or map grid under a drawing-world position. */
export function getSplatPixel(
  size: {width: number; height: number},
  world: {width: number; height: number},
  x: number,
  y: number
): {column: number; row: number; index: number} {
  const column = Math.max(0, Math.min(size.width - 1, Math.floor((x / world.width) * size.width)));
  const row = Math.max(
    0,
    Math.min(size.height - 1, Math.floor((1 - y / world.height) * size.height))
  );
  return {column, row, index: row * size.width + column};
}

/** Drawing-world position of a perspective camera's image of a scene point, or null behind it. */
export function getSplatViewPosition(
  camera: GPUSplatCamera,
  image: {width: number; height: number},
  world: {width: number; height: number},
  point: readonly [number, number, number]
): [number, number] | null {
  if (camera.kind !== 'perspective') return null;
  const matrix = camera.viewMatrix;
  const view = [0, 1, 2].map(
    axis =>
      matrix[axis] * point[0] +
      matrix[4 + axis] * point[1] +
      matrix[8 + axis] * point[2] +
      matrix[12 + axis]
  );
  if (view[2] <= 0) return null;
  const column = (camera.focalLength[0] * view[0]) / view[2] + camera.principalPoint[0];
  const row = (camera.focalLength[1] * view[1]) / view[2] + camera.principalPoint[1];
  return [(column / image.width) * world.width, (1 - row / image.height) * world.height];
}

/** Drawing-world centre of a map grid cell. */
export function getSplatCellCentre(
  grid: GPUSplatRasterGrid,
  world: {width: number; height: number},
  column: number,
  row: number
): [number, number] {
  return [
    ((column + 0.5) / grid.width) * world.width,
    (1 - (row + 0.5) / grid.height) * world.height
  ];
}
