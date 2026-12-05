// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateGPUPoseRecord} from '../../../src/analysis-core/contracts/camera-geometry';
import type {
  DepthReprojectionGrid,
  GPUDepthReprojectionParameters
} from '../../../src/raster-analysis/depth-reprojection/index';

export const MISSING_AGE = 0xffffffff;
const MINIMUM_DEPTH = 2 ** -32;
const MAXIMUM_DEPTH = 2 ** 32;

export const UNIT_INTRINSICS = {
  fx: 1,
  fy: 1,
  cx: 0,
  cy: 0
};

export const UNIT_CAMERAS: GPUDepthReprojectionParameters = {
  previous: UNIT_INTRINSICS,
  current: UNIT_INTRINSICS
};

export type DepthReprojectionScene = {
  grid: DepthReprojectionGrid;
  outputGrid?: DepthReprojectionGrid;
  parameters: GPUDepthReprojectionParameters;
  transform: Float32Array;
  frameGap?: number;
  poseUsable?: boolean;
  depth: Float32Array;
  inputValidity?: Uint32Array;
  previousAge?: Uint32Array;
  freshDepth?: Float32Array;
  freshValidity?: Uint32Array;
  fillRadius?: number;
};

export function translation(x = 0, y = 0, z = 0): Float32Array {
  return Float32Array.of(1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z);
}

export function translatedPlane(): DepthReprojectionScene {
  return {
    grid: {width: 4, height: 2},
    parameters: {
      previous: {...UNIT_INTRINSICS, fx: 2, fy: 2},
      current: {...UNIT_INTRINSICS, fx: 3, fy: 3}
    },
    transform: translation(1, 0, 1),
    depth: new Float32Array(8).fill(2),
    inputValidity: Uint32Array.of(1, 0, 1, 1, 1, 1, 1, 1),
    previousAge: Uint32Array.of(3, 40, 8, 9, 10, 11, 0xffffffff, 0)
  };
}

export function rolledPlane(): DepthReprojectionScene {
  return {
    grid: {width: 3, height: 2},
    outputGrid: {width: 2, height: 3},
    parameters: UNIT_CAMERAS,
    transform: Float32Array.of(0, -1, 0, 1, 1, 0, 0, 0, 0, 0, 1, 0),
    depth: new Float32Array(6).fill(1),
    previousAge: Uint32Array.of(0, 10, 20, 30, 40, 50)
  };
}

export function depthStep(wide = false): DepthReprojectionScene {
  const width = wide ? 160 : 12;
  const foregroundWidth = wide ? 110 : 6;
  const depth = new Float32Array(width).fill(4);
  depth.fill(1, 0, foregroundWidth);
  return {
    grid: {width, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(wide ? -100 : -4),
    depth
  };
}

export function nearCollision(): DepthReprojectionScene {
  const intrinsics = {...UNIT_INTRINSICS, fx: 2};
  return {
    grid: {width: 3, height: 1},
    outputGrid: {width: 5, height: 1},
    parameters: {previous: intrinsics, current: intrinsics},
    transform: translation(1),
    depth: Float32Array.of(1, 2, 2),
    previousAge: Uint32Array.of(19, 4, 8)
  };
}

export function equalCollision(): DepthReprojectionScene {
  return {
    grid: {width: 4, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(0, 0, 2),
    depth: Float32Array.of(2, 2, 2, 2),
    previousAge: Uint32Array.of(20, 5, 8, 40)
  };
}

export function rotatedCollision(): DepthReprojectionScene {
  return {
    grid: {width: 2, height: 1},
    parameters: UNIT_CAMERAS,
    transform: Float32Array.of(0, 0, 1, -3, 0, 1, 0, 0, -1, 0, 0, 4),
    depth: Float32Array.of(2, 3),
    previousAge: Uint32Array.of(20, 5)
  };
}

export function sparsePlane(): DepthReprojectionScene {
  return {
    grid: {width: 6, height: 3},
    parameters: UNIT_CAMERAS,
    transform: translation(),
    depth: new Float32Array(18).fill(2),
    inputValidity: Uint32Array.of(1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1),
    fillRadius: 1
  };
}

export function atPixelBoundary(cx: number): DepthReprojectionScene {
  return {
    grid: {width: 1, height: 1},
    outputGrid: {width: 2, height: 1},
    parameters: {previous: UNIT_INTRINSICS, current: {...UNIT_INTRINSICS, cx}},
    depth: Float32Array.of(2),
    transform: translation()
  };
}

export function translatedPixelBoundary(horizontalTranslation: number): DepthReprojectionScene {
  const intrinsics = {...UNIT_INTRINSICS, cx: 3};
  return {
    grid: {width: 5, height: 1},
    parameters: {previous: intrinsics, current: intrinsics},
    depth: Float32Array.of(NaN, NaN, NaN, 1, NaN),
    transform: translation(horizontalTranslation)
  };
}

export function missingBorder(): DepthReprojectionScene {
  return {
    grid: {width: 3, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(),
    depth: Float32Array.of(2, 2, 2),
    inputValidity: Uint32Array.of(0, 1, 1),
    fillRadius: 1
  };
}

export function magnifiedDepthStep(): DepthReprojectionScene {
  return {
    grid: {width: 2, height: 1},
    outputGrid: {width: 3, height: 1},
    parameters: {...UNIT_CAMERAS, current: {...UNIT_INTRINSICS, fx: 2}},
    transform: translation(),
    depth: Float32Array.of(1, 4),
    fillRadius: 1
  };
}

export function clippedDepthStep(): DepthReprojectionScene {
  return {
    grid: {width: 6, height: 1},
    parameters: UNIT_CAMERAS,
    transform: translation(-4),
    depth: Float32Array.of(1, 1, 1, 4, 4, 4),
    fillRadius: 1
  };
}

export function shiftedPrincipalPoints(): DepthReprojectionScene {
  return {
    grid: {width: 3, height: 2},
    outputGrid: {width: 3, height: 2},
    parameters: {
      previous: {...UNIT_INTRINSICS, cx: 1, cy: 1},
      current: {...UNIT_INTRINSICS, cx: 0, cy: 0}
    },
    transform: translation(),
    depth: Float32Array.of(1, 2, 3, 4, 5, 6),
    previousAge: Uint32Array.of(10, 20, 30, 40, 50, 60)
  };
}

export function makeFrameGapScene(): DepthReprojectionScene {
  return {
    grid: {width: 3, height: 2},
    parameters: UNIT_CAMERAS,
    transform: translation(),
    poseUsable: true,
    frameGap: 4,
    depth: Float32Array.of(2, NaN, 2, NaN, NaN, NaN),
    previousAge: Uint32Array.of(7, 12, 0xfffffffd, 0, 0, 0),
    freshDepth: Float32Array.of(NaN, NaN, NaN, NaN, NaN, 9),
    fillRadius: 1
  };
}

// Serialize malformed upstream pose words directly to exercise GPU-side validation.
export const REFLECTED_POSE = Float32Array.of(-1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
export const SHEARED_POSE = Float32Array.of(1, 0.125, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0);
// A 45-degree rotation after scaling source X. Row Gram errors are 0.0015 and det is
// sqrt(1.003), within tolerance. The first column's squared norm is 1.003 and must fail.
const SCALED_DIAGONAL = Math.sqrt(1.003 / 2);
export const ROW_GRAM_ONLY_POSE = Float32Array.of(
  SCALED_DIAGONAL,
  -Math.SQRT1_2,
  0,
  0,
  SCALED_DIAGONAL,
  Math.SQRT1_2,
  0,
  0,
  0,
  0,
  1,
  0
);

function isRigidPose(transform: Float32Array): boolean {
  try {
    validateGPUPoseRecord('depth-reprojection-reference', 'pose', transform);
    return true;
  } catch {
    return false;
  }
}

function isUsableDepth(value: number): boolean {
  return value >= MINIMUM_DEPTH && value <= MAXIMUM_DEPTH;
}

type Projection = {source: number; column: number; row: number; depth: number};
type Point = readonly [number, number];
type Coordinate = readonly [number, number, number];

function encodeCamera(
  camera: typeof UNIT_INTRINSICS,
  pixelOrigin: GPUDepthReprojectionParameters['pixelOrigin']
) {
  const originOffset = pixelOrigin === 'pixel-edge' ? 0.5 : 0;
  return {
    fx: Math.fround(camera.fx),
    fy: Math.fround(camera.fy),
    cx: Math.fround(camera.cx - originOffset),
    cy: Math.fround(camera.cy - originOffset)
  };
}

/**
 * Serial float64 oracle with independently quantized camera inputs. It sorts depth collisions,
 * intersects metric ray intervals, and enumerates destination centers to rasterize each gap.
 * The GPU specs use fixtures that keep the geometric decisions stable in float32.
 */
export function referenceDepthReprojection(scene: DepthReprojectionScene) {
  const {
    grid,
    outputGrid = grid,
    transform,
    parameters,
    inputValidity,
    previousAge,
    frameGap = 1
  } = scene;
  const previous = encodeCamera(parameters.previous, parameters.pixelOrigin);
  const current = encodeCamera(parameters.current, parameters.pixelOrigin);
  const threshold = Math.fround(parameters.depthDiscontinuityThreshold ?? 0.1);
  const {width, height} = outputGrid;
  const length = width * height;
  const output = {
    depth: new Float32Array(length).fill(NaN),
    age: new Uint32Array(length).fill(MISSING_AGE),
    validity: new Uint32Array(length),
    pixelStatus: new Uint32Array(length).fill(1),
    propagatedFraction: new Float32Array(length)
  };
  const originShift: Coordinate = [transform[3], transform[7], transform[11]];
  const sameCenter = originShift.every(value => value === 0);
  const cameraIsUsable =
    scene.poseUsable !== false &&
    frameGap > 0 &&
    [previous, current].every(
      camera =>
        [camera.fx, camera.fy].every(value => value >= 2 ** -16 && value <= 2 ** 16) &&
        [camera.cx, camera.cy].every(value => Math.abs(value) <= 2 ** 16)
    ) &&
    threshold >= 0 &&
    threshold <= MAXIMUM_DEPTH &&
    originShift.every(word => Math.abs(word) <= MAXIMUM_DEPTH) &&
    isRigidPose(transform);

  const sourceDepth = (source: number) =>
    inputValidity?.[source] === 0 ? NaN : scene.depth[source];

  const project = (pixel: Point, depth: number): Coordinate | undefined => {
    const point = [
      ((pixel[0] - previous.cx) * depth) / previous.fx,
      ((pixel[1] - previous.cy) * depth) / previous.fy,
      depth,
      1
    ];
    const [currentX, currentY, currentZ] = [0, 4, 8].map(offset =>
      point.reduce((sum, coordinate, axis) => sum + transform[offset + axis] * coordinate, 0)
    );
    if (!isUsableDepth(Math.fround(currentZ))) return undefined;
    return [
      (current.fx * currentX) / currentZ + current.cx,
      (current.fy * currentY) / currentZ + current.cy,
      currentZ
    ];
  };

  function previousCameraRay(column: number, row: number): Coordinate {
    return [(column - current.cx) / current.fx, (row - current.cy) / current.fy, 1];
  }

  function rotateBack(point: Coordinate): Coordinate {
    const rotated = (axis: number) =>
      point[0] * transform[axis] + point[1] * transform[axis + 4] + point[2] * transform[axis + 8];
    return [rotated(0), rotated(1), rotated(2)];
  }

  function outsideSource(column: number, row: number): boolean {
    if (!cameraIsUsable) return false;
    const direction = rotateBack(previousCameraRay(column, row));
    if (sameCenter) {
      if (direction[2] <= 0) return true;
      const sourceColumn = (previous.fx * direction[0]) / direction[2] + previous.cx;
      const sourceRow = (previous.fy * direction[1]) / direction[2] + previous.cy;
      return (
        sourceColumn < -0.5 ||
        sourceColumn >= grid.width - 0.5 ||
        sourceRow < -0.5 ||
        sourceRow >= grid.height - 0.5
      );
    }
    const origin = rotateBack([-originShift[0], -originShift[1], -originShift[2]]);
    // A half-space requires offset + slope * destinationDepth >= 0.
    const halfSpaces = [
      [origin[2] - MINIMUM_DEPTH, direction[2]],
      [MAXIMUM_DEPTH - origin[2], -direction[2]]
    ];
    for (const [axis, axisLength, focal, principal] of [
      [0, grid.width, previous.fx, previous.cx],
      [1, grid.height, previous.fy, previous.cy]
    ]) {
      for (const [edge, sign] of [
        [-0.5, 1],
        [axisLength - 0.5, -1]
      ]) {
        halfSpaces.push([
          sign * (focal * origin[axis] + (principal - edge) * origin[2]),
          sign * (focal * direction[axis] + (principal - edge) * direction[2])
        ]);
      }
    }
    let minimum = MINIMUM_DEPTH;
    let maximum = MAXIMUM_DEPTH;
    for (const [offset, slope] of halfSpaces) {
      if (offset + slope * MINIMUM_DEPTH < 0 && offset + slope * MAXIMUM_DEPTH < 0) return true;
      if (slope > 0) minimum = Math.max(minimum, -offset / slope);
      if (slope < 0) maximum = Math.min(maximum, -offset / slope);
    }
    // Translation introduces a conservative tolerance over the tested depth interval.
    return minimum - maximum > 1e-6 * MAXIMUM_DEPTH;
  }

  const direct = new Map<number, Projection>();
  const gaps = new Set<number>();
  function rasterizeGap(pixel: Point, across: Point, firstDepth: number, secondDepth: number) {
    if (
      sameCenter ||
      !isUsableDepth(secondDepth) ||
      Math.fround(Math.abs(firstDepth - secondDepth)) <= threshold
    )
      return;
    const midpoint: Point = [pixel[0] + across[0] / 2, pixel[1] + across[1] / 2];
    const first = project(midpoint, firstDepth);
    const second = project(midpoint, secondDepth);
    const farDepth = Math.max(firstDepth, secondDepth);
    const farOnFirstSide = firstDepth > secondDepth;
    const farCenter = project(
      farOnFirstSide ? pixel : [pixel[0] + across[0], pixel[1] + across[1]],
      farDepth
    );
    const tangent = project([midpoint[0] + across[1] / 2, midpoint[1] + across[0] / 2], farDepth);
    const farBoundary = farOnFirstSide ? first : second;
    if (!first || !second || !farCenter || !tangent || !farBoundary) return;
    if (
      [first, second, farCenter, tangent].some(
        point => Math.max(Math.abs(point[0]), Math.abs(point[1])) > 2 ** 20
      )
    )
      return;
    const tangentX = tangent[0] - farBoundary[0];
    const tangentY = tangent[1] - farBoundary[1];
    const side = Math.sign(
      tangentY * (farCenter[0] - farBoundary[0]) - tangentX * (farCenter[1] - farBoundary[1])
    );
    const horizontal = second[0] - first[0];
    const vertical = second[1] - first[1];
    const opening =
      side * (tangentY * horizontal - tangentX * vertical) * (farOnFirstSide ? -1 : 1);
    if (opening <= 1e-5 * Math.max(Math.abs(tangentX), Math.abs(tangentY))) return;
    const major = Math.abs(vertical) > Math.abs(horizontal) ? 1 : 0;
    const minor = 1 - major;
    const majorDelta = second[major] - first[major];
    for (let index = 0; index < length; index++) {
      const destination = [index % width, Math.floor(index / width)];
      const fraction = (destination[major] - first[major]) / majorDelta;
      if (fraction < 0 || fraction > 1) continue;
      const minorAtCenter = first[minor] + fraction * (second[minor] - first[minor]);
      if (Math.round(minorAtCenter) === destination[minor]) gaps.add(index);
    }
  }

  const ordered: Projection[] = [];
  if (cameraIsUsable) {
    for (let source = 0; source < scene.depth.length; source++) {
      const depth = sourceDepth(source);
      if (!isUsableDepth(depth)) continue;
      const column = source % grid.width;
      const row = Math.floor(source / grid.width);
      const projected = project([column, row], depth);
      if (projected) {
        const targetColumn = Math.round(projected[0]);
        const targetRow = Math.round(projected[1]);
        if (targetColumn >= 0 && targetColumn < width && targetRow >= 0 && targetRow < height) {
          ordered.push({
            source,
            column: targetColumn,
            row: targetRow,
            depth: Math.fround(projected[2])
          });
        }
      }
      if (column + 1 < grid.width)
        rasterizeGap([column, row], [1, 0], depth, sourceDepth(source + 1));
      if (row + 1 < grid.height)
        rasterizeGap([column, row], [0, 1], depth, sourceDepth(source + grid.width));
    }
  }
  ordered.sort((first, second) => first.depth - second.depth || first.source - second.source);
  for (const candidate of ordered) {
    const index = candidate.row * width + candidate.column;
    if (!direct.has(index)) direct.set(index, candidate);
  }

  for (let pixel = 0; pixel < length; pixel++) {
    const fresh = scene.freshDepth?.[pixel];
    if (fresh !== undefined && isUsableDepth(fresh) && scene.freshValidity?.[pixel] !== 0) {
      output.depth[pixel] = fresh;
      output.age[pixel] = 0;
      output.validity[pixel] = 1;
      output.pixelStatus[pixel] = 0;
      continue;
    }
    const column = pixel % width;
    const row = Math.floor(pixel / width);
    let donor = direct.get(pixel);
    if (donor) {
      output.pixelStatus[pixel] = 0;
    } else if (gaps.has(pixel)) {
      output.pixelStatus[pixel] = 2;
    } else if (outsideSource(column, row)) {
      output.pixelStatus[pixel] = 3;
    } else if (scene.fillRadius) {
      const distances = Array.from(direct, ([index, point]) => ({
        index,
        point,
        distance: Math.hypot(point.column - column, point.row - row)
      }));
      distances.sort(
        (first, second) => first.distance - second.distance || first.index - second.index
      );
      const closest = distances[0];
      if (closest && closest.distance <= scene.fillRadius) donor = closest.point;
    }
    if (donor) {
      output.depth[pixel] = donor.depth;
      output.age[pixel] = Math.min((previousAge?.[donor.source] ?? 0) + frameGap, 0xfffffffe);
      output.validity[pixel] = 1;
      output.propagatedFraction[pixel] = 1;
    }
  }
  return output;
}
