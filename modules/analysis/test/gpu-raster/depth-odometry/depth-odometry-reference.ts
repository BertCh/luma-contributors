// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUDepthOdometryIntrinsics} from '../../../src/raster-analysis/image-feature-match/depth-odometry/depth-odometry-parameters';

type Point = readonly [number, number, number];
type Pose = readonly number[];

export const IDENTITY_CAMERA = [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0];
export const TRANSLATED_CAMERA = [1, 0, 0, 0.5, 0, 1, 0, -0.25, 0, 0, 1, 0.5];
export const ROTATED_CAMERA = [0, -1, 0, 0.5, 1, 0, 0, -0.25, 0, 0, 1, 0.5];
export const ROLLED_CAMERA = [
  Math.SQRT1_2,
  -Math.SQRT1_2,
  0,
  0,
  Math.SQRT1_2,
  Math.SQRT1_2,
  0,
  0,
  0,
  0,
  1,
  0
];
export const ODOMETRY_FIXTURE_WIDTH = 64;
export const ODOMETRY_FIXTURE_HEIGHT = 60;
export const FIXTURE_INLIER_RADIUS = 0.25;

const FIRST_INTRINSICS = {
  focalLengthX: 32,
  focalLengthY: 40,
  principalPointX: 31.25,
  principalPointY: 30.25
};
const SECOND_INTRINSICS = {
  focalLengthX: 44,
  focalLengthY: 36,
  principalPointX: 30.75,
  principalPointY: 32.25
};

const TETRAHEDRON: readonly Point[] = [
  [0, 0, 4],
  [1, 0, 4],
  [0, 1, 4],
  [1, 1, 5]
];

export function transformReferencePoint(pose: Pose, point: Point): Point {
  const transformAxis = (row: number) =>
    pose[row] * point[0] + pose[row + 1] * point[1] + pose[row + 2] * point[2] + pose[row + 3];
  return [transformAxis(0), transformAxis(4), transformAxis(8)];
}

/** Apply inner first, then outer. Constructed from the images of the origin and basis points. */
export function composeReferencePoses(outer: Pose, inner: Pose): number[] {
  const apply = (point: Point) =>
    transformReferencePoint(outer, transformReferencePoint(inner, point));
  const origin = apply([0, 0, 0]);
  const firstBasis = apply([1, 0, 0]);
  const secondBasis = apply([0, 1, 0]);
  const thirdBasis = apply([0, 0, 1]);
  return origin.flatMap((value, axis) => [
    firstBasis[axis] - value,
    secondBasis[axis] - value,
    thirdBasis[axis] - value,
    value
  ]);
}

export function invertReferencePose(pose: Pose): number[] {
  const center = [pose[3], pose[7], pose[11]];
  return [0, 1, 2].flatMap(axis => {
    const first = pose[axis];
    const second = pose[4 + axis];
    const third = pose[8 + axis];
    return [first, second, third, -(first * center[0] + second * center[1] + third * center[2])];
  });
}

type CpuFrame = {
  intrinsics: GPUDepthOdometryIntrinsics;
  coordinates: Float32Array;
  depth: Float32Array;
  validity: Uint32Array;
};

function projectFrame(points: readonly Point[], intrinsics: GPUDepthOdometryIntrinsics): CpuFrame {
  const coordinates = new Float32Array(points.length * 2);
  const depth = new Float32Array(ODOMETRY_FIXTURE_WIDTH * ODOMETRY_FIXTURE_HEIGHT);
  const validity = new Uint32Array(depth.length);
  points.forEach(([x, y, z], index) => {
    coordinates[2 * index] = intrinsics.principalPointX + intrinsics.focalLengthX * (x / z);
    coordinates[2 * index + 1] = intrinsics.principalPointY + intrinsics.focalLengthY * (y / z);
    const cell = nearestCell(coordinates[2 * index], coordinates[2 * index + 1]);
    if (cell === undefined || (validity[cell] !== 0 && depth[cell] !== Math.fround(z))) {
      throw new Error(
        `odometry fixture projects outside the image or overlaps a different depth at row ${index}`
      );
    }
    depth[cell] = z;
    validity[cell] = 1;
  });
  return {intrinsics, coordinates, depth, validity};
}

function nearestCell(column: number, row: number): number | undefined {
  const nearestColumn = Math.round(column);
  const nearestRow = Math.round(row);
  if (
    !Number.isFinite(nearestColumn) ||
    !Number.isFinite(nearestRow) ||
    nearestColumn < 0 ||
    nearestColumn >= ODOMETRY_FIXTURE_WIDTH ||
    nearestRow < 0 ||
    nearestRow >= ODOMETRY_FIXTURE_HEIGHT
  ) {
    return undefined;
  }
  return nearestRow * ODOMETRY_FIXTURE_WIDTH + nearestColumn;
}

function cellAt(frame: CpuFrame, keypoint: number): number {
  const cell = nearestCell(frame.coordinates[keypoint * 2], frame.coordinates[keypoint * 2 + 1]);
  if (cell === undefined) throw new Error(`odometry fixture expected a texel at row ${keypoint}`);
  return cell;
}

function makeProjectedScene(
  firstPoints: readonly Point[],
  relative: Pose,
  secondPoints = firstPoints.map(point => transformReferencePoint(relative, point)),
  secondIntrinsics = SECOND_INTRINSICS,
  matchCapacity = firstPoints.length + 2
) {
  const first = projectFrame(firstPoints, FIRST_INTRINSICS);
  const second = projectFrame([...secondPoints].reverse(), secondIntrinsics);
  const count = firstPoints.length;
  const leftRows = new Uint32Array(matchCapacity);
  const rightRows = new Uint32Array(matchCapacity);
  // The spare rows repeat valid pairs. Lifting even one row beyond count is observable.
  for (let row = 0; row < matchCapacity; row++) {
    const liveRow = row % count;
    leftRows[row] = liveRow;
    rightRows[row] = count - 1 - liveRow;
  }
  return {first, second, leftRows, rightRows, count, relative};
}

/**
 * The spatial fixture is a cuboid centered at (0,0,5). The wrong correspondence
 * starts at the centroid and adds one unit to the second-camera X. The initial
 * rotation is unchanged and translation is biased by 1/9, within the radius for
 * the eight true matches. The outlier residual is 8/9.
 */
export function makeDepthOdometryScene(
  relative: Pose,
  kind: 'clean' | 'contaminated' | 'planar' | 'refit'
) {
  const firstPoints: Point[] = [];
  for (const x of [-1, 1]) {
    for (const y of [-0.75, 0.75]) {
      for (const z of kind === 'planar' ? [5 + x / 2] : [4, 6]) firstPoints.push([x, y, z]);
    }
  }
  if (kind === 'contaminated') {
    firstPoints.push([0, 0, 5], [0, 1.75, 7], [-1.5, 0, 7], [1.75, 0, 7], [0, -1.75, 7]);
  } else if (kind === 'refit') {
    firstPoints.push([0, 0, 5], [0, 0, 5]);
  }
  const secondPoints = firstPoints.map(point => transformReferencePoint(relative, point));
  if (kind === 'contaminated') {
    const [x, y, z] = secondPoints[8];
    secondPoints[8] = [x + 1, y, z];
  } else if (kind === 'refit') {
    // Source points at the centroid leave centered cross-covariance unchanged.
    // The initial X bias is (0.24 - 1) / 10. The eight anchors pass but both probes fail.
    const [x, y, z] = secondPoints[8];
    secondPoints[8] = [x + 0.24, y, z];
    secondPoints[9] = [x - 1, y, z];
  }
  const scene = makeProjectedScene(firstPoints, relative, secondPoints);
  const {first, second, rightRows} = scene;
  if (kind === 'contaminated') {
    const rawDepth = new Uint32Array(first.depth.buffer);
    rawDepth[cellAt(first, 9)] = 0x7fc12345;
    second.validity[cellAt(second, rightRows[10])] = 0;
    rightRows[11] = 0xffffffff;
    first.coordinates[2 * 12] = -0.75;
  }
  return scene;
}

export type DepthOdometryScene = ReturnType<typeof makeDepthOdometryScene>;

export function makeShallowDepthOdometryScene(
  relative: Pose,
  weakVariance: number
): DepthOdometryScene {
  const points: Point[] = [];
  for (const x of [-1, 1]) {
    for (const y of [-1, 1]) points.push([x, y, 5 + x * y * Math.sqrt(weakVariance)]);
  }
  return makeProjectedScene(points, relative);
}

export function makeScaledTetrahedronScene(scale: number): DepthOdometryScene {
  const points = TETRAHEDRON.map(([x, y, z]): Point => [x * scale, y * scale, z * scale]);
  return makeProjectedScene(points, IDENTITY_CAMERA);
}

/** Row 4 supplies the only point off the plane and has no sibling at the first tree level. */
export function makeUnpairedInlierScene(): DepthOdometryScene {
  const scene = makeProjectedScene(TETRAHEDRON, IDENTITY_CAMERA, undefined, undefined, 5);
  scene.leftRows[4] = scene.leftRows[3];
  scene.rightRows[4] = scene.rightRows[3];
  scene.rightRows[3] = 0xffffffff;
  return {...scene, count: 5};
}

export function makeNearestDepthBoundaryScene(column: number): DepthOdometryScene {
  const row = 16;
  const depth = column < 0.5 ? 4 : 8;
  const point: Point = [
    ((column - FIRST_INTRINSICS.principalPointX) * depth) / FIRST_INTRINSICS.focalLengthX,
    ((row - FIRST_INTRINSICS.principalPointY) * depth) / FIRST_INTRINSICS.focalLengthY,
    depth
  ];
  const scene = makeProjectedScene([...TETRAHEDRON, point], IDENTITY_CAMERA, undefined, {
    ...SECOND_INTRINSICS,
    focalLengthX: 20
  });
  scene.first.coordinates[2 * TETRAHEDRON.length] = column;
  const firstCell = row * ODOMETRY_FIXTURE_WIDTH;
  scene.first.depth.set([4, 8], firstCell);
  scene.first.validity.set([1, 1], firstCell);
  return scene;
}

function unproject(frame: CpuFrame, keypoint: number): Point | undefined {
  const column = frame.coordinates[2 * keypoint];
  const row = frame.coordinates[2 * keypoint + 1];
  const cell = nearestCell(column, row);
  if (cell === undefined || frame.validity[cell] === 0) return undefined;
  const depth = frame.depth[cell];
  if (!Number.isFinite(depth) || depth <= 0) return undefined;
  const {principalPointX, principalPointY, focalLengthX, focalLengthY} = frame.intrinsics;
  return [
    ((column - principalPointX) * depth) / focalLengthX,
    ((row - principalPointY) * depth) / focalLengthY,
    depth
  ];
}

/** Geometric rank oracle for small exact scenes, using dimensionless signed tetrahedron volumes. */
function hasNoncoplanarSupport(points: readonly Point[]): boolean {
  if (points.length < 4) return false;
  const [origin, ...rest] = points;
  const edges = rest.map(([x, y, z]): Point => [x - origin[0], y - origin[1], z - origin[2]]);
  const scale = Math.max(...edges.map(edge => Math.hypot(...edge)));
  if (scale === 0) return false;
  const deltas = edges.map(([x, y, z]): Point => [x / scale, y / scale, z / scale]);
  return deltas.some(([x, y, z], first) =>
    deltas.slice(first + 1).some(([otherX, otherY, otherZ], offset) => {
      const cross = [y * otherZ - z * otherY, z * otherX - x * otherZ, x * otherY - y * otherX];
      return deltas
        .slice(first + offset + 2)
        .some(
          point => Math.abs(point[0] * cross[0] + point[1] * cross[1] + point[2] * cross[2]) > 1e-4
        );
    })
  );
}

/** The known generating pose is the oracle. Membership is independently scored in float64. */
export function referenceDepthOdometry(scene: DepthOdometryScene) {
  let invalidCount = 0;
  const inlierRows: number[] = [];
  const firstSupport: Point[] = [];
  const secondSupport: Point[] = [];
  for (let row = 0; row < scene.count; row++) {
    const firstPoint = unproject(scene.first, scene.leftRows[row]);
    const secondPoint = unproject(scene.second, scene.rightRows[row]);
    if (!firstPoint || !secondPoint) {
      invalidCount++;
      continue;
    }
    const predicted = transformReferencePoint(scene.relative, firstPoint);
    const error = Math.hypot(...predicted.map((value, axis) => value - secondPoint[axis]));
    if (error <= FIXTURE_INLIER_RADIUS) {
      inlierRows.push(row);
      firstSupport.push(firstPoint);
      secondSupport.push(secondPoint);
    }
  }
  const valid = hasNoncoplanarSupport(firstSupport) && hasNoncoplanarSupport(secondSupport);
  return {
    invalidCount,
    inlierRows,
    valid,
    relativeTransform: valid ? Array.from(scene.relative) : new Array<number>(12).fill(NaN),
    inlierCount: valid ? inlierRows.length : 0
  };
}
