// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';

type Vector = readonly [number, number, number];
type Quaternion = readonly [number, number, number, number];

export type ReferenceSplat = {
  center: Vector;
  scale: Vector;
  rotation?: Quaternion;
  opacity?: number;
  mask?: number;
};

export type ReferenceCapsule = {
  center: Vector;
  radius: number;
  halfLength: number;
};

export type ReferenceRaster = {
  grid: GPURasterMetadata;
  minimumElevation: number;
  layerHeight: number;
  layerCount: number;
};

export type ReferenceSettings = {
  sigmaLevel: number;
  minimumOpacity: number;
  maximumSlopeDegrees: number;
  maximumStepHeight: number;
  minimumHeadroom: number;
  flatSlowness: number;
  minimumFloorElevation: number;
  maximumFloorElevation: number;
};

type Geometry = {center: Vector; radii: number[]; axes: number[][]};

const NO_LABEL = 0xffffffff;

function dot(first: readonly number[], second: readonly number[]): number {
  return first.reduce((result, value, index) => result + value * second[index], 0);
}

function getGeometry(splat: ReferenceSplat, sigmaLevel: number): Geometry {
  const rotation = splat.rotation ?? [1, 0, 0, 0];
  const norm = Math.hypot(...rotation);
  const [scalar, first, second, third] = rotation.map(value => value / norm);
  const twiceScalar = 2 * scalar;
  const axes = [
    [
      1 - 2 * (second ** 2 + third ** 2),
      2 * first * second + twiceScalar * third,
      2 * first * third - twiceScalar * second
    ],
    [
      2 * first * second - twiceScalar * third,
      1 - 2 * (first ** 2 + third ** 2),
      2 * second * third + twiceScalar * first
    ],
    [
      2 * first * third + twiceScalar * second,
      2 * second * third - twiceScalar * first,
      1 - 2 * (first ** 2 + second ** 2)
    ]
  ];
  return {center: splat.center, radii: splat.scale.map(value => value * sigmaLevel), axes};
}

function getEligibleGeometry(splats: ReferenceSplat[], settings: ReferenceSettings): Geometry[] {
  return splats
    .filter(splat => (splat.mask ?? 1) !== 0 && (splat.opacity ?? 1) >= settings.minimumOpacity)
    .map(splat => getGeometry(splat, settings.sigmaLevel));
}

/** Solve the quadratic in world elevation using the inverse covariance and differentiate it. */
function getVerticalInterval(shape: Geometry, x: number, y: number) {
  const inverseCovariance = [0, 1, 2].map(row =>
    [0, 1, 2].map(column =>
      shape.axes.reduce(
        (sum, axis, index) => sum + (axis[row] * axis[column]) / shape.radii[index] ** 2,
        0
      )
    )
  );
  const differenceX = x - shape.center[0];
  const differenceY = y - shape.center[1];
  const offset = [differenceX, differenceY, 0];
  const quadratic = inverseCovariance[2][2];
  const linear = dot(inverseCovariance[2], offset);
  const constant =
    differenceX * dot(inverseCovariance[0], offset) +
    differenceY * dot(inverseCovariance[1], offset) -
    1;
  const discriminant = linear ** 2 - quadratic * constant;
  if (discriminant < 0) return undefined;
  const root = Math.sqrt(discriminant);
  const upperDifference = (-linear + root) / quadratic;
  const gradient = inverseCovariance.map(row =>
    dot(row, [differenceX, differenceY, upperDifference])
  );
  return {
    bottom: shape.center[2] + (-linear - root) / quadratic,
    top: shape.center[2] + upperDifference,
    cosine: gradient[2] / Math.hypot(...gradient)
  };
}

export function referenceWalkableRaster(
  splats: ReferenceSplat[],
  {grid, minimumElevation, layerHeight, layerCount}: ReferenceRaster,
  settings: ReferenceSettings
) {
  const {width, height, affine, pixelInterpretation} = grid;
  const geometries = getEligibleGeometry(splats, settings);
  const count = width * height;
  const pixelOffset = pixelInterpretation === 'area' ? 0.5 : 0;
  const occupancies = new Uint32Array(count * layerCount);
  const floors = Array.from({length: count}, (_, cell) => {
    const column = (cell % width) + pixelOffset;
    const row = Math.floor(cell / width) + pixelOffset;
    const intervals = geometries.flatMap(shape => {
      const interval = getVerticalInterval(
        shape,
        affine[0] * column + affine[1] * row + affine[2],
        affine[3] * column + affine[4] * row + affine[5]
      );
      return interval ? [interval] : [];
    });
    const layers = Array.from({length: layerCount}, (_, layer) => {
      const lower = minimumElevation + layer * layerHeight;
      const upper = lower + layerHeight;
      const occupied = intervals.filter(
        interval => interval.bottom < upper && interval.top >= lower
      );
      if (occupied.length === 0) return undefined;
      occupancies[cell + count * layer] = 1;
      const bottom = Math.max(lower, Math.min(...occupied.map(interval => interval.bottom)));
      const top = Math.min(upper, Math.max(...occupied.map(interval => interval.top)));
      const cosine =
        top === upper
          ? 0
          : Math.min(
              ...occupied.filter(interval => interval.top === top).map(interval => interval.cosine)
            );
      return {bottom, top, cosine};
    });
    return layers.find((layer, index) => {
      if (
        !layer ||
        layer.cosine < Math.cos((settings.maximumSlopeDegrees * Math.PI) / 180) ||
        layer.top < settings.minimumFloorElevation ||
        layer.top > settings.maximumFloorElevation
      ) {
        return false;
      }
      const obstruction = layers.slice(index + 1).find(candidate => candidate !== undefined);
      const ceiling = obstruction?.bottom ?? minimumElevation + layerCount * layerHeight;
      return ceiling - layer.top >= settings.minimumHeadroom;
    });
  });

  function getNeighbors(cell: number): number[] {
    const column = cell % width;
    return [
      ...(column > 0 ? [cell - 1] : []),
      ...(column + 1 < width ? [cell + 1] : []),
      ...(cell >= width ? [cell - width] : []),
      ...(cell + width < count ? [cell + width] : [])
    ];
  }

  const validity = floors.map((floor, cell) =>
    Number(
      floor !== undefined &&
        getNeighbors(cell).every(neighbor => {
          const other = floors[neighbor];
          return (
            other === undefined || Math.abs(other.top - floor.top) <= settings.maximumStepHeight
          );
        })
    )
  );
  const regionLabels = Array<number>(count).fill(NO_LABEL);
  for (let cell = 0; cell < count; cell++) {
    if (validity[cell] === 0 || regionLabels[cell] !== NO_LABEL) continue;
    const queue = [cell];
    regionLabels[cell] = cell;
    for (const next of queue) {
      for (const neighbor of getNeighbors(next)) {
        if (validity[neighbor] !== 0 && regionLabels[neighbor] === NO_LABEL) {
          regionLabels[neighbor] = cell;
          queue.push(neighbor);
        }
      }
    }
  }
  return {
    occupancy: Array.from(occupancies),
    validity,
    regionLabels,
    elevation: floors.map((floor, cell) => (validity[cell] ? (floor?.top ?? NaN) : NaN)),
    slowness: floors.map((floor, cell) =>
      validity[cell] && floor ? settings.flatSlowness / floor.cosine : NaN
    )
  };
}

/** Euclidean projection via the closest world point on an ellipsoid in principal coordinates. */
function squaredPointDistance(shape: Geometry, world: Vector): number {
  const displacement = world.map((value, axis) => value - shape.center[axis]);
  const point = shape.axes.map(axis => dot(axis, displacement));
  if (point.reduce((sum, value, axis) => sum + (value / shape.radii[axis]) ** 2, 0) <= 1) return 0;
  const squares = shape.radii.map(value => value ** 2);
  const outside = (lambda: number) =>
    point.reduce(
      (sum, value, axis) => sum + ((value * shape.radii[axis]) / (squares[axis] + lambda)) ** 2,
      0
    ) > 1;
  let lower = 0;
  let upper = 1;
  while (outside(upper)) upper *= 2;
  for (let round = 0; round < 80; round++) {
    const middle = (lower + upper) / 2;
    if (outside(middle)) lower = middle;
    else upper = middle;
  }
  return point.reduce(
    (sum, value, axis) => sum + ((value * upper) / (squares[axis] + upper)) ** 2,
    0
  );
}

/** Minimize the continuous squared point distance along the capsule centerline in float64. */
function getSquaredCapsuleDistance(shape: Geometry, capsule: ReferenceCapsule): number {
  const [x, y, z] = capsule.center;
  const distanceAtHeight = (height: number) => squaredPointDistance(shape, [x, y, height]);
  let lower = z - capsule.halfLength;
  let upper = z + capsule.halfLength;
  for (let round = 0; round < 100; round++) {
    const first = (2 * lower + upper) / 3;
    const second = (lower + 2 * upper) / 3;
    if (distanceAtHeight(first) < distanceAtHeight(second)) upper = second;
    else lower = first;
  }
  return Math.min(
    distanceAtHeight(z - capsule.halfLength),
    distanceAtHeight(z + capsule.halfLength),
    distanceAtHeight((lower + upper) / 2)
  );
}

export function referenceCapsuleCollisions(
  splats: ReferenceSplat[],
  capsules: ReferenceCapsule[],
  settings: ReferenceSettings
): {collides: number[]; validity: number[]} {
  const geometries = getEligibleGeometry(splats, settings);
  const decisions = capsules.map(capsule => {
    if (!capsule.center.every(Number.isFinite) || capsule.radius <= 0 || capsule.halfLength < 0) {
      return {collides: 0, validity: 0};
    }
    // Classify the oracle's exact-distance estimate against the documented tolerance and
    // pad. The GPU can also report uncertainty outside this band if its bounds remain loose.
    let hit = false;
    for (const shape of geometries) {
      const scale = Math.max(capsule.radius, ...shape.radii);
      const distance = Math.sqrt(getSquaredCapsuleDistance(shape, capsule));
      if (distance <= capsule.radius + 3e-5 * scale) {
        hit = true;
      } else if (distance <= capsule.radius + 5e-5 * scale) {
        return {collides: 1, validity: 0};
      }
    }
    return {collides: Number(hit), validity: 1};
  });
  return {
    validity: decisions.map(decision => decision.validity),
    collides: decisions.map(decision => decision.collides)
  };
}

export const NAVIGATION_RASTER: ReferenceRaster = {
  grid: {width: 8, height: 2, pixelInterpretation: 'area', affine: [1, 0, 0, 0, -1, 2]},
  minimumElevation: 0,
  layerHeight: 0.5,
  layerCount: 8
};

export const NAVIGATION_SETTINGS: ReferenceSettings = {
  sigmaLevel: 1,
  minimumOpacity: 0.25,
  maximumSlopeDegrees: 45,
  maximumStepHeight: 0.25,
  minimumHeadroom: 0.9,
  flatSlowness: 2,
  minimumFloorElevation: 0,
  maximumFloorElevation: 1.25
};

const flatFloor = (column: number, elevation = 0.5625): ReferenceSplat => ({
  center: [column + 0.5, 1.5, elevation - 0.125],
  scale: [0.42, 0.42, 0.125]
});

export const NAVIGATION_SPLATS: ReferenceSplat[] = [
  flatFloor(0),
  flatFloor(1),
  flatFloor(2),
  flatFloor(3),
  flatFloor(4, 1.0625),
  flatFloor(6),
  // The overhang starts in the next layer, 0.4375 m above the floor top, and its
  // own top is above the requested floor window.
  {center: [2.5, 1.5, 1.5], scale: [0.27, 0.27, 0.5]},
  {...flatFloor(5), opacity: 0.1},
  {center: [7.1, 1.5, 0.3], scale: [0.5, 0.5, 0.5]},
  {
    center: [0.35, 0.5, 0.45],
    scale: [0.6, 0.2, 0.1],
    rotation: [Math.cos(Math.PI / 12), 0, Math.sin(Math.PI / 12), 0]
  },
  {center: [NaN, 0, 0], scale: [0.2, 0.2, 0.2], mask: 0},
  // Outside the raster, but still collision geometry.
  {center: [20, 5, 2], scale: [0.5, 0.5, 0.5]},
  {
    center: [23, 5, 2],
    scale: [0.75, 0.16, 0.1],
    rotation: [Math.cos(Math.PI / 8), 0, Math.sin(Math.PI / 8), 0]
  }
];

export const NAVIGATION_CAPSULES: ReferenceCapsule[] = [
  {center: [20.65, 5, 2.7], radius: 0.2, halfLength: 0.8},
  {center: [20, 5, 3.42], radius: 0.2, halfLength: 0.8},
  {center: [20, 5, 3.57], radius: 0.2, halfLength: 0.8},
  {center: [20.67, 5.67, 2], radius: 0.2, halfLength: 0.7},
  {center: [20.75, 5, 2], radius: 0.25, halfLength: 0},
  {center: [23.45, 5, 1.55], radius: 0.09, halfLength: 0.1},
  {center: [23.45, 5, 2.45], radius: 0.09, halfLength: 0.1},
  {center: [NaN, 5, 2], radius: 0.2, halfLength: 0.8}
];

export const CONTACT_BAND_SPLATS: ReferenceSplat[] = [{center: [0, 0, 1], scale: [1, 1, 1]}];

// The radial gaps are approximately 2e-5, 4e-5 and 6e-5 m. At scale 1 the
// tolerance is 4e-5 m and the bound padding is 1e-5 m.
export const CONTACT_BAND_CAPSULES: ReferenceCapsule[] = [2.00002, 2.00004, 2.00006].map(
  (x): ReferenceCapsule => ({center: [Math.fround(x), 0, 1], radius: 1, halfLength: 0})
);
