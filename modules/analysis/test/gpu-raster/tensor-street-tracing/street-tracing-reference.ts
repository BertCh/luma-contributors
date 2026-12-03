// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getPhilox4x32,
  getPhiloxOpenUnitFloat,
  PHILOX_PURPOSES
} from '../../../src/analysis-core/kernels/philox-random';
import type {
  GPUTensorFieldStreetTracingSettings,
  GPUTensorStreetBasis
} from '../../../src/gpu-network/tensor-street-tracing/street-tracing-parameters';

export type Point = readonly [number, number];
export type ReferenceScene = {
  grid: GPURasterMetadata;
  settings: GPUTensorFieldStreetTracingSettings;
  elements?: GPUTensorStreetBasis[];
  elevations?: Float32Array;
  elevationScale?: number;
  heightValidity?: Uint32Array;
  water?: Uint32Array;
  waterValidity?: Uint32Array;
  seed: number;
  seedColumns: number;
  seedRows: number;
  stepsPerDirection: number;
};
type Street = {id: number; points: Point[]; seedOffset: number; priority: number};

export const GRID_SCENE: ReferenceScene = {
  grid: {width: 6, height: 6, affine: [2, 0, 3, 0, -1, 9], pixelInterpretation: 'area'},
  settings: {stepLength: 0.375, separationDistance: 0.25, seedJitter: 0},
  elements: [{kind: 'grid', center: [0, 0], angle: 0}],
  seed: 5,
  seedColumns: 1,
  seedRows: 1,
  stepsPerDirection: 4
};

const add = (first: Point, second: Point): Point => [first[0] + second[0], first[1] + second[1]];
const subtract = (first: Point, second: Point): Point => [
  first[0] - second[0],
  first[1] - second[1]
];
const scale = (point: Point, multiplier: number): Point => [
  point[0] * multiplier,
  point[1] * multiplier
];
const dot = (first: Point, second: Point): number => first[0] * second[0] + first[1] * second[1];
const cross = (first: Point, second: Point): number => first[0] * second[1] - first[1] * second[0];
const quarterTurn = ([horizontal, vertical]: Point): Point => [-vertical, horizontal];
const magnitude = (point: Point): number => Math.hypot(...point);
const isZero = (point: Point, scale: number): boolean =>
  magnitude(point) <= 16 * Number.EPSILON * scale;

// Solve for candidate roots of a component using the power basis. This is independent
// of the GPU's interval subdivision in the Bernstein basis.
function patchHasZero(first: Point, middle: Point, last: Point): boolean {
  const quadratic = scale(subtract(add(first, last), scale(middle, 2)), 2);
  const linear = subtract(subtract(last, first), quadratic);
  const componentSize = (component: number) =>
    Math.max(
      Math.abs(first[component]),
      Math.abs(linear[component]),
      Math.abs(quadratic[component])
    );
  const component = componentSize(0) >= componentSize(1) ? 0 : 1;
  const size = componentSize(component);
  if (size === 0) return true;
  const constant = first[component] / size;
  const slope = linear[component] / size;
  const curvature = quadratic[component] / size;
  const roots = [0, 1];
  if (Math.abs(curvature) <= 1e-14) {
    if (slope !== 0) roots.push(-constant / slope);
  } else {
    const discriminant = slope ** 2 - 4 * curvature * constant;
    if (discriminant >= -1e-14) {
      const squareRoot = Math.sqrt(Math.max(0, discriminant));
      roots.push((-slope - squareRoot) / (2 * curvature), (-slope + squareRoot) / (2 * curvature));
    }
  }
  return roots.some(
    parameter =>
      parameter >= 0 &&
      parameter <= 1 &&
      magnitude(add(first, scale(add(linear, scale(quadratic, parameter)), parameter))) <=
        1e-10 * size
  );
}

export function computeStreetReference(scene: ReferenceScene) {
  const {grid, settings, seed, seedColumns, seedRows, stepsPerDirection} = scene;
  const {width, height} = grid;
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const column: Point = [columnX, columnY];
  const row: Point = [rowX, rowY];
  const determinant = cross(column, row);
  const shift = grid.pixelInterpretation === 'area' ? 0 : -0.5;
  const origin = subtract([originX, originY], settings.localOrigin ?? [0, 0]);
  const toWorld = ([columnIndex, rowIndex]: Point) =>
    add(origin, add(scale(column, columnIndex + shift), scale(row, rowIndex + shift)));
  const toPixelDelta = (displacement: Point): Point => [
    cross(displacement, row) / determinant,
    cross(column, displacement) / determinant
  ];
  const inverseNorms: Point = [
    Math.hypot(...row) / Math.abs(determinant),
    Math.hypot(...column) / Math.abs(determinant)
  ];
  const inside = ([columnIndex, rowIndex]: Point) =>
    columnIndex >= 0 && columnIndex < width && rowIndex >= 0 && rowIndex < height;
  const getIndex = (columnIndex: number, rowIndex: number) =>
    Math.floor(rowIndex) * width + Math.floor(columnIndex);
  const elevation = (columnIndex: number, rowIndex: number) => {
    const index = getIndex(columnIndex, rowIndex);
    const raw = scene.elevations![index];
    return scene.heightValidity?.[index] === 0 || Math.abs(raw) > Math.fround(1.5e38)
      ? NaN
      : raw * (scene.elevationScale ?? 1);
  };
  const tensors = Array.from({length: width * height}, (_, index): Point | undefined => {
    if (scene.water?.[index] || scene.waterValidity?.[index] === 0) return undefined;
    const columnIndex = index % width;
    const rowIndex = Math.floor(index / width);
    const center = toWorld([columnIndex + 0.5, rowIndex + 0.5]);
    let tensor: Point = [0, 0];
    let contributionSize = 0;
    if (scene.elevations) {
      const left = Math.max(columnIndex - 1, 0);
      const right = Math.min(columnIndex + 1, width - 1);
      const top = Math.max(rowIndex - 1, 0);
      const bottom = Math.min(rowIndex + 1, height - 1);
      const horizontal =
        (elevation(right, rowIndex) - elevation(left, rowIndex)) / Math.max(1, right - left);
      const vertical =
        (elevation(columnIndex, bottom) - elevation(columnIndex, top)) / Math.max(1, bottom - top);
      const gradient = scale(
        subtract(scale(quarterTurn(column), vertical), scale(quarterTurn(row), horizontal)),
        1 / determinant
      );
      const slope = Math.hypot(...gradient);
      if (
        !Number.isFinite(elevation(columnIndex, rowIndex)) ||
        !Number.isFinite(slope) ||
        slope > (settings.maximumSlope ?? 1)
      )
        return undefined;
      if (slope > 0) {
        const angle = Math.atan2(gradient[1], gradient[0]) + Math.PI / 2;
        tensor = scale(
          [Math.cos(2 * angle), Math.sin(2 * angle)],
          (settings.terrainWeight ?? 0) * slope
        );
        contributionSize = magnitude(tensor);
      }
    }
    for (const element of scene.elements ?? []) {
      const delta = subtract(center, element.center);
      const lengthSquared = dot(delta, delta);
      const strength = (element.weight ?? 1) * Math.exp(-(element.decay ?? 0) * lengthSquared);
      const basis: Point =
        element.kind === 'radial'
          ? [delta[1] ** 2 - delta[0] ** 2, -2 * delta[0] * delta[1]]
          : [Math.cos(2 * element.angle), Math.sin(2 * element.angle)];
      const contribution = scale(basis, strength);
      tensor = add(tensor, contribution);
      contributionSize += magnitude(contribution);
    }
    return isZero(tensor, contributionSize) ? [0, 0] : tensor;
  });
  const getDirection = (tensor: Point, family: number): Point | undefined => {
    if (tensor[0] === 0 && tensor[1] === 0) return undefined;
    const angle = 0.5 * Math.atan2(tensor[1], tensor[0]);
    const major: Point =
      tensor[1] === 0 ? (tensor[0] < 0 ? [0, 1] : [1, 0]) : [Math.cos(angle), Math.sin(angle)];
    return family === 0 ? major : quarterTurn(major);
  };
  const sampleNumerator = (position: Point): Point => {
    const centered = position.map((value, coordinate) =>
      Math.max(0, Math.min(value - 0.5, (coordinate === 0 ? width : height) - 1))
    );
    let tensor: Point = [0, 0];
    let contributionSize = 0;
    for (const rowIndex of new Set([Math.floor(centered[1]), Math.ceil(centered[1])])) {
      for (const columnIndex of new Set([Math.floor(centered[0]), Math.ceil(centered[0])])) {
        const corner = tensors[getIndex(columnIndex, rowIndex)];
        if (corner) {
          const weight =
            (1 - Math.abs(centered[0] - columnIndex)) * (1 - Math.abs(centered[1] - rowIndex));
          const contribution = scale(corner, weight);
          tensor = add(tensor, contribution);
          contributionSize += magnitude(contribution);
        }
      }
    }
    return isZero(tensor, contributionSize) ? [0, 0] : tensor;
  };
  const sampleDirection = (position: Point, family: number, previous?: Point) => {
    if (!inside(position) || !tensors[getIndex(...position)]) return undefined;
    const direction = getDirection(sampleNumerator(position), family);
    return direction && previous && dot(direction, previous) < 0 ? scale(direction, -1) : direction;
  };
  const segmentAllowed = (first: Point, second: Point) => {
    if (!inside(first) || !inside(second)) return false;
    for (
      let vertical = Math.floor(Math.min(first[1], second[1]));
      vertical <= Math.floor(Math.max(first[1], second[1]));
      vertical++
    ) {
      for (
        let horizontal = Math.floor(Math.min(first[0], second[0]));
        horizontal <= Math.floor(Math.max(first[0], second[0]));
        horizontal++
      ) {
        if (!tensors[getIndex(horizontal, vertical)]) return false;
      }
    }
    return true;
  };
  const segmentHasZero = (first: Point, last: Point): boolean => {
    const delta = subtract(last, first);
    const ends = new Set([0, 1]);
    for (const coordinate of [0, 1]) {
      const lower = Math.min(first[coordinate], last[coordinate]);
      const upper = Math.max(first[coordinate], last[coordinate]);
      for (let knot = Math.floor(lower - 0.5) + 1.5; knot < upper; knot++) {
        ends.add((knot - first[coordinate]) / delta[coordinate]);
      }
    }
    const boundaries = [...ends].sort((left, right) => left - right);
    const evaluate = (parameter: number) => sampleNumerator(add(first, scale(delta, parameter)));
    return boundaries.slice(1).some((end, index) => {
      const start = boundaries[index];
      return patchHasZero(evaluate(start), evaluate((start + end) / 2), evaluate(end));
    });
  };
  const candidates: Street[] = [];
  for (let seedIndex = 0; seedIndex < seedColumns * seedRows; seedIndex++) {
    const draw = getPhilox4x32([seedIndex, 0, 0, 0], [seed, PHILOX_PURPOSES.streamlinesJitter.id]);
    const jitter = (word: number) =>
      0.5 + (settings.seedJitter ?? 1) * (getPhiloxOpenUnitFloat(word) - 0.5);
    const start: Point = [
      (((seedIndex % seedColumns) + jitter(draw[0])) / seedColumns) * width,
      ((Math.floor(seedIndex / seedColumns) + jitter(draw[1])) / seedRows) * height
    ];
    for (const family of [0, 1]) {
      const initial = sampleDirection(start, family);
      if (!initial) continue;
      type Arm = {points: Point[]; tangent: Point; halted: boolean};
      const backward: Arm = {points: [], tangent: scale(initial, -1), halted: false};
      const forward: Arm = {points: [], tangent: initial, halted: false};
      const step = (arm: Arm, opposite: Arm): boolean => {
        if (arm.halted) return false;
        const position = arm.points.at(-1) ?? start;
        const tangent = sampleDirection(position, family, arm.tangent);
        arm.halted = true;
        if (!tangent) return false;
        const midpoint = add(position, toPixelDelta(scale(tangent, settings.stepLength / 2)));
        if (!segmentAllowed(position, midpoint) || segmentHasZero(position, midpoint)) return false;
        const middle = sampleDirection(midpoint, family, tangent);
        if (!middle) return false;
        const otherTip = opposite.points.at(-1) ?? start;
        const pixelGap = subtract(otherTip, position);
        const gap = add(scale(column, pixelGap[0]), scale(row, pixelGap[1]));
        const separation = magnitude(gap);
        const closed =
          arm.points.length + opposite.points.length >= 6 &&
          separation > 0 &&
          separation <= 1.05 * settings.stepLength &&
          dot(middle, gap) > 0.5 * separation &&
          dot(middle, opposite.tangent) < -0.5 &&
          segmentAllowed(position, otherTip) &&
          !segmentHasZero(position, otherTip);
        const next = closed
          ? otherTip
          : add(position, toPixelDelta(scale(middle, settings.stepLength)));
        if (!segmentAllowed(position, next) || segmentHasZero(position, next)) return false;
        arm.points.push(next);
        arm.tangent = middle;
        arm.halted = arm.points.length === stepsPerDirection;
        return closed;
      };
      for (let increment = 0; increment < stepsPerDirection; increment++) {
        if (
          step(backward, forward) ||
          step(forward, backward) ||
          (backward.halted && forward.halted)
        )
          break;
      }
      if (backward.points.length + forward.points.length > 0) {
        candidates.push({
          id: 2 * seedIndex + family,
          points: [...backward.points.reverse(), start, ...forward.points],
          seedOffset: backward.points.length,
          priority: (draw[2] >>> 16) * 65536 + 65535 - seedIndex
        });
      }
    }
  }

  // CPU oracle materializes segment footprints as sets and resolves them serially by priority.
  const extent = add(
    add(
      [Math.abs(origin[0]), Math.abs(origin[1])],
      [width * Math.abs(column[0]), width * Math.abs(column[1])]
    ),
    [height * Math.abs(row[0]), height * Math.abs(row[1])]
  );
  const worldRadius = 0.5005 * (settings.separationDistance + 2 * magnitude(extent) * 2 ** -21);
  const pitch = Math.max(1, 2 * worldRadius * Math.max(...inverseNorms));
  const radius = inverseNorms.map(norm => worldRadius * norm + 0.002);
  const footprint = (first: Point, second: Point): number[] => {
    const minColumn = Math.max(0, Math.floor((Math.min(first[0], second[0]) - radius[0]) / pitch));
    const minRow = Math.max(0, Math.floor((Math.min(first[1], second[1]) - radius[1]) / pitch));
    const maxColumn = Math.min(
      width - 1,
      Math.floor((Math.max(first[0], second[0]) + radius[0]) / pitch)
    );
    const maxRow = Math.min(
      height - 1,
      Math.floor((Math.max(first[1], second[1]) + radius[1]) / pitch)
    );
    return Array.from(
      {length: (maxColumn - minColumn + 1) * (maxRow - minRow + 1)},
      (_, offset) => {
        const columns = maxColumn - minColumn + 1;
        return (minRow + Math.floor(offset / columns)) * width + minColumn + (offset % columns);
      }
    );
  };
  const reserved = [new Set<number>(), new Set<number>()];
  const streets: {id: number; points: Point[]; seedOffset: number}[] = [];
  for (const {id, points, seedOffset} of candidates.sort(
    (first, second) => second.priority - first.priority
  )) {
    const occupied = reserved[id % 2];
    const segments = points.slice(1).map((point, index) => footprint(points[index], point));
    const isFree = (cells: number[]) => cells.every(cell => !occupied.has(cell));
    if (!isFree(footprint(points[seedOffset], points[seedOffset]))) continue;
    let first = seedOffset;
    let end = seedOffset;
    while (first > 0 && isFree(segments[first - 1])) first--;
    while (end < segments.length && isFree(segments[end])) end++;
    if (first === end) continue;
    for (const cells of segments.slice(first, end)) for (const cell of cells) occupied.add(cell);
    streets.push({
      id,
      points: points.slice(first, end + 1).map(toWorld),
      seedOffset: seedOffset - first
    });
  }
  streets.sort((first, second) => first.id - second.id);
  return {
    streets,
    eigenvectors: tensors.map(
      tensor => tensor && [getDirection(tensor, 0), getDirection(tensor, 1)]
    ),
    candidateCount: candidates.length
  };
}
