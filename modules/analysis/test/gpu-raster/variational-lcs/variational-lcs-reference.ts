// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {GPUVariationalHyperbolicLCSSettings} from '../../../src/raster-analysis/variational-lcs/index';

type Point = readonly [number, number];

export type LCSFixture = {
  grid: GPURasterMetadata;
  endpoints: Float32Array;
  validity: Uint32Array;
  seeds: Float32Array;
  settings: GPUVariationalHyperbolicLCSSettings;
  maximumIterations: number;
};

type Cell = {
  smaller: number;
  larger: number;
  tangent?: Point;
  derivatives?: readonly [number, number, number, number, number];
};

const dot = (first: Point, second: Point) => first[0] * second[0] + first[1] * second[1];
const align = (direction: Point, previous: Point): Point =>
  dot(direction, previous) < 0 ? [-direction[0], -direction[1]] : direction;

function getFrame(grid: GPURasterMetadata, localOrigin: Point = [0, 0]) {
  const [columnX, rowX, originX, columnY, rowY, originY] = grid.affine;
  const determinant = columnX * rowY - rowX * columnY;
  const shift = grid.pixelInterpretation === 'area' ? 0.5 : 0;
  const toWorld = ([column, row]: Point): Point => [
    originX - localOrigin[0] + columnX * (column + shift) + rowX * (row + shift),
    originY - localOrigin[1] + columnY * (column + shift) + rowY * (row + shift)
  ];
  const inverse = ([x, y]: Point): Point => [
    (rowY * x - rowX * y) / determinant,
    (columnX * y - columnY * x) / determinant
  ];
  const origin = toWorld([0, 0]);
  return {
    toWorld,
    inverse,
    toPixel: ([x, y]: Point) => inverse([x - origin[0], y - origin[1]])
  };
}

/** Binary64 oracle using a trigonometric eigendecomposition and global-plane integration. */
export function computeLCSReference(
  fixture: LCSFixture,
  lineCapacity = Infinity,
  vertexCapacity = Infinity
) {
  const {grid, validity, endpoints, seeds, settings, maximumIterations} = fixture;
  const {width, height} = grid;
  const {inverse, toPixel} = getFrame(grid, settings.localOrigin);
  const inverseX = inverse([1, 0]);
  const inverseY = inverse([0, 1]);
  const gap = settings.relativeEigenvalueGap ?? 1e-5;
  const gradientTolerance = settings.normalGradientTolerance ?? 1e-4;
  const curvatureTolerance = settings.minimumNormalCurvature ?? 0;
  const cells: Cell[] = Array.from({length: width * height}, () => ({smaller: NaN, larger: NaN}));

  for (let row = 1; row < height - 1; row++) {
    for (let column = 1; column < width - 1; column++) {
      const cell = row * width + column;
      const stencil = [cell, cell - 1, cell + 1, cell - width, cell + width];
      if (
        !stencil.every(
          index =>
            validity[index] !== 0 &&
            Number.isFinite(endpoints[2 * index]) &&
            Number.isFinite(endpoints[2 * index + 1])
        )
      )
        continue;
      const derivative = (component: number, pixelDirection: Point) =>
        dot(
          [
            (endpoints[2 * (cell + 1) + component] - endpoints[2 * (cell - 1) + component]) / 2,
            (endpoints[2 * (cell + width) + component] -
              endpoints[2 * (cell - width) + component]) /
              2
          ],
          pixelDirection
        );
      const columnDerivative: Point = [derivative(0, inverseX), derivative(1, inverseX)];
      const rowDerivative: Point = [derivative(0, inverseY), derivative(1, inverseY)];
      const first = dot(columnDerivative, columnDerivative);
      const second = dot(rowDerivative, rowDerivative);
      const coupling = dot(columnDerivative, rowDerivative);
      const separation = Math.hypot(first - second, 2 * coupling);
      const larger = (first + second + separation) / 2;
      // The product of the singular values is the absolute Jacobian determinant. Dividing
      // before squaring preserves the smaller eigenvalue when the trace has lost its bits.
      const jacobianDeterminant =
        columnDerivative[0] * rowDerivative[1] - columnDerivative[1] * rowDerivative[0];
      const smaller =
        larger > 0 ? Math.min(larger, (jacobianDeterminant / Math.sqrt(larger)) ** 2) : 0;
      const angle = Math.atan2(2 * coupling, first - second) / 2;
      cells[cell] = {
        smaller,
        larger,
        tangent: separation > gap * larger ? [-Math.sin(angle), Math.cos(angle)] : undefined
      };
    }
  }

  const conditionMask = new Uint32Array(cells.length);
  const conditionValidity = new Uint32Array(cells.length);
  function qualifies(cell: Cell) {
    if (
      !(cell.smaller > 0 && cell.larger > 1 && cell.larger - cell.smaller > gap * cell.larger) ||
      !cell.tangent ||
      !cell.derivatives
    )
      return false;
    const [columnGradient, rowGradient, columnCurvature, mixed, rowCurvature] = cell.derivatives;
    const [normalColumn, normalRow] = inverse([-cell.tangent[1], cell.tangent[0]]);
    return (
      Math.abs(normalColumn * columnGradient + normalRow * rowGradient) <= gradientTolerance &&
      normalColumn ** 2 * columnCurvature +
        2 * normalColumn * normalRow * mixed +
        normalRow ** 2 * rowCurvature <
        -curvatureTolerance
    );
  }
  for (let row = 2; row < height - 2; row++) {
    for (let column = 2; column < width - 2; column++) {
      const index = row * width + column;
      const box = [-width, 0, width].flatMap(rowOffset =>
        [-1, 0, 1].map(columnOffset => cells[index + rowOffset + columnOffset].larger)
      );
      if (!box.every(Number.isFinite)) continue;
      const [upperLeft, above, upperRight, left, center, right, lowerLeft, below, lowerRight] = box;
      cells[index].derivatives = [
        (right - left) / 2,
        (below - above) / 2,
        right + left - 2 * center,
        (lowerRight - lowerLeft - upperRight + upperLeft) / 4,
        below + above - 2 * center
      ];
      conditionValidity[index] = 1;
      conditionMask[index] = Number(qualifies(cells[index]));
    }
  }

  function getTangent(position: Point, previous: Point = [0, 0]): Point | undefined {
    const [column, row] = toPixel(position);
    // Account for binary64 roundoff exactly on the analytic fixture's boundary.
    const edgeTolerance = 1e-12;
    if (
      !Number.isFinite(column) ||
      !Number.isFinite(row) ||
      column < 2 - edgeTolerance ||
      column > width - 3 + edgeTolerance ||
      row < 2 - edgeTolerance ||
      row > height - 3 + edgeTolerance
    )
      return undefined;
    const lowerColumn = Math.floor(Math.max(column, 2));
    const lowerRow = Math.floor(Math.max(row, 2));
    const weighted = [0, 1]
      .flatMap(rowOffset =>
        [0, 1].map(columnOffset => ({
          cell: cells[(lowerRow + rowOffset) * width + lowerColumn + columnOffset],
          weight:
            (1 - Math.abs(column - lowerColumn - columnOffset)) *
            (1 - Math.abs(row - lowerRow - rowOffset))
        }))
      )
      .filter(({weight}) => weight > edgeTolerance);
    const referenceDirection = weighted[0]?.cell.tangent;
    if (
      !referenceDirection ||
      weighted.some(
        ({cell}) =>
          !cell.tangent ||
          !(cell.smaller > 0) ||
          !cell.derivatives ||
          Math.abs(dot(cell.tangent, referenceDirection)) <= Math.SQRT1_2
      )
    ) {
      return undefined;
    }
    const interpolate = (getValue: (cell: Cell) => number) =>
      weighted.reduce((total, {cell, weight}) => total + weight * getValue(cell), 0);
    const x = interpolate(cell => align(cell.tangent!, referenceDirection)[0]);
    const y = interpolate(cell => align(cell.tangent!, referenceDirection)[1]);
    const length = Math.hypot(x, y);
    if (!(length > 1e-6)) return undefined;
    const tangent = align([x / length, y / length], previous);
    const sample: Cell = {
      larger: interpolate(cell => cell.larger),
      smaller: interpolate(cell => cell.smaller),
      tangent,
      derivatives: [
        interpolate(cell => cell.derivatives![0]),
        interpolate(cell => cell.derivatives![1]),
        interpolate(cell => cell.derivatives![2]),
        interpolate(cell => cell.derivatives![3]),
        interpolate(cell => cell.derivatives![4])
      ]
    };
    return qualifies(sample) ? tangent : undefined;
  }

  let iterationCount = 0;
  let iterationLimitReached = 0;
  let unresolvedCount = 0;
  function integrate(seed: Point, firstDirection: Point) {
    const points: Point[] = [];
    let unresolved = false;
    let position = seed;
    let direction = firstDirection;
    while (true) {
      const midpointDirection = getTangent(
        [
          position[0] + (settings.stepLength / 2) * direction[0],
          position[1] + (settings.stepLength / 2) * direction[1]
        ],
        direction
      );
      if (!midpointDirection) break;
      const next: Point = [
        position[0] + settings.stepLength * midpointDirection[0],
        position[1] + settings.stepLength * midpointDirection[1]
      ];
      const nextDirection = getTangent(next, midpointDirection);
      if (!nextDirection) break;
      // The integration is binary64. Publication still requires two distinct float32 vertices.
      if (
        Math.fround(next[0]) === Math.fround(position[0]) &&
        Math.fround(next[1]) === Math.fround(position[1])
      ) {
        unresolved = true;
        break;
      }
      if (points.length === maximumIterations) {
        iterationLimitReached = 1;
        break;
      }
      points.push(next);
      position = next;
      direction = nextDirection;
    }
    iterationCount = Math.max(iterationCount, points.length);
    return {points, unresolved};
  }

  const candidates: {seedRow: number; points: Point[]}[] = [];
  for (let offset = 0; offset < seeds.length; offset += 2) {
    const seed: Point = [seeds[offset], seeds[offset + 1]];
    const direction = getTangent(seed);
    if (!direction) continue;
    const backward = integrate(seed, [-direction[0], -direction[1]]);
    const forward = integrate(seed, direction);
    unresolvedCount += Number(backward.unresolved || forward.unresolved);
    if (backward.points.length + forward.points.length > 0) {
      candidates.push({
        seedRow: offset / 2,
        points: [...backward.points.reverse(), seed, ...forward.points]
      });
    }
  }
  const requiredVertexCount = candidates.reduce(
    (sum, candidate) => sum + candidate.points.length,
    0
  );
  const lines: typeof candidates = [];
  const offsets = [0];
  for (const candidate of candidates) {
    const nextEnd = offsets[offsets.length - 1] + candidate.points.length;
    if (lines.length === lineCapacity || nextEnd > vertexCapacity) break;
    lines.push(candidate);
    offsets.push(nextEnd);
  }
  return {
    cells,
    conditionMask,
    conditionValidity,
    lines,
    offsets,
    status: {
      count: lines.length,
      requiredCount: candidates.length,
      overflow: Number(lines.length < candidates.length),
      vertexCount: offsets[offsets.length - 1],
      requiredVertexCount,
      iterationCount,
      iterationLimitReached,
      converged: Number(iterationLimitReached === 0 && unresolvedCount === 0),
      unresolvedCount,
      complete: Number(
        lines.length === candidates.length && iterationLimitReached === 0 && unresolvedCount === 0
      ),
      approximation: 1,
      validity: 1
    }
  };
}

export function makeLCSFixture(
  kind:
    | 'ridge'
    | 'sheared'
    | 'valley'
    | 'uniform'
    | 'contracting'
    | 'turning'
    | 'tangential-gradient' = 'ridge'
): LCSFixture {
  const sheared = kind === 'sheared';
  const grid: GPURasterMetadata = {
    width: 9,
    height: 9,
    affine: sheared ? [1, 1, -8, 1, -2, 4] : [1, 0, -4.5, 0, -1, 4.5],
    pixelInterpretation: sheared ? 'point' : 'area'
  };
  const {toWorld} = getFrame(grid);
  const endpoints = new Float32Array(2 * grid.width * grid.height);
  for (let cell = 0; cell < grid.width * grid.height; cell++) {
    const [x, y] = toWorld([cell % grid.width, Math.floor(cell / grid.width)]);
    const cubic = kind === 'valley' ? 1 / 32 : sheared ? -1 / 256 : -1 / 32;
    const bend = kind === 'turning' ? y ** 2 / 64 : 0;
    const tangentialChange = kind === 'tangential-gradient' ? y / 8 : 0;
    if (kind === 'uniform') {
      endpoints.set([2 * x, 2 * y], 2 * cell);
    } else if (kind === 'contracting') {
      endpoints.set([0.875 * x - x ** 3 / 128, y / 2], 2 * cell);
    } else {
      endpoints.set([(3 + tangentialChange) * x + cubic * x ** 3 + bend, y / 2], 2 * cell);
    }
  }
  return {
    grid,
    endpoints,
    validity: new Uint32Array(grid.width * grid.height).fill(1),
    seeds:
      kind === 'turning'
        ? Float32Array.of(0, 0, 0, -0.25)
        : Float32Array.of(0, 0, 1, 0, 0, 1.5, 0, NaN, 8, 8),
    settings: {
      stepLength: sheared ? 0.25 : 0.5,
      minimumNormalCurvature: sheared ? 0.11 : 0,
      normalGradientTolerance: kind === 'turning' ? 0.15 : 1e-4
    },
    maximumIterations: 2
  };
}

function makeEndpointFixture(
  grid: GPURasterMetadata,
  evaluate: (x: number, y: number) => Point,
  seeds: Float32Array,
  settings: GPUVariationalHyperbolicLCSSettings = {stepLength: 0.5}
): LCSFixture {
  const cellCount = grid.width * grid.height;
  const endpoints = new Float32Array(2 * cellCount);
  const {toWorld} = getFrame(grid);
  for (let cell = 0; cell < cellCount; cell++) {
    endpoints.set(
      evaluate(...toWorld([cell % grid.width, Math.floor(cell / grid.width)])),
      2 * cell
    );
  }
  return {
    grid,
    endpoints,
    validity: new Uint32Array(cellCount).fill(1),
    seeds,
    settings,
    maximumIterations: 2
  };
}

export function makeLCSSingularFixture(): LCSFixture {
  const fixture = makeLCSFixture();
  for (let offset = 1; offset < fixture.endpoints.length; offset += 2)
    fixture.endpoints[offset] = 0;
  return fixture;
}

export function makeLCSAxisExchangeFixture(): LCSFixture {
  return makeEndpointFixture(
    {width: 10, height: 9, affine: [1, 0, -4.5, 0, 1, -4], pixelInterpretation: 'point'},
    (x, y) => [2 * x + Math.cos((2 * Math.PI * x) / 3) / 8, 2 * y],
    Float32Array.of(0, 0),
    {stepLength: 0.5, normalGradientTolerance: 0.1}
  );
}

export function makeLCSBoundaryFixture(): LCSFixture {
  return makeEndpointFixture(
    {width: 6, height: 9, affine: [7, 0, -21, 0, 1, -4], pixelInterpretation: 'point'},
    (x, y) => [3 * x - (7 * (x / 7) ** 3) / 32, y / 2],
    Float32Array.of(0, 0, 0.25, 0)
  );
}

export function makeLCSTinyStepFixture(centerY = 0): LCSFixture {
  return makeEndpointFixture(
    {width: 9, height: 9, affine: [1, 0, -4, 0, 1, centerY - 4], pixelInterpretation: 'point'},
    (x, y) => [3 * x - x ** 3 / 32, (y - centerY) / 2],
    Float32Array.of(0, centerY),
    {stepLength: 1e-8}
  );
}

export function makeLCSDiagonalFixture(horizontalStretch: number): LCSFixture {
  return makeEndpointFixture(
    {width: 9, height: 9, affine: [1, 0, -4, 0, 1, -4], pixelInterpretation: 'point'},
    (x, y) => [horizontalStretch * x, y],
    Float32Array.of(0, 0)
  );
}
