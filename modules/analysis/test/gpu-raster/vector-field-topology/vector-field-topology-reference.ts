// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  getRasterGridGeoreference,
  getRasterGroundCellSize,
  type GPURasterCellSizeMode
} from '../../../src/analysis-core/contracts/raster-grid';

type Vector = readonly [number, number];
type Matrix = readonly [Vector, Vector];
type Corners = readonly [Vector, Vector, Vector, Vector];

export const CLASS = {source: 1, sink: 2, saddle: 3, centre: 4, spiralSource: 5, spiralSink: 6};

export function grid(
  width: number,
  height: number,
  affine: GPURasterMetadata['affine'] = [1, 0, 0, 0, 1, 0],
  pixelInterpretation: GPURasterMetadata['pixelInterpretation'] = 'point'
): GPURasterMetadata {
  return {width, height, affine, pixelInterpretation};
}

function world(metadata: GPURasterMetadata, column: number, row: number): Vector {
  const [columnX, rowX, originX, columnY, rowY, originY] = metadata.affine;
  const offset = metadata.pixelInterpretation === 'area' ? 0.5 : 0;
  return [
    originX + (column + offset) * columnX + (row + offset) * rowX,
    originY + (column + offset) * columnY + (row + offset) * rowY
  ];
}

export function sampleField(
  metadata: GPURasterMetadata,
  velocity: (positionX: number, positionY: number) => Vector
) {
  const {width, height} = metadata;
  const u = new Float32Array(width * height);
  const v = new Float32Array(width * height);
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const index = row * width + column;
      const [velocityU, velocityV] = velocity(...world(metadata, column, row));
      u[index] = velocityU;
      v[index] = velocityV;
    }
  }
  return {u, v};
}

export type Field = ReturnType<typeof sampleField> & {
  validityU?: Uint32Array;
  validityV?: Uint32Array;
};

const difference = (end: Vector, start: Vector): Vector => [end[0] - start[0], end[1] - start[1]];

function interpolate(first: Vector, second: Vector, fraction: number): Vector {
  return [
    first[0] + (second[0] - first[0]) * fraction,
    first[1] + (second[1] - first[1]) * fraction
  ];
}

function transformJacobian(
  metadata: GPURasterMetadata,
  mode: GPURasterCellSizeMode,
  row: number,
  columnDerivative: Vector,
  rowDerivative: Vector
): Matrix {
  const [columnX, rowX, , columnY, rowY] = metadata.affine;
  const georeference = getRasterGridGeoreference(metadata);
  const [width, height] = getRasterGroundCellSize(mode, georeference, row + 0.5, metadata.height);
  const [cellX, cellY] = georeference.cellSize;
  const xScale = width / cellX;
  const yScale = height / cellY;
  const determinant = columnX * rowY - rowX * columnY;
  const getVelocityGradient = (component: number): Vector => [
    (columnDerivative[component] * rowY - rowDerivative[component] * columnY) /
      (determinant * xScale),
    (rowDerivative[component] * columnX - columnDerivative[component] * rowX) /
      (determinant * yScale)
  ];
  return [getVelocityGradient(0), getVelocityGradient(1)];
}

export function diagnosticsFromJacobian(jacobian: Matrix) {
  const [[uEast, uNorth], [vEast, vNorth]] = jacobian;
  const vorticity = vEast - uNorth;
  const divergence = uEast + vNorth;
  const offDiagonalProduct = uNorth * vEast;
  const quarterDiscriminant = ((uEast - vNorth) / 2) ** 2 + offDiagonalProduct;
  const okuboWeiss = 4 * quarterDiscriminant;
  const qCriterion = -0.5 * (uEast ** 2 + vNorth ** 2) - offDiagonalProduct;
  const swirlingStrength = Math.sqrt(Math.max(0, -quarterDiscriminant));
  return {metrics: [vorticity, divergence, okuboWeiss, qCriterion], swirlingStrength};
}

function classify(jacobian: Matrix, tolerance: number) {
  const maximum = Math.max(...jacobian.flat().map(Math.abs));
  const [[uEast, uNorth], [vEast, vNorth]] = jacobian;
  const trace = uEast + vNorth;
  const determinant = uEast * vNorth - uNorth * vEast;
  if (Math.abs(determinant) <= tolerance * maximum ** 2) return 0;
  if (determinant < 0) return CLASS.saddle;
  if (trace ** 2 < 4 * determinant) {
    if (Math.abs(trace) <= tolerance * maximum) return CLASS.centre;
    return trace > 0 ? CLASS.spiralSource : CLASS.spiralSink;
  }
  return trace > 0 ? CLASS.source : CLASS.sink;
}

function findBilinearZeros(corners: Corners) {
  const [lowerLeft, lowerRight, upperLeft, upperRight] = corners;
  // Eliminate the column instead of the row and evaluate the resultant at -1, 0, 1.
  const rowResultant = (row: number) => {
    const left = interpolate(lowerLeft, upperLeft, row);
    const right = interpolate(lowerRight, upperRight, row);
    return left[0] * right[1] - right[0] * left[1];
  };
  const negative = rowResultant(-1);
  const constant = rowResultant(0);
  const positive = rowResultant(1);
  const quadratic = (positive + negative) / 2 - constant;
  const linear = (positive - negative) / 2;
  const candidates: number[] = [];
  const epsilon = 1e-11;
  const scale = Math.max(Math.abs(quadratic), Math.abs(linear), Math.abs(constant));
  if (scale === 0) return {positions: [], singular: true};
  if (Math.abs(quadratic) <= epsilon * scale) {
    if (Math.abs(linear) > epsilon * scale) candidates.push(-constant / linear);
  } else {
    const discriminant = linear ** 2 - 4 * quadratic * constant;
    if (discriminant >= 0) {
      const radical = Math.sqrt(discriminant);
      candidates.push((-linear + radical) / (2 * quadratic));
      if (radical !== 0) candidates.push((-linear - radical) / (2 * quadratic));
    }
  }
  const positions: Vector[] = [];
  let singular = false;
  for (const row of candidates) {
    if (row < -epsilon || row > 1 + epsilon) continue;
    const left = interpolate(lowerLeft, upperLeft, row);
    const right = interpolate(lowerRight, upperRight, row);
    const delta = difference(right, left);
    const component = Math.abs(delta[0]) > Math.abs(delta[1]) ? 0 : 1;
    if (delta[component] === 0) {
      singular ||= left.every(value => Math.abs(value) <= epsilon);
      continue;
    }
    const column = -left[component] / delta[component];
    if (column < -epsilon || column > 1 + epsilon) continue;
    if (interpolate(left, right, column).some(value => Math.abs(value) > epsilon)) continue;
    const snapBoundary = (coordinate: number) =>
      coordinate <= epsilon ? 0 : coordinate >= 1 - epsilon ? 1 : coordinate;
    positions.push([snapBoundary(column), snapBoundary(row)]);
  }
  positions.sort((first, second) => first[0] - second[0] || first[1] - second[1]);
  return {positions, singular};
}

function cellDerivatives(corners: Corners, [column, row]: Vector): Matrix {
  const [lowerLeft, lowerRight, upperLeft, upperRight] = corners;
  return [
    interpolate(difference(lowerRight, lowerLeft), difference(upperRight, upperLeft), row),
    interpolate(difference(upperLeft, lowerLeft), difference(upperRight, lowerRight), column)
  ];
}

export function evaluateTopology(
  metadata: GPURasterMetadata,
  field: Field,
  mode: GPURasterCellSizeMode = 'uniform',
  tolerance = 1e-6
) {
  const {width, height} = metadata;
  const read = (column: number, row: number): Vector => {
    const index = row * width + column;
    if (field.validityU?.[index] === 0 || field.validityV?.[index] === 0) return [NaN, NaN];
    return [field.u[index], field.v[index]];
  };
  const metrics = [];
  const swirlingStrength = [];
  const validity = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const left = Math.max(0, column - 1);
      const right = Math.min(width - 1, column + 1);
      const firstRow = Math.max(0, row - 1);
      const lastRow = Math.min(height - 1, row + 1);
      const samples = [
        read(column, row),
        read(left, row),
        read(right, row),
        read(column, firstRow),
        read(column, lastRow)
      ];
      if (!samples.flat().every(Number.isFinite)) {
        metrics.push(NaN, NaN, NaN, NaN);
        swirlingStrength.push(NaN);
        validity.push(0);
        continue;
      }
      const columnDifference = difference(samples[2], samples[1]);
      const rowDifference = difference(samples[4], samples[3]);
      const jacobian = transformJacobian(
        metadata,
        mode,
        row,
        [columnDifference[0] / (right - left), columnDifference[1] / (right - left)],
        [rowDifference[0] / (lastRow - firstRow), rowDifference[1] / (lastRow - firstRow)]
      );
      const result = diagnosticsFromJacobian(jacobian);
      metrics.push(...result.metrics);
      swirlingStrength.push(result.swirlingStrength);
      validity.push(1);
    }
  }
  const roots: {id: number; position: Vector; pointClass: number}[] = [];
  const readCell = (column: number, row: number): Corners => [
    read(column, row),
    read(column + 1, row),
    read(column, row + 1),
    read(column + 1, row + 1)
  ];
  const getBoundaryCells = (
    column: number,
    row: number,
    columnFraction: number,
    rowFraction: number
  ) => {
    const cells: {column: number; row: number; corners: Corners}[] = [];
    const firstRow = Math.max(0, row - Number(rowFraction === 0));
    const lastRow = Math.min(height - 2, row + Number(rowFraction === 1));
    const firstColumn = Math.max(0, column - Number(columnFraction === 0));
    const lastColumn = Math.min(width - 2, column + Number(columnFraction === 1));
    for (let incidentRow = firstRow; incidentRow <= lastRow; incidentRow++) {
      for (let incidentColumn = firstColumn; incidentColumn <= lastColumn; incidentColumn++) {
        const corners = readCell(incidentColumn, incidentRow);
        if (corners.flat().every(Number.isFinite))
          cells.push({column: incidentColumn, row: incidentRow, corners});
      }
    }
    return cells;
  };
  let unresolvedCount = 0;
  for (let row = 0; row < height - 1; row++) {
    for (let column = 0; column < width - 1; column++) {
      const corners = readCell(column, row);
      if (!corners.flat().every(Number.isFinite)) continue;
      if (
        [0, 1].some(component => {
          const values = corners.map(corner => corner[component]);
          return values.every(value => value > 0) || values.every(value => value < 0);
        })
      )
        continue;
      const zeros = findBilinearZeros(corners);
      let unresolved = zeros.singular;
      for (const [columnFraction, rowFraction] of zeros.positions) {
        const location: Vector = [column + columnFraction, row + rowFraction];
        const [columnDerivative, rowDerivative] = cellDerivatives(corners, [
          columnFraction,
          rowFraction
        ]);
        const pointClass = classify(
          transformJacobian(metadata, mode, location[1], columnDerivative, rowDerivative),
          tolerance
        );
        if (
          columnFraction === 0 ||
          columnFraction === 1 ||
          rowFraction === 0 ||
          rowFraction === 1
        ) {
          const incident = getBoundaryCells(column, row, columnFraction, rowFraction);
          if (incident[0].column !== column || incident[0].row !== row) continue;
          const incompatibleIncident = incident.some(other => {
            const derivatives = cellDerivatives(other.corners, [
              location[0] - other.column,
              location[1] - other.row
            ]);
            const [[uColumn, vColumn], [uRow, vRow]] = derivatives;
            const product = uColumn * vRow;
            const cross = uRow * vColumn;
            if (Math.abs(product - cross) <= 1e-11 * (Math.abs(product) + Math.abs(cross))) {
              return true;
            }
            return (
              classify(
                transformJacobian(metadata, mode, location[1], ...derivatives),
                tolerance
              ) !== pointClass
            );
          });
          if (incompatibleIncident) {
            unresolved = true;
            continue;
          }
        }
        if (pointClass === 0) unresolved = true;
        else
          roots.push({
            id: row * (width - 1) + column,
            position: world(metadata, ...location),
            pointClass
          });
      }
      unresolvedCount += Number(unresolved);
    }
  }
  return {metrics, swirlingStrength, validity, roots, unresolvedCount};
}

export function lambOseen(positionX: number, positionY: number): Vector {
  const radiusSquared = positionX ** 2 + positionY ** 2;
  const angularSpeed = radiusSquared === 0 ? 1 : -Math.expm1(-radiusSquared) / radiusSquared;
  return [-positionY * angularSpeed, positionX * angularSpeed];
}

export function doubleGyre(positionX: number, positionY: number): Vector {
  return [
    -Math.PI * Math.sin(Math.PI * positionX) * Math.cos(Math.PI * positionY),
    Math.PI * Math.cos(Math.PI * positionX) * Math.sin(Math.PI * positionY)
  ];
}

/** Two simple roots with nearly coincident columns and well-separated rows. */
export function closeColumnPair(positionX: number, positionY: number): Vector {
  const centeredX = positionX - 0.5;
  const centeredY = positionY - 0.5;
  const epsilon = 2 ** -10;
  const velocityU = centeredX * centeredY - epsilon / 16;
  return [velocityU, velocityU + (centeredX - epsilon * centeredY) / 16];
}

/** An exact float32 corner fixture whose column resultant loses the discriminant sign. */
export function cancelledResultantPair(positionX: number, positionY: number): Vector {
  const centeredX = positionX - 5 / 8;
  const centeredY = positionY - 1 / 2;
  const velocityU = centeredX * centeredY - 1 / 4096;
  return [velocityU, velocityU + (centeredX - centeredY / 256) / 8192];
}

export function foldedBoundaryRoot(positionX: number, positionY: number): Vector {
  return [Math.abs(positionX - 1), positionY - 0.5];
}

export function cancelledVortex(positionX: number, positionY: number): Vector {
  return [8192 * positionX + 5 * positionY, -13421773 * positionX - 8192 * positionY];
}

/** Reflecting the field moves the continuum to the other side of the shared edge. */
export function boundaryContinuum(metadata: GPURasterMetadata, reflected: boolean): Field {
  return sampleField(metadata, (positionX, positionY) => [
    Math.min((reflected ? 2 - positionX : positionX) - 1, 0),
    positionY - 0.5
  ]);
}

/** Roots in cells 254 and 255, then two in cell 256, the first cell of a second scan block. */
export function scanBoundaryField(metadata: GPURasterMetadata, twoLastCellRoots: boolean): Field {
  return sampleField(metadata, (positionX, positionY) => {
    if (positionX <= 254) return [positionY - 1, -3 / 16];
    if (positionX === 255) return [positionY, 3 / 16];
    const fraction = positionX - 256;
    return [fraction + positionY - 1, (twoLastCellRoots ? fraction * positionY : 0) - 3 / 16];
  });
}
