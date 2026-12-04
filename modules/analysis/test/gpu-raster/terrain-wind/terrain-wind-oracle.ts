// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export type TerrainWindOracleGrid = {
  width: number;
  height: number;
  columnStep: readonly [number, number];
  rowStep: readonly [number, number];
};

/** Dense, binary64 projection using the signed incidence matrix of the periodic face graph. */
export function solveTerrainWindOnCPU(
  grid: TerrainWindOracleGrid,
  elevation: ArrayLike<number>,
  velocity: ArrayLike<number>,
  upperSurface: number
) {
  const {width, height, columnStep, rowStep} = grid;
  const cellCount = width * height;
  const columnSpacing = Math.hypot(...columnStep);
  const rowSpacing = Math.hypot(...rowStep);
  const columnDirection = columnStep.map(component => component / columnSpacing);
  const rowDirection = rowStep.map(component => component / rowSpacing);
  // Pin the last cell's multiplier to zero. The dropped divergence equation is the sum of
  // the others with opposite sign, since each face has one outgoing and one incoming endpoint.
  const pinnedCell = cellCount - 1;
  const laplacian = Array.from({length: pinnedCell}, () => new Float64Array(pinnedCell));
  const divergence = new Float64Array(pinnedCell);
  const depth = Float64Array.from(elevation, value => upperSurface - value);
  const centeredFlux = new Float64Array(cellCount * 2);
  const faces: {
    from: number;
    to: number;
    axis: number;
    inverseSpacing: number;
    initial: number;
  }[] = [];
  for (let row = 0; row < height; row++) {
    for (let column = 0; column < width; column++) {
      const from = row * width + column;
      for (const [axis, to, direction, spacing] of [
        [0, row * width + ((column + 1) % width), columnDirection, columnSpacing],
        [1, ((row + 1) % height) * width + column, rowDirection, rowSpacing]
      ] as const) {
        const initial =
          (depth[from] *
            (velocity[from * 2] * direction[0] + velocity[from * 2 + 1] * direction[1]) +
            depth[to] * (velocity[to * 2] * direction[0] + velocity[to * 2 + 1] * direction[1])) /
          2;
        const inverseSpacing = 1 / spacing;
        const incidence = [
          [from, inverseSpacing],
          [to, -inverseSpacing]
        ] as const;
        for (const [equation, coefficient] of incidence) {
          if (equation === pinnedCell) continue;
          divergence[equation] += coefficient * initial;
          for (const [unknown, weight] of incidence) {
            if (unknown !== pinnedCell) laplacian[equation][unknown] += coefficient * weight;
          }
        }
        faces.push({from, to, axis, inverseSpacing, initial});
      }
    }
  }
  const multipliers = solvePinnedSystem(laplacian, divergence);
  const faceDischargeX = new Float64Array((width + 1) * height);
  const faceDischargeY = new Float64Array(width * (height + 1));
  const initialFluxSum = [0, 0];
  for (const {from, to, axis, inverseSpacing, initial} of faces) {
    const difference = (multipliers[from] ?? 0) - (multipliers[to] ?? 0);
    const dischargePerMetre = initial - difference * inverseSpacing;
    initialFluxSum[axis] += initial;
    centeredFlux[from * 2 + axis] += dischargePerMetre / 2;
    centeredFlux[to * 2 + axis] += dischargePerMetre / 2;
    const row = Math.floor(from / width);
    const column = from % width;
    if (axis === 0) {
      const discharge = dischargePerMetre * rowSpacing;
      faceDischargeX[row * (width + 1) + column + 1] = discharge;
      if (column === width - 1) faceDischargeX[row * (width + 1)] = discharge;
    } else {
      const discharge = dischargePerMetre * columnSpacing;
      faceDischargeY[(row + 1) * width + column] = discharge;
      if (row === height - 1) faceDischargeY[column] = discharge;
    }
  }
  const adjustedVelocity = Float64Array.from(centeredFlux, (_, component) => {
    const cell = Math.floor(component / 2);
    const axis = component % 2;
    return (
      (centeredFlux[cell * 2] * columnDirection[axis] +
        centeredFlux[cell * 2 + 1] * rowDirection[axis]) /
      depth[cell]
    );
  });
  return {faceDischargeX, faceDischargeY, depth, velocity: adjustedVelocity, initialFluxSum};
}

/** The gauge-fixed graph Laplacian is symmetric positive definite, so pivots are positive. */
function solvePinnedSystem(matrix: Float64Array[], rightHandSide: Float64Array): Float64Array {
  const count = rightHandSide.length;
  for (let pivot = 0; pivot < count; pivot++) {
    for (let row = pivot + 1; row < count; row++) {
      const scale = matrix[row][pivot] / matrix[pivot][pivot];
      for (let column = pivot + 1; column < count; column++) {
        matrix[row][column] -= scale * matrix[pivot][column];
      }
      rightHandSide[row] -= scale * rightHandSide[pivot];
    }
  }
  const result = new Float64Array(count);
  for (let row = count - 1; row >= 0; row--) {
    let remaining = rightHandSide[row];
    for (let column = row + 1; column < count; column++) {
      remaining -= matrix[row][column] * result[column];
    }
    result[row] = remaining / matrix[row][row];
  }
  return result;
}

/** Both components add a forward gradient to a constant face flux on a 4×4 grid. */
export function makeTerrainWindManufacturedInput() {
  const grid: TerrainWindOracleGrid = {width: 4, height: 4, columnStep: [2, 0], rowStep: [0, 3]};
  const upperSurface = 16;
  const depth = Float32Array.from({length: 16}, (_, index) => 2 ** (index % 4));
  const elevation = depth.map(value => upperSurface - value);
  const columnPerturbation = [2, 0, -2, 0];
  const rowPerturbation = [0, 2, 0, -2];
  const velocity = new Float32Array(32);
  for (let index = 0; index < depth.length; index++) {
    velocity[index * 2] = (8 + columnPerturbation[index % 4]) / depth[index];
    velocity[index * 2 + 1] = (-4 + rowPerturbation[Math.floor(index / 4)]) / depth[index];
  }
  return {grid, elevation, depth, velocity, upperSurface};
}

/** Pure gradient with potential components [0, ±2^-12] by column and [±16384, 0] by row. */
export function makeAnisotropicTerrainWindInput() {
  const grid: TerrainWindOracleGrid = {
    width: 4,
    height: 4,
    columnStep: [1, 0],
    rowStep: [0, 1024]
  };
  const columnWind = [2 ** -11, 0, -(2 ** -11), 0];
  const rowWind = [0, 32, 0, -32];
  const elevation = new Float32Array(16);
  const velocity = new Float32Array(32);
  for (let index = 0; index < elevation.length; index++) {
    velocity[index * 2] = columnWind[index % 4];
    velocity[index * 2 + 1] = rowWind[Math.floor(index / 4)];
  }
  return {grid, elevation, velocity, upperSurface: 1};
}
