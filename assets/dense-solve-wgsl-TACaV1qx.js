import{u as e}from"./wgsl-kernel-nodes-fscJqtt3.js";var t=`
const DENSE_SOLVE_OK: u32 = 0u;
const DENSE_SOLVE_NONFINITE: u32 = 1u;
const DENSE_SOLVE_SINGULAR: u32 = 2u;
const DENSE_SOLVE_ILL_CONDITIONED: u32 = 3u;
const DENSE_SOLVE_NOT_CONVERGED: u32 = 4u;
`;function n(t,n){if(!Number.isInteger(t)||t<1||t>45)throw Error(`getEquilibratedCholeskyWGSL size must be an integer in [1, 45], got ${t}`);if(!Number.isFinite(n)||n<0||!Number.isFinite(Math.fround(n**2)))throw Error(`getEquilibratedCholeskyWGSL pivotTolerance must be finite, nonnegative and have a finite float32 square`);let r=e(n**2);return`
fn factorEquilibrated_${t}(a: ptr<function, array<f32, ${t*t}>>, scale: ptr<function, array<f32, ${t}>>) -> bool {
  let factorization = factorDenseCholesky_${t}(a, ${t}u, true, ${r});
  *scale = factorization.scale;
  return factorization.status == 0u;
}

fn solveEquilibrated_${t}(a: ptr<function, array<f32, ${t*t}>>, scale: ptr<function, array<f32, ${t}>>, vector: ptr<function, array<f32, ${t}>>) {
  var factorization = DenseCholesky_${t}(*scale, ${t}u, 0u, 1.0);
  solveDenseCholesky_${t}(a, &factorization, vector);
}

fn inverseDiagonalEquilibrated_${t}(a: ptr<function, array<f32, ${t*t}>>, scale: ptr<function, array<f32, ${t}>>, column: u32) -> f32 {
  return choleskyInverseDiagonal_${t}(a, column) * (*scale)[column] * (*scale)[column];
}
`}function r(e,t){if(!Number.isInteger(t)||t<1||t>64)throw Error(`${e} capacity must be an integer in [1, 64], got ${t}`)}function i(e){r(`getDenseCholeskyWGSL`,e);let t=e;return`
struct DenseCholesky_${t} {
  scale: array<f32, ${t}>,
  size: u32,
  status: u32,
  smallestPivotRatio: f32,
}

fn factorDenseCholesky_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  size: u32,
  equilibrate: bool,
  minimumPivotRatio: f32
) -> DenseCholesky_${t} {
  var result: DenseCholesky_${t};
  result.size = min(size, ${t}u);
  result.status = 0u;
  result.smallestPivotRatio = 1.0;
  let count = result.size;
  for (var row = 0u; row < count; row++) {
    for (var column = 0u; column <= row; column++) {
      if (!isFiniteValue((*matrix)[row * ${t}u + column])) {
        result.status = 1u;
        return result;
      }
    }
  }
  for (var column = 0u; column < count; column++) {
    let diagonal = (*matrix)[column * ${t}u + column];
    if (!(diagonal > 0.0)) {
      result.status = 2u;
      return result;
    }
    result.scale[column] = select(1.0, 1.0 / sqrt(diagonal), equilibrate);
  }
  if (equilibrate) {
    for (var row = 0u; row < count; row++) {
      for (var column = 0u; column <= row; column++) {
        (*matrix)[row * ${t}u + column] = (*matrix)[row * ${t}u + column] * result.scale[row] * result.scale[column];
      }
    }
  }
  for (var column = 0u; column < count; column++) {
    let original = (*matrix)[column * ${t}u + column];
    var diagonal = original;
    for (var k = 0u; k < column; k++) {
      let value = (*matrix)[column * ${t}u + k];
      diagonal = diagonal - value * value;
    }
    if (!isFiniteValue(diagonal)) {
      result.status = 1u;
      return result;
    }
    if (!(diagonal > 0.0) || !(original > 0.0)) {
      result.status = 2u;
      result.smallestPivotRatio = 0.0;
      return result;
    }
    result.smallestPivotRatio = min(result.smallestPivotRatio, diagonal / original);
    let pivot = sqrt(diagonal);
    (*matrix)[column * ${t}u + column] = pivot;
    for (var row = column + 1u; row < count; row++) {
      var value = (*matrix)[row * ${t}u + column];
      for (var k = 0u; k < column; k++) {
        value = value - (*matrix)[row * ${t}u + k] * (*matrix)[column * ${t}u + k];
      }
      (*matrix)[row * ${t}u + column] = value / pivot;
    }
  }
  if (result.smallestPivotRatio < minimumPivotRatio) {
    result.status = 3u;
  }
  return result;
}

fn solveDenseCholesky_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseCholesky_${t}>,
  vector: ptr<function, array<f32, ${t}>>
) -> bool {
  let count = (*factorization).size;
  for (var row = 0u; row < count; row++) {
    (*vector)[row] = (*vector)[row] * (*factorization).scale[row];
  }
  for (var row = 0u; row < count; row++) {
    var value = (*vector)[row];
    for (var k = 0u; k < row; k++) {
      value = value - (*matrix)[row * ${t}u + k] * (*vector)[k];
    }
    (*vector)[row] = value / (*matrix)[row * ${t}u + row];
  }
  for (var offset = 0u; offset < count; offset++) {
    let row = count - 1u - offset;
    var value = (*vector)[row];
    for (var k = row + 1u; k < count; k++) {
      value = value - (*matrix)[k * ${t}u + row] * (*vector)[k];
    }
    (*vector)[row] = value / (*matrix)[row * ${t}u + row];
  }
  var finite = true;
  for (var row = 0u; row < count; row++) {
    (*vector)[row] = (*vector)[row] * (*factorization).scale[row];
    finite = finite && isFiniteValue((*vector)[row]);
  }
  return finite;
}

fn getDenseCholeskyInverseDiagonal_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseCholesky_${t}>,
  column: u32
) -> f32 {
  var unit: array<f32, ${t}>;
  unit[column] = 1.0;
  solveDenseCholesky_${t}(matrix, factorization, &unit);
  return unit[column];
}

fn invertDenseCholesky_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseCholesky_${t}>,
  inverse: ptr<function, array<f32, ${t*t}>>
) -> bool {
  let count = (*factorization).size;
  var finite = true;
  for (var column = 0u; column < count; column++) {
    var unit: array<f32, ${t}>;
    unit[column] = 1.0;
    finite = solveDenseCholesky_${t}(matrix, factorization, &unit) && finite;
    for (var row = 0u; row < count; row++) {
      (*inverse)[row * ${t}u + column] = unit[row];
    }
  }
  return finite;
}

fn getDenseCholeskyLogDeterminant_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseCholesky_${t}>
) -> f32 {
  var total = 0.0;
  for (var row = 0u; row < (*factorization).size; row++) {
    total = total + 2.0 * (log((*matrix)[row * ${t}u + row]) - log((*factorization).scale[row]));
  }
  return total;
}
`}function a(e){r(`getDenseLUWGSL`,e);let t=e;return`
struct DenseLU_${t} {
  rowScale: array<f32, ${t}>,
  columnScale: array<f32, ${t}>,
  pivots: array<u32, ${t}>,
  size: u32,
  status: u32,
  pivotRatio: f32,
  logAbsDeterminant: f32,
  determinantSign: f32,
}

fn factorDenseLU_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  size: u32,
  equilibrationPasses: u32,
  pivotTolerance: f32,
  minimumPivotRatio: f32
) -> DenseLU_${t} {
  var result: DenseLU_${t};
  result.size = min(size, ${t}u);
  result.status = 0u;
  result.pivotRatio = 0.0;
  result.logAbsDeterminant = 0.0;
  result.determinantSign = 1.0;
  let count = result.size;
  for (var row = 0u; row < count; row++) {
    result.rowScale[row] = 1.0;
    result.columnScale[row] = 1.0;
    result.pivots[row] = row;
    for (var column = 0u; column < count; column++) {
      if (!isFiniteValue((*matrix)[row * ${t}u + column])) {
        result.status = 1u;
        return result;
      }
    }
  }
  for (var equilibrationPass = 0u; equilibrationPass < equilibrationPasses; equilibrationPass++) {
    var rowMaximum: array<f32, ${t}>;
    var columnMaximum: array<f32, ${t}>;
    for (var row = 0u; row < count; row++) {
      for (var column = 0u; column < count; column++) {
        let magnitude = abs((*matrix)[row * ${t}u + column]) * result.rowScale[row] * result.columnScale[column];
        rowMaximum[row] = max(rowMaximum[row], magnitude);
        columnMaximum[column] = max(columnMaximum[column], magnitude);
      }
    }
    for (var index = 0u; index < count; index++) {
      if (!(rowMaximum[index] > 0.0) || !(columnMaximum[index] > 0.0)) {
        result.status = 2u;
        return result;
      }
      result.rowScale[index] = result.rowScale[index] / sqrt(rowMaximum[index]);
      result.columnScale[index] = result.columnScale[index] / sqrt(columnMaximum[index]);
    }
  }
  var largestEntry = 0.0;
  for (var row = 0u; row < count; row++) {
    for (var column = 0u; column < count; column++) {
      let value = (*matrix)[row * ${t}u + column] * result.rowScale[row] * result.columnScale[column];
      (*matrix)[row * ${t}u + column] = value;
      largestEntry = max(largestEntry, abs(value));
    }
  }
  var smallestPivot = 3.402823e38;
  var largestPivot = 0.0;
  for (var column = 0u; column < count; column++) {
    var pivotRow = column;
    for (var row = column + 1u; row < count; row++) {
      if (abs((*matrix)[row * ${t}u + column]) > abs((*matrix)[pivotRow * ${t}u + column])) {
        pivotRow = row;
      }
    }
    let pivotMagnitude = abs((*matrix)[pivotRow * ${t}u + column]);
    if (!isFiniteValue(pivotMagnitude)) {
      result.status = 1u;
      return result;
    }
    if (!(pivotMagnitude > pivotTolerance * largestEntry) || !(pivotMagnitude > 0.0)) {
      result.status = 2u;
      return result;
    }
    result.pivots[column] = pivotRow;
    if (pivotRow != column) {
      result.determinantSign = -result.determinantSign;
      for (var entry = 0u; entry < count; entry++) {
        let held = (*matrix)[column * ${t}u + entry];
        (*matrix)[column * ${t}u + entry] = (*matrix)[pivotRow * ${t}u + entry];
        (*matrix)[pivotRow * ${t}u + entry] = held;
      }
    }
    let pivot = (*matrix)[column * ${t}u + column];
    smallestPivot = min(smallestPivot, pivotMagnitude);
    largestPivot = max(largestPivot, pivotMagnitude);
    result.logAbsDeterminant = result.logAbsDeterminant + log(pivotMagnitude);
    if (pivot < 0.0) {
      result.determinantSign = -result.determinantSign;
    }
    for (var row = column + 1u; row < count; row++) {
      let factor = (*matrix)[row * ${t}u + column] / pivot;
      (*matrix)[row * ${t}u + column] = factor;
      for (var entry = column + 1u; entry < count; entry++) {
        (*matrix)[row * ${t}u + entry] = (*matrix)[row * ${t}u + entry] - factor * (*matrix)[column * ${t}u + entry];
      }
    }
  }
  for (var index = 0u; index < count; index++) {
    result.logAbsDeterminant = result.logAbsDeterminant - log(result.rowScale[index]) - log(result.columnScale[index]);
  }
  result.pivotRatio = select(1.0, smallestPivot / largestPivot, count > 0u);
  if (result.pivotRatio < minimumPivotRatio) {
    result.status = 3u;
  }
  return result;
}

fn solveDenseLU_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseLU_${t}>,
  vector: ptr<function, array<f32, ${t}>>
) -> bool {
  let count = (*factorization).size;
  for (var row = 0u; row < count; row++) {
    (*vector)[row] = (*vector)[row] * (*factorization).rowScale[row];
  }
  for (var column = 0u; column < count; column++) {
    let pivotRow = (*factorization).pivots[column];
    if (pivotRow != column) {
      let held = (*vector)[column];
      (*vector)[column] = (*vector)[pivotRow];
      (*vector)[pivotRow] = held;
    }
  }
  for (var row = 0u; row < count; row++) {
    var value = (*vector)[row];
    for (var k = 0u; k < row; k++) {
      value = value - (*matrix)[row * ${t}u + k] * (*vector)[k];
    }
    (*vector)[row] = value;
  }
  var finite = true;
  for (var offset = 0u; offset < count; offset++) {
    let row = count - 1u - offset;
    var value = (*vector)[row];
    for (var k = row + 1u; k < count; k++) {
      value = value - (*matrix)[row * ${t}u + k] * (*vector)[k];
    }
    (*vector)[row] = value / (*matrix)[row * ${t}u + row];
  }
  for (var row = 0u; row < count; row++) {
    (*vector)[row] = (*vector)[row] * (*factorization).columnScale[row];
    finite = finite && isFiniteValue((*vector)[row]);
  }
  return finite;
}

fn invertDenseLU_${t}(
  matrix: ptr<function, array<f32, ${t*t}>>,
  factorization: ptr<function, DenseLU_${t}>,
  inverse: ptr<function, array<f32, ${t*t}>>
) -> bool {
  let count = (*factorization).size;
  var finite = true;
  for (var column = 0u; column < count; column++) {
    var unit: array<f32, ${t}>;
    unit[column] = 1.0;
    finite = solveDenseLU_${t}(matrix, factorization, &unit) && finite;
    for (var row = 0u; row < count; row++) {
      (*inverse)[row * ${t}u + column] = unit[row];
    }
  }
  return finite;
}
`}export{n as i,i as n,a as r,t};