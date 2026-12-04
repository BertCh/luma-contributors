// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/** Reads the intercept and packed predictor columns of a Poisson GLM design. @internal */
export function getPoissonGLMDesignWGSL(predictorRow: string | undefined): string {
  return /* wgsl */ `
fn getDesignValue(row: u32, column: u32) -> f32 {
  ${
    predictorRow
      ? `if (column == 0u) { return 1.0; }
  return ${predictorRow};`
      : 'return 1.0;'
  }
}
`;
}

/** Log exposure, or zero when the contributor has no exposure column. @internal */
export function getPoissonGLMLogOffsetWGSL(logOffset: string): string {
  return /* wgsl */ `
fn getLogOffset(row: u32) -> f32 {
  return ${logOffset};
}
`;
}

/** Evaluates either the coefficient or Newton-direction vector for one design row. @internal */
export function getPoissonGLMLinearCombinationWGSL(state: string): string {
  return /* wgsl */ `
fn getLinearCombination(row: u32, start: u32) -> f32 {
  var result = ${state}[${state}Offset + start];
  for (var column = 1u; column < COEFFICIENT_COUNT; column++) {
    result += getDesignValue(row, column) * ${state}[${state}Offset + start + column];
  }
  return result;
}
`;
}

/** Initial sufficient statistics for a row that passed the contributor's eligibility rules. @internal */
export const POISSON_GLM_INITIAL_TERMS_WGSL = /* wgsl */ `
fn getPoissonInitialTerm(field: u32, response: f32, logOffset: f32) -> f32 {
  switch field {
    case 0u: { return response; }
    case 1u: { return exp(logOffset); }
    case 2u: { return 1.0; }
    default: { return 0.0; }
  }
}
`;

/** Poisson score and lower-triangle Fisher terms, preserving each route's rounding order. @internal */
export function getPoissonGLMInformationTermsWGSL(squareRootWeight: boolean): string {
  return /* wgsl */ `
fn getPoissonInformationTerm(row: u32, field: u32, residual: f32, weight: f32) -> f32 {
  if (field < COEFFICIENT_COUNT) {
    return getDesignValue(row, field) * residual;
  }
  var entry = field - COEFFICIENT_COUNT;
  for (var lowerRow = 0u; lowerRow < COEFFICIENT_COUNT; lowerRow++) {
    if (entry <= lowerRow) {
      let rowValue = getDesignValue(row, lowerRow);
      let columnValue = getDesignValue(row, entry);
      ${
        squareRootWeight
          ? 'let scale = sqrt(weight);\n      return (scale * rowValue) * (scale * columnValue);'
          : 'return weight * rowValue * columnValue;'
      }
    }
    entry -= lowerRow + 1u;
  }
  return 0.0;
}
`;
}
