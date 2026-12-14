// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUSplatViewColorProps} from './gpu-splat-view-color';
import {SPLAT_SH_BASIS_WGSL, SPLAT_SH_ROW_WGSL} from './splat-sh-basis-wgsl';
import {SPLAT_SH_COLOR_SUM_WGSL, SPLAT_SH_DIRECTION_WGSL} from './splat-sh-numerics-wgsl';

/** @internal Declares one evaluation invocation per Gaussian. */
export function createSplatViewColorNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Pick<
    GPUSplatViewColorProps,
    'degree' | 'positions' | 'coefficients' | 'parameters' | 'mask' | 'output'
  > & {
    id: string;
    operation: string;
    rowCount: number;
    coefficientCount: number;
    invalidRows: GraphDataView<'uint32'>;
  }
) {
  const {
    id,
    operation,
    degree,
    rowCount,
    coefficientCount,
    positions,
    coefficients,
    parameters,
    mask,
    output,
    invalidRows
  } = props;
  return createWGSLKernelNode(graph, {
    id,
    operation,
    invocationCount: rowCount,
    bindings: [
      {name: 'positions', view: positions, type: 'u32', access: 'read'},
      {name: 'coefficients', view: coefficients, type: 'f32', access: 'read'},
      {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
      ...(mask ? [{name: 'rowMask', view: mask, type: 'u32', access: 'read'} as const] : []),
      {name: 'outputColors', view: output.colors, type: 'f32', access: 'read_write'},
      {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'},
      {name: 'invalidRows', view: invalidRows, type: 'u32', access: 'read_write'}
    ],
    declarations: /* wgsl */ `
${degree > 0 ? SPLAT_SH_DIRECTION_WGSL : ''}
${SPLAT_SH_BASIS_WGSL}
${SPLAT_SH_ROW_WGSL}
${SPLAT_SH_COLOR_SUM_WGSL}

const COEFFICIENT_COUNT: u32 = ${coefficientCount}u;

fn evaluateSplatColor(rowIndex: u32) -> SplatSHResult {
  let positionWord = positionsOffset + rowIndex * 3u;
  let position = vec3u(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let cameraPosition = vec3u(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
  let exponentMask = vec3u(0x7f800000u);
  if (any((position & exponentMask) == exponentMask) || any((cameraPosition & exponentMask) == exponentMask)) {
    return SPLAT_SH_INVALID_RESULT;
  }
  ${
    degree > 0
      ? `
  let direction = getSplatSHViewDirection(position, cameraPosition);
  if (all(direction == vec3f(0.0))) { return SPLAT_SH_INVALID_RESULT; }
  `
      : 'let direction = vec3f(0.0);'
  }
  let firstWord = coefficientsOffset + rowIndex * 3u * COEFFICIENT_COUNT;
  var redBins: SplatSHColorBins;
  var greenBins: SplatSHColorBins;
  var blueBins: SplatSHColorBins;
  for (var basisIndex = 0u; basisIndex < COEFFICIENT_COUNT; basisIndex++) {
    let word = firstWord + basisIndex * 3u;
    let coefficient = vec3f(coefficients[word], coefficients[word + 1u], coefficients[word + 2u]);
    if (!isSplatSHVectorFinite(coefficient)) { return SPLAT_SH_INVALID_RESULT; }
    // The normalized degree-0 through degree-3 basis weights have magnitude below one.
    let product = getSplatSHBasis(basisIndex, direction) * coefficient;
    addSplatSHColorTerm(&redBins, product.r);
    addSplatSHColorTerm(&greenBins, product.g);
    addSplatSHColorTerm(&blueBins, product.b);
  }
  addSplatSHColorTerm(&redBins, 0.5);
  addSplatSHColorTerm(&greenBins, 0.5);
  addSplatSHColorTerm(&blueBins, 0.5);
  return finishSplatSHColor(finishSplatSHColorChannel(&redBins),
    finishSplatSHColorChannel(&greenBins), finishSplatSHColorChannel(&blueBins));
}
`,
    body: /* wgsl */ `
let kept = ${mask ? 'rowMask[rowMaskOffset + index] != 0u' : 'true'};
var rgb = vec3f(getNaN());
var valid = false;
if (kept) {
  let evaluated = evaluateSplatColor(index);
  valid = evaluated.valid;
  if (valid) { rgb = evaluated.value; }
}
let colorWord = outputColorsOffset + index * 4u;
outputColors[colorWord] = rgb.x;
outputColors[colorWord + 1u] = rgb.y;
outputColors[colorWord + 2u] = rgb.z;
outputColors[colorWord + 3u] = f32(valid);
validity[validityOffset + index] = u32(valid);
invalidRows[invalidRowsOffset + index] = u32(kept && !valid);
`
  });
}
