// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUFFT2D} from '@luma.gl/graph/gpu-primitives';
import {createSpatialStatisticsParameterNodes} from '../../analysis-core/kernels/spatial-statistics-parameter-nodes';
import {
  createWGSLKernelNode,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding as binding} from '../remote-sensing/raster-kernel-utils';
import type {
  GPURasterSpectralPoissonOutput,
  GPURasterSpectralPoissonProps,
  SpectralPoissonTransform
} from './gpu-raster-spectral-poisson';
import {
  getSpectralPoissonMeanWGSL,
  SPECTRAL_POISSON_ARITHMETIC_WGSL,
  SPECTRAL_POISSON_FFT_INPUT_EXPONENT,
  SPECTRAL_POISSON_MEAN_BIN_COUNT,
  SPECTRAL_POISSON_RESPONSE_EXPONENT_BIAS
} from './spectral-poisson-arithmetic';
import {
  MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA,
  MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA
} from './spectral-poisson-parameters';

const OPERATION = 'GPURasterSpectralPoisson';
/** Bound local atomics so each workgroup merges only a fixed number of exponent bins. */
export const SPECTRAL_POISSON_WORKGROUP_SIZE = 256;
/** Signed bins, one maximum exponent, one invalid cell count and two ordered extrema. */
export const SPECTRAL_POISSON_REDUCTION_WORKGROUP_BYTES =
  (SPECTRAL_POISSON_MEAN_BIN_COUNT + 4) * Uint32Array.BYTES_PER_ELEMENT;
/** Reconstruction and publication each bind at most six storage buffers. */
const SPECTRAL_POISSON_CORE_BINDING_COUNT = 6;
/** Geometry upload, clear, calibration, pack, divide, rescale, reconstruct and publish. */
const SPECTRAL_POISSON_CORE_NODE_COUNT = 8;
// Beyond this condition number, float32 roundoff in a strong mode can mask a weak mode.
const MAXIMUM_SPECTRAL_POISSON_CONDITION_NUMBER = 2 ** 22;

const ALPHA_WGSL = /* wgsl */ `
fn zeroAlpha(alphaBits: u32) -> bool {
  return (alphaBits & 0x7fffffffu) == 0u;
}
fn validAlpha(alphaBits: u32) -> bool {
  return zeroAlpha(alphaBits) ||
    (alphaBits >= bitcast<u32>(${MINIMUM_POSITIVE_RASTER_SPECTRAL_POISSON_ALPHA}f) &&
     alphaBits <= bitcast<u32>(${MAXIMUM_RASTER_SPECTRAL_POISSON_ALPHA}f));
}
`;

const COMPLETE_WGSL = /* wgsl */ `
let alphaBits = parameters[parametersOffset];
let complete = statistics[statisticsOffset + 1u] == 0u &&
  rangeState[rangeStateOffset] == 0u && validAlpha(alphaBits);
`;

const READ_MEAN_WGSL = /* wgsl */ `
let forcingMean = SpectralValue(
  bitcast<f32>(mean[meanOffset]), bitcast<i32>(mean[meanOffset + 1u])
);
`;

export function getSpectralPoissonNodeAllowance(
  boundary: GPURasterSpectralPoissonProps['boundary'],
  output: GPURasterSpectralPoissonOutput
): number {
  const hasDiagnostics =
    output.removedMean || output.status?.complete || output.status?.invalidCount;
  return (
    SPECTRAL_POISSON_CORE_NODE_COUNT +
    Number(boundary !== 'dirichlet') +
    Number(Boolean(hasDiagnostics))
  );
}

export function getSpectralPoissonStorageBindingCount(
  boundary: GPURasterSpectralPoissonProps['boundary'],
  output: GPURasterSpectralPoissonOutput
): number {
  const {removedMean, status} = output;
  const diagnostics =
    3 +
    Number(Boolean(removedMean && boundary !== 'dirichlet')) +
    Number(Boolean(removedMean)) +
    Number(Boolean(status?.complete)) +
    Number(Boolean(status?.invalidCount));
  return Math.max(SPECTRAL_POISSON_CORE_BINDING_COUNT, diagnostics);
}

/** Declares range-checked forcing preparation, two published FFTs and the raster response. */
export function getSpectralPoissonNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: GPURasterSpectralPoissonProps,
  transform: SpectralPoissonTransform,
  views: {
    forcing: GraphDataView<'uint32'>;
    validity?: GraphDataView<'uint32'>;
    parameters: GraphDataView<'uint32'>;
    values: GraphDataView<'uint32'>;
    outputValidity: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters>[] {
  const {grid, input, boundary, output} = props;
  const {forcing, validity, parameters, values, outputValidity} = views;
  const {width, height, columnCoefficient, rowCoefficient} = transform;
  const cellCount = grid.width * grid.height;
  const transformCount = width * height;
  const mirrored = boundary !== 'periodic';
  const hasConstantMode = boundary !== 'dirichlet';
  const calibrated = createTransientView(graph, `${id}-calibrated`, 'uint32', cellCount);
  const candidates = createTransientView(graph, `${id}-candidates`, 'uint32', cellCount);
  const packed = createTransientView(graph, `${id}-packed`, 'float32x2', transformCount);
  const spectrum = createTransientView(graph, `${id}-spectrum`, 'float32x2', transformCount);
  const divided = createTransientView(graph, `${id}-divided`, 'float32x2', transformCount);
  const solution = createTransientView(graph, `${id}-solution`, 'float32x2', transformCount);
  // [maximum calibrated exponent bits, invalid input count, ordered min/max for centering]
  const statistics = createTransientView(
    graph,
    `${id}-statistics`,
    'uint32',
    hasConstantMode ? 4 : 2
  );
  // [range failure flag, maximum biased spectral response exponent]
  const rangeState = createTransientView(graph, `${id}-range-state`, 'uint32', 2);
  const bins =
    hasConstantMode &&
    createTransientView(graph, `${id}-mean-bins`, 'sint32', SPECTRAL_POISSON_MEAN_BIN_COUNT);
  // [extended-exponent significand and exponent, directly rounded binary32 word]
  const mean = hasConstantMode && createTransientView(graph, `${id}-mean`, 'uint32', 3);
  const eigenvalueBounds = hasConstantMode
    ? getNonconstantEigenvalueBounds(transform, mirrored)
    : [];
  const geometry = createSpatialStatisticsParameterNodes(
    graph,
    `${id}-laplacian-coefficients`,
    new Float32Array([columnCoefficient, rowCoefficient, ...eigenvalueBounds])
  );
  // Complex FFT fields share their bytes with scalar views for the raster-specific passes.
  const words = <Format extends 'uint32' | 'float32'>(
    view: GraphDataView<'float32x2'>,
    format: Format
  ) =>
    graph.createDataView(view.buffer, {
      format,
      byteOffset: view.byteOffset,
      length: transformCount * 2
    });
  const spectrumWords = words(spectrum, 'uint32');
  const dividedScalars = words(divided, 'float32');
  const atomicRange = {...binding('rangeState', rangeState, true), type: 'atomic<u32>' as const};
  const node = (suffix: string, options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation'>) =>
    createWGSLKernelNode(graph, {id: `${id}-${suffix}`, operation: OPERATION, ...options});
  const nodes: GPUCommandNode<Parameters>[] = [
    ...geometry.nodes,
    node('clear', {
      invocationCount: bins ? SPECTRAL_POISSON_MEAN_BIN_COUNT : 2,
      bindings: [
        binding('statistics', statistics, true),
        binding('rangeState', rangeState, true),
        ...(bins ? [binding('bins', bins, true)] : [])
      ],
      body: /* wgsl */ `
if (index < 2u) {
  statistics[statisticsOffset + index] = 0u;
  rangeState[rangeStateOffset + index] = 0u;
}
${
  bins
    ? `
if (index == 0u) {
  statistics[statisticsOffset + 2u] = 0xffffffffu;
  statistics[statisticsOffset + 3u] = 0u;
}
bins[binsOffset + index] = 0;
`
    : ''
}
`
    }),
    node('calibrate', {
      invocationCount: cellCount,
      workgroupSize: SPECTRAL_POISSON_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        binding('forcing', forcing),
        binding('calibrated', calibrated, true),
        {...binding('statistics', statistics, true), type: 'atomic<u32>'},
        ...(validity ? [binding('inputValidity', validity)] : []),
        ...(bins ? [{...binding('bins', bins, true), type: 'atomic<i32>' as const}] : [])
      ],
      declarations:
        SPECTRAL_POISSON_ARITHMETIC_WGSL +
        /* wgsl */ `
var<workgroup> groupExponent: atomic<u32>;
var<workgroup> groupInvalid: atomic<u32>;
${
  bins
    ? `
var<workgroup> groupBins: array<atomic<i32>, ${SPECTRAL_POISSON_MEAN_BIN_COUNT}>;
var<workgroup> groupMinimumKey: atomic<u32>;
var<workgroup> groupMaximumKey: atomic<u32>;
`
    : ''
}
`,
      body: getCalibrationWGSL(input, Boolean(validity), Boolean(bins))
    }),
    ...(mean && bins
      ? [
          node('mean', {
            invocationCount: 1,
            bindings: [binding('bins', bins), binding('mean', mean, true)],
            declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL,
            body: getSpectralPoissonMeanWGSL(cellCount)
          })
        ]
      : []),
    node('pack', {
      invocationCount: transformCount,
      bindings: [
        binding('calibrated', calibrated),
        binding('statistics', statistics),
        binding('packed', words(packed, 'float32'), true),
        atomicRange
      ],
      declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL,
      body: /* wgsl */ `
${
  mirrored
    ? `
let column = index % ${width}u;
let row = index / ${width}u;
let mirrorColumn = column >= ${grid.width}u;
let mirrorRow = row >= ${grid.height}u;
let sourceColumn = select(column, ${width - 1}u - column, mirrorColumn);
let sourceRow = select(row, ${height - 1}u - row, mirrorRow);
let sourceIndex = sourceRow * ${grid.width}u + sourceColumn;
`
    : 'let sourceIndex = index;'
}
var sample = unpackSpectralValue(calibrated[calibratedOffset + sourceIndex]);
${
  hasConstantMode
    ? `
let offset = spectralPackingOffset(statistics[statisticsOffset + 2u], statistics[statisticsOffset + 3u]);
sample = addSpectralValues(sample, offset);
`
    : ''
}
var value = 0.0;
if (sample.significand != 0.0) {
  let forcingExponent = i32(statistics[statisticsOffset]) - 127;
  sample.exponent += ${SPECTRAL_POISSON_FFT_INPUT_EXPONENT} - forcingExponent;
  if (sample.exponent < -126) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  } else {
    value = bitcast<f32>(encodeSpectralValue(sample));
  }
}
${boundary === 'dirichlet' ? 'value = select(value, -value, mirrorColumn != mirrorRow);' : ''}
packed[packedOffset + 2u * index] = value;
packed[packedOffset + 2u * index + 1u] = 0.0;
`
    }),
    ...new GPUFFT2D({
      id: `${id}-forward`,
      input: packed,
      output: spectrum,
      width,
      height
    }).getCommandNodes(graph),
    node('divide', {
      invocationCount: transformCount,
      workgroupSize: SPECTRAL_POISSON_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        // Forward spectrum words are dead after each invocation reads its own two entries.
        binding('spectrum', spectrumWords, true),
        binding('divided', dividedScalars, true),
        binding('parameters', parameters),
        binding('coefficients', geometry.parameters),
        atomicRange
      ],
      declarations:
        SPECTRAL_POISSON_ARITHMETIC_WGSL +
        ALPHA_WGSL +
        'var<workgroup> groupResponseExponent: atomic<u32>;',
      body: getDivisionWGSL(boundary, width, height)
    }),
    node('rescale', {
      invocationCount: transformCount * 2,
      bindings: [
        binding('responseExponent', spectrumWords),
        binding('divided', dividedScalars, true),
        atomicRange
      ],
      declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL,
      body: /* wgsl */ `
let exponent = bitcast<i32>(responseExponent[responseExponentOffset + index]);
let largest = i32(atomicLoad(&rangeState[rangeStateOffset + 1u])) - ${SPECTRAL_POISSON_RESPONSE_EXPONENT_BIAS};
var value = divided[dividedOffset + index];
if (value != 0.0) {
  let scaled = exponent - largest + ${SPECTRAL_POISSON_FFT_INPUT_EXPONENT};
  if (scaled < -126) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
    value = 0.0;
  } else {
    value = bitcast<f32>(encodeSpectralValue(SpectralValue(value, scaled)));
  }
}
divided[dividedOffset + index] = value;
`
    }),
    ...new GPUFFT2D({
      id: `${id}-inverse`,
      input: divided,
      output: solution,
      direction: 'inverse',
      width,
      height
    }).getCommandNodes(graph),
    node('reconstruct', {
      invocationCount: cellCount,
      bindings: [
        binding('solution', words(solution, 'uint32')),
        binding('candidates', candidates, true),
        binding('statistics', statistics),
        binding('parameters', parameters),
        atomicRange,
        ...(mean ? [binding('mean', mean)] : [])
      ],
      declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL + ALPHA_WGSL,
      body: /* wgsl */ `
let solutionIndex = ${mirrored ? `(index / ${grid.width}u) * ${width}u + (index % ${grid.width}u)` : 'index'};
let solutionWord = solution[solutionOffset + 2u * solutionIndex];
var resultWord = 0u;
if (exponentBits(solutionWord) == 255u) {
  atomicOr(&rangeState[rangeStateOffset], 1u);
} else {
  let forcingExponent = i32(statistics[statisticsOffset]) - 127;
  let inverseExponent = i32(atomicLoad(&rangeState[rangeStateOffset + 1u])) - ${SPECTRAL_POISSON_RESPONSE_EXPONENT_BIAS};
  var result = unpackSpectralValue(solutionWord);
  // Undo both power-of-two packings. GPUFFT2D inverse already divides by the transform size.
  result.exponent += forcingExponent + inverseExponent - ${2 * SPECTRAL_POISSON_FFT_INPUT_EXPONENT};
  ${
    mean
      ? `
  let alphaBits = parameters[parametersOffset];
  if (!zeroAlpha(alphaBits) && validAlpha(alphaBits)) {
    ${READ_MEAN_WGSL}
    let constant = divideSpectralValues(forcingMean, unpackSpectralValue(alphaBits));
    result = addSpectralValues(result, constant);
  }
  `
      : ''
  }
  resultWord = encodeSpectralValue(result);
  if (resultWord == OVERFLOW_WORD) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  }
}
candidates[candidatesOffset + index] = resultWord;
`
    }),
    node('publish', {
      invocationCount: cellCount,
      bindings: [
        binding('candidates', candidates),
        binding('statistics', statistics),
        binding('rangeState', rangeState),
        binding('parameters', parameters),
        // Store the value as a word so the final subnormal representation is preserved.
        binding('values', values, true),
        binding('validity', outputValidity, true)
      ],
      declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL + ALPHA_WGSL,
      body: /* wgsl */ `
${COMPLETE_WGSL}
values[valuesOffset + index] = select(MISSING_WORD, candidates[candidatesOffset + index], complete);
validity[validityOffset + index] = u32(complete);
`
    })
  ];

  const {removedMean, status} = output;
  if (removedMean || status?.invalidCount || status?.complete) {
    const reportMean = removedMean && mean;
    nodes.push(
      node('diagnostics', {
        invocationCount: 1,
        bindings: [
          binding('statistics', statistics),
          binding('rangeState', rangeState),
          binding('parameters', parameters),
          ...(reportMean ? [binding('mean', reportMean)] : []),
          ...(removedMean
            ? [
                binding(
                  'removedMean',
                  graph.createDataView(removedMean.buffer, {
                    format: 'uint32',
                    byteOffset: removedMean.byteOffset,
                    length: 1
                  }),
                  true
                )
              ]
            : []),
          ...(status?.invalidCount
            ? [binding('reportedInvalidCount', status.invalidCount, true)]
            : []),
          ...(status?.complete ? [binding('reportedComplete', status.complete, true)] : [])
        ],
        declarations: SPECTRAL_POISSON_ARITHMETIC_WGSL + ALPHA_WGSL,
        body: /* wgsl */ `
${COMPLETE_WGSL}
${
  removedMean
    ? `
let meanWord = ${reportMean ? 'select(0u, mean[meanOffset + 2u], zeroAlpha(alphaBits))' : '0u'};
removedMean[removedMeanOffset] = select(MISSING_WORD, meanWord, complete);
`
    : ''
}
${status?.invalidCount ? 'reportedInvalidCount[reportedInvalidCountOffset] = statistics[statisticsOffset + 1u];' : ''}
${status?.complete ? 'reportedComplete[reportedCompleteOffset] = u32(complete);' : ''}
`
      })
    );
  }
  return nodes;
}

function getCalibrationWGSL(
  input: GPURasterSpectralPoissonProps['input'],
  hasValidity: boolean,
  hasBins: boolean
): string {
  const floatValue = new Float32Array(1);
  const floatWord = new Uint32Array(floatValue.buffer);
  const word = (value: number) => {
    floatValue[0] = value;
    return floatWord[0];
  };
  const scale = word(input.scale ?? 1);
  const offset = word(input.offset ?? 0);
  const nodata = word(input.noDataValue ?? NaN);
  const hasCalibration = scale !== word(1) || (offset & 0x7fffffff) !== 0;
  // The sign mask clears the high bit, so JS's signed bitwise operators are safe in this check.
  const hasNoData = (nodata & 0x7fffffff) < 0x7f800000;
  return /* wgsl */ `
if (localInvocationIndex == 0u) {
  atomicStore(&groupExponent, 0u);
  atomicStore(&groupInvalid, 0u);
  ${hasBins ? 'atomicStore(&groupMinimumKey, 0xffffffffu); atomicStore(&groupMaximumKey, 0u);' : ''}
}
${
  hasBins
    ? `
if (localInvocationIndex < ${SPECTRAL_POISSON_MEAN_BIN_COUNT}u) {
  atomicStore(&groupBins[localInvocationIndex], 0);
}
`
    : ''
}
workgroupBarrier();
if (index < INVOCATION_COUNT) {
  let rawWord = forcing[forcingOffset + index];
  let magnitude = rawWord & 0x7fffffffu;
  let rawExponent = exponentBits(rawWord);
  var valid = rawExponent != 255u && (rawExponent != 0u || magnitude == 0u);
  ${hasValidity ? 'valid = valid && inputValidity[inputValidityOffset + index] != 0u;' : ''}
  ${hasNoData ? `valid = valid && ${(nodata & 0x7fffffff) === 0 ? 'magnitude != 0u' : `rawWord != ${nodata}u`};` : ''}
  var calibratedWord = rawWord;
  ${
    hasCalibration
      ? `
  if (valid) {
    let sample = unpackSpectralValue(rawWord);
    let scale = unpackSpectralValue(${scale}u);
    let offset = unpackSpectralValue(${offset}u);
    let product = normalizeSpectralValue(sample.significand * scale.significand, sample.exponent + scale.exponent);
    let calibratedValue = addSpectralValues(product, offset);
    calibratedWord = encodeSpectralValue(calibratedValue);
    let calibratedExponent = exponentBits(calibratedWord);
    valid = calibratedExponent != 255u &&
      (calibratedExponent != 0u || calibratedValue.significand == 0.0);
  }
  `
      : ''
  }
  calibrated[calibratedOffset + index] = select(0u, calibratedWord, valid);
  if (valid) {
    ${
      hasBins
        ? `
    let key = orderedSpectralWord(calibratedWord);
    atomicMin(&groupMinimumKey, key);
    atomicMax(&groupMaximumKey, key);
    `
        : ''
    }
    let exponent = exponentBits(calibratedWord);
    if (exponent != 0u) {
      atomicMax(&groupExponent, exponent);
      ${
        hasBins
          ? `
      let shift = exponent - 1u;
      let firstDigit = shift >> 3u;
      let significand = ((1u << 23u) | (calibratedWord & FRACTION_MASK)) << (shift & 7u);
      let sign = select(1, -1, (calibratedWord & SIGN_MASK) != 0u);
      for (var digit = 0u; digit < 4u; digit++) {
        let contribution = (significand >> (8u * digit)) & 255u;
        if (contribution != 0u) {
          atomicAdd(&groupBins[firstDigit + digit], sign * i32(contribution));
        }
      }
      `
          : ''
      }
    }
  } else {
    atomicAdd(&groupInvalid, 1u);
  }
}
workgroupBarrier();
if (localInvocationIndex == 0u) {
  let maximum = atomicLoad(&groupExponent);
  if (maximum != 0u) { atomicMax(&statistics[statisticsOffset], maximum); }
  let invalid = atomicLoad(&groupInvalid);
  if (invalid != 0u) { atomicAdd(&statistics[statisticsOffset + 1u], invalid); }
  ${
    hasBins
      ? `
  atomicMin(&statistics[statisticsOffset + 2u], atomicLoad(&groupMinimumKey));
  atomicMax(&statistics[statisticsOffset + 3u], atomicLoad(&groupMaximumKey));
  `
      : ''
  }
}
${
  hasBins
    ? `
if (localInvocationIndex < ${SPECTRAL_POISSON_MEAN_BIN_COUNT}u) {
  let contribution = atomicLoad(&groupBins[localInvocationIndex]);
  if (contribution != 0) { atomicAdd(&bins[binsOffset + localInvocationIndex], contribution); }
}
`
    : ''
}
`;
}

function getNonconstantEigenvalueBounds(
  transform: SpectralPoissonTransform,
  mirrored: boolean
): [minimum: number, maximum: number] {
  const {width, height, columnCoefficient, rowCoefficient} = transform;
  let minimum = Infinity;
  let maximum = 0;
  for (const [dimension, coefficient] of [
    [width, columnCoefficient],
    [height, rowCoefficient]
  ]) {
    const lastFrequency = dimension / 2 - Number(mirrored);
    if (lastFrequency === 0) continue;
    minimum = Math.min(minimum, coefficient * Math.sin(Math.PI / dimension) ** 2);
    maximum += coefficient * Math.sin((Math.PI * lastFrequency) / dimension) ** 2;
  }
  return [maximum === 0 ? 0 : minimum, maximum];
}

function getDivisionWGSL(
  boundary: GPURasterSpectralPoissonProps['boundary'],
  width: number,
  height: number
): string {
  // Even mirrors have no Nyquist bin on either axis. Odd mirrors have no axis DC.
  const retained =
    boundary === 'periodic'
      ? 'index != 0u'
      : boundary === 'neumann'
        ? `index != 0u && column != ${width / 2}u && row != ${height / 2}u`
        : 'column != 0u && row != 0u';
  return /* wgsl */ `
if (localInvocationIndex == 0u) { atomicStore(&groupResponseExponent, 0u); }
workgroupBarrier();
if (index < INVOCATION_COUNT) {
  let column = index % ${width}u;
  let row = index / ${width}u;
  let alphaBits = parameters[parametersOffset];
  ${
    boundary !== 'dirichlet'
      ? `
  if (index == 0u && validAlpha(alphaBits)) {
    let alpha = bitcast<f32>(alphaBits);
    let minimumDivisor = coefficients[coefficientsOffset + 2u] + alpha;
    let maximumDivisor = coefficients[coefficientsOffset + 3u] + alpha;
    if (maximumDivisor * ${1 / MAXIMUM_SPECTRAL_POISSON_CONDITION_NUMBER} > minimumDivisor) {
      atomicOr(&rangeState[rangeStateOffset], 1u);
    }
  }
  `
      : ''
  }
  let realWord = spectrum[spectrumOffset + 2u * index];
  let imaginaryWord = spectrum[spectrumOffset + 2u * index + 1u];
  var real = SpectralValue(0.0, 0);
  var imaginary = SpectralValue(0.0, 0);
  if (exponentBits(realWord) == 255u || exponentBits(imaginaryWord) == 255u) {
    atomicOr(&rangeState[rangeStateOffset], 1u);
  } else if (validAlpha(alphaBits) && ${retained}) {
    // Fold reflected bins identically. sin^2 avoids cancellation in the first modes.
    let columnFrequency = min(column, ${width}u - column);
    let rowFrequency = min(row, ${height}u - row);
    let columnSine = sin(3.14159265358979323846 * f32(columnFrequency) / ${width}.0);
    let rowSine = sin(3.14159265358979323846 * f32(rowFrequency) / ${height}.0);
    let eigenvalue = coefficients[coefficientsOffset] * (columnSine * columnSine) +
      coefficients[coefficientsOffset + 1u] * (rowSine * rowSine);
    let divisorWord = bitcast<u32>(eigenvalue + bitcast<f32>(alphaBits));
    let divisorExponent = exponentBits(divisorWord);
    if (divisorExponent == 0u || divisorExponent == 255u) {
      atomicOr(&rangeState[rangeStateOffset], 1u);
    } else {
      let denominator = unpackSpectralValue(divisorWord);
      real = divideSpectralValues(unpackSpectralValue(realWord), denominator);
      imaginary = divideSpectralValues(unpackSpectralValue(imaginaryWord), denominator);
      let bias = ${SPECTRAL_POISSON_RESPONSE_EXPONENT_BIAS};
      atomicMax(&groupResponseExponent, max(
        select(0u, u32(real.exponent + bias), real.significand != 0.0),
        select(0u, u32(imaginary.exponent + bias), imaginary.significand != 0.0)
      ));
    }
  }
  spectrum[spectrumOffset + 2u * index] = bitcast<u32>(real.exponent);
  spectrum[spectrumOffset + 2u * index + 1u] = bitcast<u32>(imaginary.exponent);
  divided[dividedOffset + 2u * index] = real.significand;
  divided[dividedOffset + 2u * index + 1u] = imaginary.significand;
}
workgroupBarrier();
if (localInvocationIndex == 0u) {
  let maximum = atomicLoad(&groupResponseExponent);
  if (maximum != 0u) { atomicMax(&rangeState[rangeStateOffset + 1u], maximum); }
}
`;
}
