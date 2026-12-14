// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createFixedPointClearNode,
  createFixedPointScaleNodes,
  FIXED_POINT_WGSL,
  FIXED_POINT_WORD_COUNT,
  getFixedPointAtomicAddWGSL,
  getFixedPointHeadroomBits
} from '../../analysis-core/kernels/fixed-point-accumulator';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPU_SPLAT_CHANGE_CLASS_APPEARED,
  GPU_SPLAT_CHANGE_CLASS_DISAPPEARED,
  GPU_SPLAT_CHANGE_CLASS_GAIN,
  GPU_SPLAT_CHANGE_CLASS_LOSS,
  GPU_SPLAT_CHANGE_CLASS_NO_DATA,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
  GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE,
  type GPUSplatChangeDetectionOutput
} from './gpu-splat-change-detection';
import {SPLAT_COVARIANCE_WGSL} from './splat-covariance-wgsl';

// Both markers publish as class 5. Only the nonfinite-input marker increments nonfinitePixelCount.
const NONFINITE_INPUT_PIXEL = 6;
const MISSING_VARIANCE_PIXEL = 7;
const EPOCH_NONFINITE = '2.0';
const EPOCH_OUT_OF_DOMAIN = '3.0';
const EPOCH_MISSING_VARIANCE = '4.0';
const VOLUME_WORKGROUP_SIZE = 64;
// Reserve the eighth core WebGPU storage binding for the output flag.
const LOSS_PORTS_PER_NODE = 7;

/** Validated epoch views in the single packed layout used by the kernels. @internal */
export type SplatChangeEpochInput = {
  surface: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  perspective: boolean;
  variance?: GraphDataView<'float32'>;
  varianceValidity?: GraphDataView<'uint32'>;
  opacity?: GraphDataView<'float32'>;
  opacityValidity?: GraphDataView<'uint32'>;
  colors?: GraphDataView<'float32x4'>;
  colorValidity?: GraphDataView<'uint32'>;
};

/** One producer indicator and the value that would certify no loss. @internal */
export type SplatChangeLossPort = {
  path: string;
  view: GraphDataView<'uint32'>;
  completeValue: 0 | 1;
};

/** Validated kernel configuration. @internal */
export type SplatChangeNodeProps = {
  before: SplatChangeEpochInput;
  after: SplatChangeEpochInput;
  parameters: GraphDataView<'float32'>;
  output: GPUSplatChangeDetectionOutput;
  lossPorts: readonly SplatChangeLossPort[];
};

/** A requested loss output always has a writer, even with no supplied evidence. @internal */
export function getSplatChangeLossNodeCount(portCount: number): number {
  return Math.max(1, Math.ceil(portCount / LOSS_PORTS_PER_NODE));
}

function createEpochNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  epoch: SplatChangeEpochInput,
  prepared: GraphDataView<'float32x3'>
): GPUCommandNode<Parameters> {
  const {surface, validity, perspective, variance, varianceValidity, opacity, opacityValidity} =
    epoch;
  return createWGSLKernelNode(graph, {
    id: `${id}-prepare-${name}`,
    operation: id,
    invocationCount: prepared.length,
    bindings: [
      getWGSLKernelBinding('surface', surface),
      getWGSLKernelBinding('epochValidity', validity),
      ...(variance ? [getWGSLKernelBinding('variance', variance)] : []),
      ...(varianceValidity ? [getWGSLKernelBinding('varianceValidity', varianceValidity)] : []),
      ...(opacity ? [getWGSLKernelBinding('opacity', opacity)] : []),
      ...(opacityValidity ? [getWGSLKernelBinding('opacityValidity', opacityValidity)] : []),
      getWGSLKernelBinding('prepared', prepared, 'read_write')
    ],
    declarations: SPLAT_COVARIANCE_WGSL,
    body: /* wgsl */ `
let base = preparedOffset + 3u * index;
prepared[base] = 0.0;
prepared[base + 1u] = 0.0;
prepared[base + 2u] = 0.0;
if (epochValidity[epochValidityOffset + index] == 0u) { return; }

let observation = surface[surfaceOffset + index];
let finiteSurface = isSplatFinite(observation);
${perspective ? 'if (finiteSurface && observation <= 0.0) { return; }' : ''}
let hasVariance = ${varianceValidity ? 'varianceValidity[varianceValidityOffset + index] != 0u' : 'true'};
var dispersion = 0.0;
${variance ? 'if (hasVariance) { dispersion = variance[varianceOffset + index]; }' : ''}
var finite = finiteSurface && isSplatFinite(dispersion);
var inDomain = dispersion >= 0.0;
${
  opacity
    ? /* wgsl */ `
if (${opacityValidity ? 'opacityValidity[opacityValidityOffset + index] != 0u' : 'true'}) {
  let coverage = opacity[opacityOffset + index];
  finite = finite && isSplatFinite(coverage);
  inDomain = inDomain && coverage >= 0.0 && coverage <= 1.0;
}
`
    : ''
}
if (!finite) {
  prepared[base + 2u] = ${EPOCH_NONFINITE};
  return;
}
if (!inDomain) {
  prepared[base + 2u] = ${EPOCH_OUT_OF_DOMAIN};
  return;
}
prepared[base] = observation;
prepared[base + 1u] = dispersion;
prepared[base + 2u] = select(${EPOCH_MISSING_VARIANCE}, 1.0, hasVariance);`
  });
}

function createEpochColorValidationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  colors: GraphDataView<'float32x4'>,
  colorValidity: GraphDataView<'uint32'> | undefined,
  prepared: GraphDataView<'float32x3'>
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id: `${id}-validate-color-${name}`,
    operation: id,
    invocationCount: prepared.length,
    bindings: [
      getWGSLKernelBinding('colors', colors),
      ...(colorValidity ? [getWGSLKernelBinding('colorValidity', colorValidity)] : []),
      getWGSLKernelBinding('prepared', prepared, 'read_write')
    ],
    declarations: SPLAT_COVARIANCE_WGSL,
    body: /* wgsl */ `
let state = preparedOffset + 3u * index + 2u;
if (prepared[state] == 0.0${colorValidity ? ' || colorValidity[colorValidityOffset + index] == 0u' : ''}) {
  return;
}
let color = colorsOffset + 4u * index;
if (!isSplatFinite(colors[color]) || !isSplatFinite(colors[color + 1u]) ||
    !isSplatFinite(colors[color + 2u]) || !isSplatFinite(colors[color + 3u])) {
  prepared[state] = ${EPOCH_NONFINITE};
}`
  });
}

function createComparisonNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: SplatChangeNodeProps,
  before: GraphDataView<'float32x3'>,
  after: GraphDataView<'float32x3'>,
  classified: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {difference, levelOfDetection, significance, validity} = props.output;
  return createWGSLKernelNode(graph, {
    id: `${id}-compare`,
    operation: id,
    invocationCount: classified.length,
    bindings: [
      getWGSLKernelBinding('before', before),
      getWGSLKernelBinding('after', after),
      getWGSLKernelBinding('parameters', props.parameters),
      getWGSLKernelBinding('difference', difference, 'read_write'),
      getWGSLKernelBinding('levelOfDetection', levelOfDetection, 'read_write'),
      getWGSLKernelBinding('significance', significance, 'read_write'),
      getWGSLKernelBinding('validity', validity, 'read_write'),
      getWGSLKernelBinding('classified', classified, 'read_write')
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
const MAXIMUM_SIGNIFICANCE: f32 = ${GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE}.0;

fn isNonnegativeFinite(value: f32) -> bool {
  return isSplatFinite(value) && value >= 0.0;
}

fn scaleNonnegative(value: f32, exponent: i32) -> f32 {
  if (value == 0.0) { return 0.0; }
  let parts = frexp(value);
  return ldexp(parts.fract, parts.exp - exponent);
}

fn getDetectionLevel(beforeVariance: f32, afterVariance: f32, registrationError: f32,
    confidence: f32) -> f32 {
  let maximumVariance = max(beforeVariance, afterVariance);
  if (maximumVariance == 0.0 && registrationError == 0.0) { return 0.0; }

  // Scale the original variances by 2^(-2 * scaleExponent). Each retains its original
  // significand when comparable in size. Sum before taking the only square root.
  var scaleExponent = -149;
  if (maximumVariance > 0.0) {
    scaleExponent = (frexp(maximumVariance).exp + 1) >> 1u;
  }
  if (registrationError > 0.0) {
    scaleExponent = max(scaleExponent, frexp(registrationError).exp);
  }
  let scaledBeforeVariance = scaleNonnegative(beforeVariance, 2 * scaleExponent);
  let scaledAfterVariance = scaleNonnegative(afterVariance, 2 * scaleExponent);
  let scaledRegistration = scaleNonnegative(registrationError, scaleExponent);
  let combinedVariance = scaledBeforeVariance + scaledAfterVariance;
  let normalizedDeviation = sqrt(combinedVariance + scaledRegistration * scaledRegistration);
  let multiplier = frexp(confidence);
  let product = frexp(normalizedDeviation * multiplier.fract);
  let exponent = product.exp + scaleExponent + multiplier.exp;
  if (exponent > 128) { return -1.0; }
  return ldexp(product.fract, exponent);
}

fn getSignificance(change: f32, detectionLevel: f32, confidence: f32) -> f32 {
  if (change == 0.0) { return 0.0; }
  let direction = select(-1.0, 1.0, change > 0.0);
  if (detectionLevel == 0.0) { return direction * MAXIMUM_SIGNIFICANCE; }
  // Divide only normalized mantissas. A tiny level cannot underflow the divisor or overflow z.
  let numerator = frexp(abs(change));
  let multiplier = frexp(confidence);
  let divisor = frexp(detectionLevel);
  if (divisor.fract == 0.0) { return direction * MAXIMUM_SIGNIFICANCE; }
  let quotient = frexp(numerator.fract * multiplier.fract / divisor.fract);
  let exponent = numerator.exp + multiplier.exp - divisor.exp + quotient.exp;
  if (exponent > 20) { return direction * MAXIMUM_SIGNIFICANCE; }
  return direction * min(MAXIMUM_SIGNIFICANCE, ldexp(quotient.fract, exponent));
}
`,
    body: /* wgsl */ `
let beforeBase = beforeOffset + 3u * index;
let afterBase = afterOffset + 3u * index;
let beforeState = before[beforeBase + 2u];
let afterState = after[afterBase + 2u];
difference[differenceOffset + index] = 0.0;
levelOfDetection[levelOfDetectionOffset + index] = 0.0;
significance[significanceOffset + index] = 0.0;
validity[validityOffset + index] = 0u;
classified[classifiedOffset + index] = ${GPU_SPLAT_CHANGE_CLASS_NO_DATA}u;
if (beforeState == ${EPOCH_NONFINITE} || afterState == ${EPOCH_NONFINITE}) {
  classified[classifiedOffset + index] = ${NONFINITE_INPUT_PIXEL}u;
  return;
}
if ((beforeState == 0.0 && afterState == 0.0) ||
    beforeState == ${EPOCH_OUT_OF_DOMAIN} || afterState == ${EPOCH_OUT_OF_DOMAIN}) { return; }

let confidence = parameters[parametersOffset];
let registrationError = parameters[parametersOffset + 1u];
let detectionFloor = parameters[parametersOffset + 2u];
let colorThreshold = parameters[parametersOffset + 3u];
let cellArea = parameters[parametersOffset + 4u];
if (!isSplatFinite(confidence) ||
    confidence < 0x1p-126f || !isNonnegativeFinite(registrationError) ||
    !isNonnegativeFinite(detectionFloor) || !isNonnegativeFinite(colorThreshold) ||
    !isNonnegativeFinite(cellArea)) {
  return;
}
if (beforeState == 0.0) {
  classified[classifiedOffset + index] = ${GPU_SPLAT_CHANGE_CLASS_APPEARED}u;
  return;
}
if (afterState == 0.0) {
  classified[classifiedOffset + index] = ${GPU_SPLAT_CHANGE_CLASS_DISAPPEARED}u;
  return;
}

let change = after[afterBase] - before[beforeBase];
if (!isSplatFinite(change)) { return; }
if (beforeState == ${EPOCH_MISSING_VARIANCE} || afterState == ${EPOCH_MISSING_VARIANCE}) {
  difference[differenceOffset + index] = change;
  classified[classifiedOffset + index] = ${MISSING_VARIANCE_PIXEL}u;
  return;
}
let computedLevel = getDetectionLevel(before[beforeBase + 1u], after[afterBase + 1u],
  registrationError, confidence);
if (!isSplatFinite(computedLevel) || computedLevel < 0.0) { return; }
let detectionLevel = max(detectionFloor, computedLevel);
var changeCode = ${GPU_SPLAT_CHANGE_CLASS_UNCHANGED}u;
if (change > detectionLevel) { changeCode = ${GPU_SPLAT_CHANGE_CLASS_GAIN}u; }
if (change < -detectionLevel) { changeCode = ${GPU_SPLAT_CHANGE_CLASS_LOSS}u; }
classified[classifiedOffset + index] = changeCode;
difference[differenceOffset + index] = change;
levelOfDetection[levelOfDetectionOffset + index] = detectionLevel;
significance[significanceOffset + index] = getSignificance(change, detectionLevel, confidence);
validity[validityOffset + index] = 1u;`
  });
}

function createColorNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: SplatChangeNodeProps,
  before: GraphDataView<'float32x4'>,
  after: GraphDataView<'float32x4'>,
  classified: GraphDataView<'uint32'>
): GPUCommandNode<Parameters> {
  const {colorDifference, colorChanged} = props.output;
  const beforeMask = props.before.colorValidity;
  const afterMask = props.after.colorValidity;
  return createWGSLKernelNode(graph, {
    id: `${id}-color`,
    operation: id,
    invocationCount: classified.length,
    bindings: [
      getWGSLKernelBinding('before', before),
      getWGSLKernelBinding('after', after),
      ...(beforeMask ? [getWGSLKernelBinding('beforeMask', beforeMask)] : []),
      ...(afterMask ? [getWGSLKernelBinding('afterMask', afterMask)] : []),
      getWGSLKernelBinding('classified', classified),
      getWGSLKernelBinding('parameters', props.parameters),
      ...(colorDifference
        ? [getWGSLKernelBinding('colorDifference', colorDifference, 'read_write')]
        : []),
      ...(colorChanged ? [getWGSLKernelBinding('colorChanged', colorChanged, 'read_write')] : [])
    ],
    declarations: /* wgsl */ `
${SPLAT_COVARIANCE_WGSL}
const MAXIMUM_COLOR_DISTANCE: f32 = 0x1.fffffep127f;

fn getColorDistance(delta: vec3f) -> f32 {
  let absolute = abs(delta);
  let largest = max(max(absolute.x, absolute.y), absolute.z);
  if (largest == 0.0) { return 0.0; }
  if (!isSplatFinite(largest)) { return -1.0; }
  let scaleExponent = max(frexp(largest).exp, -126);
  let normalized = frexp(length(ldexp(absolute, vec3i(-scaleExponent))));
  let exponent = normalized.exp + scaleExponent;
  if (exponent > 128) { return -1.0; }
  return ldexp(normalized.fract, exponent);
}`,
    body: /* wgsl */ `
let code = classified[classifiedOffset + index];
var distance = 0.0;
var exceeds = false;
let hasSurfacePair = code <= ${GPU_SPLAT_CHANGE_CLASS_LOSS}u || code == ${MISSING_VARIANCE_PIXEL}u;
if (hasSurfacePair${beforeMask ? ' && beforeMask[beforeMaskOffset + index] != 0u' : ''}${afterMask ? ' && afterMask[afterMaskOffset + index] != 0u' : ''}) {
  let beforeWord = beforeOffset + 4u * index;
  let afterWord = afterOffset + 4u * index;
  let beforeColor = vec3f(before[beforeWord], before[beforeWord + 1u], before[beforeWord + 2u]);
  let afterColor = vec3f(after[afterWord], after[afterWord + 1u], after[afterWord + 2u]);
  let measuredDistance = getColorDistance(afterColor - beforeColor);
  let finite = isSplatFinite(measuredDistance) && measuredDistance >= 0.0;
  distance = select(MAXIMUM_COLOR_DISTANCE, measuredDistance, finite);
  exceeds = !finite || distance > parameters[parametersOffset + 3u];
}
${colorDifference ? 'colorDifference[colorDifferenceOffset + index] = distance;' : ''}
${
  colorChanged
    ? `colorChanged[colorChangedOffset + index] =
  u32(code == ${GPU_SPLAT_CHANGE_CLASS_UNCHANGED}u && exceeds);`
    : ''
}`
  });
}

function createVolumeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: SplatChangeNodeProps,
  name: string,
  code: number,
  sign: string,
  output: GraphDataView<'float32'>,
  terms: GraphDataView<'float32'>,
  scale: GraphDataView<'uint32'>,
  words: GraphDataView<'uint32'>
): GPUCommandNode<Parameters>[] {
  const {changeClass, difference} = props.output;
  const prefix = `${id}-${name}`;
  const headroom = getFixedPointHeadroomBits(terms.length);
  return [
    createWGSLKernelNode(graph, {
      id: `${prefix}-terms`,
      operation: id,
      invocationCount: terms.length,
      bindings: [
        getWGSLKernelBinding('changeClass', changeClass),
        getWGSLKernelBinding('difference', difference),
        getWGSLKernelBinding('parameters', props.parameters),
        getWGSLKernelBinding('terms', terms, 'read_write')
      ],
      body: /* wgsl */ `
var volume = 0.0;
if (changeClass[changeClassOffset + index] == ${code}u) {
  volume = difference[differenceOffset + index] * parameters[parametersOffset + 4u];
}
terms[termsOffset + index] = volume;`
    }),
    ...createFixedPointScaleNodes(graph, {
      id: `${prefix}-scale`,
      operation: id,
      values: terms,
      scale
    }),
    createFixedPointClearNode(graph, {id: `${prefix}-clear`, operation: id, words}),
    createWGSLKernelNode(graph, {
      id: `${prefix}-accumulate`,
      operation: id,
      invocationCount: terms.length,
      workgroupSize: VOLUME_WORKGROUP_SIZE,
      guardIndex: false,
      bindings: [
        getWGSLKernelBinding('terms', terms),
        getWGSLKernelBinding('scale', scale),
        getWGSLKernelBinding('words', words, 'atomic')
      ],
      declarations: /* wgsl */ `
${FIXED_POINT_WGSL}
${getFixedPointAtomicAddWGSL('words')}
var<workgroup> partials: array<vec4u, ${VOLUME_WORKGROUP_SIZE}>;
`,
      body: /* wgsl */ `
let lane = localInvocationIndex;
var entry = vec4u(0u);
if (index < INVOCATION_COUNT) {
  let value = terms[termsOffset + index];
  if ((bitcast<u32>(value) & 0x7fffffffu) >= 0x7f800000u) {
    entry.w = 1u;
  } else {
    let unit = getFixedPointUnitExponent(scale[scaleOffset], ${headroom}u);
    entry = vec4u(quantizeFixedPoint(value, unit), 0u);
  }
}
partials[lane] = entry;
workgroupBarrier();
// Workgroup tree, then one integer atomic add per group to limit global contention.
for (var stride = ${VOLUME_WORKGROUP_SIZE / 2}u; stride > 0u; stride /= 2u) {
  if (lane < stride) {
    let left = partials[lane];
    let right = partials[lane + stride];
    partials[lane] = vec4u(addFixedPoint(left.xyz, right.xyz), left.w | right.w);
  }
  workgroupBarrier();
}
if (lane == 0u) {
  let total = partials[0];
  addFixedPointToWords(0u, total.xyz);
  if (total.w != 0u) { atomicOr(&words[wordsOffset + ${FIXED_POINT_WORD_COUNT}u], total.w); }
}`
    }),
    createWGSLKernelNode(graph, {
      id: `${prefix}-publish`,
      operation: id,
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('scale', scale),
        getWGSLKernelBinding('words', words),
        getWGSLKernelBinding('volume', output, 'read_write')
      ],
      declarations: FIXED_POINT_WGSL,
      body: /* wgsl */ `
let unit = getFixedPointUnitExponent(scale[scaleOffset], ${headroom}u);
var value = getFixedPointFloat(vec3u(words[wordsOffset], words[wordsOffset + 1u], words[wordsOffset + 2u]), unit);
if (words[wordsOffset + ${FIXED_POINT_WORD_COUNT}u] != 0u) {
  var infinityBits = ${sign};
  value = bitcast<f32>(infinityBits);
}
volume[volumeOffset] = value;`
    })
  ];
}

/** Declares the per-epoch checks, pixel outputs and parallel scalar summaries. @internal */
export function createSplatChangeDetectionNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: SplatChangeNodeProps,
  pixelCount: number
): GPUCommandNode<Parameters>[] {
  const {output} = props;
  const {status, changeClass} = output;
  const before = createTransientView(graph, `${id}-before`, 'float32x3', pixelCount);
  const after = createTransientView(graph, `${id}-after`, 'float32x3', pixelCount);
  const classified = createTransientView(graph, `${id}-classified`, 'uint32', pixelCount);
  const reductionFields = [
    [
      'changedCount',
      status.changedCount,
      `code >= ${GPU_SPLAT_CHANGE_CLASS_GAIN}u && code <= ${GPU_SPLAT_CHANGE_CLASS_DISAPPEARED}u`
    ],
    ['gainCount', status.gainCount, `code == ${GPU_SPLAT_CHANGE_CLASS_GAIN}u`],
    ['lossCount', status.lossCount, `code == ${GPU_SPLAT_CHANGE_CLASS_LOSS}u`],
    ['nonfinitePixelCount', status.nonfinitePixelCount, `code == ${NONFINITE_INPUT_PIXEL}u`]
  ] as const;
  const reductions = reductionFields.map(([name, view, predicate]) => ({
    name,
    view,
    predicate,
    flags: createTransientView(graph, `${id}-${name}-flags`, 'uint32', pixelCount)
  }));
  const nodes = [
    createEpochNode(graph, id, 'before', props.before, before),
    createEpochNode(graph, id, 'after', props.after, after)
  ];
  for (const [name, {colors, colorValidity}, prepared] of [
    ['before', props.before, before],
    ['after', props.after, after]
  ] as const) {
    if (colors) {
      nodes.push(createEpochColorValidationNode(graph, id, name, colors, colorValidity, prepared));
    }
  }
  nodes.push(
    createComparisonNode(graph, id, props, before, after, classified),
    createWGSLKernelNode(graph, {
      id: `${id}-classes`,
      operation: id,
      invocationCount: pixelCount,
      bindings: [
        getWGSLKernelBinding('classified', classified),
        getWGSLKernelBinding('changeClass', changeClass, 'read_write'),
        ...reductions.map(({name, flags}) => getWGSLKernelBinding(name, flags, 'read_write'))
      ],
      body: /* wgsl */ `
let code = classified[classifiedOffset + index];
changeClass[changeClassOffset + index] = min(code, ${GPU_SPLAT_CHANGE_CLASS_NO_DATA}u);
${reductions.map(({name, predicate}) => `${name}[${name}Offset + index] = u32(${predicate});`).join('\n')}`
    })
  );
  for (const {name, view, flags} of reductions) {
    nodes.push(
      ...new GPUReduction({
        id: `${id}-${name}`,
        input: flags,
        output: view,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
  }
  const candidateOverflow = status.candidateOverflow;
  if (candidateOverflow) {
    for (let batch = 0; batch < getSplatChangeLossNodeCount(props.lossPorts.length); batch++) {
      const start = batch * LOSS_PORTS_PER_NODE;
      const ports = props.lossPorts.slice(start, start + LOSS_PORTS_PER_NODE);
      const lossConditions = ports.map(
        ({completeValue}, index) => `loss${index}[loss${index}Offset] != ${completeValue}u`
      );
      if (batch > 0) lossConditions.unshift('candidateOverflow[candidateOverflowOffset] != 0u');
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${id}-candidate-overflow-${batch}`,
          operation: id,
          invocationCount: 1,
          bindings: [
            ...ports.map(({view}, index) => getWGSLKernelBinding(`loss${index}`, view)),
            getWGSLKernelBinding('candidateOverflow', candidateOverflow, 'read_write')
          ],
          body: `candidateOverflow[candidateOverflowOffset] = ${lossConditions.length ? `u32(${lossConditions.join(' || ')})` : '0u'};`
        })
      );
    }
  }
  if (
    (output.colorDifference || output.colorChanged) &&
    props.before.colors &&
    props.after.colors
  ) {
    nodes.push(
      createColorNode(graph, id, props, props.before.colors, props.after.colors, classified)
    );
  }
  if (status.gainVolume || status.lossVolume) {
    const terms = createTransientView(graph, `${id}-volume-terms`, 'float32', pixelCount);
    const scale = createTransientView(graph, `${id}-volume-scale`, 'uint32', 1);
    // Three fixed-point words followed by one flag for an unrepresentable input product.
    const words = createTransientView(
      graph,
      `${id}-volume-words`,
      'uint32',
      FIXED_POINT_WORD_COUNT + 1
    );
    for (const [name, volume, code, sign] of [
      ['gainVolume', status.gainVolume, GPU_SPLAT_CHANGE_CLASS_GAIN, '0x7f800000u'],
      ['lossVolume', status.lossVolume, GPU_SPLAT_CHANGE_CLASS_LOSS, '0xff800000u']
    ] as const) {
      if (volume)
        nodes.push(
          ...createVolumeNodes(graph, id, props, name, code, sign, volume, terms, scale, words)
        );
    }
  }
  return nodes;
}
