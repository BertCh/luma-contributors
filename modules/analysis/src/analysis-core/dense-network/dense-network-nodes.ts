// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUMatMul, GPUTranspose} from '@luma.gl/graph/gpu-primitives';
import {COMPENSATED_SUM_WGSL} from '../kernels/compensated-sum-wgsl';
import {
  GPU_FITTING_GRADIENT_TILE_ROWS,
  GPUFittingGradientSums
} from '../kernels/gpu-fitting-gradient-sums';
import {createWGSLKernelNode, type WGSLKernelBinding} from '../kernels/wgsl-kernel-nodes';
import {
  DENSE_NETWORK_GRADIENT_PARTIAL_WORDS,
  DENSE_NETWORK_MAXIMUM_FREQUENCY,
  DENSE_NETWORK_MINIMUM_FREQUENCY,
  DENSE_NETWORK_MINIMUM_POSITIVE_CONTROL,
  DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS,
  DENSE_NETWORK_NORMALIZATION_WORDS,
  DENSE_NETWORK_SQUARED_LOSS_PARTIAL_WORDS,
  getDenseNetworkActivationCode,
  type GPUDenseNetworkLayout
} from './dense-network-parameters';
import {DENSE_NETWORK_LAYER_WGSL} from './dense-network-layer-wgsl';
import type {DenseNetworkSnapshot} from './gpu-dense-network';

type FloatView = GraphDataView<'float32'>;
type Layer = GPUDenseNetworkLayout['layers'][number];

const SCALE_POWER_WGSL = `
// Adjust the exponent directly so a power-of-two factor outside the normal range
// cannot flush or overflow before multiplication.
fn denseNetworkScalePower(value: f32, power: i32) -> f32 {
  let bits = bitcast<u32>(value);
  let exponent = i32((bits >> 23u) & 255u);
  if (exponent == 255 || (bits & 0x7fffffffu) == 0u) { return value; }
  if (exponent == 0) { return ldexp(value, min(power, 128)); }
  let shifted = exponent + power;
  if (shifted >= 255) { return getNaN(); }
  let significand = bits & 0x807fffffu;
  if (shifted > 0) { return bitcast<f32>(significand | (u32(shifted) << 23u)); }
  if (shifted < -23) { return 0.0; }
  return ldexp(bitcast<f32>(significand | 0x00800000u), shifted - 1);
}`;

const NORMALIZATION_GRADIENT_WGSL = `${SCALE_POWER_WGSL}
fn denseNetworkScaleAdjoint(adjoint: f32, inverseFactor: f32, scalePower: i32) -> f32 {
  if (!isFiniteValue(adjoint) || !isFiniteValue(inverseFactor)) { return getNaN(); }
  let parts = frexp(adjoint);
  return denseNetworkScalePower(parts.fract * inverseFactor, parts.exp - scalePower);
}

fn denseNetworkAttenuateAdjoint(adjoint: f32, epsilon: f32, inverseFactor: f32, scalePower: i32) -> f32 {
  if (!isFiniteValue(adjoint) || !isFiniteValue(inverseFactor) || !isFiniteValue(epsilon)) { return getNaN(); }
  if (adjoint == 0.0) { return 0.0; }
  let adjointParts = frexp(adjoint);
  let epsilonParts = frexp(epsilon);
  let fraction = adjointParts.fract * epsilonParts.fract * inverseFactor * inverseFactor * inverseFactor;
  // The affine derivative along the centered direction is adjoint * epsilon / deviation^3.
  return denseNetworkScalePower(fraction, adjointParts.exp + epsilonParts.exp - 3 * scalePower);
}`;

const SQUARED_LOSS_WGSL = `${SCALE_POWER_WGSL}
// A partial represents largestMagnitude^2 * scaledSquares without squaring the magnitude.
fn denseNetworkMergeSquares(first: vec2f, second: vec2f) -> vec2f {
  if (!isFiniteValue(first.x) || !isFiniteValue(second.x)) { return vec2f(getNaN(), 0.0); }
  let largest = max(first.x, second.x);
  if (largest == 0.0) { return vec2f(0.0); }
  let ratio = min(first.x, second.x) / largest;
  let largestSquares = select(second.y, first.y, first.x >= second.x);
  let smallerSquares = select(first.y, second.y, first.x >= second.x);
  return vec2f(largest, largestSquares + smallerSquares * ratio * ratio);
}

fn denseNetworkMeanSquares(partial: vec2f, count: f32) -> f32 {
  if (!isFiniteValue(partial.x) || partial.x == 0.0) { return partial.x; }
  let magnitude = frexp(partial.x);
  return denseNetworkScalePower(magnitude.fract * magnitude.fract * (partial.y / count), 2 * magnitude.exp);
}`;

function read(name: string, view: FloatView): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read'};
}

function write(name: string, view: FloatView): WGSLKernelBinding {
  return {name, view, type: 'f32', access: 'read_write'};
}

export function getDenseNetworkNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: DenseNetworkSnapshot,
  layout: GPUDenseNetworkLayout
): readonly GPUCommandNode<Parameters>[] {
  const {rowCount, inputs, parameters, controls, output, backward} = props;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const scratch = (name: string, length: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', length);
  const append = (
    name: string,
    variant: string,
    invocationCount: number,
    bindings: WGSLKernelBinding[],
    body: string,
    declarations = ''
  ) => {
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-${name}`,
        operation: 'GPUDenseNetwork',
        variant,
        invocationCount,
        bindings,
        declarations: DENSE_NETWORK_LAYER_WGSL + declarations,
        body
      })
    );
  };

  const complete = output.status.complete;
  const certificate: WGSLKernelBinding = {
    name: 'complete',
    view: complete,
    type: 'atomic<u32>',
    access: 'read_write'
  };
  const controlChecks = layout.layers.flatMap((layer, index) => [
    ...(layer.activation === 'sine' ? [getSineFrequencyCheck(2 * index)] : []),
    ...(layer.scaleOffset === undefined ? [] : [getPositiveControlCheck(2 * index + 1)])
  ]);
  if (backward?.loss === 'huber')
    controlChecks.push(getPositiveControlCheck(2 * layout.layers.length));
  append(
    'initialize-complete',
    'initialize-complete',
    1,
    [certificate, ...(controlChecks.length ? [read('controls', controls)] : [])],
    `atomicStore(&complete[completeOffset], select(0u, 1u, ${controlChecks.join(' && ') || 'true'}));`
  );

  const forward = [];
  let previous = inputs;
  for (const [layerIndex, layer] of layout.layers.entries()) {
    const prefix = `layer-${layerIndex}`;
    const {inputWidth, width, biasOffset, scaleOffset, shiftOffset} = layer;
    const weightView = getSlice(graph, parameters, layer.weightOffset, inputWidth * width);
    const layerLength = rowCount * width;
    const products = scratch(`${prefix}-products`, layerLength);
    const predictions =
      layerIndex === layout.layers.length - 1
        ? output.predictions
        : scratch(`${prefix}-predictions`, layerLength);
    const preactivation =
      backward && layer.activation !== 'identity'
        ? scratch(`${prefix}-preactivation`, layerLength)
        : undefined;
    const centeredValues =
      backward && scaleOffset !== undefined
        ? scratch(`${prefix}-centered`, layerLength)
        : undefined;
    const relativeValues =
      scaleOffset !== undefined ? scratch(`${prefix}-relative-values`, layerLength) : undefined;
    const normalization =
      scaleOffset !== undefined
        ? scratch(`${prefix}-normalization`, rowCount * DENSE_NETWORK_NORMALIZATION_WORDS)
        : undefined;
    const activation = getDenseNetworkActivationCode(layer.activation);
    const useSine = layer.activation === 'sine';
    const frequency = useSine ? `controls[controlsOffset + ${2 * layerIndex}u]` : '1.0';
    nodes.push(
      ...new GPUMatMul({
        id: `${id}-${prefix}-product`,
        left: previous,
        right: weightView,
        output: products,
        m: rowCount,
        k: inputWidth,
        n: width
      }).getCommandNodes(graph)
    );

    if (normalization && relativeValues) {
      // Separate storage writes keep the shader compiler from folding the relative mean into
      // the large anchor or regrouping the biased-channel difference across the bias addition.
      append(
        `${prefix}-bias`,
        'layer-norm-bias',
        layerLength,
        [write('products', products), read('model', parameters)],
        `
  let channel = index % ${width}u;
  products[productsOffset + index] += model[modelOffset + ${biasOffset}u + channel];`
      );
      append(
        `${prefix}-relative-values`,
        'layer-norm-relative-values',
        layerLength,
        [read('products', products), write('relativeValues', relativeValues)],
        `
  let rowStart = (index / ${width}u) * ${width}u;
  relativeValues[relativeValuesOffset + index] = products[productsOffset + index] - products[productsOffset + rowStart];`
      );
      append(
        `${prefix}-normalization`,
        'layer-norm-statistics',
        rowCount,
        [
          read('relativeValues', relativeValues),
          read('controls', controls),
          write('normalization', normalization)
        ],
        `
  let rowStart = relativeValuesOffset + index * ${width}u;
  let epsilon = controls[controlsOffset + ${2 * layerIndex + 1}u];
  let epsilonRoot = sqrt(epsilon);
  var scale = epsilonRoot;
  for (var channel = 0u; channel < ${width}u; channel++) {
    scale = max(scale, abs(relativeValues[rowStart + channel]));
  }
  let scalePower = frexp(min(scale, 0x1.fffffep127f)).exp - 1;
  var relativeMean = 0.0;
  for (var channel = 0u; channel < ${width}u; channel++) {
    relativeMean += denseNetworkScalePower(relativeValues[rowStart + channel], -scalePower) / ${width}.0;
  }
  var squared = 0.0;
  for (var channel = 0u; channel < ${width}u; channel++) {
    let centered = denseNetworkScalePower(relativeValues[rowStart + channel], -scalePower) - relativeMean;
    squared += (centered / ${width}.0) * centered;
  }
  let variance = squared;
  let scaledEpsilonRoot = denseNetworkScalePower(epsilonRoot, -scalePower);
  let stabilized = variance + scaledEpsilonRoot * scaledEpsilonRoot;
  var inverseStandardDeviation = getNaN();
  if (isFiniteValue(stabilized) && stabilized > 0.0) {
    inverseStandardDeviation = inverseSqrt(stabilized);
  }
  let statistics = normalizationOffset + ${DENSE_NETWORK_NORMALIZATION_WORDS}u * index;
  normalization[statistics] = relativeMean;
  normalization[statistics + 1u] = variance;
  normalization[statistics + 2u] = inverseStandardDeviation;
  normalization[statistics + 3u] = f32(scalePower);`,
        SCALE_POWER_WGSL
      );
    }
    append(
      `${prefix}-activation`,
      'layer-activation',
      layerLength,
      [
        read('model', parameters),
        ...(normalization && relativeValues
          ? [read('relativeValues', relativeValues), read('normalization', normalization)]
          : [read('products', products)]),
        ...(useSine ? [read('controls', controls), certificate] : []),
        write('predictions', predictions),
        ...(preactivation ? [write('preactivation', preactivation)] : []),
        ...(centeredValues ? [write('centeredValues', centeredValues)] : [])
      ],
      `
  let channel = index % ${width}u;
  ${
    normalization
      ? `
  let statistics = normalizationOffset + ${DENSE_NETWORK_NORMALIZATION_WORDS}u * (index / ${width}u);
  let scalePower = i32(normalization[statistics + 3u]);
  let centered = denseNetworkScalePower(relativeValues[relativeValuesOffset + index], -scalePower) - normalization[statistics];
  let normalized = centered * normalization[statistics + 2u];
  let value = denseNetworkLayerNormAffine(normalized, model[modelOffset + ${scaleOffset}u + channel],
    model[modelOffset + ${shiftOffset}u + channel]);
  ${centeredValues ? 'centeredValues[centeredValuesOffset + index] = centered;' : ''}`
      : `let value = products[productsOffset + index] + model[modelOffset + ${biasOffset}u + channel];`
  }
  ${
    useSine
      ? `
  let phase = denseNetworkSinePhase(value, ${frequency});
  var prediction = getNaN();
  if (isFiniteValue(phase)) {
    prediction = sin(phase);
  } else {
    atomicAnd(&complete[completeOffset], 0u);
  }
  predictions[predictionsOffset + index] = prediction;`
      : `predictions[predictionsOffset + index] = denseNetworkActivate(value, ${activation}u, ${frequency});`
  }
  ${preactivation ? 'preactivation[preactivationOffset + index] = value;' : ''}`,
      normalization ? SCALE_POWER_WGSL : ''
    );
    if (backward) {
      forward.push({
        layer,
        weightView,
        previous,
        preactivation,
        centeredValues,
        normalization,
        activation,
        useSine,
        frequency
      });
    }
    previous = predictions;
  }

  let summedLoss: FloatView | undefined;
  if (backward) {
    let incoming: FloatView;
    if (backward.targets) {
      const {targets, loss} = backward;
      const {outputWidth} = layout;
      incoming = scratch('loss-derivatives', rowCount * outputWidth);
      summedLoss = scratch('summed-loss', 1);
      const lossInputs = [read('predictions', output.predictions), read('expectedValues', targets)];
      if (loss === 'huber') {
        const rowLoss = scratch('row-loss', rowCount);
        append(
          'loss',
          'huber-loss',
          rowCount,
          [
            ...lossInputs,
            read('controls', controls),
            write('derivatives', incoming),
            write('rowLoss', rowLoss)
          ],
          `
  let first = index * ${outputWidth}u;
  let scale = 1.0 / ${rowCount * outputWidth}.0;
  let delta = controls[controlsOffset + ${2 * layout.layers.length}u];
  var total = 0.0;
  for (var channel = 0u; channel < ${outputWidth}u; channel++) {
    let element = first + channel;
    let prediction = predictions[predictionsOffset + element];
    let expectedValue = expectedValues[expectedValuesOffset + element];
    if ((prediction > 0.0 && expectedValue < 0.0) || (prediction < 0.0 && expectedValue > 0.0)) {
      let larger = max(abs(prediction), abs(expectedValue));
      let smaller = min(abs(prediction), abs(expectedValue));
      if (larger > delta || smaller > delta - larger) {
        // Halve magnitudes through exponent bits so fast math cannot recreate the overflowing sum.
        let halfMagnitude = denseNetworkHalfMagnitude(larger) + denseNetworkHalfMagnitude(smaller);
        let scaledDelta = delta * scale;
        total += (2.0 * scaledDelta) * (halfMagnitude - 0.25 * delta);
        derivatives[derivativesOffset + element] = select(-scaledDelta, scaledDelta, prediction > 0.0);
        continue;
      }
    }
    let residual = prediction - expectedValue;
    let magnitude = abs(residual);
    let quadratic = min(magnitude, delta);
    total += (quadratic * scale) * (magnitude - 0.5 * quadratic);
    derivatives[derivativesOffset + element] = sign(residual) * quadratic * scale;
  }
  rowLoss[rowLossOffset + index] = total;`
        );
        nodes.push(
          ...new GPUFittingGradientSums({
            id: `${id}-sum-loss`,
            rowCount,
            parameterCount: 1,
            gradients: rowLoss,
            output: {sums: summedLoss}
          }).getCommandNodes(graph)
        );
      } else {
        const elementCount = rowCount * outputWidth;
        append(
          'loss',
          'mean-squared-loss-derivatives',
          elementCount,
          [...lossInputs, write('derivatives', incoming)],
          `
  let residual = predictions[predictionsOffset + index] - expectedValues[expectedValuesOffset + index];
  derivatives[derivativesOffset + index] = residual * (2.0 / ${elementCount}.0);`
        );
        const words = DENSE_NETWORK_SQUARED_LOSS_PARTIAL_WORDS;
        const tileElements = GPU_FITTING_GRADIENT_TILE_ROWS * outputWidth;
        let tileCount = Math.ceil(rowCount / GPU_FITTING_GRADIENT_TILE_ROWS);
        let partials =
          tileCount === 1 ? summedLoss : scratch('squared-loss-tiles', tileCount * words);
        const writeSquares = (final: boolean) =>
          final
            ? `destination[destinationOffset + index] = denseNetworkMeanSquares(total, ${elementCount}.0);`
            : `let destinationIndex = destinationOffset + index * ${words}u;
  destination[destinationIndex] = total.x;
  destination[destinationIndex + 1u] = total.y;`;
        append(
          'squared-loss-tiles',
          'squared-loss-row-tiles',
          tileCount,
          [...lossInputs, write('destination', partials)],
          `
  let first = index * ${tileElements}u;
  let end = min(first + ${tileElements}u, ${elementCount}u);
  var total = vec2f(0.0);
  for (var element = first; element < end; element++) {
    let residual = predictions[predictionsOffset + element] - expectedValues[expectedValuesOffset + element];
    total = denseNetworkMergeSquares(total, vec2f(abs(residual), 1.0));
  }
  ${writeSquares(tileCount === 1)}`,
          SQUARED_LOSS_WGSL
        );
        let level = 0;
        while (tileCount > 1) {
          const nextCount = Math.ceil(tileCount / 2);
          const next =
            nextCount === 1
              ? summedLoss
              : scratch(`squared-loss-reduced-${level}`, nextCount * words);
          append(
            `squared-loss-merge-${level++}`,
            'squared-loss-pairwise-merge',
            nextCount,
            [read('source', partials), write('destination', next)],
            `
  let first = 2u * index;
  let sourceIndex = sourceOffset + first * ${words}u;
  var total = vec2f(source[sourceIndex], source[sourceIndex + 1u]);
  if (first + 1u < ${tileCount}u) {
    let second = sourceIndex + ${words}u;
    total = denseNetworkMergeSquares(total, vec2f(source[second], source[second + 1u]));
  }
  ${writeSquares(nextCount === 1)}`,
            SQUARED_LOSS_WGSL
          );
          partials = next;
          tileCount = nextCount;
        }
      }
    } else {
      incoming = backward.outputGradients;
    }

    for (let layerIndex = forward.length - 1; layerIndex >= 0; layerIndex--) {
      const {
        layer,
        weightView,
        previous,
        preactivation,
        centeredValues,
        normalization,
        activation,
        useSine,
        frequency
      } = forward[layerIndex];
      const prefix = `layer-${layerIndex}`;
      const {inputWidth, width, scaleOffset} = layer;
      const layerLength = rowCount * width;
      let activationGradient = incoming;
      if (preactivation) {
        activationGradient = scratch(`${prefix}-activation-gradient`, layerLength);
        append(
          `${prefix}-activation-gradient`,
          'activation-gradient',
          layerLength,
          [
            read('upstream', incoming),
            read('preactivation', preactivation),
            ...(useSine ? [read('controls', controls)] : []),
            write('activationGradient', activationGradient)
          ],
          `
  activationGradient[activationGradientOffset + index] = denseNetworkActivationAdjoint(
    preactivation[preactivationOffset + index], ${activation}u, ${frequency}, upstream[upstreamOffset + index]);`
        );
      }

      let affineGradient = activationGradient;
      if (centeredValues && normalization) {
        // For two channels the entire zero-mean subspace is the centered direction.
        const normalizationGradient =
          width === 2
            ? undefined
            : scratch(
                `${prefix}-normalization-gradient`,
                rowCount * DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS
              );
        affineGradient = scratch(`${prefix}-affine-gradient`, layerLength);
        if (normalizationGradient)
          append(
            `${prefix}-normalization-gradient`,
            'layer-norm-gradient-statistics',
            rowCount,
            [
              read('activationGradient', activationGradient),
              read('centeredValues', centeredValues),
              read('model', parameters),
              read('normalization', normalization),
              write('rowGradient', normalizationGradient)
            ],
            `
  let rowStart = index * ${width}u;
  let variance = normalization[normalizationOffset + ${DENSE_NETWORK_NORMALIZATION_WORDS}u * index + 1u];
  let anchorGradient = activationGradient[activationGradientOffset + rowStart] *
    model[modelOffset + ${scaleOffset}u];
  var inverseDeviation = 0.0;
  if (variance >= 0x1p-126f) { inverseDeviation = inverseSqrt(variance); }
  var meanGradient = 0.0;
  var projected = 0.0;
  for (var channel = 0u; channel < ${width}u; channel++) {
    let gradient = activationGradient[activationGradientOffset + rowStart + channel] *
      model[modelOffset + ${scaleOffset}u + channel];
    let relativeGradient = gradient - anchorGradient;
    let unitCentered = centeredValues[centeredValuesOffset + rowStart + channel] * inverseDeviation;
    meanGradient += relativeGradient / ${width}.0;
    projected += (relativeGradient / ${width}.0) * unitCentered;
  }
  let statistics = rowGradientOffset + ${DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS}u * index;
  rowGradient[statistics] = meanGradient;
  rowGradient[statistics + 1u] = projected;
  rowGradient[statistics + 2u] = inverseDeviation;`
          );
        append(
          `${prefix}-affine-gradient`,
          'layer-norm-affine-gradient',
          layerLength,
          [
            read('activationGradient', activationGradient),
            read('model', parameters),
            read('controls', controls),
            ...(normalizationGradient
              ? [read('centeredValues', centeredValues), read('rowGradient', normalizationGradient)]
              : []),
            read('normalization', normalization),
            write('affineGradient', affineGradient)
          ],
          `
  let row = index / ${width}u;
  let channel = index % ${width}u;
  let gradient = activationGradient[activationGradientOffset + index] *
    model[modelOffset + ${scaleOffset}u + channel];
  let normalizationStatistics = normalizationOffset + ${DENSE_NETWORK_NORMALIZATION_WORDS}u * row;
  let inverseFactor = normalization[normalizationStatistics + 2u];
  let scalePower = i32(normalization[normalizationStatistics + 3u]);
  let epsilon = controls[controlsOffset + ${2 * layerIndex + 1}u];
  ${
    normalizationGradient
      ? `let anchorGradient = activationGradient[activationGradientOffset + row * ${width}u] *
    model[modelOffset + ${scaleOffset}u];
  let relativeGradient = gradient - anchorGradient;
  let gradientStatistics = rowGradientOffset + ${DENSE_NETWORK_NORMALIZATION_GRADIENT_WORDS}u * row;
  let meanGradient = rowGradient[gradientStatistics];
  let unitCentered = centeredValues[centeredValuesOffset + index] * rowGradient[gradientStatistics + 2u];
  let parallel = unitCentered * rowGradient[gradientStatistics + 1u];
  let orthogonal = (relativeGradient - meanGradient) - parallel;
  let orthogonalGradient = denseNetworkScaleAdjoint(orthogonal, inverseFactor, scalePower);
  let stabilizedGradient = orthogonalGradient + denseNetworkAttenuateAdjoint(parallel, epsilon, inverseFactor, scalePower);`
      : `let peer = 1u - channel;
  let peerGradient = activationGradient[activationGradientOffset + row * 2u + peer] *
    model[modelOffset + ${scaleOffset}u + peer];
  let centeredGradient = 0.5 * gradient - 0.5 * peerGradient;
  let stabilizedGradient = denseNetworkAttenuateAdjoint(centeredGradient, epsilon, inverseFactor, scalePower);`
  }
  affineGradient[affineGradientOffset + index] = stabilizedGradient;`,
          NORMALIZATION_GRADIENT_WGSL
        );
      }

      const weightCount = inputWidth * width;
      const termCount = weightCount + (centeredValues ? 3 : 1) * width;
      const destination = getSlice(
        graph,
        backward.parameterGradients,
        layer.weightOffset,
        termCount
      );
      let tileCount = Math.ceil(rowCount / GPU_FITTING_GRADIENT_TILE_ROWS);
      const words = DENSE_NETWORK_GRADIENT_PARTIAL_WORDS;
      let partials =
        tileCount === 1
          ? destination
          : scratch(`${prefix}-partials`, tileCount * termCount * words);
      append(
        `${prefix}-partials`,
        'parameter-gradient-row-tiles',
        tileCount * termCount,
        [
          read('layerInputs', previous),
          read('affineGradient', affineGradient),
          ...(centeredValues && normalization
            ? [
                read('activationGradient', activationGradient),
                read('centeredValues', centeredValues),
                read('normalization', normalization)
              ]
            : []),
          write('partials', partials)
        ],
        getGradientTileBody(layer, rowCount, weightCount, termCount, tileCount === 1),
        COMPENSATED_SUM_WGSL
      );
      let level = 0;
      while (tileCount > 1) {
        const nextCount = Math.ceil(tileCount / 2);
        const next =
          nextCount === 1
            ? destination
            : scratch(`${prefix}-reduced-${level}`, nextCount * termCount * words);
        append(
          `${prefix}-gradient-merge-${level++}`,
          'parameter-gradient-pairwise-merge',
          nextCount * termCount,
          [read('partials', partials), write('merged', next)],
          `
  let term = index % ${termCount}u;
  let first = 2u * (index / ${termCount}u);
  let sourceIndex = partialsOffset + (first * ${termCount}u + term) * ${words}u;
  var total = vec2f(partials[sourceIndex], partials[sourceIndex + 1u]);
  if (first + 1u < ${tileCount}u) {
    let second = sourceIndex + ${termCount * words}u;
    total = addCompensatedValue(total, partials[second]);
    total.y += partials[second + 1u];
  }
  ${writeGradientPartial('merged', nextCount === 1)}`,
          COMPENSATED_SUM_WGSL
        );
        partials = next;
        tileCount = nextCount;
      }

      const transposed = scratch(`${prefix}-transposed-weights`, weightCount);
      incoming =
        layerIndex === 0
          ? backward.inputGradients
          : scratch(`${prefix}-input-gradient`, rowCount * inputWidth);
      nodes.push(
        ...new GPUTranspose({
          id: `${id}-${prefix}-transpose`,
          input: weightView,
          output: transposed,
          rows: inputWidth,
          columns: width
        }).getCommandNodes(graph)
      );
      nodes.push(
        ...new GPUMatMul({
          id: `${id}-${prefix}-input-gradient`,
          left: affineGradient,
          right: transposed,
          output: incoming,
          m: rowCount,
          k: width,
          n: inputWidth
        }).getCommandNodes(graph)
      );
    }
  }

  const checkedViews: [string, FloatView][] = [
    ['batchInputs', inputs],
    ['model', parameters],
    ['predictions', output.predictions]
  ];
  if (backward)
    checkedViews.push(
      ['upstream', backward.outputGradients ?? backward.targets],
      ['parameterGradient', backward.parameterGradients],
      ['inputGradient', backward.inputGradients]
    );
  if (summedLoss) checkedViews.push(['summedLoss', summedLoss]);
  let tileOffset = 0;
  const checks = checkedViews.map(([name, view]) => {
    const firstTile = tileOffset;
    tileOffset += Math.ceil(view.length / GPU_FITTING_GRADIENT_TILE_ROWS);
    return `
  if (index < ${tileOffset}u) {
    let first = (index - ${firstTile}u) * ${GPU_FITTING_GRADIENT_TILE_ROWS}u;
    let end = min(first + ${GPU_FITTING_GRADIENT_TILE_ROWS}u, ${view.length}u);
    for (var element = first; element < end; element++) {
      if (!isFiniteValue(${name}[${name}Offset + element])) {
        atomicAnd(&complete[completeOffset], 0u);
        break;
      }
    }
    return;
  }`;
  });
  append(
    'check-complete',
    'check-finite-result',
    tileOffset,
    [certificate, ...checkedViews.map(([name, view]) => read(name, view))],
    checks.join('\n')
  );
  if (summedLoss && backward?.meanLoss) {
    append(
      'publish-loss',
      'publish-certified-loss',
      1,
      [
        {name: 'complete', view: complete, type: 'u32', access: 'read'},
        read('summedLoss', summedLoss),
        write('meanLoss', backward.meanLoss)
      ],
      `meanLoss[meanLossOffset] = select(getNaN(), summedLoss[summedLossOffset], complete[completeOffset] == 1u);`
    );
  }
  return nodes;
}

function getSineFrequencyCheck(offset: number): string {
  const value = `controls[controlsOffset + ${offset}u]`;
  return `(isFiniteValue(${value}) && ${value} >= ${DENSE_NETWORK_MINIMUM_FREQUENCY} &&
    ${value} <= ${DENSE_NETWORK_MAXIMUM_FREQUENCY}.0)`;
}

function getPositiveControlCheck(offset: number): string {
  const value = `controls[controlsOffset + ${offset}u]`;
  return `(isFiniteValue(${value}) && ${value} >= ${DENSE_NETWORK_MINIMUM_POSITIVE_CONTROL})`;
}

function getSlice<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  view: FloatView,
  first: number,
  length: number
): FloatView {
  return graph.createDataView(view.buffer, {
    format: 'float32',
    length,
    byteOffset: view.byteOffset + first * 4
  });
}

function getGradientTileBody(
  layer: Layer,
  rowCount: number,
  weightCount: number,
  termCount: number,
  final: boolean
): string {
  const {inputWidth, width, scaleOffset} = layer;
  return `
  let term = index % ${termCount}u;
  let channel = term % ${width}u;
  let firstRow = (index / ${termCount}u) * ${GPU_FITTING_GRADIENT_TILE_ROWS}u;
  let end = min(firstRow + ${GPU_FITTING_GRADIENT_TILE_ROWS}u, ${rowCount}u);
  var total = vec2f(0.0);
  for (var row = firstRow; row < end; row++) {
    let element = row * ${width}u + channel;
    var contribution = 0.0;
    if (term < ${weightCount}u) {
      let inputChannel = term / ${width}u;
      contribution = layerInputs[layerInputsOffset + row * ${inputWidth}u + inputChannel] *
        affineGradient[affineGradientOffset + element];
    } ${scaleOffset === undefined ? 'else' : `else if (term < ${weightCount + width}u)`} {
      contribution = affineGradient[affineGradientOffset + element];
    } ${
      scaleOffset === undefined
        ? ''
        : `else if (term < ${weightCount + 2 * width}u) {
      let inverseStandardDeviation = normalization[normalizationOffset + ${DENSE_NETWORK_NORMALIZATION_WORDS}u * row + 2u];
      let normalized = centeredValues[centeredValuesOffset + element] * inverseStandardDeviation;
      contribution = activationGradient[activationGradientOffset + element] * normalized;
    } else {
      contribution = activationGradient[activationGradientOffset + element];
    }`
    }
    total = addCompensatedValue(total, contribution);
  }
  ${writeGradientPartial('partials', final)}`;
}

function writeGradientPartial(destination: string, final: boolean): string {
  return final
    ? `${destination}[${destination}Offset + index] = getCompensated(total);`
    : `let destinationIndex = ${destination}Offset + index * ${DENSE_NETWORK_GRADIENT_PARTIAL_WORDS}u;
  ${destination}[destinationIndex] = total.x;
  ${destination}[destinationIndex + 1u] = total.y;`;
}
