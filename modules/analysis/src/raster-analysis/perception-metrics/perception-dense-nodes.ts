// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUReduction, GPUSegmentedReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {VertexFormat} from '@luma.gl/core/api';
import {createContributorTransientView} from '../../analysis-core/kernels/contributor-transient-view';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  DEPTH_ERROR_BODY,
  DEPTH_MEDIAN_RATIO_WGSL,
  DEPTH_METRIC_QUOTIENT_WGSL,
  DEPTH_METRICS_BODY,
  DEPTH_PRODUCT_SCALE_WGSL,
  NORMAL_ANGLE_WGSL
} from './perception-dense-kernels';
import type {PerceptionMetricProps} from './perception-metrics-types';

const OPERATION = 'GPUPerceptionMetrics';
const binding = getWGSLKernelBinding;

export function createDenseMetricNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PerceptionMetricProps<'depth' | 'normals'>
): readonly GPUCommandNode<Parameters>[] {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const rowCount =
    props.metric === 'depth'
      ? props.prediction.storage.values.length
      : props.prediction.values.length;

  const scratch = <Format extends VertexFormat>(name: string, format: Format, length = rowCount) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, format, length);

  function kernel(
    name: string,
    options: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) {
    nodes.push(
      createWGSLKernelNode(graph, {
        ...options,
        id: `${id}-${name}`,
        operation: OPERATION,
        variant: name
      })
    );
  }

  function reduce<Format extends 'uint32' | 'float32'>(
    name: string,
    input: GraphDataView<Format>,
    operation: 'sum' | 'max' = 'sum'
  ): GraphDataView<Format> {
    const output = scratch(name, input.format, 1);
    nodes.push(
      ...new GPUReduction({
        id: `${id}-internal-${name}-reduce`,
        input,
        output,
        operation
      }).getCommandNodes(graph)
    );
    return output;
  }

  const validityBindings: WGSLKernelBinding[] = [];
  const predictionPresent = props.prediction.validity
    ? 'predictionValidity[predictionValidityOffset + index] != 0u'
    : 'true';
  const referencePresent = props.reference.validity
    ? 'referenceValidity[referenceValidityOffset + index] != 0u'
    : 'true';
  if (props.prediction.validity) {
    validityBindings.push(binding('predictionValidity', props.prediction.validity));
  }
  if (props.reference.validity) {
    validityBindings.push(binding('referenceValidity', props.reference.validity));
  }
  const includedRows = scratch('included', 'uint32');
  const outputBindings = [
    binding('metrics', props.output.metrics, 'read_write'),
    binding('validCount', props.output.validCount, 'read_write'),
    binding('validity', props.output.validity, 'read_write')
  ];

  if (props.metric === 'normals') {
    const angleRows = scratch('angles', 'float32');
    const normalFlags = scratch('normal-flags', 'uint32');
    kernel('normal-angles', {
      invocationCount: rowCount,
      bindings: [
        binding('prediction', props.prediction.values),
        binding('reference', props.reference.values),
        ...validityBindings,
        ...(props.mask ? [binding('evaluationMask', props.mask)] : []),
        binding('angleRows', angleRows, 'read_write'),
        binding('normalFlags', normalFlags, 'read_write')
      ],
      declarations: NORMAL_ANGLE_WGSL,
      body: /* wgsl */ `
        var angle = -1.0;
        var belowEleven = false;
        var belowTwentyTwo = false;
        var belowThirty = false;
        if ((${referencePresent})${props.mask ? ' && evaluationMask[evaluationMaskOffset + index] != 0u' : ''}) {
          let referenceBase = referenceOffset + index * 3u;
          let rawExpected = vec3f(
            reference[referenceBase], reference[referenceBase + 1u], reference[referenceBase + 2u]);
          let expected = normalizedMetricNormal(rawExpected);
          if (any(expected != vec3f(0.0))) {
            angle = ${props.missingPrediction === 'exclude' ? '-1.0' : '180.0'};
            if (${predictionPresent}) {
              let predictionBase = predictionOffset + index * 3u;
              let rawPredicted = vec3f(
                prediction[predictionBase], prediction[predictionBase + 1u], prediction[predictionBase + 2u]);
              let predicted = normalizedMetricNormal(rawPredicted);
              if (any(predicted != vec3f(0.0))) {
                angle = guardedAtan2(length(cross(predicted, expected)), dot(predicted, expected))
                  * 57.29577951308232;
                belowEleven = angle < 11.25;
                belowTwentyTwo = angle < 22.5;
                belowThirty = angle < 30.0;
                // The f32 dot/cross and atan2 error near these cutoffs is under
                // 0.001 degrees. Recheck only the nearby cutoff with the packed inputs.
                if (abs(angle - 11.25) <= 0.001) {
                  belowEleven = normalBelowCutoff(rawPredicted, rawExpected, 11.25);
                } else if (abs(angle - 22.5) <= 0.001) {
                  belowTwentyTwo = normalBelowCutoff(rawPredicted, rawExpected, 22.5);
                } else if (abs(angle - 30.0) <= 0.001) {
                  belowThirty = normalBelowCutoff(rawPredicted, rawExpected, 30.0);
                }
              }
            }
          }
        }
        angleRows[angleRowsOffset + index] = angle;
        normalFlags[normalFlagsOffset + index] =
          u32(belowEleven) | (u32(belowTwentyTwo) << 1u) | (u32(belowThirty) << 2u);`
    });
    const usableAngles = scratch('usable-angles', 'float32');
    const underEleven = scratch('under-eleven', 'uint32');
    const underTwentyTwo = scratch('under-twenty-two', 'uint32');
    const underThirty = scratch('under-thirty', 'uint32');
    kernel('normal-thresholds', {
      invocationCount: rowCount,
      bindings: [
        binding('angleRows', angleRows),
        binding('normalFlags', normalFlags),
        binding('usableAngles', usableAngles, 'read_write'),
        binding('underEleven', underEleven, 'read_write'),
        binding('underTwentyTwo', underTwentyTwo, 'read_write'),
        binding('underThirty', underThirty, 'read_write'),
        binding('includedRows', includedRows, 'read_write')
      ],
      body: /* wgsl */ `
        let angle = angleRows[angleRowsOffset + index];
        let included = angle >= 0.0;
        usableAngles[usableAnglesOffset + index] = select(0.0, angle, included);
        let flags = normalFlags[normalFlagsOffset + index];
        underEleven[underElevenOffset + index] = flags & 1u;
        underTwentyTwo[underTwentyTwoOffset + index] = (flags >> 1u) & 1u;
        underThirty[underThirtyOffset + index] = (flags >> 2u) & 1u;
        includedRows[includedRowsOffset + index] = u32(included);`
    });
    kernel('normal-summary', {
      invocationCount: 1,
      bindings: [
        binding('angleSum', reduce('angle-sum', usableAngles)),
        binding('elevenTotal', reduce('eleven-total', underEleven)),
        binding('twentyTwoTotal', reduce('twenty-two-total', underTwentyTwo)),
        binding('thirtyTotal', reduce('thirty-total', underThirty)),
        binding('includedTotal', reduce('included-total', includedRows)),
        ...outputBindings
      ],
      declarations: GET_NAN_WGSL,
      body: /* wgsl */ `
        let population = includedTotal[includedTotalOffset];
        let divisor = f32(max(1u, population));
        let defined = population > 0u;
        metrics[metricsOffset] = select(getNaN(), angleSum[angleSumOffset] / divisor, defined);
        metrics[metricsOffset + 1u] = select(getNaN(), f32(elevenTotal[elevenTotalOffset]) / divisor, defined);
        metrics[metricsOffset + 2u] = select(getNaN(), f32(twentyTwoTotal[twentyTwoTotalOffset]) / divisor, defined);
        metrics[metricsOffset + 3u] = select(getNaN(), f32(thirtyTotal[thirtyTotalOffset]) / divisor, defined);
        validCount[validCountOffset] = population;
        validity[validityOffset] = u32(defined);`
    });
    return nodes;
  }

  const predictionValues = scratch('prediction-values', 'float32');
  const referenceValues = scratch('reference-values', 'float32');
  kernel('depth-usable-pairs', {
    invocationCount: rowCount,
    bindings: [
      binding('prediction', props.prediction.storage.values),
      binding('reference', props.reference.storage.values),
      ...validityBindings,
      binding('predictionValues', predictionValues, 'read_write'),
      binding('referenceValues', referenceValues, 'read_write'),
      binding('includedRows', includedRows, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
      let predicted = prediction[predictionOffset + index];
      let expected = reference[referenceOffset + index];
      let included = (${predictionPresent}) && (${referencePresent}) &&
        isFiniteValue(predicted) && isFiniteValue(expected) &&
        predicted > 0.0 && expected > 0.0;
      predictionValues[predictionValuesOffset + index] = select(0.0, predicted, included);
      referenceValues[referenceValuesOffset + index] = select(0.0, expected, included);
      includedRows[includedRowsOffset + index] = u32(included);`
  });
  const includedTotal = reduce('included-total', includedRows);
  const alignmentScale = scratch('alignment-scale', 'float32', 1);
  const scaleOutput = binding('alignmentScale', alignmentScale, 'read_write');
  if (props.alignment === 'median') {
    const ratioKeys = scratch('ratio-keys', 'uint32');
    const rowIndices = scratch('sort-values', 'uint32');
    const sortedRatios = scratch('sorted-ratios', 'uint32');
    const sortedIndices = scratch('sorted-values', 'uint32');
    kernel('depth-median-keys', {
      invocationCount: rowCount,
      bindings: [
        binding('predictionValues', predictionValues),
        binding('referenceValues', referenceValues),
        binding('ratioKeys', ratioKeys, 'read_write'),
        binding('rowIndices', rowIndices, 'read_write')
      ],
      declarations: DEPTH_MEDIAN_RATIO_WGSL,
      body: /* wgsl */ `
        let predicted = predictionValues[predictionValuesOffset + index];
        let expected = referenceValues[referenceValuesOffset + index];
        var key = 0xffffffffu;
        if (predicted > 0.0) {
          key = depthMedianRatioKey(expected, predicted);
        }
        ratioKeys[ratioKeysOffset + index] = key;
        rowIndices[rowIndicesOffset + index] = index;`
    });
    nodes.push(
      ...new GPUSort({
        id: `${id}-internal-ratio-sort`,
        keys: ratioKeys,
        values: rowIndices,
        outputKeys: sortedRatios,
        outputValues: sortedIndices
      }).getCommandNodes(graph)
    );
    kernel('depth-median-scale', {
      invocationCount: 1,
      bindings: [
        binding('sortedRatios', sortedRatios),
        binding('includedTotal', includedTotal),
        scaleOutput
      ],
      declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
      body: /* wgsl */ `
        let population = includedTotal[includedTotalOffset];
        alignmentScale[alignmentScaleOffset] = getNaN();
        if (population == 0u) { return; }
        let lower = (population - 1u) / 2u;
        let upper = population / 2u;
        let lowerKey = sortedRatios[sortedRatiosOffset + lower];
        let upperKey = sortedRatios[sortedRatiosOffset + upper];
        if (upperKey < 0x7f800000u) {
          let lowerRatio = bitcast<f32>(lowerKey);
          let upperRatio = bitcast<f32>(upperKey);
          alignmentScale[alignmentScaleOffset] = lowerRatio + (upperRatio - lowerRatio) * 0.5;
        } else if (lowerKey < 0x7f800000u && upperKey < 0x80000000u) {
          // Only one middle ratio exceeds f32, and its half can still fit. Decrementing
          // its extended exponent encodes the half directly as an ordinary f32 word.
          let upperHalf = bitcast<f32>(upperKey - 0x00800000u);
          let midpoint = bitcast<f32>(lowerKey) * 0.5 + upperHalf;
          if (isFiniteValue(midpoint)) {
            alignmentScale[alignmentScaleOffset] = midpoint;
          }
        }`
    });
  } else if (props.alignment === 'least-squares') {
    const predictionMaximum = reduce('prediction-maximum', predictionValues, 'max');
    const referenceMaximum = reduce('reference-maximum', referenceValues, 'max');
    const productRows = scratch('scale-products', 'float32');
    const squaredRows = scratch('scale-squares', 'float32');
    const productExponents = scratch('scale-product-exponents', 'uint32');
    kernel('depth-least-squares-terms', {
      invocationCount: rowCount,
      bindings: [
        binding('predictionValues', predictionValues),
        binding('referenceValues', referenceValues),
        binding('predictionMaximum', predictionMaximum),
        binding('referenceMaximum', referenceMaximum),
        binding('productRows', productRows, 'read_write'),
        binding('squaredRows', squaredRows, 'read_write'),
        binding('productExponents', productExponents, 'read_write')
      ],
      declarations: DEPTH_PRODUCT_SCALE_WGSL + DEPTH_METRIC_QUOTIENT_WGSL,
      body: /* wgsl */ `
        let predicted = predictionValues[predictionValuesOffset + index];
        var predictionNormalized = 0.0;
        var referenceNormalized = 0.0;
        var exponent = 0u;
        if (predicted > 0.0) {
          let expected = referenceValues[referenceValuesOffset + index];
          predictionNormalized = divideDepthMetric(predicted, predictionMaximum[predictionMaximumOffset]);
          referenceNormalized = divideDepthMetric(expected, referenceMaximum[referenceMaximumOffset]);
          exponent = u32(depthExponent(predicted) + depthExponent(expected) + PRODUCT_EXPONENT_BIAS);
        }
        productRows[productRowsOffset + index] = predictionNormalized * referenceNormalized;
        squaredRows[squaredRowsOffset + index] = predictionNormalized * predictionNormalized;
        productExponents[productExponentsOffset + index] = exponent;`
    });
    const productSum = reduce('scale-product-sum', productRows);
    const maximumExponent = reduce('scale-maximum-exponent', productExponents, 'max');
    const fallbackProducts = scratch('fallback-products', 'float32');
    // Up to 2^22 normalized products may each flush below 2^-126. Their sum
    // is below one binary32 unit roundoff relative to a product sum >= 2^-80.
    const fallbackCondition = 'productSum[productSumOffset] < 8.271806125530277e-25';
    kernel('depth-least-squares-fallback-products', {
      invocationCount: rowCount,
      bindings: [
        binding('predictionValues', predictionValues),
        binding('referenceValues', referenceValues),
        binding('maximumExponent', maximumExponent),
        binding('productSum', productSum),
        binding('fallbackProducts', fallbackProducts, 'read_write')
      ],
      declarations: DEPTH_PRODUCT_SCALE_WGSL,
      body: /* wgsl */ `
        let predicted = predictionValues[predictionValuesOffset + index];
        var product = 0.0;
        if (predicted > 0.0 && ${fallbackCondition}) {
          let expected = referenceValues[referenceValuesOffset + index];
          let predictionExponent = depthExponent(predicted);
          let referenceExponent = depthExponent(expected);
          let peakExponent = i32(maximumExponent[maximumExponentOffset]) - PRODUCT_EXPONENT_BIAS;
          let significand = depthSignificand(predicted, predictionExponent) *
            depthSignificand(expected, referenceExponent);
          product = ldexp(significand, predictionExponent + referenceExponent - peakExponent);
        }
        fallbackProducts[fallbackProductsOffset + index] = product;`
    });
    kernel('depth-least-squares-scale', {
      invocationCount: 1,
      bindings: [
        binding('productSum', productSum),
        binding('maximumExponent', maximumExponent),
        binding('fallbackSum', reduce('scale-fallback-sum', fallbackProducts)),
        binding('squaredSum', reduce('scale-squared-sum', squaredRows)),
        binding('predictionMaximum', predictionMaximum),
        binding('referenceMaximum', referenceMaximum),
        scaleOutput
      ],
      declarations:
        GET_NAN_WGSL + IS_FINITE_VALUE_WGSL + DEPTH_PRODUCT_SCALE_WGSL + DEPTH_METRIC_QUOTIENT_WGSL,
      body: /* wgsl */ `
        let denominator = squaredSum[squaredSumOffset];
        alignmentScale[alignmentScaleOffset] = getNaN();
        if (denominator <= 0.0) { return; }
        let normalizedScale = productSum[productSumOffset] / denominator;
        let referencePeak = referenceMaximum[referenceMaximumOffset];
        let predictionPeak = predictionMaximum[predictionMaximumOffset];
        if (${fallbackCondition}) {
          let predictionExponent = depthExponent(predictionPeak);
          let predictionSignificand = depthSignificand(predictionPeak, predictionExponent);
          let peakExponent = i32(maximumExponent[maximumExponentOffset]) - PRODUCT_EXPONENT_BIAS;
          let significand = fallbackSum[fallbackSumOffset] /
            (denominator * predictionSignificand * predictionSignificand);
          let significandExponent = depthExponent(significand);
          let scaleExponent = peakExponent - 2 * predictionExponent + significandExponent;
          if (scaleExponent <= 127) {
            alignmentScale[alignmentScaleOffset] = ldexp(depthSignificand(significand, significandExponent), scaleExponent);
          }
          return;
        }
        let scaledPeak = referencePeak * normalizedScale;
        if (!isFiniteValue(scaledPeak) || scaledPeak == 0.0) {
          alignmentScale[alignmentScaleOffset] = divideDepthMetric(referencePeak, predictionPeak) * normalizedScale;
        } else {
          alignmentScale[alignmentScaleOffset] = divideDepthMetric(scaledPeak, predictionPeak);
        }`
    });
  } else {
    kernel('depth-identity-scale', {
      invocationCount: 1,
      bindings: [scaleOutput],
      body: 'alignmentScale[alignmentScaleOffset] = 1.0;'
    });
  }

  const errorRows = scratch('depth-errors', 'float32');
  kernel('depth-errors', {
    invocationCount: rowCount,
    bindings: [
      binding('predictionValues', predictionValues),
      binding('referenceValues', referenceValues),
      binding('alignmentScale', alignmentScale),
      binding('errorRows', errorRows, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: DEPTH_ERROR_BODY
  });
  const errorMaximum = reduce('depth-error-maximum', errorRows, 'max');
  const relativeRows = scratch('relative-errors', 'float32');
  const squareRows = scratch('normalized-squares', 'float32');
  const thresholdRows = scratch('delta-hits', 'uint32');
  const faultRows = scratch('arithmetic-faults', 'uint32');
  kernel('depth-metric-terms', {
    invocationCount: rowCount,
    bindings: [
      binding('referenceValues', referenceValues),
      binding('errorRows', errorRows),
      binding('errorMaximum', errorMaximum),
      binding('includedTotal', includedTotal),
      binding('relativeRows', relativeRows, 'read_write'),
      binding('squareRows', squareRows, 'read_write'),
      binding('faultRows', faultRows, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL + DEPTH_METRIC_QUOTIENT_WGSL,
    body: DEPTH_METRICS_BODY
  });
  kernel('depth-delta-terms', {
    invocationCount: rowCount,
    bindings: [
      binding('predictionValues', predictionValues),
      binding('referenceValues', referenceValues),
      binding('alignmentScale', alignmentScale),
      binding('thresholdRows', thresholdRows, 'read_write')
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
      let predicted = predictionValues[predictionValuesOffset + index];
      let expected = referenceValues[referenceValuesOffset + index];
      let aligned = alignmentScale[alignmentScaleOffset] * predicted;
      var withinThreshold = false;
      if (expected > 0.0 && aligned > 0.0 && isFiniteValue(aligned)) {
        let smaller = min(aligned, expected);
        let larger = max(aligned, expected);
        // Near 1.25 the subtraction is exact for normal f32 operands. A quotient could
        // round an in-range pair up to equality. Equal depths also pass at tiny scales.
        withinThreshold = larger == smaller || larger - smaller < smaller * 0.25;
      }
      thresholdRows[thresholdRowsOffset + index] = u32(withinThreshold);`
  });
  const relativeSum = reduce('relative-sum', relativeRows);
  const squareSum = reduce('square-sum', squareRows);
  const thresholdTotal = reduce('threshold-total', thresholdRows);
  const faultTotal = reduce('fault-total', faultRows);
  const summary = scratch('depth-summary', 'float32x4', 1);
  kernel('depth-summary', {
    invocationCount: 1,
    bindings: [
      binding('relativeSum', relativeSum),
      binding('squareSum', squareSum),
      binding('thresholdTotal', thresholdTotal),
      binding('faultTotal', faultTotal),
      binding('errorMaximum', errorMaximum),
      binding('includedTotal', includedTotal),
      binding('alignmentScale', alignmentScale),
      binding('summary', summary, 'read_write')
    ],
    declarations: GET_NAN_WGSL + IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
      let population = includedTotal[includedTotalOffset];
      let divisor = f32(max(1u, population));
      let relative = relativeSum[relativeSumOffset];
      let rmse = max(0.0, errorMaximum[errorMaximumOffset]) * sqrt(squareSum[squareSumOffset] / divisor);
      let scale = alignmentScale[alignmentScaleOffset];
      let defined = population > 0u && faultTotal[faultTotalOffset] == 0u &&
        isFiniteValue(relative) && isFiniteValue(rmse) && isFiniteValue(scale) && scale > 0.0;
      summary[summaryOffset] = select(getNaN(), relative, defined);
      summary[summaryOffset + 1u] = select(getNaN(), rmse, defined);
      summary[summaryOffset + 2u] = select(getNaN(), f32(thresholdTotal[thresholdTotalOffset]) / divisor, defined);
      summary[summaryOffset + 3u] = select(getNaN(), scale, defined);`
  });
  kernel('depth-publish', {
    invocationCount: 1,
    bindings: [
      binding('summary', summary),
      binding('includedTotal', includedTotal),
      ...outputBindings
    ],
    declarations: IS_FINITE_VALUE_WGSL,
    body: /* wgsl */ `
      metrics[metricsOffset] = summary[summaryOffset];
      metrics[metricsOffset + 1u] = summary[summaryOffset + 1u];
      metrics[metricsOffset + 2u] = summary[summaryOffset + 2u];
      metrics[metricsOffset + 3u] = summary[summaryOffset + 3u];
      validity[validityOffset] = u32(isFiniteValue(summary[summaryOffset]));
      validCount[validCountOffset] = includedTotal[includedTotalOffset];`
  });
  return nodes;
}

export function createMaskMetricNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: PerceptionMetricProps<'masks'>
): readonly GPUCommandNode<Parameters>[] {
  const rows = props.prediction.length;
  const instances = props.output.iou.length;
  const scratch = (name: string, length: number) =>
    createContributorTransientView(graph, `${id}-internal-${name}`, 'uint32', length);
  const nodes: GPUCommandNode<Parameters>[] = [];
  const intersectionRows = scratch('intersection', rows);
  const mask = props.mask;
  const evaluatedRows = mask ? scratch('evaluated', rows) : undefined;
  const unionRows = scratch('union', rows);
  const offsets = scratch('offsets', instances + 1);
  // Each plane is a segment. Offsets describe the whole stack, including the end sentinel.
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mask-terms`,
      operation: OPERATION,
      variant: 'mask-terms',
      invocationCount: rows,
      bindings: [
        binding('prediction', props.prediction),
        binding('reference', props.reference),
        binding('intersectionRows', intersectionRows, 'read_write'),
        binding('unionRows', unionRows, 'read_write'),
        ...(mask && evaluatedRows
          ? [binding('mask', mask), binding('evaluatedRows', evaluatedRows, 'read_write')]
          : [])
      ],
      body: /* wgsl */ `
      let evaluateCell = ${mask ? 'mask[maskOffset + index] != 0u' : 'true'};
      ${mask ? 'evaluatedRows[evaluatedRowsOffset + index] = u32(evaluateCell);' : ''}
      let predicted = prediction[predictionOffset + index] != 0u;
      let expected = reference[referenceOffset + index] != 0u;
      intersectionRows[intersectionRowsOffset + index] = u32(evaluateCell && predicted && expected);
      unionRows[unionRowsOffset + index] = u32(evaluateCell && (predicted || expected));`
    })
  );
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mask-offsets`,
      operation: OPERATION,
      variant: 'mask-offsets',
      invocationCount: offsets.length,
      bindings: [binding('segmentOffsets', offsets, 'read_write')],
      declarations: 'override CELL_COUNT: u32;',
      constants: {CELL_COUNT: props.cellCount},
      body: 'segmentOffsets[segmentOffsetsOffset + index] = index * CELL_COUNT;'
    })
  );
  const segmentedSum = (name: string, input: GraphDataView<'uint32'>) => {
    const output = scratch(name, instances);
    nodes.push(
      ...new GPUSegmentedReduction({
        id: `${id}-internal-${name}-reduce`,
        input,
        segmentOffsets: offsets,
        output,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    return output;
  };
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-mask-summary`,
      operation: OPERATION,
      variant: 'mask-summary',
      invocationCount: instances,
      bindings: [
        binding('intersectionCount', segmentedSum('intersection-count', intersectionRows)),
        binding('unionCount', segmentedSum('union-count', unionRows)),
        ...(evaluatedRows
          ? [binding('evaluatedCount', segmentedSum('evaluated-count', evaluatedRows))]
          : []),
        binding('iou', props.output.iou, 'read_write')
      ],
      declarations: GET_NAN_WGSL,
      body: /* wgsl */ `
      let unionSize = unionCount[unionCountOffset + index];
      let intersectionSize = intersectionCount[intersectionCountOffset + index];
      let score = select(f32(intersectionSize) / f32(max(1u, unionSize)), 1.0, unionSize == 0u);
      iou[iouOffset + index] = ${evaluatedRows ? 'select(getNaN(), score, evaluatedCount[evaluatedCountOffset + index] != 0u)' : 'score'};`
    })
  );
  return nodes;
}
