// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUGraphDataView as GraphDataView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../analysis-core/kernels/addition-rounding-error-wgsl';
import {GUARDED_ATAN2_WGSL} from '../../analysis-core/kernels/wgsl-common';
import type {GPURasterPansharpenMetricsOutput} from './gpu-raster-pansharpen';
import {
  getPansharpenSpectrumRead,
  PANSHARPEN_SPECTRUM_WGSL,
  type PansharpenSpectra
} from './pansharpen-kernels';
import {createPansharpenQualityNodes, MAXIMUM_COMPONENT_WGSL} from './pansharpen-quality-kernels';
import {
  createPansharpenMomentNodes,
  getPansharpenMomentCodecs,
  PANSHARPEN_METRICS_STATE_WORDS,
  PANSHARPEN_OPERATION,
  PANSHARPEN_QUALITY_STATE_WORDS
} from './pansharpen-reductions';

export function createPansharpenMetricsNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  width: number,
  height: number,
  bandCount: number,
  fusedSpectra: PansharpenSpectra,
  validity: GraphDataView<'uint32'>,
  referenceSpectra: PansharpenSpectra,
  parameters: GraphDataView<'float32'>,
  output: GPURasterPansharpenMetricsOutput
): GPUCommandNode<Parameters>[] {
  // Each tree writes its own row. A single binding reads both rows for publication.
  const state = createTransientView(
    graph,
    `${id}-metric-state`,
    'uint32',
    PANSHARPEN_METRICS_STATE_WORDS + PANSHARPEN_QUALITY_STATE_WORDS
  );
  const metricsRow = graph.createDataView(state.buffer, {
    format: 'uint32',
    length: PANSHARPEN_METRICS_STATE_WORDS
  });
  const qualityRow = graph.createDataView(state.buffer, {
    format: 'uint32',
    byteOffset: PANSHARPEN_METRICS_STATE_WORDS * Uint32Array.BYTES_PER_ELEMENT,
    length: PANSHARPEN_QUALITY_STATE_WORDS
  });
  const {nodes} = createPansharpenMomentNodes(graph, id, width * height, {
    stage: 'metrics',
    wordCount: PANSHARPEN_METRICS_STATE_WORDS,
    result: metricsRow,
    sampleBindings: [
      getWGSLKernelBinding('fusedSpectra', fusedSpectra),
      getWGSLKernelBinding('referenceSpectra', referenceSpectra),
      getWGSLKernelBinding('validity', validity)
    ],
    declarations: `
${ADDITION_ROUNDING_ERROR_WGSL}
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let firstFraction = f32(first.count) / f32(count);
  let secondFraction = f32(second.count) / f32(count);
  let referenceSum = first.referenceSum + second.referenceSum;
  // Carry terms rounded away before cancellation in a later tile or tree level.
  let correction = vec4f(
${['x', 'y', 'z', 'w'].map(component => `    getAdditionRoundingError(first.referenceSum.${component}, second.referenceSum.${component}, referenceSum.${component})`).join(',\n')}
  );
  // Merge norms on their common scale, keeping squares of tiny normal errors representable.
  let scale = max(first.errorScale, second.errorScale);
  let divisor = select(vec4f(1.0), scale, scale > vec4f(0.0));
  let firstScale = first.errorScale / divisor;
  let secondScale = second.errorScale / divisor;
  return Moments(count, first.angleCount + second.angleCount, first.angleSum + second.angleSum,
    first.referenceMeanFallback * firstFraction + second.referenceMeanFallback * secondFraction,
    referenceSum, first.referenceSumCorrection + second.referenceSumCorrection + correction,
    scale, first.scaledSquaredError * (firstScale * firstScale) +
      second.scaledSquaredError * (secondScale * secondScale));
}
`,
    sampleDeclarations: `
${PANSHARPEN_SPECTRUM_WGSL}
${GUARDED_ATAN2_WGSL}
${MAXIMUM_COMPONENT_WGSL}
fn readPixel(index: u32) -> Moments {
  var moments: Moments;
  if (validity[validityOffset + index] == 0u) { return moments; }
  let fused = ${getPansharpenSpectrumRead('fusedSpectra')};
  let reference = ${getPansharpenSpectrumRead('referenceSpectra')};
  if (!finiteSpectrum(reference)) { return moments; }
  moments.count = 1u;
  moments.referenceMeanFallback = reference;
  moments.referenceSum = reference;
  moments.errorScale = abs(fused - reference);
  moments.scaledSquaredError = select(vec4f(0.0), vec4f(1.0), moments.errorScale > vec4f(0.0));
  let fusedScale = maximumAbsoluteComponent(fused);
  let referenceScale = maximumAbsoluteComponent(reference);
  if (fusedScale > 0.0 && referenceScale > 0.0) {
    let fusedUnit = normalize(fused / fusedScale);
    let referenceUnit = normalize(reference / referenceScale);
    moments.angleSum = abs(guardedAtan2(length(fusedUnit - referenceUnit),
      length(fusedUnit + referenceUnit))) * 114.59155902616465;
    moments.angleCount = 1u;
  }
  return moments;
}
`
  });
  nodes.push(
    ...createPansharpenQualityNodes(
      graph,
      id,
      width,
      height,
      Boolean(output.q4),
      fusedSpectra,
      validity,
      referenceSpectra,
      qualityRow
    )
  );

  const names = ['rmse', 'uiqi', 'meanUiqi', 'meanSpectralAngle', 'ergas', 'q4'] as const;
  const bandPublication = Array.from(
    {length: bandCount},
    (_, band) => `
let band${band} = computeBandError(moments, ${band}u);
rmse[rmseOffset + ${band}u] = band${band}.error;
uiqi[uiqiOffset + ${band}u] = qualities[${band}u];
relativeErrors[${band}u] = band${band}.relativeError;
qualitySum += qualities[${band}u];`
  ).join('\n');
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-publish-metrics`,
      operation: PANSHARPEN_OPERATION,
      variant: 'publish-metrics',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('momentWords', state),
        getWGSLKernelBinding('parameters', parameters),
        ...names.flatMap(name => {
          const view = output[name];
          return view ? [getWGSLKernelBinding(name, view, 'read_write')] : [];
        })
      ],
      declarations: `
${PANSHARPEN_SPECTRUM_WGSL}
${MAXIMUM_COMPONENT_WGSL}
${getPansharpenMomentCodecs('metrics', 'momentWords')}
${getPansharpenMomentCodecs('quality', 'momentWords', undefined, 'QualityMoments')}
struct BandError { error: f32, relativeError: f32 }
fn computeBandError(moments: Moments, band: u32) -> BandError {
  var result = BandError(missing(), missing());
  if (moments.count == 0u) { return result; }
  if (finite(moments.errorScale[band]) && finite(moments.scaledSquaredError[band])) {
    result.error = moments.errorScale[band] *
      sqrt(moments.scaledSquaredError[band] / f32(moments.count));
  }
  let referenceSum = moments.referenceSum[band] + moments.referenceSumCorrection[band];
  // The weighted mean still represents same-sign data whose unnormalized sum overflows.
  var referenceMean = moments.referenceMeanFallback[band];
  if (finite(referenceSum)) { referenceMean = referenceSum / f32(moments.count); }
  if (result.error == 0.0 && referenceMean == 0.0) {
    result.relativeError = 0.0;
  } else if (finite(result.error) && finite(referenceMean) && abs(referenceMean) > 0.0) {
    result.relativeError = result.error / abs(referenceMean);
  }
  return result;
}
`,
      body: `
let moments = decodeMoments(momentWordsOffset);
let quality = decodeQualityMoments(momentWordsOffset + ${PANSHARPEN_METRICS_STATE_WORDS}u);
var qualities = vec4f(missing());
if (quality.uiqiWindowCount > 0u) { qualities = quality.uiqiSum / f32(quality.uiqiWindowCount); }
var relativeErrors = vec4f(0.0);
var qualitySum = 0.0;
${bandPublication}
meanUiqi[meanUiqiOffset] = qualitySum / ${bandCount}.0;
var angle = missing();
if (moments.angleCount > 0u) { angle = clamp(moments.angleSum / f32(moments.angleCount), 0.0, 180.0); }
meanSpectralAngle[meanSpectralAngleOffset] = angle;
let resolutionRatio = parameters[parametersOffset + 5u];
var ergasValue = missing();
if (finiteSpectrum(relativeErrors) && finite(resolutionRatio) && resolutionRatio > 0.0 && resolutionRatio <= 1.0) {
  let errorScale = maximumAbsoluteComponent(relativeErrors);
  ergasValue = 0.0;
  if (errorScale > 0.0) {
    ergasValue = (100.0 * resolutionRatio * length(relativeErrors / errorScale) / sqrt(${bandCount}.0)) * errorScale;
    if (!finite(ergasValue)) { ergasValue = missing(); }
  }
}
ergas[ergasOffset] = ergasValue;
${
  output.q4
    ? `
var jointQuality = missing();
if (quality.q4BlockCount > 0u) { jointQuality = quality.q4Sum / f32(quality.q4BlockCount); }
q4[q4Offset] = jointQuality;`
    : ''
}
`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish-metric-status`,
      operation: PANSHARPEN_OPERATION,
      variant: 'publish-metric-status',
      invocationCount: 1,
      bindings: [
        getWGSLKernelBinding('momentWords', state),
        getWGSLKernelBinding('validCount', output.status.validCount, 'read_write'),
        getWGSLKernelBinding(
          'spectralAngleValidCount',
          output.status.spectralAngleValidCount,
          'read_write'
        )
      ],
      body: `
validCount[validCountOffset] = momentWords[momentWordsOffset];
spectralAngleValidCount[spectralAngleValidCountOffset] = momentWords[momentWordsOffset + 1u];
`
    })
  );
  return nodes;
}
