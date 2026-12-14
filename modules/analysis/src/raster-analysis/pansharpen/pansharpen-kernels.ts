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
import {COMPENSATED_SUM_WGSL} from '../../analysis-core/kernels/compensated-sum-wgsl';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {EMBEDDING_CENTERING_WGSL} from '../../analysis-core/kernels/embedding-centering';
import {
  createPansharpenMomentNodes,
  getPansharpenMomentCodecs,
  PANSHARPEN_GRAM_SCHMIDT_STATE_WORDS,
  PANSHARPEN_OPERATION
} from './pansharpen-reductions';
import type {GPURasterPansharpenMethod} from './pansharpen-parameters';

export type PansharpenSpectra = GraphDataView<'float32x4'>;

export const PANSHARPEN_SPECTRUM_WGSL = `
${RASTER_FINITE_WGSL}
fn finiteSpectrum(spectrum: vec4f) -> bool {
  return finite(spectrum.x) && finite(spectrum.y) && finite(spectrum.z) && finite(spectrum.w);
}
`;

const ANCHORED_SPECTRUM_WGSL = `
${EMBEDDING_CENTERING_WGSL}
fn spectrumAnchorDifference(value: vec4f, anchor: vec4f) -> vec4f {
  return vec4f(
    getEmbeddingAnchorDifference(value.x, anchor.x),
    getEmbeddingAnchorDifference(value.y, anchor.y),
    getEmbeddingAnchorDifference(value.z, anchor.z),
    getEmbeddingAnchorDifference(value.w, anchor.w)
  );
}
`;

export function getPansharpenSpectrumRead(binding: string, index = 'index'): string {
  const position = `${binding}Offset + ${index} * 4u`;
  return `vec4f(${['0u', '1u', '2u', '3u'].map(word => `${binding}[${position} + ${word}]`).join(', ')})`;
}

/** Inactive channels are always zero, keeping the same vector layout for 2–4 bands. */
export function createPansharpenSpectra<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  bands: readonly GraphDataView<'float32'>[]
): {spectra: PansharpenSpectra; node: GPUCommandNode<Parameters>} {
  const spectra = createTransientView(graph, `${id}-spectra`, 'float32x4', cellCount);
  return {
    spectra,
    node: createWGSLKernelNode(graph, {
      id: `${id}-pack`,
      operation: PANSHARPEN_OPERATION,
      variant: 'pack-spectra',
      invocationCount: cellCount,
      bindings: [
        ...bands.map((view, index) => getWGSLKernelBinding(`band${index}`, view)),
        getWGSLKernelBinding('spectra', spectra, 'read_write')
      ],
      body: Array.from(
        {length: 4},
        (_, index) =>
          `spectra[spectraOffset + index * 4u + ${index}u] = ${index < bands.length ? `band${index}[band${index}Offset + index]` : '0.0'};`
      ).join('\n')
    })
  };
}

function getWeightDeclarations(bandCount: number): string {
  return `
fn readWeights() -> vec4f {
  let weights = vec4f(${Array.from({length: 4}, (_, index) => (index < bandCount ? `parameters[parametersOffset + ${index}u]` : '0.0')).join(', ')});
  let weightSum = dot(weights, vec4f(1.0));
  if (!finiteSpectrum(weights) || any(weights < vec4f(0.0)) || !finite(weightSum) || weightSum <= 0.0) {
    return vec4f(missing());
  }
  return weights;
}

fn weightedIntensity(spectrum: vec4f, weights: vec4f) -> f32 {
  return dot(spectrum, weights) / dot(weights, vec4f(1.0));
}
`;
}

export function createPansharpenGramSchmidtNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  bandCount: number,
  spectra: PansharpenSpectra,
  pan: GraphDataView<'float32'>,
  parameters: GraphDataView<'float32'>
) {
  const weightBinding = getWGSLKernelBinding('parameters', parameters);
  return createPansharpenMomentNodes(graph, id, cellCount, {
    stage: 'gram-schmidt',
    wordCount: PANSHARPEN_GRAM_SCHMIDT_STATE_WORDS,
    sampleBindings: [
      getWGSLKernelBinding('spectra', spectra),
      getWGSLKernelBinding('pan', pan),
      weightBinding
    ],
    mergeBindings: [weightBinding],
    // Chan's merge in coordinates relative to a supported sample. Rebase the second tree
    // onto the first sample before merging means; never round large means back into source units.
    declarations: `
${PANSHARPEN_SPECTRUM_WGSL}
${ANCHORED_SPECTRUM_WGSL}
${getWeightDeclarations(bandCount)}
fn mergeMoments(first: Moments, second: Moments) -> Moments {
  if (first.count == 0u) { return second; }
  if (second.count == 0u) { return first; }
  let count = first.count + second.count;
  let fraction = f32(second.count) / f32(count);
  let weight = f32(first.count) * fraction;
  let bandDifference = spectrumAnchorDifference(second.bandAnchor, first.bandAnchor) +
    (second.bandMeanOffset - first.bandMeanOffset);
  // Center each band before mixing. Absolute intensities can round to the same value.
  let intensityDifference = weightedIntensity(bandDifference, readWeights());
  let hasIntensityContrast = first.hasIntensityContrast | second.hasIntensityContrast |
    select(0u, 1u, intensityDifference != 0.0);
  let panDifference = getEmbeddingAnchorDifference(second.panAnchor, first.panAnchor) +
    (second.panMeanOffset - first.panMeanOffset);
  return Moments(count, first.bandAnchor, first.bandMeanOffset + bandDifference * fraction,
    first.bandCovariance + second.bandCovariance + (bandDifference * intensityDifference) * weight,
    hasIntensityContrast, first.panAnchor,
    first.panMeanOffset + panDifference * fraction,
    first.intensitySquares + second.intensitySquares + intensityDifference * intensityDifference * weight,
    first.panSquares + second.panSquares + panDifference * panDifference * weight);
}
`,
    sampleDeclarations: `
fn readPixel(index: u32) -> Moments {
  var moments: Moments;
  let spectrum = ${getPansharpenSpectrumRead('spectra')};
  let panValue = pan[panOffset + index];
  if (!finiteSpectrum(spectrum) || !finite(panValue)) { return moments; }
  let weights = readWeights();
  if (!finiteSpectrum(weights)) { return moments; }
  if (!finite(weightedIntensity(spectrum, weights))) { return moments; }
  moments.count = 1u;
  moments.bandAnchor = spectrum;
  moments.panAnchor = panValue;
  return moments;
}
`
  });
}

/** The clipped box residual is the average of center-minus-neighbor differences. */
export function createPansharpenHighPassNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  width: number,
  height: number,
  boxFilterSize: number,
  pan: GraphDataView<'float32'>
): {node: GPUCommandNode<Parameters>; residual: GraphDataView<'float32'>} {
  const radius = (boxFilterSize - 1) / 2;
  const residual = createTransientView(graph, `${id}-high-pass-pan`, 'float32', width * height);
  const node = createWGSLKernelNode(graph, {
    id: `${id}-box-filter`,
    operation: PANSHARPEN_OPERATION,
    variant: 'box-residual',
    invocationCount: width * height,
    bindings: [
      getWGSLKernelBinding('pan', pan),
      getWGSLKernelBinding('residual', residual, 'read_write')
    ],
    declarations: RASTER_FINITE_WGSL + COMPENSATED_SUM_WGSL,
    body: `
let center = pan[panOffset + index];
if (!finite(center)) { residual[residualOffset + index] = missing(); return; }
let column = i32(index % ${width}u);
let row = i32(index / ${width}u);
var count = 0u;
var differenceSum = vec2f(0.0);
// Both loops are bounded by boxFilterSize (at most 17 cells per axis).
for (var neighborRow = max(row - ${radius}i, 0); neighborRow <= min(row + ${radius}i, ${height - 1}i); neighborRow++) {
  for (var neighborColumn = max(column - ${radius}i, 0); neighborColumn <= min(column + ${radius}i, ${width - 1}i); neighborColumn++) {
    let neighbor = pan[panOffset + u32(neighborRow) * ${width}u + u32(neighborColumn)];
    if (finite(neighbor)) {
      let difference = center - neighbor;
      // Retain terms lost in both the subtraction and the sum of the differences.
      differenceSum = addCompensatedValue(differenceSum, difference);
      differenceSum.y += getAdditionRoundingError(center, -neighbor, difference);
      count++;
    }
  }
}
residual[residualOffset + index] = getCompensated(differenceSum) / f32(count);
`
  });
  return {node, residual};
}

type FusionKernelInputs = {
  id: string;
  method: GPURasterPansharpenMethod;
  cellCount: number;
  bandCount: number;
  spectra: PansharpenSpectra;
  pan: GraphDataView<'float32'>;
  parameters: GraphDataView<'float32'>;
  gramSchmidtMoments?: GraphDataView<'uint32'>;
  highPassPan?: GraphDataView<'float32'>;
  fused: PansharpenSpectra;
  validity: GraphDataView<'uint32'>;
};

export function createPansharpenFusionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  options: FusionKernelInputs
): GPUCommandNode<Parameters> {
  const {
    id,
    method,
    cellCount,
    bandCount,
    spectra,
    pan,
    parameters,
    gramSchmidtMoments,
    highPassPan,
    fused,
    validity
  } = options;
  const injection = {
    brovey: `
  // Four rounded products and their sum can leave a spurious residual at cancellation.
  let cancellationBound = 4.76837158203125e-7 * dot(abs(spectrum), weights);
  if (abs(weightedNumerator) <= cancellationBound || intensity == 0.0) { return spectrum; }
  let ratio = panValue / intensity;
  if (!finite(ratio)) { return vec4f(missing()); }
  return spectrum * ratio;`,
    'fast-ihs': `
  let detail = panValue - intensity;
  if (detail == 0.0) { return spectrum; }
  let detailTerms = vec2f(detail, getAdditionRoundingError(panValue, -intensity, detail));
  return vec4f(
    getCompensated(addCompensatedValue(detailTerms, spectrum.x)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.y)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.z)),
    getCompensated(addCompensatedValue(detailTerms, spectrum.w))
  );`,
    'gram-schmidt': `
  let moments = decodeMoments(momentWordsOffset);
  if (
    moments.count == 0u || !finite(moments.panMeanOffset) ||
    !finite(moments.intensitySquares) || !finite(moments.panSquares) ||
    !finiteSpectrum(moments.bandCovariance)
  ) { return vec4f(missing()); }
  if (moments.panSquares == 0.0) { return spectrum; }
  // Backends can flush subnormal centered squares to zero. Keep genuine zero contrast distinct.
  if (moments.hasIntensityContrast != 0u && moments.intensitySquares < 0x1p-126) {
    return vec4f(missing());
  }
  if (moments.intensitySquares == 0.0) { return spectrum; }
  let centeredPan = getEmbeddingAnchorDifference(panValue, moments.panAnchor) - moments.panMeanOffset;
  let centeredBands = spectrumAnchorDifference(spectrum, moments.bandAnchor) - moments.bandMeanOffset;
  let centeredIntensity = weightedIntensity(centeredBands, weights);
  let detail = (centeredPan / sqrt(moments.panSquares)) * sqrt(moments.intensitySquares) - centeredIntensity;
  return spectrum + (moments.bandCovariance / moments.intensitySquares) * detail;`,
    hpf: `
  let gain = parameters[parametersOffset + 4u];
  let residual = highPass[highPassOffset + index];
  if (!finite(gain) || gain < 0.0 || !finite(residual)) { return vec4f(missing()); }
  return spectrum + vec4f(gain * residual);`
  }[method];
  const intensity =
    method === 'hpf'
      ? ''
      : `
  let weights = readWeights();
  if (!finiteSpectrum(weights)) { return vec4f(missing()); }
  let weightedNumerator = dot(spectrum, weights);
  let intensity = weightedNumerator / dot(weights, vec4f(1.0));
  if (!finite(intensity)) { return vec4f(missing()); }`;
  return createWGSLKernelNode(graph, {
    id: `${id}-fuse`,
    operation: PANSHARPEN_OPERATION,
    variant: method,
    invocationCount: cellCount,
    bindings: [
      getWGSLKernelBinding('spectra', spectra),
      getWGSLKernelBinding('pan', pan),
      getWGSLKernelBinding('parameters', parameters),
      ...(gramSchmidtMoments ? [getWGSLKernelBinding('momentWords', gramSchmidtMoments)] : []),
      ...(highPassPan ? [getWGSLKernelBinding('highPass', highPassPan)] : []),
      getWGSLKernelBinding('fused', fused, 'read_write'),
      getWGSLKernelBinding('validity', validity, 'read_write')
    ],
    declarations: `
${PANSHARPEN_SPECTRUM_WGSL}
${method === 'hpf' ? '' : getWeightDeclarations(bandCount)}
${gramSchmidtMoments ? ANCHORED_SPECTRUM_WGSL + getPansharpenMomentCodecs('gram-schmidt', 'momentWords') : ''}
${method === 'fast-ihs' ? COMPENSATED_SUM_WGSL : ''}
fn fusePixel(index: u32) -> vec4f {
  let spectrum = ${getPansharpenSpectrumRead('spectra')};
  let panValue = pan[panOffset + index];
  if (!finiteSpectrum(spectrum) || !finite(panValue)) { return vec4f(missing()); }
${intensity}
${injection}
}
`,
    body: `
let spectrum = fusePixel(index);
let valid = ${Array.from({length: bandCount}, (_, index) => `finite(spectrum[${index}])`).join(' && ')};
validity[validityOffset + index] = select(0u, 1u, valid);
${Array.from(
  {length: 4},
  (_, index) =>
    `fused[fusedOffset + index * 4u + ${index}u] = ${index < bandCount ? `select(missing(), spectrum[${index}], valid)` : '0.0'};`
).join('\n')}`
  });
}

export function createPansharpenBandOutputNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  cellCount: number,
  fused: PansharpenSpectra,
  outputBands: readonly GraphDataView<'float32'>[]
): GPUCommandNode<Parameters>[] {
  return outputBands.map((band, index) =>
    createWGSLKernelNode(graph, {
      id: `${id}-publish-band-${index}`,
      operation: PANSHARPEN_OPERATION,
      variant: 'publish-band',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('fused', fused),
        getWGSLKernelBinding('outputBand', band, 'read_write')
      ],
      body: `outputBand[outputBandOffset + index] = fused[fusedOffset + index * 4u + ${index}u];`
    })
  );
}
