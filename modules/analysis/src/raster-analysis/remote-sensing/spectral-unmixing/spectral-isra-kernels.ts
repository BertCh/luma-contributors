// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {createWGSLKernelNode} from '../../../analysis-core/kernels/wgsl-kernel-nodes';
import {validateRasterStorageBindings} from '../raster-binding-validation';
import {RASTER_FINITE_WGSL, rasterBinding} from '../raster-kernel-utils';
import type {GPURasterSpectralISRAProps} from './gpu-raster-spectral-isra';
import {SPECTRAL_TOLERANCE_WGSL} from './spectral-unmixing-parameters';

/** Below this magnitude the square is subnormal in float32 and the backend may flush it. */
const MINIMUM_NORMALIZED_RESIDUAL_MAGNITUDE = 2 ** -63;

export function getRasterSpectralISRANodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterSpectralISRAProps>,
  maximumIterations: number
): GPUCommandNode<Parameters>[] {
  const {bandCount, cellCount, endmemberCount, output} = props;
  const operation = 'GPURasterSpectralISRA';
  validateRasterStorageBindings(graph, id, [], {'cellCount status scratch': cellCount * 16});
  const diagnostics = createTransientView(graph, `${id}-diagnostics`, 'uint32', cellCount * 4);
  return [
    createWGSLKernelNode(graph, {
      id: `${id}-solve`,
      operation,
      invocationCount: cellCount,
      workgroupSize: 64,
      bindings: [
        rasterBinding('values', props.values),
        rasterBinding('endmembers', props.endmembers),
        rasterBinding('parameters', props.parameters),
        ...(props.mask ? [rasterBinding('mask', props.mask)] : []),
        rasterBinding('abundances', output.abundances, true),
        rasterBinding('residual', output.residual, true),
        rasterBinding('diagnostics', diagnostics, true)
      ],
      declarations: /* wgsl */ `
const BAND_COUNT: u32 = ${bandCount}u;
const ENDMEMBER_COUNT: u32 = ${endmemberCount}u;
${RASTER_FINITE_WGSL}
${SPECTRAL_TOLERANCE_WGSL}
fn readSignature(member: u32, band: u32) -> f32 {
  return endmembers[endmembersOffset + member * BAND_COUNT + band];
}`,
      body: /* wgsl */ `
let spectrumOffset = valuesOffset + index * BAND_COUNT;
let statusOffset = diagnosticsOffset + index * 4u;
let tolerance = readTolerance();
var usableBands: array<bool, ${bandCount}>;
var validBandCount = 0u;
var hasNegative = false;
var signatureScale = 0.0;
var spectrumScale = 0.0;
for (var band = 0u; band < BAND_COUNT; band++) {
  let observation = values[spectrumOffset + band];
  if (!finite(observation)${props.mask ? ' || mask[maskOffset + index * BAND_COUNT + band] == 0u' : ''}) { continue; }
  var bandUsable = true;
  var bandScale = 0.0;
  var negativeSignature = false;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let signature = readSignature(member, band);
    if (!finite(signature)) { bandUsable = false; break; }
    bandScale = max(bandScale, signature);
    negativeSignature = negativeSignature || signature < 0.0;
  }
  if (!bandUsable) { continue; }
  usableBands[band] = true;
  validBandCount++;
  hasNegative = hasNegative || negativeSignature || observation < 0.0;
  signatureScale = max(signatureScale, bandScale);
  spectrumScale = max(spectrumScale, observation);
}

var fitValid = validTolerance(tolerance) && validBandCount >= ENDMEMBER_COUNT &&
  !hasNegative && signatureScale > 0.0;
var iterationCount = 0u;
var converged = false;
var residualValue = missing();
var abundance: array<f32, ${endmemberCount}>;
var outputAbundance: array<f32, ${endmemberCount}>;
if (fitValid) {
  var gram: array<f32, ${endmemberCount ** 2}>;
  var crossProducts: array<f32, ${endmemberCount}>;
  let responseDivisor = select(1.0, spectrumScale, spectrumScale > 0.0);
  for (var band = 0u; band < BAND_COUNT; band++) {
    if (!usableBands[band]) { continue; }
    let observed = values[spectrumOffset + band] / responseDivisor;
    var normalized: array<f32, ${endmemberCount}>;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      normalized[member] = readSignature(member, band) / signatureScale;
    }
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      crossProducts[member] += normalized[member] * observed;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        gram[member * ENDMEMBER_COUNT + other] += normalized[member] * normalized[other];
      }
    }
  }
  var normalScale = 0.0;
  var crossScale = 0.0;
  for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
    let diagonal = gram[member * ENDMEMBER_COUNT + member];
    abundance[member] = select(0.0, 1.0, diagonal > 0.0 && spectrumScale > 0.0);
    normalScale += diagonal;
    crossScale = max(crossScale, crossProducts[member]);
  }

  for (var iteration = 0u; iteration < ${maximumIterations}u; iteration++) {
    // All ratios use the same old abundance, not partially updated coefficients.
    var candidate: array<f32, ${endmemberCount}>;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      var denominator = 0.0;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        denominator += gram[member * ENDMEMBER_COUNT + other] * abundance[other];
      }
      if (!finite(denominator)) { fitValid = false; break; }
      if (denominator > 0.0 && abundance[member] > 0.0) {
        candidate[member] = abundance[member] * (crossProducts[member] / denominator);
      }
      fitValid = fitValid && finite(candidate[member]);
    }
    if (!fitValid) { break; }
    abundance = candidate;
    iterationCount++;

    var mapping = 0.0;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      var denominator = 0.0;
      for (var other = 0u; other < ENDMEMBER_COUNT; other++) {
        denominator += gram[member * ENDMEMBER_COUNT + other] * abundance[other];
      }
      // L * (x - max(0, x - gradient/L)) = min(L*x, gradient), with L = trace(E'E).
      if (!finite(denominator)) { fitValid = false; break; }
      mapping = max(mapping,
        abs(min(normalScale * abundance[member], denominator - crossProducts[member])));
    }
    if (!fitValid) { break; }
    if (mapping <= tolerance * crossScale) { converged = true; break; }
  }

  if (fitValid) {
    var squaredError = 0.0;
    for (var band = 0u; band < BAND_COUNT; band++) {
      if (!usableBands[band]) { continue; }
      var error = -values[spectrumOffset + band] / responseDivisor;
      for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
        error += (readSignature(member, band) / signatureScale) * abundance[member];
      }
      if (error != 0.0 && abs(error) < ${MINIMUM_NORMALIZED_RESIDUAL_MAGNITUDE}) {
        fitValid = false;
        break;
      }
      squaredError += error * error;
    }
    let originalNorm = sqrt(squaredError) * spectrumScale;
    residualValue = originalNorm * originalNorm;
    fitValid = fitValid && finite(residualValue);
    let scaleRatio = spectrumScale / signatureScale;
    for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
      if (abundance[member] != 0.0) {
        if (finite(scaleRatio) && scaleRatio > 0.0) {
          outputAbundance[member] = abundance[member] * scaleRatio;
        } else {
          outputAbundance[member] = (abundance[member] * spectrumScale) / signatureScale;
        }
        fitValid = fitValid && finite(outputAbundance[member]);
      }
    }
  }
}

for (var member = 0u; member < ENDMEMBER_COUNT; member++) {
  abundances[abundancesOffset + index * ENDMEMBER_COUNT + member] =
    select(missing(), outputAbundance[member], fitValid);
}
residual[residualOffset + index] = select(missing(), residualValue, fitValid);
diagnostics[statusOffset] = u32(fitValid);
diagnostics[statusOffset + 1u] = iterationCount;
diagnostics[statusOffset + 2u] = u32(fitValid && converged);
diagnostics[statusOffset + 3u] = u32(fitValid && !converged);`
    }),
    createWGSLKernelNode(graph, {
      id: `${id}-publish`,
      operation,
      invocationCount: cellCount,
      workgroupSize: 64,
      bindings: [
        rasterBinding('diagnostics', diagnostics),
        rasterBinding('validity', output.validity, true),
        rasterBinding('iterationCount', output.iterationCount, true),
        rasterBinding('converged', output.converged, true),
        rasterBinding('iterationLimitReached', output.iterationLimitReached, true)
      ],
      body: /* wgsl */ `
let statusOffset = diagnosticsOffset + index * 4u;
validity[validityOffset + index] = diagnostics[statusOffset];
iterationCount[iterationCountOffset + index] = diagnostics[statusOffset + 1u];
converged[convergedOffset + index] = diagnostics[statusOffset + 2u];
iterationLimitReached[iterationLimitReachedOffset + index] = diagnostics[statusOffset + 3u];`
    })
  ];
}
