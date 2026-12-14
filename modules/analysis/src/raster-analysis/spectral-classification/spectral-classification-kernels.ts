// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode
} from '@luma.gl/graph/api';
import {GPUGroupAggregation} from '@luma.gl/graph/gpu-primitives';
import {SCALED_PLANAR_DISTANCE_WGSL} from '../../analysis-core/kernels/scaled-planar-distance-wgsl';
import {SCALED_QUOTIENT_WGSL} from '../../analysis-core/kernels/scaled-quotient-wgsl';
import {GUARDED_ATAN2_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import {
  createRasterCountNodes,
  rasterBinding,
  RASTER_FINITE_WGSL
} from '../remote-sensing/raster-kernel-utils';
import type {GPURasterSpectralClassificationProps} from './gpu-raster-spectral-classification';
import {
  SPECTRAL_MEAN_ACCUMULATE_WGSL,
  SPECTRAL_MEAN_FINALIZE_WGSL
} from './spectral-classification-mean-wgsl';
import {
  getSpectralMeanDigitLength,
  needsSpectralBandCanonicalization,
  SPECTRAL_CLASSIFICATION_OPERATION
} from './spectral-classification-parameters';

const SPECTRAL_NORM_WGSL = /* wgsl */ `
${SCALED_PLANAR_DISTANCE_WGSL}

fn addSpectralSquare(sum: PlanarDistanceValue, value: PlanarDistanceValue) -> PlanarDistanceValue {
  return addPlanarDistanceValues(sum, multiplyPlanarDistanceValues(value, value));
}

fn getSpectralLength(squared: PlanarDistanceValue) -> f32 {
  if (squared.significand == 0.0) { return 0.0; }
  let oddExponent = squared.exponent & 1;
  let root = sqrt(ldexp(squared.significand, oddExponent));
  return convertPlanarDistanceValue(
    getPlanarDistanceValue(root, (squared.exponent - oddExponent) / 2));
}
`;

const MINIMUM_DISTANCE_WGSL = /* wgsl */ `
fn getSquaredDistance(query: ptr<function, Spectrum>, meanIndex: u32) -> PlanarDistanceValue {
  var squared = PlanarDistanceValue(0.0, 0);
  // BAND_COUNT is capped at construction.
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let difference = getPlanarDistanceDifference((*query)[bandIndex], means[meanIndex + bandIndex]);
    squared = addSpectralSquare(squared, difference);
  }
  return squared;
}

fn isShorter(first: PlanarDistanceValue, second: PlanarDistanceValue) -> bool {
  if (second.significand == 0.0) { return false; }
  return first.significand == 0.0 || first.exponent < second.exponent ||
    (first.exponent == second.exponent && first.significand < second.significand);
}
`;

const SPECTRAL_NORMALIZATION_WGSL = /* wgsl */ `
${SCALED_QUOTIENT_WGSL}

fn normalizeSpectrum(spectrum: ptr<function, Spectrum>, peak: f32) {
  var squares = 0.0;
  // Scaling makes at least one component +/-1 and bounds the sum in [1, BAND_COUNT].
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let scaled = getScaledQuotient((*spectrum)[bandIndex], peak, 1.0, 0);
    (*spectrum)[bandIndex] = scaled;
    squares += scaled * scaled;
  }
  let norm = sqrt(squares);
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    (*spectrum)[bandIndex] /= norm;
  }
}
`;

const SPECTRAL_ANGLE_WGSL = /* wgsl */ `
${SPECTRAL_NORMALIZATION_WGSL}
${GUARDED_ATAN2_WGSL}
fn getAngle(query: ptr<function, Spectrum>, meanIndex: u32) -> f32 {
  if (!finite(means[meanIndex])) { return missing(); }
  var differenceSquares = PlanarDistanceValue(0.0, 0);
  var sumSquares = PlanarDistanceValue(0.0, 0);
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let queryValue = (*query)[bandIndex];
    let meanValue = means[meanIndex + bandIndex];
    differenceSquares = addSpectralSquare(
      differenceSquares, getPlanarDistanceValue(queryValue - meanValue, 0));
    sumSquares = addSpectralSquare(
      sumSquares, getPlanarDistanceValue(queryValue + meanValue, 0));
  }
  // Unit-vector chord lengths are 2*sin(angle/2) and 2*cos(angle/2).
  return 2.0 * guardedAtan2(getSpectralLength(differenceSquares), getSpectralLength(sumSquares));
}
`;

/** Groups training samples and classifies the aligned raster without a host readback. @internal */
export function getSpectralClassificationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterSpectralClassificationProps>,
  cellCount: number
): GPUCommandNode<Parameters>[] {
  const {bands, classCount, grid, method, output, zones} = props;
  const operation = SPECTRAL_CLASSIFICATION_OPERATION;
  const angular = method === 'spectral-angle';
  const spectra = createTransientView(graph, `${id}-spectra`, 'float32', cellCount * bands.length);
  const usableZones = createTransientView(graph, `${id}-usable-zones`, 'uint32', cellCount);
  const pixelPeak = createTransientView(graph, `${id}-peak`, 'float32', cellCount);
  const meanDigits = createTransientView(
    graph,
    `${id}-mean-digits`,
    'sint32',
    getSpectralMeanDigitLength(classCount)
  );
  const unresolved = output.status?.unresolvedCount
    ? createTransientView(graph, `${id}-unresolved`, 'uint32', cellCount)
    : undefined;
  const nodes: GPUCommandNode<Parameters>[] = [];
  for (const [bandIndex, band] of bands.entries()) {
    const bandId = `${id}-band-${bandIndex}`;
    const source = getRasterBufferBandNodes(
      graph,
      bandId,
      band,
      grid,
      needsSpectralBandCanonicalization(band)
    );
    const sourceValidity = source.band.validity;
    nodes.push(
      ...source.nodes,
      createWGSLKernelNode(graph, {
        id: `${bandId}-pack`,
        operation,
        invocationCount: cellCount,
        declarations: RASTER_FINITE_WGSL,
        bindings: [
          rasterBinding('bandValues', source.band.storage.values),
          ...(sourceValidity ? [rasterBinding('bandValidity', sourceValidity)] : []),
          rasterBinding('spectra', spectra, true)
        ],
        body: /* wgsl */ `
  let value = bandValues[bandValuesOffset + index];
  let usable = finite(value)${sourceValidity ? ' && bandValidity[bandValidityOffset + index] != 0u' : ''};
  spectra[spectraOffset + ${bandIndex * cellCount}u + index] = select(missing(), value, usable);`
      })
    );
  }
  const dimensions = /* wgsl */ `
const BAND_COUNT = ${bands.length}u;
const CELL_COUNT = ${cellCount}u;
const CLASS_COUNT = ${classCount}u;
const NO_CLASS = 0xffffffffu;
alias Spectrum = array<f32, ${bands.length}>;
`;
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-eligible-spectra`,
      operation,
      invocationCount: cellCount,
      declarations: `${RASTER_FINITE_WGSL}${dimensions}`,
      bindings: [
        rasterBinding('spectra', spectra),
        rasterBinding('zones', zones),
        rasterBinding('usableZones', usableZones, true),
        rasterBinding('pixelPeak', pixelPeak, true)
      ],
      body: /* wgsl */ `
  var peak = 0.0;
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    let value = spectra[spectraOffset + bandIndex * CELL_COUNT + index];
    if (!finite(value)) {
      peak = -1.0;
      break;
    }
    peak = max(peak, abs(value));
  }
  pixelPeak[pixelPeakOffset + index] = peak;
  usableZones[usableZonesOffset + index] = select(NO_CLASS, zones[zonesOffset + index], peak >= 0.0);`
    }),
    ...new GPUGroupAggregation({
      id: `${id}-training-count`,
      keys: usableZones,
      output: output.classCounts
    }).getCommandNodes(graph)
  );

  for (let bandIndex = 0; bandIndex < bands.length; bandIndex++) {
    const bandId = `${id}-training-band-${bandIndex}`;
    nodes.push(
      createFillNode(graph, {
        id: `${bandId}-clear-digits`,
        operation,
        view: meanDigits,
        type: 'i32',
        value: '0i'
      }),
      createWGSLKernelNode(graph, {
        id: `${bandId}-accumulate`,
        operation,
        invocationCount: cellCount,
        declarations: `${dimensions}${SPECTRAL_MEAN_ACCUMULATE_WGSL}`,
        bindings: [
          rasterBinding('usableZones', usableZones),
          rasterBinding('spectra', spectra),
          {name: 'meanDigits', view: meanDigits, type: 'atomic<i32>', access: 'read_write'}
        ],
        body: /* wgsl */ `
  let classIndex = usableZones[usableZonesOffset + index];
  if (classIndex < CLASS_COUNT) {
    let value = spectra[spectraOffset + ${bandIndex * cellCount}u + index];
    addSpectralMeanSample(classIndex, workgroupIndex % MEAN_PARTITION_COUNT, value);
  }`
      }),
      createWGSLKernelNode(graph, {
        id: `${bandId}-publish`,
        operation,
        invocationCount: classCount,
        declarations: `${dimensions}${SPECTRAL_MEAN_FINALIZE_WGSL}`,
        bindings: [
          rasterBinding('classCounts', output.classCounts),
          rasterBinding('meanDigits', meanDigits),
          {name: 'meanBits', view: output.mean, type: 'u32', access: 'read_write'}
        ],
        body: /* wgsl */ `
  let count = classCounts[classCountsOffset + index];
  var bits = 0x7fc00000u;
  if (count != 0u) {
    bits = getSpectralMeanBits(index, count);
  }
  meanBits[meanBitsOffset + index * BAND_COUNT + ${bandIndex}u] = bits;`
      })
    );
  }

  let classificationMeans = output.mean;
  if (angular) {
    const directions = createTransientView(
      graph,
      `${id}-class-directions`,
      'float32',
      classCount * bands.length
    );
    nodes.push(
      createWGSLKernelNode(graph, {
        id: `${id}-normalize-means`,
        operation,
        invocationCount: classCount,
        declarations: `${RASTER_FINITE_WGSL}${dimensions}${SPECTRAL_NORMALIZATION_WGSL}`,
        bindings: [
          rasterBinding('means', output.mean),
          rasterBinding('classCounts', output.classCounts),
          rasterBinding('directions', directions, true)
        ],
        body: /* wgsl */ `
  let base = index * BAND_COUNT;
  var centroid: Spectrum;
  var peak = 0.0;
  if (classCounts[classCountsOffset + index] != 0u) {
    for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
      let value = means[meansOffset + base + bandIndex];
      centroid[bandIndex] = value;
      peak = max(peak, abs(value));
    }
  }
  if (peak > 0.0) { normalizeSpectrum(&centroid, peak); }
  for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
    directions[directionsOffset + base + bandIndex] = select(missing(), centroid[bandIndex], peak > 0.0);
  }`
      })
    );
    classificationMeans = directions;
  }
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-classify-${method}`,
      operation,
      invocationCount: cellCount,
      declarations: /* wgsl */ `
${RASTER_FINITE_WGSL}
${dimensions}
${SPECTRAL_NORM_WGSL}
${angular ? SPECTRAL_ANGLE_WGSL : MINIMUM_DISTANCE_WGSL}`,
      bindings: [
        rasterBinding('spectra', spectra),
        rasterBinding('pixelPeak', pixelPeak),
        rasterBinding('means', classificationMeans),
        rasterBinding('classCounts', output.classCounts),
        rasterBinding('labels', output.labels, true),
        rasterBinding('distance', output.distance, true),
        rasterBinding('validity', output.validity, true),
        ...(unresolved ? [rasterBinding('unresolved', unresolved, true)] : [])
      ],
      body: /* wgsl */ `
  let peak = pixelPeak[pixelPeakOffset + index];
  var label = NO_CLASS;
  var bestDistance = missing();
  if (peak ${angular ? '> 0.0' : '>= 0.0'}) {
    var query: Spectrum;
    for (var bandIndex = 0u; bandIndex < BAND_COUNT; bandIndex++) {
      query[bandIndex] = spectra[spectraOffset + bandIndex * CELL_COUNT + index];
    }
    ${angular ? 'normalizeSpectrum(&query, peak);' : 'var bestSquared = PlanarDistanceValue(0.0, 0);'}
    // CLASS_COUNT is capped at construction. Strict improvement preserves the smallest class ID.
    for (var classIndex = 0u; classIndex < CLASS_COUNT; classIndex++) {
      if (classCounts[classCountsOffset + classIndex] == 0u) { continue; }
      let meanIndex = meansOffset + classIndex * BAND_COUNT;
      ${
        angular
          ? /* wgsl */ `
      let candidate = getAngle(&query, meanIndex);
      if (finite(candidate) && (label == NO_CLASS || candidate < bestDistance)) {
        bestDistance = candidate;
        label = classIndex;
      }`
          : /* wgsl */ `
      let candidate = getSquaredDistance(&query, meanIndex);
      if (label == NO_CLASS || isShorter(candidate, bestSquared)) {
        bestSquared = candidate;
        label = classIndex;
      }`
      }
    }
    ${angular ? '' : 'if (label != NO_CLASS) { bestDistance = getSpectralLength(bestSquared); }'}
  }
  labels[labelsOffset + index] = label;
  distance[distanceOffset + index] = bestDistance;
  validity[validityOffset + index] = u32(label != NO_CLASS);
  ${unresolved ? 'unresolved[unresolvedOffset + index] = u32(peak >= 0.0 && label == NO_CLASS);' : ''}`
    })
  );
  if (output.status?.invalidCount) {
    nodes.push(
      ...createRasterCountNodes(graph, {
        id: `${id}-invalid`,
        operation,
        values: pixelPeak,
        count: cellCount,
        condition: 'value < 0.0',
        output: output.status.invalidCount
      })
    );
  }
  if (unresolved && output.status?.unresolvedCount) {
    nodes.push(
      ...createRasterCountNodes(graph, {
        id: `${id}-unresolved`,
        operation,
        values: unresolved,
        count: cellCount,
        condition: 'value != 0u',
        output: output.status.unresolvedCount
      })
    );
  }
  return nodes;
}
