// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {TERRAIN_INCIDENCE_WGSL} from '../../analysis-core/kernels/terrain-incidence-wgsl';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GET_QUIET_NAN_SEEDED_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../analysis-core/kernels/wgsl-common';
import {RASTER_DEGREES_TO_RADIANS_WGSL} from '../../analysis-core/contracts/raster-grid';
import type {
  GPURasterTopographicCorrectionOutput,
  GPURasterTopographicCorrectionProps
} from './gpu-raster-topographic-correction';
import {
  GPU_RASTER_TOPOGRAPHIC_CORRECTION_MINIMUM_COSINE,
  GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS
} from './topographic-correction-parameters';

const OPERATION = 'GPURasterTopographicCorrection';
const STATUS = GPU_RASTER_TOPOGRAPHIC_CORRECTION_STATUS;

// WGSL's native trigonometric error (2^-11) exceeds the grazing threshold. Fold degrees into
// [0, 45], then evaluate the sine through degree 9 and cosine through degree 10. On [0, pi/4]
// the alternating-series remainders are below 1.8e-9 and 1.2e-10, respectively. An absolute
// error budget of 1.2e-7 per evaluation covers f32 conversion and Horner rounding, using
// unfused product-plus-add rounding for fma. The shortest bearing
// subtraction adds at most 2^-17 degrees, and the incidence products and sum add below 1.5e-7.
// This puts the incidence error below 9e-7 for the stated evaluation on the supplied f32 angles.
const INCIDENCE_TRIGONOMETRY_WGSL = /* wgsl */ `
${RASTER_DEGREES_TO_RADIANS_WGSL}

fn terrainSineCosine(degrees: f32) -> vec2<f32> {
  let absoluteDegrees = abs(degrees);
  let useComplement = absoluteDegrees > 45.0;
  let radians = select(absoluteDegrees, 90.0 - absoluteDegrees, useComplement) * DEGREES_TO_RADIANS;
  let squaredRadians = radians * radians;
  let sinePolynomial = fma(squaredRadians, fma(squaredRadians, fma(squaredRadians,
    fma(squaredRadians, 1.0 / 362880.0, -1.0 / 5040.0), 1.0 / 120.0), -1.0 / 6.0), 1.0);
  let cosinePolynomial = fma(squaredRadians, fma(squaredRadians, fma(squaredRadians,
    fma(squaredRadians, fma(squaredRadians, -1.0 / 3628800.0, 1.0 / 40320.0),
      -1.0 / 720.0), 1.0 / 24.0), -0.5), 1.0);
  let sineValue = clamp(radians * sinePolynomial, 0.0, 1.0);
  let cosineValue = clamp(cosinePolynomial, 0.0, 1.0);
  let absoluteSine = select(sineValue, cosineValue, useComplement);
  return vec2<f32>(select(absoluteSine, -absoluteSine, degrees < 0.0),
    select(cosineValue, sineValue, useComplement));
}

fn terrainBearingCosine(firstBearing: f32, secondBearing: f32) -> f32 {
  let largerBearing = max(firstBearing, secondBearing);
  let smallerBearing = min(firstBearing, secondBearing);
  let difference = largerBearing - smallerBearing;
  // Across north, subtract the larger bearing from 360 first. The subtraction is exact
  // and avoids rounding the almost-full-turn difference before reducing it.
  let separation = select(difference, (360.0 - largerBearing) + smallerBearing, difference > 180.0);
  let obtuse = separation > 90.0;
  let magnitude = terrainSineCosine(select(separation, 180.0 - separation, obtuse)).y;
  return select(magnitude, -magnitude, obtuse);
}
`;

export function createTopographicIncidenceNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  terrain: GPURasterTopographicCorrectionProps['terrain'],
  sun: GPURasterTopographicCorrectionProps['sun'],
  incidenceCosine: GraphDataView<'float32'>,
  horizontalCosine: GraphDataView<'float32'>
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'slopes', view: terrain.slope, type: 'f32', access: 'read'},
    {name: 'aspects', view: terrain.aspect, type: 'f32', access: 'read'},
    {name: 'sunAzimuths', view: sun.azimuth, type: 'f32', access: 'read'},
    {name: 'sunAltitudes', view: sun.altitude, type: 'f32', access: 'read'},
    {name: 'localCosines', view: incidenceCosine, type: 'f32', access: 'read_write'},
    {name: 'horizontalCosines', view: horizontalCosine, type: 'f32', access: 'read_write'}
  ];
  if (terrain.validity) {
    bindings.push({name: 'terrainValidity', view: terrain.validity, type: 'u32', access: 'read'});
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-incidence`,
    operation: OPERATION,
    variant: sun.azimuth.length === 1 ? 'scene-sun' : 'per-pixel-sun',
    bindings,
    invocationCount: incidenceCosine.length,
    declarations: `${IS_FINITE_VALUE_WGSL}
${GET_QUIET_NAN_SEEDED_WGSL}
${INCIDENCE_TRIGONOMETRY_WGSL}
${TERRAIN_INCIDENCE_WGSL}

fn isBearing(value: f32) -> bool {
  return isFiniteValue(value) && value >= 0.0 && value < 360.0;
}`,
    body: `let sunRow = ${sun.azimuth.length === 1 ? '0u' : 'index'};
  let slopeDegrees = slopes[slopesOffset + index];
  let aspectDegrees = aspects[aspectsOffset + index];
  let azimuthDegrees = sunAzimuths[sunAzimuthsOffset + sunRow];
  let altitudeDegrees = sunAltitudes[sunAltitudesOffset + sunRow];
  var localCosine = getQuietNaN(index);
  var horizontalCosine = getQuietNaN(index);
  if (isFiniteValue(altitudeDegrees) && altitudeDegrees >= -90.0 && altitudeDegrees <= 90.0) {
    let solarDirection = terrainSineCosine(altitudeDegrees);
    horizontalCosine = solarDirection.x;
    if (${terrain.validity ? 'terrainValidity[terrainValidityOffset + index] != 0u && ' : ''}
        isFiniteValue(slopeDegrees) && slopeDegrees >= 0.0 && slopeDegrees <= 90.0 &&
        (isBearing(aspectDegrees) || (slopeDegrees == 0.0 && aspectDegrees == -1.0)) &&
        isBearing(azimuthDegrees)) {
      localCosine = horizontalCosine;
      if (slopeDegrees > 0.0) {
        let normalDirection = terrainSineCosine(slopeDegrees);
        let bearingCosine = terrainBearingCosine(azimuthDegrees, aspectDegrees);
        // Project the slope's unit normal and the sun onto their vertical and horizontal axes.
        localCosine = clamp(getTerrainIncidenceCosine(normalDirection, solarDirection, bearingCosine), -1.0, 1.0);
      }
    }
  }
  localCosines[localCosinesOffset + index] = localCosine;
  horizontalCosines[horizontalCosinesOffset + index] = horizontalCosine;`
  });
}

export function createTopographicCorrectionNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GraphDataView<'float32'>,
  sourceValidity: GraphDataView<'uint32'> | undefined,
  parameters: GraphDataView<'float32'>,
  horizontalCosine: GraphDataView<'float32'>,
  output: GPURasterTopographicCorrectionOutput
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'reflectanceValues', view: source, type: 'f32', access: 'read'},
    {name: 'localCosines', view: output.incidenceCosine, type: 'f32', access: 'read'},
    {name: 'horizontalCosines', view: horizontalCosine, type: 'f32', access: 'read'},
    {name: 'settings', view: parameters, type: 'f32', access: 'read'},
    {name: 'correctedValues', view: output.values, type: 'f32', access: 'read_write'},
    {name: 'correctedValidity', view: output.validity, type: 'u32', access: 'read_write'},
    {name: 'statusWords', view: output.status, type: 'u32', access: 'read_write'}
  ];
  if (sourceValidity) {
    bindings.push({name: 'sourceValidity', view: sourceValidity, type: 'u32', access: 'read'});
  }
  return createWGSLKernelNode(graph, {
    id: `${id}-correct-reflectance`,
    operation: OPERATION,
    variant: 'cosine-and-c',
    bindings,
    invocationCount: output.values.length,
    declarations: `${IS_FINITE_VALUE_WGSL}
${GET_QUIET_NAN_SEEDED_WGSL}
// Leave headroom for the f32 division's 2.5-ULP error when estimating the multiplication limit.
const MAXIMUM_AMPLIFIED_PRODUCT: f32 = 3.402821e38;`,
    body: `let reflectance = reflectanceValues[reflectanceValuesOffset + index];
  let localCosine = localCosines[localCosinesOffset + index];
  let horizontalCosine = horizontalCosines[horizontalCosinesOffset + index];
  let coefficient = settings[settingsOffset];
  let minimumCosine = settings[settingsOffset + 1u];
  let thresholdValid = isFiniteValue(minimumCosine) &&
    minimumCosine >= ${GPU_RASTER_TOPOGRAPHIC_CORRECTION_MINIMUM_COSINE} && minimumCosine < 1.0;
  let parametersValid = thresholdValid && isFiniteValue(coefficient);
  let reflectanceValid = isFiniteValue(reflectance)${
    sourceValidity ? ' && sourceValidity[sourceValidityOffset + index] != 0u' : ''
  };
  var statusWord = select(${STATUS.invalidParameters}u, 0u, parametersValid) |
    select(${STATUS.invalidReflectance}u, 0u, reflectanceValid);
  let localValid = isFiniteValue(localCosine);
  let horizontalValid = isFiniteValue(horizontalCosine);
  if (!localValid || !horizontalValid) {
    statusWord |= ${STATUS.invalidGeometry}u;
  }
  if ((horizontalValid && horizontalCosine < 0.0) ||
      (localValid && localCosine < -select(0.0, minimumCosine, thresholdValid))) {
    statusWord |= ${STATUS.shadow}u;
  } else if (localValid && horizontalValid && thresholdValid &&
      (abs(localCosine) <= minimumCosine || horizontalCosine <= minimumCosine)) {
    statusWord |= ${STATUS.grazing}u;
  }
  var corrected = getQuietNaN(index);
  if (statusWord == 0u) {
    let numerator = horizontalCosine + coefficient;
    let denominator = localCosine + coefficient;
    if (isFiniteValue(numerator) && isFiniteValue(denominator) &&
        abs(denominator) > minimumCosine) {
      // Preserve the exact flat-surface identity once the divisor has been checked.
      if (numerator == denominator) {
        corrected = reflectance;
      } else {
        let gain = numerator / denominator;
        let absoluteGain = abs(gain);
        if (absoluteGain > 1.0 && abs(reflectance) > MAXIMUM_AMPLIFIED_PRODUCT / absoluteGain) {
          statusWord = ${STATUS.undefinedCorrection}u;
        } else {
          let candidate = reflectance * gain;
          if (isFiniteValue(candidate)) {
            corrected = candidate;
          } else {
            statusWord = ${STATUS.undefinedCorrection}u;
          }
        }
      }
    } else {
      statusWord = ${STATUS.undefinedCorrection}u;
    }
  }
  correctedValues[correctedValuesOffset + index] = corrected;
  correctedValidity[correctedValidityOffset + index] = select(0u, 1u, statusWord == 0u);
  statusWords[statusWordsOffset + index] = statusWord;`
  });
}
