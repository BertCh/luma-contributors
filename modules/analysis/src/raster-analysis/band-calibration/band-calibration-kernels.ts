// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {IS_FINITE_VALUE_BITS_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {rasterBinding} from '../remote-sensing/raster-kernel-utils';
import type {NativeBandCalibration} from './band-calibration-encoding';

/** Applies asset metadata or identity calibration while native sample bits are still available. */
export function createNativeBandCalibrationNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  input: GPURasterBand,
  width: number,
  values: GraphDataView<'float32'>,
  validity: GraphDataView<'uint32'>,
  calibration: NativeBandCalibration
) {
  const storage = input.storage;
  let rawWord = 'sourceValues[sourceValuesOffset + index]';
  if (storage.kind === 'texture') {
    const coordinates = `vec2i(i32(index % ${width}u), i32(index / ${width}u))`;
    const texel = `textureLoad(sourceTexture, ${coordinates}, 0)[${storage.channel ?? 0}]`;
    rawWord = input.format === 'uint32' ? texel : `bitcast<u32>(${texel})`;
  }
  const validSource =
    [
      input.validity ? 'sourceValidity[sourceValidityOffset + index] != 0u' : '',
      input.format === 'float32' ? 'isFiniteValueBits(rawWord)' : '',
      getNativeNoDataPredicate(input)
    ]
      .filter(Boolean)
      .join(' && ') || 'true';
  const sampleType =
    input.format === 'float32' ? 'unfilterable-float' : input.format === 'uint32' ? 'uint' : 'sint';

  return createWGSLKernelNode(graph, {
    id,
    operation: 'GPURasterBandCalibration',
    invocationCount: values.length,
    bindings: [
      // Every native scalar occupies one word. Integer loads preserve float exponent and mantissa
      // bits in storage buffers until the validity checks have accepted the sample.
      ...(storage.kind === 'buffer'
        ? [{name: 'sourceValues', view: storage.values, type: 'u32', access: 'read'} as const]
        : []),
      ...(input.validity ? [rasterBinding('sourceValidity', input.validity)] : []),
      {name: 'reflectanceValues', view: values, type: 'u32', access: 'read_write'},
      rasterBinding('validity', validity, true)
    ],
    textures:
      storage.kind === 'texture'
        ? [{name: 'sourceTexture', texture: storage.view, sampleType}]
        : undefined,
    declarations: `${IS_FINITE_VALUE_BITS_WGSL}\n${getCalibrationWGSL(input.format, calibration)}`,
    body: /* wgsl */ `
  let rawWord = ${rawWord};
  var usable = ${validSource};
  var reflectanceWord = 0x7fc00000u;
  if (usable) {
    let calibratedWord = bitcast<u32>(calibrateBandSample(rawWord));
    usable = isFiniteValueBits(calibratedWord);
    if (usable) { reflectanceWord = calibratedWord; }
  }
  reflectanceValues[reflectanceValuesOffset + index] = reflectanceWord;
  validity[validityOffset + index] = u32(usable);`
  });
}

function getNativeNoDataPredicate(input: GPURasterBand): string {
  const sentinel = input.noDataValue;
  if (sentinel === undefined || Number.isNaN(sentinel)) return '';
  if (input.format !== 'float32') return `rawWord != ${sentinel >>> 0}u`;
  const sentinelWord = new Uint32Array(new Float32Array([sentinel]).buffer)[0];
  // Both signs of zero compare equal in the raster contract.
  return (sentinelWord & 0x7fffffff) === 0
    ? '(rawWord & 0x7fffffffu) != 0u'
    : `rawWord != ${sentinelWord}u`;
}

function getCalibrationWGSL(
  format: GPURasterBand['format'],
  {scale, offset, integerOriginKey, floatOrigin}: NativeBandCalibration
): string {
  const scaleLiteral = getWGSLFloatLiteral(scale);
  const offsetLiteral = getWGSLFloatLiteral(offset);
  let body: string;
  if (Math.fround(scale) === 0) {
    body = `return ${offsetLiteral};`;
  } else if (integerOriginKey !== undefined) {
    // Bias signed words into unsigned order and subtract before float conversion. Either side of
    // the origin is bounded by 0xffffffff, including signed spans wider than INT32_MAX.
    body = /* wgsl */ `let orderedWord = rawWord${format === 'sint32' ? ' ^ 0x80000000u' : ''};
  let difference = orderedWord - ${integerOriginKey}u;
  let signedDifference = select(-f32(0u - difference), f32(difference), orderedWord >= ${integerOriginKey}u);
  return fma(signedDifference, ${scaleLiteral}, ${offsetLiteral});`;
  } else if (floatOrigin) {
    // Only same-sign samples can cancel the original offset. The other side can use the
    // original affine and avoids overflowing a difference between opposite-sign float32 values.
    const originSign = floatOrigin.value < 0 ? '0x80000000u' : '0u';
    const originLiteral = getWGSLFloatLiteral(floatOrigin.value);
    const residualLiteral = getWGSLFloatLiteral(floatOrigin.residualOffset);
    // Publish the origin's residual directly so shader reassociation cannot change an exact zero.
    body = /* wgsl */ `let rawValue = bitcast<f32>(rawWord);
  if (rawValue == ${originLiteral}) { return ${residualLiteral}; }
  if ((rawWord & 0x80000000u) == ${originSign}) {
    return fma(rawValue - (${originLiteral}), ${scaleLiteral}, ${residualLiteral});
  }
  return fma(rawValue, ${scaleLiteral}, ${offsetLiteral});`;
  } else {
    body =
      Math.fround(scale) === 1 && Math.fround(offset) === 0
        ? 'return bitcast<f32>(rawWord);'
        : `return fma(bitcast<f32>(rawWord), ${scaleLiteral}, ${offsetLiteral});`;
  }
  return `fn calibrateBandSample(rawWord: u32) -> f32 {\n  ${body}\n}`;
}

/** Finishes Sentinel calibration in place after a gather has rejected nodata and shifted DN. */
export function createSentinelReflectanceTextureNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  values: GraphDataView<'float32'>,
  validity: GraphDataView<'uint32'>,
  gain: number
) {
  return createWGSLKernelNode(graph, {
    id: `${id}-reflectance`,
    operation: 'GPURasterBandCalibration',
    invocationCount: values.length,
    bindings: [
      rasterBinding('reflectanceValues', values, true),
      rasterBinding('validity', validity)
    ],
    body: `if (validity[validityOffset + index] != 0u) {
    reflectanceValues[reflectanceValuesOffset + index] *= ${gain};
  }`
  });
}
