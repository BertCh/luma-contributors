// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterTextureToBuffer,
  type GPURasterBand,
  type GPURasterTextureBand
} from '@luma.gl/graph/gpu-raster';
import {captureGraphCommandNodes} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLFloatLiteral,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {RASTER_FINITE_WGSL} from '../remote-sensing/raster-kernel-utils';
import {PANSHARPEN_OPERATION} from './pansharpen-reductions';

type PansharpenIntegerFormat = 'uint32' | 'sint32';

export function needsPansharpenIntegerCentering(
  band: GPURasterBand
): band is GPURasterBand<PansharpenIntegerFormat> {
  return band.format !== 'float32' && band.offset !== undefined && band.offset !== 0;
}

/**
 * Convert offset integer radiometry without discarding low native bits first. The packed
 * texture gather deliberately uses the public primitive's uncalibrated, native-format route.
 */
export function createPansharpenIntegerCalibrationNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  band: GPURasterBand<PansharpenIntegerFormat>,
  cellCount: number
): {values: GraphDataView<'float32'>; nodes: GPUCommandNode<Parameters>[]} {
  const nodes: GPUCommandNode<Parameters>[] = [];
  const {format, storage} = band;
  let validity =
    band.validity &&
    graph.createDataView(band.validity.buffer, {
      format: 'uint32',
      byteOffset: band.validity.byteOffset,
      length: cellCount
    });
  let native: GraphDataView<PansharpenIntegerFormat>;
  let noDataValue = band.noDataValue;
  if (storage.kind === 'buffer') {
    native = graph.createDataView(storage.values.buffer, {
      format,
      byteOffset: storage.values.byteOffset,
      length: cellCount
    });
  } else {
    native = createTransientView(graph, `${id}-native-values`, format, cellCount);
    const nativeValidity = createTransientView(graph, `${id}-native-validity`, 'uint32', cellCount);
    const gather = new GPURasterTextureToBuffer({
      id: `${id}-native-gather`,
      input: {...band, validity} as GPURasterTextureBand<PansharpenIntegerFormat>,
      output: native,
      outputValidity: nativeValidity,
      applyCalibration: false
    });
    nodes.push(...captureGraphCommandNodes(graph, () => gather.addToGraph(graph)));
    validity = nativeValidity;
    noDataValue = undefined;
  }

  const scale = band.scale ?? 1;
  const offset = band.offset ?? 0;
  const minimum = format === 'uint32' ? 0 : -0x80000000;
  const maximum = format === 'uint32' ? 0xffffffff : 0x7fffffff;
  const anchor =
    scale === 0 ? 0 : Math.max(minimum, Math.min(maximum, Math.round(-offset / scale)));
  // Splitting the 32-bit integer at 16 bits keeps both anchor products exact for a
  // float32 scale in float64. Cancel the offset before summing the remaining low part.
  const highAnchor = Math.trunc(anchor / 65536) * 65536;
  const anchorValue = highAnchor * scale + offset + (anchor - highAnchor) * scale;
  const nativeLiteral = (value: number) =>
    format === 'uint32' ? `${value}u` : `bitcast<i32>(${value >>> 0}u)`;
  const values = createTransientView(graph, `${id}-calibrated`, 'float32', cellCount);
  nodes.push(
    createWGSLKernelNode(graph, {
      id: `${id}-recenter-integer`,
      operation: PANSHARPEN_OPERATION,
      variant: 'recenter-integer',
      invocationCount: cellCount,
      bindings: [
        getWGSLKernelBinding('nativeValues', native),
        ...(validity ? [getWGSLKernelBinding('nativeValidity', validity)] : []),
        getWGSLKernelBinding('calibrated', values, 'read_write')
      ],
      declarations: RASTER_FINITE_WGSL,
      body: `
let rawValue = nativeValues[nativeValuesOffset + index];
if (${validity ? 'nativeValidity[nativeValidityOffset + index] == 0u' : 'false'}
    ${noDataValue === undefined ? '' : `|| rawValue == ${nativeLiteral(noDataValue)}`}) {
  calibrated[calibratedOffset + index] = missing();
  return;
}
let rawBits = bitcast<u32>(rawValue);
let anchorBits = ${anchor >>> 0}u;
// The ordered native comparison gives the sign. A wrapping uint32 subtraction gives the
// exact magnitude even when subtracting signed values across the integer sign boundary.
let difference = select(-f32(anchorBits - rawBits), f32(rawBits - anchorBits),
  rawValue >= ${nativeLiteral(anchor)});
let calibratedValue = difference * ${getWGSLFloatLiteral(scale)} + ${getWGSLFloatLiteral(anchorValue)};
calibrated[calibratedOffset + index] = select(missing(), calibratedValue, finite(calibratedValue));
`
    })
  );
  return {values, nodes};
}
