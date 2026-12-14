// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import {makeGPUFFT2DStats, type GPUConvolutionProps} from '@luma.gl/graph/gpu-primitives';

// Analysis admission limits for the radix-2 and tiled transpose routes.
export const MINIMUM_TRANSFORM_SIDE = 2;
export const MAXIMUM_TRANSFORM_SIDE = 2048;
export const ANALYSIS_TRANSPOSE_TILE_SIZE = 16;

export function getAnalysisTransformSupport(
  device: Device,
  {width, height, batchCount}: {width: number; height: number; batchCount?: number}
): {stats: ReturnType<typeof makeGPUFFT2DStats>; supported: boolean; reason?: string} {
  const stats = makeGPUFFT2DStats(width, height, batchCount);
  const limits = device.limits;
  const failure =
    stats.complexBufferByteLength > limits.maxStorageBufferBindingSize
      ? 'maxStorageBufferBindingSize'
      : stats.complexBufferByteLength > limits.maxBufferSize
        ? 'maxBufferSize'
        : stats.workgroupCount.some(count => count > limits.maxComputeWorkgroupsPerDimension)
          ? 'maxComputeWorkgroupsPerDimension'
          : stats.workgroupSize[0] > limits.maxComputeWorkgroupSizeX
            ? 'maxComputeWorkgroupSizeX'
            : stats.workgroupSize[1] > limits.maxComputeWorkgroupSizeY
              ? 'maxComputeWorkgroupSizeY'
              : stats.workgroupSize[0] * stats.workgroupSize[1] >
                  limits.maxComputeInvocationsPerWorkgroup
                ? 'maxComputeInvocationsPerWorkgroup'
                : undefined;
  return {stats, supported: !failure, reason: failure};
}

/** Bound scratch and dispatch count before declaring the analysis smoothing passes. */
export function getAnalysisConvolutionSupport(
  device: Device,
  props: Omit<GPUConvolutionProps, 'input' | 'output' | 'kernel'>
) {
  const {width, height, kernelWidth, kernelHeight} = props;
  const paddedWidth = 2 ** Math.ceil(Math.log2(width + kernelWidth - 1));
  const paddedHeight = 2 ** Math.ceil(Math.log2(height + kernelHeight - 1));
  const fits = paddedWidth <= MAXIMUM_TRANSFORM_SIDE && paddedHeight <= MAXIMUM_TRANSFORM_SIDE;
  const strategy =
    props.strategy === 'fft' ||
    (props.strategy !== 'direct' && kernelWidth * kernelHeight > 4096 && fits)
      ? ('fft' as const)
      : ('direct' as const);
  const transform = fits
    ? makeGPUFFT2DStats(Math.max(2, paddedWidth), Math.max(2, paddedHeight))
    : undefined;
  const fftComplexBufferByteLength =
    transform?.complexBufferByteLength ?? paddedWidth * paddedHeight * 8;
  // Two forward transforms, one inverse, packing, multiplication and cropping.
  const fftDispatchCount = 3 * (transform?.dispatchCountPerEncode ?? 0) + 3;
  const bytes =
    strategy === 'fft'
      ? fftComplexBufferByteLength
      : 4 * Math.max(width * height, kernelWidth * kernelHeight);
  const reason =
    strategy === 'fft' && !fits
      ? 'FFT dimensions'
      : bytes > device.limits.maxStorageBufferBindingSize
        ? 'maxStorageBufferBindingSize'
        : bytes > device.limits.maxBufferSize
          ? 'maxBufferSize'
          : device.limits.maxComputeInvocationsPerWorkgroup < 256 ||
              device.limits.maxComputeWorkgroupSizeX < 256
            ? 'requires 256 compute invocations'
            : device.limits.maxStorageBuffersPerShaderStage < 3
              ? 'requires three storage buffers per shader stage'
              : undefined;
  return {
    strategy,
    supported: !reason,
    reason,
    stats: {fftComplexBufferByteLength, fftDispatchCount}
  };
}
