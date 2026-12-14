// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getAutomaticWGSLKernelWorkgroupSize,
  preflightWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPURasterWaveletLevel} from './wavelet-transform-parameters';

const OPERATION = 'GPURasterWaveletTransform';

function getWaveletWorkgroupSize<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  invocationCount: number
): number {
  const {maxComputeInvocationsPerWorkgroup, maxComputeWorkgroupSizeX} = graph.device.limits;
  const maximumWorkgroupSize = Math.min(
    getAutomaticWGSLKernelWorkgroupSize(invocationCount),
    maxComputeInvocationsPerWorkgroup,
    maxComputeWorkgroupSizeX
  );
  // The bounded dispatch helper requires a power of two even when the device cap is not one.
  return 2 ** Math.floor(Math.log2(maximumWorkgroupSize));
}

/** Checks dispatch geometry before the contributor creates graph-owned scratch views. */
export function preflightRasterWaveletDispatch<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  invocationCount: number
): void {
  preflightWGSLKernelNode(graph, {
    id,
    operation: id,
    bindings: [],
    invocationCount,
    workgroupSize: getWaveletWorkgroupSize(graph, invocationCount)
  });
}

/** Grid of lifting pairs, with a final singleton where the transformed axis is odd. */
export function getRasterWaveletPairGrid(
  shape: Pick<GPURasterWaveletLevel, 'width' | 'height'>,
  axis: 'row' | 'column'
): {width: number; height: number} {
  return axis === 'column'
    ? {width: shape.width, height: Math.ceil(shape.height / 2)}
    : {width: Math.ceil(shape.width / 2), height: shape.height};
}

// Arithmetic right shifts give floor division even when the numerator is negative. Splitting
// each operand into its floor quotient and nonnegative remainder avoids overflowing a sum
// that can need 33 bits before division (also with the update's +2 bias).
const WAVELET_LIFTING_WGSL = /* wgsl */ `
override PAIR_GRID_WIDTH: u32;
override AXIS_LENGTH: u32;
override ROW_STRIDE: u32;
override VERTICAL: u32;

fn predictAverage(left: i32, right: i32) -> i32 {
  return (left >> 1u) + (right >> 1u) + (((left & 1i) + (right & 1i)) >> 1u);
}

fn updateAverage(left: i32, right: i32) -> i32 {
  return (left >> 2u) + (right >> 2u) + (((left & 3i) + (right & 3i) + 2i) >> 2u);
}

fn checkedAdd(left: i32, right: i32) -> i32 {
  let sum = bitcast<i32>(bitcast<u32>(left) + bitcast<u32>(right));
  if (((left ^ sum) & (right ^ sum)) < 0i) {
    atomicOr(&arithmeticOverflow[arithmeticOverflowOffset], 1u);
  }
  return sum;
}

fn checkedSubtract(left: i32, right: i32) -> i32 {
  let difference = bitcast<i32>(bitcast<u32>(left) - bitcast<u32>(right));
  if (((left ^ right) & (left ^ difference)) < 0i) {
    atomicOr(&arithmeticOverflow[arithmeticOverflowOffset], 1u);
  }
  return difference;
}

fn readLine(base: u32, stride: u32, position: u32) -> i32 {
  return sourceValues[sourceValuesOffset + base + position * stride];
}

fn writeLine(base: u32, stride: u32, position: u32, value: i32) {
  destinationValues[destinationValuesOffset + base + position * stride] = value;
}
`;

const FORWARD_LIFTING_WGSL = /* wgsl */ `
fn getDetail(base: u32, stride: u32, pair: u32, lowLength: u32) -> i32 {
  let left = readLine(base, stride, 2u * pair);
  let right = readLine(base, stride, 2u * min(pair + 1u, lowLength - 1u));
  let odd = readLine(base, stride, 2u * pair + 1u);
  return checkedSubtract(odd, predictAverage(left, right));
}

fn liftPair(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) {
  let even = readLine(base, stride, 2u * pair);
  let rightDetail = getDetail(base, stride, min(pair, highLength - 1u), lowLength);
  var leftDetail = rightDetail;
  if (pair > 0u && pair < highLength) {
    leftDetail = getDetail(base, stride, pair - 1u, lowLength);
  }
  writeLine(base, stride, pair, checkedAdd(even, updateAverage(leftDetail, rightDetail)));
  if (pair < highLength) {
    writeLine(base, stride, lowLength + pair, rightDetail);
  }
}
`;

const INVERSE_LIFTING_WGSL = /* wgsl */ `
fn getEven(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) -> i32 {
  let approximation = readLine(base, stride, pair);
  let leftPair = max(pair, 1u) - 1u;
  let rightPair = min(pair, highLength - 1u);
  let leftDetail = readLine(base, stride, lowLength + leftPair);
  let rightDetail = readLine(base, stride, lowLength + rightPair);
  return checkedSubtract(approximation, updateAverage(leftDetail, rightDetail));
}

fn liftPair(base: u32, stride: u32, pair: u32, lowLength: u32, highLength: u32) {
  let even = getEven(base, stride, pair, lowLength, highLength);
  writeLine(base, stride, 2u * pair, even);
  if (pair < highLength) {
    let rightPair = min(pair + 1u, lowLength - 1u);
    let rightEven = getEven(base, stride, rightPair, lowLength, highLength);
    let detail = readLine(base, stride, lowLength + pair);
    writeLine(base, stride, 2u * pair + 1u, checkedAdd(detail, predictAverage(even, rightEven)));
  }
}
`;

/** Declares one separable pass. Each invocation owns one even/odd pair (or the singleton tail). */
export function createRasterWaveletAxisNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: {
    id: string;
    operation?: string;
    shape: Pick<GPURasterWaveletLevel, 'width' | 'height'>;
    rowStride: number;
    axis: 'row' | 'column';
    direction: 'forward' | 'inverse';
    source: GraphDataView<'sint32'>;
    destination: GraphDataView<'sint32'>;
    overflow: GraphDataView<'uint32'>;
  }
): GPUCommandNode<Parameters> {
  const {
    id,
    operation = OPERATION,
    shape,
    rowStride,
    axis,
    direction,
    source,
    destination,
    overflow
  } = props;
  const vertical = axis === 'column';
  const {width: pairGridWidth, height: pairGridHeight} = getRasterWaveletPairGrid(shape, axis);
  const invocationCount = pairGridWidth * pairGridHeight;
  return createWGSLKernelNode(graph, {
    id,
    operation,
    variant: `${direction}-${axis}`,
    bindings: [
      {name: 'sourceValues', view: source, type: 'i32', access: 'read'},
      {name: 'destinationValues', view: destination, type: 'i32', access: 'read_write'},
      {name: 'arithmeticOverflow', view: overflow, type: 'atomic<u32>', access: 'read_write'}
    ],
    invocationCount,
    workgroupSize: getWaveletWorkgroupSize(graph, invocationCount),
    constants: {
      PAIR_GRID_WIDTH: pairGridWidth,
      AXIS_LENGTH: vertical ? shape.height : shape.width,
      ROW_STRIDE: rowStride,
      VERTICAL: Number(vertical)
    },
    declarations:
      WAVELET_LIFTING_WGSL +
      (direction === 'forward' ? FORWARD_LIFTING_WGSL : INVERSE_LIFTING_WGSL),
    body: `let column = index % PAIR_GRID_WIDTH;
  let row = index / PAIR_GRID_WIDTH;
  let isVertical = VERTICAL != 0u;
  let base = select(row * ROW_STRIDE, column, isVertical);
  let stride = select(1u, ROW_STRIDE, isVertical);
  if (AXIS_LENGTH == 1u) {
    writeLine(base, stride, 0u, readLine(base, stride, 0u));
    return;
  }
  let pair = select(column, row, isVertical);
  let highLength = AXIS_LENGTH / 2u;
  liftPair(base, stride, pair, AXIS_LENGTH - highLength, highLength);`
  });
}

/** Copies the requested top-left atlas rectangle into a dense destination. */
export function createRasterWaveletCopyNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  source: GraphDataView<'sint32'>,
  destination: GraphDataView<'sint32'>,
  sourceRowStride: number,
  destinationRowStride: number,
  operation = OPERATION
): GPUCommandNode<Parameters> {
  return createWGSLKernelNode(graph, {
    id,
    operation,
    variant: 'copy-rectangle',
    bindings: [
      {name: 'sourceValues', view: source, type: 'i32', access: 'read'},
      {name: 'destinationValues', view: destination, type: 'i32', access: 'read_write'}
    ],
    invocationCount: destination.length,
    workgroupSize: getWaveletWorkgroupSize(graph, destination.length),
    constants: {SOURCE_STRIDE: sourceRowStride, DESTINATION_STRIDE: destinationRowStride},
    declarations: `override SOURCE_STRIDE: u32;
override DESTINATION_STRIDE: u32;`,
    body: `let sourceIndex = (index / DESTINATION_STRIDE) * SOURCE_STRIDE + index % DESTINATION_STRIDE;
  destinationValues[destinationValuesOffset + index] = sourceValues[sourceValuesOffset + sourceIndex];`
  });
}

type WaveletStatusViews = {
  complete: GraphDataView<'uint32'>;
  overflow: GraphDataView<'uint32'>;
};

export function createRasterWaveletStatusNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  overflow: GraphDataView<'uint32'>,
  outputStatus: WaveletStatusViews,
  inputStatus: WaveletStatusViews | undefined,
  operation = OPERATION
): GPUCommandNode<Parameters> {
  const bindings: WGSLKernelBinding[] = [
    {name: 'arithmeticOverflow', view: overflow, type: 'u32', access: 'read'},
    {name: 'outputComplete', view: outputStatus.complete, type: 'u32', access: 'read_write'},
    {name: 'outputOverflow', view: outputStatus.overflow, type: 'u32', access: 'read_write'}
  ];
  if (inputStatus) {
    bindings.push(
      {name: 'inputComplete', view: inputStatus.complete, type: 'u32', access: 'read'},
      {name: 'inputOverflow', view: inputStatus.overflow, type: 'u32', access: 'read'}
    );
  }
  return createWGSLKernelNode(graph, {
    id,
    operation,
    variant: 'publish-status',
    bindings,
    invocationCount: 1,
    body: `let hasOverflow = arithmeticOverflow[arithmeticOverflowOffset] != 0u${
      inputStatus ? ' || inputOverflow[inputOverflowOffset] != 0u' : ''
    };
  let isComplete = !hasOverflow${inputStatus ? ' && inputComplete[inputCompleteOffset] == 1u' : ''};
  outputOverflow[outputOverflowOffset] = select(0u, 1u, hasOverflow);
  outputComplete[outputCompleteOffset] = select(0u, 1u, isComplete);`
  });
}
