// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../kernels/wgsl-common';
import {getNeuralActivationWGSL, getNeuralEpilogueWGSL} from './neural-activation-wgsl';
import type {
  GPUNeuralConvolutionBaseProps,
  NeuralConvolutionPlan
} from './neural-convolution-parameters';
import {getNeuralGemmShader, selectNeuralGemmTile} from './neural-gemm-wgsl';
import {
  neuralBinding,
  neuralElementCount,
  NEURAL_MAXIMUM_WORD_COUNT,
  NEURAL_WORKGROUP_SIZE,
  type NeuralFloatView
} from './neural-kernel';
import {getNeuralWeightShader} from './neural-quantized-weights';

type DeformableViews = {
  offsetGroups: number;
  offsets: NeuralFloatView;
  modulation?: NeuralFloatView;
};

const DEPTHWISE_TAPS_PER_PARTIAL = 256;

export function getNeuralConvolutionShader(
  id: string,
  props: GPUNeuralConvolutionBaseProps,
  plan: NeuralConvolutionPlan,
  method: 'depthwise' | 'implicit-gemm' | DeformableViews
) {
  const {
    batchSize,
    inputChannels,
    outputChannels,
    inputHeight,
    inputWidth,
    kernelWidth,
    strideY,
    strideX,
    paddingY,
    paddingX,
    dilationY,
    dilationX,
    outputWidth,
    groupCount,
    kernelArea,
    outputArea,
    inputChannelsPerGroup,
    outputChannelsPerGroup,
    inputLength,
    outputLength,
    inner
  } = plan;
  const {device, input, weights, bias, residual, activation = 'identity'} = props;
  const weight = getNeuralWeightShader(
    id,
    weights,
    outputChannels,
    inner,
    Boolean(device?.features.has('shader-f16'))
  );
  const bindings = [neuralBinding(id, 'input', input, 'float32', inputLength), weight.binding];
  if (bias !== undefined) bindings.push(neuralBinding(id, 'bias', bias, 'float32', outputChannels));
  if (residual !== undefined)
    bindings.push(neuralBinding(id, 'residual', residual, 'float32', outputLength));
  const deformable = typeof method === 'object' ? method : undefined;
  if (deformable) {
    const modulationLength = neuralElementCount(
      id,
      'modulation element count',
      batchSize,
      deformable.offsetGroups,
      kernelArea,
      outputArea
    );
    bindings.push(
      neuralBinding(
        id,
        'offsets',
        deformable.offsets,
        'float32',
        neuralElementCount(id, 'offsets element count', modulationLength, 2)
      )
    );
    if (deformable.modulation !== undefined) {
      bindings.push(
        neuralBinding(id, 'modulation', deformable.modulation, 'float32', modulationLength)
      );
    }
  }

  const declarations = `
${getNeuralActivationWGSL(id, activation)}
${weight.declarations}
fn tap(plane: u32, row: i32, column: i32) -> f32 {
  if (row < 0 || column < 0 || row >= ${inputHeight}i || column >= ${inputWidth}i) { return 0.0; }
  return input[inputOffset + (plane * ${inputHeight}u + u32(row)) * ${inputWidth}u + u32(column)];
}
${deformable ? IS_FINITE_VALUE_WGSL + GET_NAN_WGSL + 'struct DeformableTap { value: f32, invalid: u32 }' : ''}
fn sampleInput(batch: u32, inputChannel: u32, kernelTap: u32, pixel: u32) -> ${deformable ? 'DeformableTap' : 'f32'} {
  let baseRow = i32((pixel / ${outputWidth}u) * ${strideY}u + (kernelTap / ${kernelWidth}u) * ${dilationY}u) - ${paddingY}i;
  let baseColumn = i32((pixel % ${outputWidth}u) * ${strideX}u + (kernelTap % ${kernelWidth}u) * ${dilationX}u) - ${paddingX}i;
  let plane = batch * ${inputChannels}u + inputChannel;
  ${
    deformable
      ? `
  let offsetGroup = inputChannel / ${inputChannels / deformable.offsetGroups}u;
  let offsetBase = (batch * ${deformable.offsetGroups}u + offsetGroup) * ${kernelArea}u + kernelTap;
  let offsetIndex = offsetBase * 2u * ${outputArea}u + pixel;
  let rowOffset = offsets[offsetsOffset + offsetIndex];
  let columnOffset = offsets[offsetsOffset + offsetIndex + ${outputArea}u];
  if (!isFiniteValue(rowOffset) || !isFiniteValue(columnOffset)) { return DeformableTap(0.0, 1u); }
  // Base indices and padded extents are at most 2^23. Larger displacements cannot intersect
  // the input. The bound also keeps the integer addition and one-pixel neighbour in range.
  if (abs(rowOffset) > 16777216.0 || abs(columnOffset) > 16777216.0) { return DeformableTap(0.0, 0u); }
  let integerRow = trunc(rowOffset);
  let integerColumn = trunc(columnOffset);
  let row = baseRow + i32(integerRow);
  let column = baseColumn + i32(integerColumn);
  let rowFraction = rowOffset - integerRow;
  let columnFraction = columnOffset - integerColumn;
  let nextRow = row + select(1, -1, rowFraction < 0.0);
  let nextColumn = column + select(1, -1, columnFraction < 0.0);
  if (row < -1 || column < -1 || row > ${inputHeight}i || column > ${inputWidth}i) { return DeformableTap(0.0, 0u); }
  let upper = mix(tap(plane, row, column), tap(plane, row, nextColumn), abs(columnFraction));
  let lower = mix(tap(plane, nextRow, column), tap(plane, nextRow, nextColumn), abs(columnFraction));
  return DeformableTap(mix(upper, lower, abs(rowFraction))${deformable.modulation ? ` * modulation[modulationOffset + offsetBase * ${outputArea}u + pixel]` : ''}, 0u);`
      : 'return tap(plane, baseRow, baseColumn);'
  }
}
`;
  const common = {bindings, modules: weight.modules};
  if (method === 'depthwise') {
    const reduce = kernelArea > DEPTHWISE_TAPS_PER_PARTIAL;
    const tapsPerRound = DEPTHWISE_TAPS_PER_PARTIAL * NEURAL_WORKGROUP_SIZE;
    const roundCount = Math.ceil(kernelArea / tapsPerRound);
    const dispatchedOutputs = Math.min(
      outputLength,
      Math.floor(NEURAL_MAXIMUM_WORD_COUNT / NEURAL_WORKGROUP_SIZE)
    );
    const levels = 1 + Math.floor(Math.log2(roundCount));
    const epilogue = getNeuralEpilogueWGSL(
      Boolean(bias),
      Boolean(residual),
      'accumulator',
      'outputChannel',
      'outputIndex'
    );
    return {
      ...common,
      declarations: reduce
        ? `${declarations}
var<workgroup> laneSums: array<f32, ${NEURAL_WORKGROUP_SIZE}>;
`
        : declarations,
      invocationCount: reduce ? dispatchedOutputs * NEURAL_WORKGROUP_SIZE : outputLength,
      workgroupStorageBytes: reduce ? NEURAL_WORKGROUP_SIZE * 4 : 0,
      guardIndex: !reduce,
      variant: reduce ? 'tree-reduced-depthwise' : 'direct-depthwise',
      body: `
  ${
    reduce
      ? `let lane = localInvocationIndex;
  for (var outputIndex = workgroupIndex; outputIndex < ${outputLength}u; outputIndex += ${dispatchedOutputs}u) {`
      : 'let outputIndex = index;'
  }
  let pixel = outputIndex % ${outputArea}u;
  let outputChannel = (outputIndex / ${outputArea}u) % ${outputChannels}u;
  let batch = outputIndex / ${outputArea * outputChannels}u;
  let inputChannel = outputChannel / ${outputChannelsPerGroup}u;
  ${
    reduce
      ? `
  // Each lane streams bounded dot products into a binary tree. The bits in the
  // number of completed rounds mark the occupied subtree levels.
  var subtrees: array<f32, ${levels}>;
  for (var roundIndex = 0u; roundIndex < ${roundCount}u; roundIndex++) {
    let first = roundIndex * ${tapsPerRound}u;
    let end = first + min(${tapsPerRound}u, ${kernelArea}u - first);
    var partial = 0.0;
    for (var kernelTap = first + lane; kernelTap < end; kernelTap += ${NEURAL_WORKGROUP_SIZE}u) {
      partial += loadWeight(outputChannel, kernelTap) * sampleInput(batch, inputChannel, kernelTap, pixel);
    }
    var level = 0u;
    for (var pending = roundIndex; (pending & 1u) != 0u; pending >>= 1u) {
      partial = subtrees[level] + partial;
      level++;
    }
    subtrees[level] = partial;
  }
  var laneSum = 0.0;
  for (var level = 0u; level < ${levels}u; level++) {
    if ((${roundCount}u & (1u << level)) != 0u) { laneSum = subtrees[level] + laneSum; }
  }
  laneSums[lane] = laneSum;
  workgroupBarrier();
  for (var distance = ${NEURAL_WORKGROUP_SIZE / 2}u; distance > 0u; distance >>= 1u) {
    if (lane < distance) { laneSums[lane] += laneSums[lane + distance]; }
    workgroupBarrier();
  }
  if (lane == 0u) {
    let accumulator = laneSums[0];
    ${epilogue}
  }
  if (${outputLength}u - outputIndex <= ${dispatchedOutputs}u) { break; }
  workgroupBarrier();
  }`
      : `
  var accumulator = 0.0;
  for (var kernelTap = 0u; kernelTap < ${kernelArea}u; kernelTap++) {
    accumulator += loadWeight(outputChannel, kernelTap) * sampleInput(batch, inputChannel, kernelTap, pixel);
  }
  ${epilogue}`
  }
`
    };
  }

  const tile = selectNeuralGemmTile(
    outputChannelsPerGroup,
    outputArea,
    device?.limits.maxComputeWorkgroupStorageSize ?? 0,
    Boolean(deformable)
  );
  return {
    ...common,
    ...getNeuralGemmShader(
      {
        rows: outputChannelsPerGroup,
        columns: outputArea,
        inner,
        matrices: batchSize * groupCount
      },
      tile,
      `
${declarations}
fn loadLeft(matrix: u32, row: u32, channel: u32) -> f32 {
  return loadWeight((matrix % ${groupCount}u) * ${outputChannelsPerGroup}u + row, channel);
}
fn loadRight(matrix: u32, channel: u32, column: u32) -> ${deformable ? 'DeformableTap' : 'f32'} {
  let inputChannel = (matrix % ${groupCount}u) * ${inputChannelsPerGroup}u + channel / ${kernelArea}u;
  return sampleInput(matrix / ${groupCount}u, inputChannel, channel % ${kernelArea}u, column);
}
fn storeResult(matrix: u32, row: u32, column: u32, accumulator: f32${deformable ? ', invalid: u32' : ''}) {
  let outputChannel = (matrix % ${groupCount}u) * ${outputChannelsPerGroup}u + row;
  let destination = ((matrix / ${groupCount}u) * ${outputChannels}u + outputChannel) * ${outputArea}u + column;
  ${
    deformable
      ? `if (invalid != 0u) {
    values[valuesOffset + destination] = getNaN();
    return;
  }`
      : ''
  }
  ${getNeuralEpilogueWGSL(Boolean(bias), Boolean(residual), 'accumulator', 'outputChannel', 'destination')}
}
`,
      Boolean(deformable)
    )
  };
}
