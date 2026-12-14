// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import {GPUMatMul} from '@luma.gl/graph/gpu-primitives';
import {type GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../kernels/construction-snapshot';
import {validateCapacity, validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  getNeuralActivationWGSL,
  getNeuralEpilogueWGSL,
  type GPUNeuralActivationKind
} from './neural-activation-wgsl';
import {getNeuralGemmShader, selectNeuralGemmTile} from './neural-gemm-wgsl';
import {
  neuralBinding,
  neuralElementCount,
  NeuralKernel,
  NEURAL_MAXIMUM_WORD_COUNT,
  type GPUNeuralKernelProps,
  type NeuralFloatView
} from './neural-kernel';
import {getNeuralWeightShader, type GPUNeuralWeights} from './neural-quantized-weights';

export type GPUNeuralMatMulProps = GPUNeuralKernelProps & {
  rowCount: number;
  innerWidth: number;
  columnCount: number;
  /** [rowCount, innerWidth] */
  left: NeuralFloatView;
  right: GPUNeuralWeights;
  /** Default: [innerWidth, columnCount]. Quantized weights require [columnCount, innerWidth]. */
  transposeRight?: boolean;
  bias?: NeuralFloatView;
  activation?: GPUNeuralActivationKind;
  /** [rowCount, columnCount], added after activation. */
  residual?: NeuralFloatView;
};

/**
 * Compile-time: packed layouts, matrix dimensions, activation, and optional epilogue views.
 * Per-frame: all view contents. The plain float32 product uses published GPUMatMul.
 * Transposed, quantized and fused products reuse two workgroup tiles in register blocks.
 */
export class GPUNeuralMatMul extends NeuralKernel implements GPUCommandNodeProducer {
  constructor(props: GPUNeuralMatMulProps) {
    const {
      device,
      output,
      rowCount,
      innerWidth,
      columnCount,
      left,
      right,
      transposeRight = false,
      bias,
      residual,
      activation = 'identity',
      id = 'neural-mat-mul'
    } = captureConstructionFields(props, [
      'id',
      'device',
      'output',
      'rowCount',
      'innerWidth',
      'columnCount',
      'left',
      'right',
      'transposeRight',
      'bias',
      'residual',
      'activation'
    ]);
    validateCapacity(id, 'rowCount', rowCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'innerWidth', innerWidth, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateCapacity(id, 'columnCount', columnCount, 1, NEURAL_MAXIMUM_WORD_COUNT);
    validateRequirement(id, typeof transposeRight === 'boolean', 'transposeRight must be boolean');
    const outputLength = neuralElementCount(
      id,
      'output.values element count',
      rowCount,
      columnCount
    );
    const leftBinding = neuralBinding(
      id,
      'left',
      left,
      'float32',
      neuralElementCount(id, 'left element count', rowCount, innerWidth)
    );
    neuralElementCount(id, 'right element count', innerWidth, columnCount);
    const weight = getNeuralWeightShader(
      id,
      right,
      transposeRight ? columnCount : innerWidth,
      transposeRight ? innerWidth : columnCount,
      Boolean(device?.features.has('shader-f16')),
      'right',
      transposeRight
    );
    const rightValues = weight.floatValues;
    const activate = getNeuralActivationWGSL(id, activation);
    const bindings = [leftBinding, weight.binding];
    if (bias !== undefined) bindings.push(neuralBinding(id, 'bias', bias, 'float32', columnCount));
    if (residual !== undefined)
      bindings.push(neuralBinding(id, 'residual', residual, 'float32', outputLength));

    if (
      rightValues &&
      !transposeRight &&
      bias === undefined &&
      residual === undefined &&
      activation === 'identity'
    ) {
      super(id, device, output, outputLength, {
        bindings,
        invocationCount: Math.ceil(rowCount / 16) * Math.ceil(columnCount / 16) * 256,
        workgroupSize: [16, 16],
        workgroupStorageBytes: 2048,
        createProducer: values =>
          new GPUMatMul({
            id: `${id}-compute`,
            left,
            right: rightValues,
            output: values,
            m: rowCount,
            k: innerWidth,
            n: columnCount
          })
      });
      return;
    }

    const registerTile = selectNeuralGemmTile(
      rowCount,
      columnCount,
      device?.limits.maxComputeWorkgroupStorageSize ?? 0
    );
    super(id, device, output, outputLength, {
      bindings,
      modules: weight.modules,
      ...getNeuralGemmShader(
        {rows: rowCount, columns: columnCount, inner: innerWidth, matrices: 1},
        registerTile,
        `
${activate}
${weight.declarations}
fn loadLeft(matrix: u32, row: u32, channel: u32) -> f32 {
  return left[leftOffset + row * ${innerWidth}u + channel];
}
fn loadRight(matrix: u32, channel: u32, column: u32) -> f32 {
  return loadWeight(${transposeRight ? 'column, channel' : 'channel, column'});
}
fn storeResult(matrix: u32, row: u32, column: u32, accumulator: f32) {
  let destination = row * ${columnCount}u + column;
  ${getNeuralEpilogueWGSL(Boolean(bias), Boolean(residual), 'accumulator', 'column', 'destination')}
}
`
      )
    });
  }
}
