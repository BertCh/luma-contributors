// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {vi} from 'vitest';
import {
  GPUNeuralActivation,
  GPUNeuralConvolution,
  GPUNeuralDeformableConvolution,
  GPUNeuralDepthwiseConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralKernelSet,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm,
  GPUNeuralRotaryEmbedding
} from '../../../src/analysis-core';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeOutput({view}: KernelAuditContext, length: number) {
  return {values: view('float32', length), status: {complete: view('uint32', 1)}};
}

function makeGroupedConvolution(context: KernelAuditContext) {
  const {device, view} = context;
  return {
    device,
    groups: 2,
    shape: {
      batchSize: 1,
      inputChannels: 6,
      inputHeight: 3,
      inputWidth: 5,
      outputChannels: 6,
      kernelHeight: 1,
      kernelWidth: 3,
      paddingX: 1
    },
    input: view('float32', 90),
    weights: {format: 'float32' as const, values: view('float32', 54)},
    output: makeOutput(context, 90)
  };
}

const neuralKernelCases: KernelAuditCase[] = [
  {
    exportName: 'GPUNeuralKernelSet',
    name: 'facade selects the plain float32 matrix product',
    build: context => {
      const {device, graph, view} = context;
      graph.add(
        new GPUNeuralKernelSet({
          kind: 'mat-mul',
          props: {
            device,
            rowCount: 2,
            innerWidth: 3,
            columnCount: 5,
            left: view('float32', 6),
            right: {format: 'float32', values: view('float32', 15)},
            output: makeOutput(context, 10)
          }
        })
      );
    }
  },
  {
    exportName: 'GPUNeuralActivation',
    name: 'channel bias and residual with GELU',
    build: context => {
      const {device, graph, view} = context;
      graph.add(
        new GPUNeuralActivation({
          device,
          rowCount: 2,
          width: 3,
          activation: 'gelu',
          input: view('float32', 6),
          bias: view('float32', 3),
          residual: view('float32', 6),
          output: makeOutput(context, 6)
        })
      );
    }
  },
  {
    exportName: 'GPUNeuralConvolution',
    name: 'grouped padded cross-correlation',
    build: context => context.graph.add(new GPUNeuralConvolution(makeGroupedConvolution(context)))
  },
  {
    exportName: 'GPUNeuralDeformableConvolution',
    name: 'grouped bilinear sampling with modulation',
    build: context =>
      context.graph.add(
        new GPUNeuralDeformableConvolution({
          ...makeGroupedConvolution(context),
          offsetGroups: 2,
          offsets: context.view('float32', 180),
          modulation: context.view('float32', 90)
        })
      )
  },
  {
    exportName: 'GPUNeuralDepthwiseConvolution',
    name: 'direct depthwise cross-correlation',
    build: context => {
      const {groups: _groups, ...props} = makeGroupedConvolution(context);
      context.graph.add(
        new GPUNeuralDepthwiseConvolution({
          ...props,
          weights: {format: 'float32', values: context.view('float32', 18)}
        })
      );
    }
  },
  {
    exportName: 'GPUNeuralFlashAttention',
    name: 'multi-tile masked attention with rotary tables and replay controls',
    build: context => {
      const {device, graph, view} = context;
      graph.add(
        new GPUNeuralFlashAttention({
          device,
          batchSize: 1,
          headCount: 2,
          queryCount: 3,
          keyCount: 35,
          queryWidth: 5,
          valueWidth: 3,
          query: view('float32', 30),
          key: view('float32', 350),
          inputValues: view('float32', 210),
          mask: {shape: [1, 1, 3, 35], values: view('float32', 105)},
          rotary: {
            table: {
              rotaryWidth: 4,
              positionCount: 40,
              cosine: view('float32', 80),
              sine: view('float32', 80)
            }
          },
          parameters: view('uint32', 3),
          output: makeOutput(context, 18)
        })
      );
    }
  },
  ...([false, true] as const).map(
    (usesHalfScale): KernelAuditCase => ({
      exportName: 'GPUNeuralMatMul',
      name: usesHalfScale ? 'transposed int8 with shader-f16' : 'portable transposed int4 epilogue',
      build: context => {
        const {device, graph, view} = context;
        const supportsFeature = device.features.has.bind(device.features);
        const feature = vi
          .spyOn(device.features, 'has')
          .mockImplementation(name =>
            name === 'shader-f16' ? usesHalfScale : supportsFeature(name)
          );
        try {
          graph.add(
            new GPUNeuralMatMul({
              device,
              rowCount: 2,
              innerWidth: 3,
              columnCount: 5,
              left: view('float32', 6),
              transposeRight: true,
              right: {
                format: usesHalfScale ? 'int8' : 'int4',
                groupSize: 2,
                words: view('uint32', usesHalfScale ? 9 : 7)
              },
              bias: view('float32', 5),
              activation: 'silu',
              residual: view('float32', 10),
              output: makeOutput(context, 10)
            })
          );
        } finally {
          feature.mockRestore();
        }
      }
    })
  ),
  {
    exportName: 'GPUNeuralResidualLayerNorm',
    name: 'publishes a rounded residual sum with normalization',
    build: context => {
      const {device, graph, view} = context;
      graph.add(
        new GPUNeuralResidualLayerNorm({
          device,
          rowCount: 2,
          width: 3,
          input: view('float32', 6),
          residual: view('float32', 6),
          scale: view('float32', 3),
          shift: view('float32', 3),
          parameters: view('float32', 1),
          output: {...makeOutput(context, 6), residualSum: view('float32', 6)}
        })
      );
    }
  },
  {
    exportName: 'GPUNeuralRotaryEmbedding',
    name: 'interleaved pairs with replayed table offsets',
    build: context => {
      const {device, graph, view} = context;
      graph.add(
        new GPUNeuralRotaryEmbedding({
          device,
          input: view('float32', 15),
          sequenceCount: 1,
          positionCount: 3,
          width: 5,
          rotary: {
            rotaryWidth: 4,
            positionCount: 5,
            pairing: 'interleaved',
            cosine: view('float32', 10),
            sine: view('float32', 10)
          },
          parameters: view('uint32', 1),
          output: makeOutput(context, 15)
        })
      );
    }
  }
];

export const NEURAL_KERNEL_AUDIT_CASES = neuralKernelCases.map(auditCase => ({
  ...auditCase,
  build(context: KernelAuditContext) {
    Object.assign(context.device.limits, {
      maxBindGroups: 4,
      maxBindingsPerBindGroup: 1000,
      minStorageBufferOffsetAlignment: 256
    });
    auditCase.build(context);
  }
}));
