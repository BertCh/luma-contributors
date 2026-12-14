// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {describe, expect, it, vi} from 'vitest';
import {
  GPUNeuralActivation,
  GPUNeuralConvolution,
  GPUNeuralDeformableConvolution,
  GPUNeuralDepthwiseConvolution,
  GPUNeuralFlashAttention,
  GPUNeuralKernelSet,
  GPUNeuralMatMul,
  GPUNeuralResidualLayerNorm,
  GPUNeuralRotaryEmbedding,
  getGPUNeuralAttentionParameterValues,
  getGPUNeuralLayerNormParameterValues,
  getGPUNeuralRotaryParameterValues,
  getNeuralConvolutionOutputShape,
  type GPUNeuralActivationKind,
  type GPUNeuralKernelSetProps,
  type GPUNeuralWeights
} from '../../../src/analysis-core/neural-kernels/index';
import {selectNeuralGemmTile} from '../../../src/analysis-core/neural-kernels/neural-gemm-wgsl';
import {getParsedKernelSources} from '../../utils/gpu-contributor-test-utils';
import {
  createKernelAuditContext,
  type KernelAuditContext
} from '../kernel-audit/kernel-audit-context';
import {auditWGSLModule} from '../kernel-audit/kernel-audit-wgsl';
import {
  referenceAttention,
  referenceConvolution,
  referenceEpilogue,
  referenceLayerNorm,
  referenceMatMul,
  referenceRotary
} from './neural-kernel-reference';

function makeContext() {
  const context = createKernelAuditContext('neural-audit');
  const {device} = context;
  Object.assign(device.limits, {
    maxBindGroups: 4,
    maxBindingsPerBindGroup: 1000,
    minStorageBufferOffsetAlignment: 256
  });
  return context;
}

function makeOutput(context: KernelAuditContext, length: number) {
  return {values: context.view('float32', length), status: {complete: context.view('uint32', 1)}};
}

function makeMatMul(context: KernelAuditContext) {
  return {
    device: context.device,
    rowCount: 2,
    innerWidth: 3,
    columnCount: 5,
    left: context.view('float32', 6),
    right: {format: 'float32' as const, values: context.view('float32', 15)},
    output: makeOutput(context, 10)
  };
}

function makeConvolution(context: KernelAuditContext) {
  return {
    device: context.device,
    input: context.view('float32', 90),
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
    weights: {format: 'float32' as const, values: context.view('float32', 54)},
    groups: 2,
    output: makeOutput(context, 90)
  };
}

function makeAttention(context: KernelAuditContext) {
  return {
    device: context.device,
    batchSize: 1,
    headCount: 2,
    queryCount: 3,
    keyCount: 5,
    queryWidth: 5,
    valueWidth: 3,
    query: context.view('float32', 30),
    key: context.view('float32', 50),
    inputValues: context.view('float32', 30),
    output: makeOutput(context, 18)
  };
}

describe('Rigi CPU references', () => {
  it('multiplies both layouts and applies bias before activation and residual afterward', () => {
    const shape = {rows: 1, inner: 3, columns: 2};
    expect(referenceMatMul([1, 2, -1], [2, 4, 0, 1, 3, 5], shape)).toEqual(Float64Array.of(-1, 1));
    expect(
      referenceMatMul([1, 2, -1], [2, 0, 3, 4, 1, 5], {...shape, transposeRight: true})
    ).toEqual(Float64Array.of(-1, 1));
    expect(
      referenceEpilogue([-1, 1], 2, {bias: [-2, 1], activation: 'relu', residual: [-3, 6]})
    ).toEqual(Float64Array.of(-3, 8));
  });

  it('zero-pads correlation, isolates depthwise channels, and interpolates a modulated edge', () => {
    const shape = {
      batchSize: 1,
      inputChannels: 2,
      outputChannels: 2,
      inputHeight: 1,
      inputWidth: 3,
      kernelHeight: 1,
      kernelWidth: 2,
      paddingX: 1
    };
    expect(getNeuralConvolutionOutputShape(shape)).toEqual({outputHeight: 1, outputWidth: 4});
    expect(referenceConvolution([1, 2, 3, 10, 20, 30], [1, 2, -1, 1], shape, {groups: 2})).toEqual(
      Float64Array.of(2, 5, 8, 3, 10, 10, 10, -30)
    );
    const deformShape = {
      ...shape,
      inputChannels: 1,
      outputChannels: 1,
      kernelWidth: 1,
      paddingX: 0
    };
    expect(
      referenceConvolution([4, 10, 18], [2], deformShape, {
        deformable: {
          offsetGroups: 1,
          offsets: [-0.5, 0, 0, -0.5, 0.5, 0.5],
          modulation: [0.25, 0.5, 1]
        }
      })
    ).toEqual(Float64Array.of(0.5, 14, 18));
  });

  it('rotates the specified pairs, excludes fully masked rows, and uses population variance', () => {
    expect(
      referenceRotary([2, 3, 5, 7, 11], 1, 5, 0, {width: 4, cosine: [0, 0], sine: [1, 1]})
    ).toEqual(Float64Array.of(-5, -7, 2, 3, 11));
    expect(
      referenceRotary([2, 3, 5, 7, 11], 1, 5, 0, {
        width: 4,
        cosine: [0, 0],
        sine: [1, 1],
        pairing: 'interleaved'
      })
    ).toEqual(Float64Array.of(-3, 2, -7, 5, 11));
    const shape = {
      batchSize: 1,
      headCount: 1,
      queryCount: 2,
      keyCount: 2,
      queryWidth: 1,
      valueWidth: 1
    };
    expect(
      referenceAttention([1, 1], [1000, 1000], [2, 8], shape, {
        mask: {shape: [1, 1, 2, 2], values: [0, 0, -Infinity, -Infinity]}
      })
    ).toEqual(Float64Array.of(5, 0));
    const result = referenceLayerNorm([1, 2, 3], 3, 1 / 3, [1, 1, 1], [2, 1, 3], [1, 2, 3]);
    expect(result.sum).toEqual(Float64Array.of(2, 3, 4));
    expect(result.values).toEqual(Float64Array.of(-1, 2, 6));
  });
});

it('rejects invalid matrix, epilogue, layout, status, graph ownership and aliasing configurations', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const props = makeMatMul(context);
    const reject = (
      overrides: Partial<typeof props> & Partial<ConstructorParameters<typeof GPUNeuralMatMul>[0]>,
      expected: RegExp
    ) => expect(() => new GPUNeuralMatMul({...props, ...overrides})).toThrow(expected);
    reject({rowCount: 0}, /^neural-mat-mul rowCount.*1/);
    reject({innerWidth: 0.5}, /^neural-mat-mul innerWidth.*integer/);
    reject({columnCount: Infinity}, /^neural-mat-mul columnCount.*integer/);
    reject(
      {rowCount: 100_000, columnCount: 100_000},
      /^neural-mat-mul output.values element count.*429/
    );
    reject(
      {transposeRight: 1 as unknown as boolean},
      /^neural-mat-mul transposeRight must be boolean/
    );
    reject(
      {activation: 'constructor' as GPUNeuralActivationKind},
      /^neural-mat-mul activation must be identity/
    );
    reject(
      {left: view('uint32', 6) as unknown as GraphDataView<'float32'>},
      /^neural-mat-mul left.*float32/
    );
    reject({left: view('float32', 7)}, /^neural-mat-mul left must have 6 rows/);
    reject({bias: view('float32', 2)}, /^neural-mat-mul bias must have 5 rows/);
    reject({residual: view('float32', 9)}, /^neural-mat-mul residual must have 10 rows/);
    reject(
      {output: {...props.output, values: view('float32', 9)}},
      /^neural-mat-mul output.values must have 10 rows/
    );
    reject(
      {output: {...props.output, status: {complete: view('uint32', 2)}}},
      /^neural-mat-mul output.status.complete must have 1 rows/
    );
    const status = {...props.output.status, overflow: view('uint32', 1)};
    reject(
      {output: {...props.output, status}},
      /^neural-mat-mul output.status.overflow has no writer/
    );
    reject(
      {residual: props.output.values},
      /^neural-mat-mul outputs must not share buffers.*values.*residual/
    );
    const notStorage = graph.createTransientBuffer({
      id: 'not-storage',
      byteLength: 24,
      usage: Buffer.COPY_DST
    });
    reject(
      {left: graph.createDataView(notStorage, {format: 'float32', length: 6})},
      /^neural-mat-mul left buffer usage must include Buffer.STORAGE/
    );

    const quantized = {format: 'int8' as const, groupSize: 2, words: view('uint32', 9)};
    expect(() => new GPUNeuralMatMul({...props, right: quantized})).toThrow(
      /^neural-mat-mul right must be float32 unless transposeRight is true/
    );
    expect(
      () =>
        new GPUNeuralMatMul({...props, transposeRight: true, right: {...quantized, groupSize: 0}})
    ).toThrow(/^neural-mat-mul right.groupSize.*1/);
    expect(
      () =>
        new GPUNeuralMatMul({
          ...props,
          transposeRight: true,
          right: {...quantized, words: view('uint32', 8)}
        })
    ).toThrow(/^neural-mat-mul right must have 9 rows/);
    const invalidFormat = {format: 'int16'} as unknown as GPUNeuralWeights;
    expect(
      () => new GPUNeuralMatMul({...props, transposeRight: true, right: invalidFormat})
    ).toThrow(/^neural-mat-mul right.format must be float32, int8 or int4/);

    const foreign = makeContext();
    try {
      expect(() => new GPUNeuralMatMul(props).getCommandNodes(foreign.graph)).toThrow(
        /^neural-mat-mul graph.device must match device/
      );
      expect(() =>
        new GPUNeuralMatMul({...props, left: foreign.view('float32', 6)}).getCommandNodes(graph)
      ).toThrow(/^neural-mat-mul views must belong to the target graph/);
    } finally {
      foreign.device.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('refuses non-enumerable and inherited status destinations on activation', () => {
  const context = makeContext();
  const {device, view} = context;
  try {
    const output = makeOutput(context, 1);
    const overflow = view('uint32', 1);
    const hidden = Object.defineProperty({...output.status}, 'overflow', {value: overflow});
    const inherited = Object.setPrototypeOf({...output.status}, {overflow});
    for (const status of [hidden, inherited]) {
      expect(
        () =>
          new GPUNeuralActivation({
            device,
            rowCount: 1,
            width: 1,
            input: view('float32', 1),
            activation: 'identity',
            output: {...output, status}
          })
      ).toThrow(
        /^neural-activation output.status\.overflow has no writer; supported fields: complete/
      );
    }
  } finally {
    device.destroy();
  }
});

it('preflights actual aligned bindings and the selected dispatch against device limits', () => {
  const context = makeContext();
  const {device, graph, buffer} = context;
  try {
    const props = makeMatMul(context);
    const left = graph.createDataView(buffer(512), {format: 'float32', length: 6, byteOffset: 252});
    const limits = device.limits;
    const originalLimits = {...limits};
    const reject = (override: Partial<typeof limits>, pattern: RegExp, useOffset = false) => {
      Object.assign(limits, originalLimits, override);
      expect(() => new GPUNeuralMatMul({...props, left: useOffset ? left : props.left})).toThrow(
        pattern
      );
    };
    reject(
      {maxStorageBufferBindingSize: 255},
      /^neural-mat-mul left needs 276 bytes.*limit 255/,
      true
    );
    reject({maxBufferSize: 511}, /^neural-mat-mul left buffer byteLength.*511/, true);
    reject({maxComputeWorkgroupSizeX: 15}, /^neural-mat-mul workgroupSize.x.*15/);
    reject({maxComputeWorkgroupSizeY: 15}, /^neural-mat-mul workgroupSize.y.*15/);
    reject({maxComputeWorkgroupSizeZ: 0}, /^neural-mat-mul workgroupSize.z.*0/);
    reject(
      {maxComputeInvocationsPerWorkgroup: 128},
      /^neural-mat-mul workgroupSize invocation count.*128/
    );
    reject({maxComputeWorkgroupStorageSize: 2047}, /^neural-mat-mul workgroup storage bytes.*2047/);
    reject({maxComputeWorkgroupsPerDimension: 0}, /^neural-mat-mul dispatch workgroup count.*0/);
    reject({maxStorageBuffersPerShaderStage: 2}, /^neural-mat-mul storage buffer count.*2/);
    reject({maxBindGroups: 0}, /^neural-mat-mul bind group count.*0/);
    reject({maxBindingsPerBindGroup: 2}, /^neural-mat-mul bindings per bind group.*2/);
    Object.assign(limits, originalLimits);
    const alignment = graph.createDataView(buffer(512), {
      format: 'float32',
      length: 6,
      byteOffset: 256
    });
    Object.assign(limits, {minStorageBufferOffsetAlignment: 512});
    expect(() => new GPUNeuralMatMul({...props, left: alignment})).toThrow(
      /^neural-mat-mul left binding offset must be a multiple of 512/
    );
  } finally {
    device.destroy();
  }
});

it('names incompatible convolution shapes, group mappings and deformable inputs', () => {
  const context = makeContext();
  const {device, view} = context;
  try {
    const props = makeConvolution(context);
    expect(() => new GPUNeuralConvolution({...props, groups: 4})).toThrow(
      /^neural-convolution groups must divide/
    );
    expect(() => new GPUNeuralConvolution({...props, shape: {...props.shape, strideY: 0}})).toThrow(
      /^neural-convolution shape.strideY.*1/
    );
    expect(
      () => new GPUNeuralConvolution({...props, shape: {...props.shape, paddingX: -1}})
    ).toThrow(/^neural-convolution shape.paddingX.*0/);
    expect(
      () => new GPUNeuralConvolution({...props, shape: {...props.shape, dilationX: 9}})
    ).toThrow(/^neural-convolution shape.kernelWidth with dilation.*7/);
    expect(
      () =>
        new GPUNeuralDepthwiseConvolution({...props, shape: {...props.shape, outputChannels: 5}})
    ).toThrow(/^neural-depthwise-convolution groups must divide/);
    const offsets = view('float32', 180);
    expect(() => new GPUNeuralDeformableConvolution({...props, offsets, offsetGroups: 4})).toThrow(
      /^neural-deformable-convolution offsetGroups must divide/
    );
    expect(
      () =>
        new GPUNeuralDeformableConvolution({
          ...props,
          offsetGroups: 2,
          offsets: view('float32', 179)
        })
    ).toThrow(/^neural-deformable-convolution offsets must have 180 rows/);
    expect(
      () =>
        new GPUNeuralDeformableConvolution({
          ...props,
          offsetGroups: 2,
          offsets,
          modulation: view('float32', 89)
        })
    ).toThrow(/^neural-deformable-convolution modulation must have 90 rows/);
  } finally {
    device.destroy();
  }
});

it('names incompatible attention, rotary, normalization, and facade configurations', () => {
  const context = makeContext();
  const {device, view} = context;
  try {
    const props = makeAttention(context);
    const mask = {values: view('float32', 15), shape: [1, 1, 3, 5] as const};
    expect(
      () => new GPUNeuralFlashAttention({...props, mask: {...mask, shape: [1, 3, 3, 5]}})
    ).toThrow(/^neural-flash-attention mask.shape\[1\] must be 1 or 2/);
    expect(() => new GPUNeuralFlashAttention({...props, parameters: view('uint32', 2)})).toThrow(
      /^neural-flash-attention parameters must have 3 rows/
    );
    const table = {
      rotaryWidth: 4,
      positionCount: 5,
      cosine: view('float32', 10),
      sine: view('float32', 10)
    };
    expect(
      () =>
        new GPUNeuralFlashAttention({
          ...props,
          rotary: {table: {...table, positionCount: 4}}
        })
    ).toThrow(
      /^neural-flash-attention key sequence length must be at most rotary.positionCount.*4/
    );
    expect(
      () => new GPUNeuralFlashAttention({...props, rotary: {table: {...table, rotaryWidth: 3}}})
    ).toThrow(/^neural-flash-attention rotary.rotaryWidth must be even/);
    expect(
      () => new GPUNeuralFlashAttention({...props, rotary: {table: {...table, rotaryWidth: 6}}})
    ).toThrow(/^neural-flash-attention rotary.rotaryWidth.*5/);
    expect(
      () =>
        new GPUNeuralFlashAttention({
          ...props,
          rotary: {table: {...table, sine: view('float32', 9)}}
        })
    ).toThrow(/^neural-flash-attention rotary.sine.*10 rows/);
    expect(() => getGPUNeuralRotaryParameterValues(-1)).toThrow(
      /^neural-rotary-embedding positionOffset.*0/
    );
    expect(() => getGPUNeuralAttentionParameterValues(undefined, 0, -1)).toThrow(
      /^neural-flash-attention keyPositionOffset.*0/
    );
    Object.assign(device.limits, {maxComputeWorkgroupStorageSize: 31});
    expect(() => new GPUNeuralFlashAttention(props)).toThrow(
      /^neural-flash-attention workgroup storage bytes.*31/
    );
    Object.assign(device.limits, {maxComputeWorkgroupStorageSize: 16384});
    const layerProps = {
      device,
      rowCount: 2,
      width: 3,
      input: view('float32', 6),
      parameters: view('float32', 1),
      output: makeOutput(context, 6)
    };
    expect(
      () => new GPUNeuralResidualLayerNorm({...layerProps, shift: view('float32', 2)})
    ).toThrow(/^neural-residual-layer-norm shift must have 3 rows/);
    expect(
      () =>
        new GPUNeuralResidualLayerNorm({
          ...layerProps,
          output: {...layerProps.output, residualSum: layerProps.output.values}
        })
    ).toThrow(/^neural-residual-layer-norm outputs must not share buffers.*residualSum.*values/);
    expect(() => getGPUNeuralLayerNormParameterValues(0)).toThrow(
      /^neural-residual-layer-norm epsilon must be a finite number/
    );
    expect(() => getGPUNeuralAttentionParameterValues(Infinity)).toThrow(
      /^neural-flash-attention scale must be a finite number/
    );
    expect(
      () =>
        new GPUNeuralKernelSet({kind: 'not-a-kernel', props} as unknown as GPUNeuralKernelSetProps)
    ).toThrow(/^neural-kernel-set kind must be mat-mul/);
  } finally {
    device.destroy();
  }
});

it('snapshots nested views and checks each published WGSL route, including device-gated half scales', () => {
  const context = makeContext();
  const {graph, device, view} = context;
  const supportsFeature = device.features.has.bind(device.features);
  const feature = vi.spyOn(device.features, 'has');
  try {
    const matmul = makeMatMul(context);
    const activationOutput = makeOutput(context, 6);
    const input = view('float32', 6);
    const activation = new GPUNeuralActivation({
      device,
      rowCount: 2,
      width: 3,
      activation: 'gelu',
      input,
      output: activationOutput
    });
    activationOutput.values = input;
    const activationNodes = activation.getCommandNodes(graph);
    expect(activationNodes).toHaveLength(activation.estimatedCommandNodeCount);

    const regular = new GPUNeuralKernelSet({kind: 'mat-mul', props: matmul});
    const quantized = new GPUNeuralMatMul({
      ...matmul,
      id: 'quant-portable',
      transposeRight: true,
      right: {format: 'int4', groupSize: 2, words: view('uint32', 7)}
    });
    feature.mockImplementation(name => name === 'shader-f16' || supportsFeature(name));
    const half = new GPUNeuralMatMul({
      ...matmul,
      id: 'quant-half',
      transposeRight: true,
      right: {format: 'int8', groupSize: 2, words: view('uint32', 9)}
    });
    feature.mockRestore();

    const convolution = makeConvolution(context);
    const grouped = new GPUNeuralConvolution(convolution);
    const depthwise = new GPUNeuralDepthwiseConvolution({
      ...convolution,
      weights: {format: 'float32', values: view('float32', 18)}
    });
    const deformable = new GPUNeuralDeformableConvolution({
      ...convolution,
      offsetGroups: 2,
      offsets: view('float32', 180),
      modulation: view('float32', 90)
    });
    const table = {
      rotaryWidth: 4,
      positionCount: 5,
      cosine: view('float32', 10),
      sine: view('float32', 10)
    };
    const attention = new GPUNeuralFlashAttention({
      ...makeAttention(context),
      rotary: {table},
      mask: {shape: [1, 1, 3, 5], values: view('float32', 15)},
      parameters: view('uint32', 3)
    });
    const rotary = new GPUNeuralRotaryEmbedding({
      device,
      input: view('float32', 15),
      sequenceCount: 1,
      positionCount: 3,
      width: 5,
      rotary: {...table, pairing: 'interleaved'},
      output: makeOutput(context, 15)
    });
    const layerProps = {
      device,
      input,
      rowCount: 2,
      width: 3,
      parameters: view('float32', 1)
    };
    const residual = view('float32', 6);
    const layer = new GPUNeuralResidualLayerNorm({
      ...layerProps,
      residual,
      output: {...makeOutput(context, 6), residualSum: view('float32', 6)}
    });
    const layerNodes = layer.getCommandNodes(graph);
    expect(layer.estimatedCommandNodeCount).toBe(5);
    expect(layerNodes.map(node => node.id)).toEqual([
      'neural-residual-layer-norm-initialize-status',
      'neural-residual-layer-norm-residual-sum',
      'neural-residual-layer-norm-relative-values',
      'neural-residual-layer-norm-compute',
      'neural-residual-layer-norm-publish-status'
    ]);
    const withoutResidual = new GPUNeuralResidualLayerNorm({
      ...layerProps,
      id: 'plain-layer-norm',
      output: makeOutput(context, 6)
    });
    const plainLayerNodes = withoutResidual.getCommandNodes(graph);
    expect(plainLayerNodes).toHaveLength(4);
    expect(plainLayerNodes).toHaveLength(withoutResidual.estimatedCommandNodeCount);
    const withScratch = new GPUNeuralResidualLayerNorm({
      ...layerProps,
      id: 'scratch-layer-norm',
      residual,
      output: makeOutput(context, 6)
    });
    const scratchLayerNodes = withScratch.getCommandNodes(graph);
    expect(scratchLayerNodes).toHaveLength(5);
    expect(scratchLayerNodes).toHaveLength(withScratch.estimatedCommandNodeCount);
    const nodes = [
      regular,
      quantized,
      half,
      grouped,
      depthwise,
      deformable,
      attention,
      rotary
    ].flatMap(contributor => [...contributor.getCommandNodes(graph)]);
    const kernels = getParsedKernelSources([
      ...activationNodes,
      ...nodes,
      ...layerNodes,
      ...plainLayerNodes,
      ...scratchLayerNodes
    ]);
    expect(kernels.get('neural-mat-mul-compute-0')).toContain('@workgroup_size(16, 16)');
    expect(kernels.get('quant-portable-compute')).toContain('unpack2x16float(scaleWord)');
    expect(kernels.get('quant-portable-compute')).not.toContain('enable f16;');
    expect(kernels.get('quant-half-compute')).toMatch(/^\s*(?:(?:\/\/[^\n]*\n)\s*)*enable f16;/);
    expect(kernels.get('quant-half-compute')).toContain('bitcast<vec2<f16>>(scaleWord)');
    expect(kernels.get('quant-half-compute')).toContain('var sum_1_1');
    expect(kernels.get('neural-convolution-compute')).toContain('fn sampleInput');
    expect(kernels.get('neural-depthwise-convolution-compute')).not.toContain('leftTile');
    expect(kernels.get('neural-deformable-convolution-compute')).toContain('mix(upper, lower');
    expect(kernels.get('neural-deformable-convolution-compute')).toContain('rightInvalidTile');
    expect(kernels.get('neural-flash-attention-compute')).toContain('relativeWeight');
    expect(kernels.get('neural-flash-attention-compute')).toContain('rotate_query');
    expect(kernels.get('neural-rotary-embedding-compute')).toContain('channel ^ 1u');
    expect(kernels.get('neural-residual-layer-norm-residual-sum')).toContain(
      'input[inputOffset + index] + residual[residualOffset + index]'
    );
    expect(kernels.get('neural-residual-layer-norm-relative-values')).toContain(
      'shrinkNeuralValue(sum[sumOffset + word], exponent) - anchor'
    );
    const normalization = kernels.get('neural-residual-layer-norm-compute');
    expect(normalization).toContain('sumLanes(squared, lane)');
    expect(normalization).toContain('exponent = frexp(epsilonRoot).exp - inputExponent');
    expect(normalization).toContain('shrinkNeuralValue(epsilonRoot, totalExponent)');
    expect(normalization).not.toContain('residualOffset');
    for (const kernel of kernels.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    expect(selectNeuralGemmTile(5, 7, 16384)).toMatchObject({tileRows: 16, tileColumns: 16});
    expect(selectNeuralGemmTile(37, 129, 16384)).toMatchObject({tileRows: 32, tileColumns: 64});
    expect(selectNeuralGemmTile(37, 129, 768)).toMatchObject({tileInner: 2});
  } finally {
    feature.mockRestore();
    device.destroy();
  }
});

it('uses bounded dot products and a workgroup tree for a 25-million-tap depthwise filter', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const width = 5000;
    const input = view('float32', width * width);
    const convolution = new GPUNeuralDepthwiseConvolution({
      device,
      shape: {
        batchSize: 1,
        inputChannels: 1,
        outputChannels: 1,
        inputHeight: width,
        inputWidth: width,
        kernelHeight: width,
        kernelWidth: width
      },
      input,
      weights: {format: 'float32', values: input},
      output: makeOutput(context, 1)
    });
    const nodes = convolution.getCommandNodes(graph);
    expect(nodes[1].workload).toMatchObject({
      maximumWorkgroupCount: 1,
      variant: 'tree-reduced-depthwise'
    });
    const kernels = getParsedKernelSources(nodes);
    for (const kernel of kernels.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
  } finally {
    device.destroy();
  }
});

it('admits an aligned two-key cache, channel tiles for wide rows, and a fixed merge tree for long rows', () => {
  const context = makeContext();
  const {device, graph, view} = context;
  try {
    const make = (id: string, queryWidth: number, valueWidth: number, keyCount: number) =>
      new GPUNeuralFlashAttention({
        id,
        device,
        queryWidth,
        valueWidth,
        keyCount,
        queryCount: 1,
        batchSize: 1,
        headCount: 1,
        query: view('float32', queryWidth),
        key: view('float32', keyCount * queryWidth),
        inputValues: view('float32', keyCount * valueWidth),
        output: makeOutput(context, valueWidth)
      });
    const aligned = make('aligned-attention', 682, 683, 3);
    // Largest total width for two cached rows with 816 bytes of fixed WG state and
    // two independently aligned tiles, e.g. 972 + 974 channels.
    const boundary = make('cache-boundary-attention', 972, 974, 2);
    const wide = make('wide-attention', 1024, 1024, 2);
    const widestOldRoute = make('old-private-boundary', 1023, 1023, 2);
    const long = make('long-attention', 1, 1, 1_000_000);
    const alignedNodes = aligned.getCommandNodes(graph);
    const longNodes = long.getCommandNodes(graph);
    const kernels = getParsedKernelSources([
      ...alignedNodes,
      ...boundary.getCommandNodes(graph),
      ...wide.getCommandNodes(graph),
      ...widestOldRoute.getCommandNodes(graph),
      ...longNodes
    ]);
    expect(alignedNodes[1].workload?.variant).toBe('cached-softmax-2');
    expect(kernels.get('aligned-attention-compute')).toContain('keyTile: array<f32, 1364>');
    expect(kernels.get('cache-boundary-attention-compute')).toContain(
      'valueTile: array<f32, 1948>'
    );
    expect(kernels.get('wide-attention-compute')).not.toContain('var<workgroup> keyTile');
    expect(kernels.get('old-private-boundary-compute')).not.toContain('var<workgroup> keyTile');
    for (const kernel of kernels.configurations) {
      expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
    }
    expect(longNodes[1].workload?.maximumWorkgroupCount).toBe(62_500);
    expect(
      longNodes.filter(node => node.workload?.variant === 'fixed-order-summary-merge')
    ).toHaveLength(16);
    expect(longNodes).toHaveLength(long.estimatedCommandNodeCount);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 1600});
    expect(() => make('scratch-refusal', 8, 8, 48)).not.toThrow();
    // Many queries can make the summaries exceed a binding even though each input fits.
    const scratchProperties = {
      id: 'scratch-refusal',
      device,
      queryWidth: 1,
      valueWidth: 1,
      keyCount: 64,
      queryCount: 32,
      batchSize: 1,
      headCount: 1,
      query: view('float32', 32),
      key: view('float32', 64),
      inputValues: view('float32', 64),
      output: makeOutput(context, 32)
    };
    expect(() => new GPUNeuralFlashAttention(scratchProperties)).toThrow(
      /^scratch-refusal attention summary scratch needs 2048 bytes.*1600/
    );
  } finally {
    device.destroy();
  }
});

it('distinguishes an excluded key from an invalid logit and rounds the residual storage boundary', () => {
  const shape = {
    batchSize: 1,
    headCount: 1,
    queryCount: 1,
    keyCount: 1,
    queryWidth: 1,
    valueWidth: 1
  };
  expect(referenceAttention([1], [-Infinity], [7], shape)[0]).toBeNaN();
  expect(
    referenceAttention([1], [-Infinity], [7], shape, {
      mask: {shape: [1, 1, 1, 1], values: [-Infinity]}
    })
  ).toEqual(Float64Array.of(0));
  const norm = referenceLayerNorm([2 ** 24, 2 ** 24], 2, 1, [0, 1]);
  expect(norm.sum).toEqual(Float64Array.of(2 ** 24, 2 ** 24));
  expect(norm.values).toEqual(Float64Array.of(0, 0));
});
