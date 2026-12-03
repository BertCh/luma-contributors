// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, Texture} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {describe, expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {packNeuralQuantizedWeights} from '../../../src/analysis-core/neural-kernels/index';
import {
  DEPTH_BICUBIC_WGSL,
  DEPTH_BILINEAR_WGSL
} from '../../../src/raster-analysis/monocular-depth/monocular-depth-kernels';
import {
  GPUModelTensorInput,
  GPUModelTensorOutput,
  getGPUModelTensorGeometry,
  getGPUModelTensorInputParameterValues,
  validateGPUModelCapability,
  type GPUModelCapability,
  type GPUModelTensorInputProps,
  type GPUModelTensorOutputProps
} from '../../../src/raster-analysis/model-tensor/index';
import {getModelOutputKernel} from '../../../src/raster-analysis/model-tensor/model-tensor-kernels';
import {planMobileSAMDecoder} from '../../../src/raster-analysis/segment-anything/mobile-sam-decoder';
import {
  MOBILE_SAM_CONFIGURATION,
  resolveMobileSAMGrid
} from '../../../src/raster-analysis/segment-anything/mobile-sam-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {makeCenteredConvolutionModel, makeModel, ROTATED_GRID} from './model-tensor-fixtures';
import {prepareModelTileOnCPU, restoreModelTileOnCPU} from './model-tensor-oracle';

const CLASS_ID_SCHEMA = {
  kind: 'class-id',
  dtype: 'uint32',
  layout: 'NHWC',
  outputStride: 2,
  classNames: ['water', 'land']
} as const;

function createFixture(model = makeModel(), sourceGrid = ROTATED_GRID) {
  const device = createNullWebGPUDevice();
  Object.assign(device.limits, {maxBindingsPerBindGroup: 16, maxBindGroups: 4});
  const graph = new GPUCommandGraph(device);
  const geometry = getGPUModelTensorGeometry(sourceGrid, model);
  let serial = 0;
  const view = <Format extends 'float32' | 'sint32' | 'uint32'>(format: Format, length: number) =>
    createTransientView(graph, `fixture-${serial++}`, format, length);
  const sourceCellCount = sourceGrid.width * sourceGrid.height;
  const band = {
    id: 'red',
    format: 'float32',
    storage: {kind: 'buffer', values: view('float32', sourceCellCount)}
  } satisfies GPURasterBand;
  const input: GPUModelTensorInputProps = {
    device,
    model,
    sourceGrid,
    bands: [band],
    output: {
      tensor: view(
        model.input.dtype === 'float16' ? 'uint32' : 'float32',
        geometry.tensorWordCount
      ),
      validity: view('uint32', geometry.tensorGrid.width * geometry.tensorGrid.height),
      status: {complete: view('uint32', 1)}
    }
  };
  const output: GPUModelTensorOutputProps = {
    device,
    model,
    geometry,
    predictions: view(
      model.output.dtype === 'float32' ? 'float32' : 'uint32',
      geometry.predictionWordCount
    ),
    inputValidity: input.output.validity,
    output: {
      values: model.output.kind === 'class-id' ? undefined : view('float32', sourceCellCount),
      classIds: model.output.kind === 'class-id' ? view('uint32', sourceCellCount) : undefined,
      validity: view('uint32', sourceCellCount),
      status: {complete: view('uint32', 1)}
    }
  };
  return {device, graph, view, band, input, output};
}

describe('model capability validation', () => {
  it('asks for the actual padded tile and accepts the neural quantized weight layout', () => {
    const estimateMemory = vi.fn(([width, height]: readonly [number, number]) => ({
      weightsBytes: 128,
      peakActivationBytes: width * height * 16,
      maximumStorageBindingBytes: 128
    }));
    const model = makeModel({
      weights: {format: 'safetensors', quantization: {bits: 4, groupSize: 32}},
      estimateMemory
    });
    const {input, device} = createFixture(model);
    const contributor = new GPUModelTensorInput(input);
    expect(estimateMemory).toHaveBeenCalledExactlyOnceWith([4, 4]);
    expect(contributor.memory).toEqual({
      weightsBytes: 128,
      peakActivationBytes: 256,
      maximumStorageBindingBytes: 128
    });
    expect(validateGPUModelCapability(model, device).peakActivationBytes).toBe(32 * 32 * 16);
  });

  it.each<{message: string; patch: (model: GPUModelCapability) => GPUModelCapability}>([
    {message: 'model.id must be a nonempty string', patch: model => ({...model, id: ''})},
    {message: 'model.task must be a nonempty string', patch: model => ({...model, task: ''})},
    {message: 'model.license must be a nonempty string', patch: model => ({...model, license: ''})},
    {
      message: 'model.estimateMemory must be a function',
      patch: model => ({...model, estimateMemory: null!})
    },
    {message: 'model.input must supply', patch: model => ({...model, input: null!})},
    {message: 'model.output must supply', patch: model => ({...model, output: null!})},
    {message: 'model.weights must supply', patch: model => ({...model, weights: null!})},
    {
      message: 'model.input.bands must be an array',
      patch: model => ({...model, input: {...model.input, bands: null!}})
    },
    {
      message: 'model.input.bands count must be an integer in [1, 64]',
      patch: model => ({...model, input: {...model.input, bands: []}})
    },
    {
      message: 'model.input.bands[0] must be a nonempty string',
      patch: model => ({
        ...model,
        input: {...model.input, bands: [{...model.input.bands[0], name: ''}]}
      })
    },
    {
      message: 'model.input.bands must contain unique names',
      patch: model => ({
        ...model,
        input: {...model.input, bands: [model.input.bands[0], model.input.bands[0]]}
      })
    },
    {
      message: 'model.input.bands[0].normalization must supply mean-std or min-max',
      patch: model => ({
        ...model,
        input: {...model.input, bands: [{name: 'red', normalization: null!}]}
      })
    },
    {
      message: 'model.input.bands[0].normalization.kind must be mean-std or min-max',
      patch: model => ({
        ...model,
        input: {...model.input, bands: [{name: 'red', normalization: {kind: 'other'} as never}]}
      })
    },
    {
      message: 'model.input.bands[0].normalization.standardDeviation must be a finite number',
      patch: () =>
        makeModel({
          input: {
            bands: [{name: 'red', normalization: {kind: 'mean-std', mean: 0, standardDeviation: 0}}]
          }
        })
    },
    {
      message: 'model.input.bands[0].normalization.mean must be a finite number',
      patch: () =>
        makeModel({
          input: {
            bands: [
              {name: 'red', normalization: {kind: 'mean-std', mean: Infinity, standardDeviation: 1}}
            ]
          }
        })
    },
    {
      message: 'model.input.bands[0].normalization.minimum must be a finite number',
      patch: () =>
        makeModel({
          input: {
            bands: [{name: 'red', normalization: {kind: 'min-max', minimum: NaN, maximum: 1}}]
          }
        })
    },
    {
      message: 'model.input.bands[0].normalization.maximum must be a finite number',
      patch: () =>
        makeModel({
          input: {
            bands: [{name: 'red', normalization: {kind: 'min-max', minimum: 0, maximum: Infinity}}]
          }
        })
    },
    {
      message: 'model.input.bands[0].normalization maximum - minimum must be a finite number',
      patch: () =>
        makeModel({
          input: {bands: [{name: 'red', normalization: {kind: 'min-max', minimum: 5, maximum: 4}}]}
        })
    },
    {
      message: 'model.input.layout must be NCHW or NHWC',
      patch: () => makeModel({input: {layout: 'CHW' as never}})
    },
    {
      message: 'model.input.dtype must be float32 or float16',
      patch: () => makeModel({input: {dtype: 'int4' as never}})
    },
    {
      message: 'model.input.dtype float16 requires device feature shader-f16',
      patch: () => makeModel({input: {dtype: 'float16'}})
    },
    {
      message: 'model.input.padding must be zero, edge or reflect',
      patch: () => makeModel({input: {padding: 'wrap' as never}})
    },
    {
      message: 'model.input.paddingMultiple must be an integer',
      patch: () => makeModel({input: {paddingMultiple: 0}})
    },
    {
      message: 'model.input.tileSize[0] must be a multiple of 4',
      patch: () => makeModel({input: {tileSize: [7, 8]}})
    },
    {
      message: 'model.input.tileSize must be [width, height]',
      patch: () => makeModel({input: {tileSize: [8] as never}})
    },
    {
      message: 'model.input.receptiveField[1] must be an integer',
      patch: () => makeModel({input: {receptiveField: [1, 0]}})
    },
    {
      message: 'model.input.recommendedHalo[0] must be an integer',
      patch: () => makeModel({input: {recommendedHalo: [-1, 0]}})
    },
    {
      message: 'model.output.layout must be NCHW or NHWC',
      patch: model => ({...model, output: {...model.output, layout: 'CHW' as never}})
    },
    {
      message: 'model.output.outputStride must be an integer',
      patch: model => ({...model, output: {...model.output, outputStride: 0}})
    },
    {
      message: 'model.output.kind must be probability, logit, regression or class-id',
      patch: model => ({...model, output: {...model.output, kind: 'other'} as never})
    },
    {
      message: 'model.output.dtype must be uint32 for class-id',
      patch: () => makeModel({output: {...CLASS_ID_SCHEMA, dtype: 'float32'} as never})
    },
    {
      message: 'model.output.dtype must be float32 or float16',
      patch: model => ({...model, output: {...model.output, dtype: 'uint32'} as never})
    },
    {
      message: 'model.output.dtype float16 requires device feature shader-f16',
      patch: model => ({
        ...model,
        output: {...model.output, dtype: 'float16'} as GPUModelCapability['output']
      })
    },
    {
      message: 'model.output.classNames must contain unique names',
      patch: () => makeModel({output: {...CLASS_ID_SCHEMA, classNames: ['x', 'x']}})
    },
    {
      message: 'model.output.bandNames count must be an integer in [1, 1024]',
      patch: () =>
        makeModel({
          output: {
            kind: 'regression',
            dtype: 'float32',
            layout: 'NCHW',
            outputStride: 1,
            bandNames: []
          }
        })
    },
    {
      message: 'model.weights.format must be safetensors',
      patch: () => makeModel({weights: {format: 'pickle' as never}})
    },
    {
      message: 'model.weights.quantization.bits must be 4 or 8',
      patch: () =>
        makeModel({
          weights: {format: 'safetensors', quantization: {bits: 3 as never, groupSize: 32}}
        })
    },
    {
      message: 'model.weights.quantization.groupSize must be an integer',
      patch: () =>
        makeModel({weights: {format: 'safetensors', quantization: {bits: 4, groupSize: 0}}})
    },
    {
      message: 'model.estimateMemory must return weightsBytes and peakActivationBytes',
      patch: () => makeModel({estimateMemory: () => null!})
    },
    {
      message: 'model.estimateMemory must return a memory estimate for tile 32 × 32',
      patch: () =>
        makeModel({
          estimateMemory: () => {
            throw new Error('underlying');
          }
        })
    },
    {
      message: 'model.estimateMemory.weightsBytes must be an integer',
      patch: () => makeModel({estimateMemory: () => ({weightsBytes: -1, peakActivationBytes: 0})})
    },
    {
      message: 'model.estimateMemory.peakActivationBytes must be an integer',
      patch: () => makeModel({estimateMemory: () => ({weightsBytes: 0, peakActivationBytes: 0.5})})
    },
    {
      message: 'model.estimateMemory total bytes must be an integer',
      patch: () =>
        makeModel({
          estimateMemory: () => ({weightsBytes: Number.MAX_SAFE_INTEGER, peakActivationBytes: 1})
        })
    },
    {
      message: 'model.estimateMemory.maximumAllocationBytes must be at most 268435456',
      patch: () =>
        makeModel({
          estimateMemory: () => ({
            weightsBytes: 1_000_000_000,
            peakActivationBytes: 32,
            maximumAllocationBytes: 1_000_000_000
          })
        })
    },
    {
      message: 'model.estimateMemory.maximumStorageBindingBytes must be an integer',
      patch: () =>
        makeModel({
          estimateMemory: () => ({
            weightsBytes: 24,
            peakActivationBytes: 8,
            maximumStorageBindingBytes: 33
          })
        })
    },
    {
      message:
        'model.estimateMemory.maximumStorageBindingBytes needs 150000000 bytes in one binding (limit 134217728)',
      patch: () =>
        makeModel({
          estimateMemory: () => ({
            weightsBytes: 150_000_000,
            peakActivationBytes: 16,
            maximumStorageBindingBytes: 150_000_000
          })
        })
    }
  ])('refuses $message', ({patch, message}) => {
    const device = createNullWebGPUDevice();
    // Keep the memory-limit checks independent of NullDevice's platform defaults.
    Object.assign(device.limits, {maxBufferSize: 268435456});
    expect(() => validateGPUModelCapability(patch(makeModel()), device)).toThrow(
      `model-capability ${message}`
    );
  });

  it('rejects a non-WebGPU device and a nonaligned requested tile', () => {
    const device = createNullWebGPUDevice();
    expect(() => validateGPUModelCapability(makeModel(), device, [3, 4])).toThrow(
      'model-capability padded tile size[0] must be a multiple of 4'
    );
    expect(() => validateGPUModelCapability(makeModel(), null!)).toThrow(
      'model-capability device must be a WebGPU device'
    );
  });

  it('admits split allocations and enforces an explicitly supplied aggregate budget', () => {
    const mebibyte = 1024 ** 2;
    const estimate = {
      weightsBytes: 288 * mebibyte,
      peakActivationBytes: 32 * mebibyte,
      maximumAllocationBytes: 96 * mebibyte,
      maximumStorageBindingBytes: 96 * mebibyte
    };
    const model = makeModel({estimateMemory: () => estimate});
    const {input, output, device} = createFixture(model);
    Object.assign(device.limits, {
      maxBufferSize: 256 * mebibyte,
      maxStorageBufferBindingSize: 128 * mebibyte
    });
    expect(new GPUModelTensorInput(input).memory).toEqual(estimate);
    expect(new GPUModelTensorOutput(output).memory).toEqual(estimate);
    expect(validateGPUModelCapability(model, device, undefined, 320 * mebibyte)).toEqual(estimate);
    expect(() => validateGPUModelCapability(model, device, undefined, 319 * mebibyte)).toThrow(
      'model-capability model.estimateMemory weightsBytes + peakActivationBytes must be at most 334495744'
    );
    expect(() => new GPUModelTensorInput({...input, memoryBudgetBytes: 319 * mebibyte})).toThrow(
      'model-tensor-input model.estimateMemory weightsBytes + peakActivationBytes'
    );
    expect(() => new GPUModelTensorOutput({...output, memoryBudgetBytes: -1})).toThrow(
      'model-tensor-output memoryBudgetBytes must be an integer'
    );
  });

  it('requires explicit memory maxima when the reported bounds cannot prove they fit', () => {
    const mebibyte = 1024 ** 2;
    const device = createNullWebGPUDevice();
    Object.assign(device.limits, {
      maxBufferSize: 256 * mebibyte,
      maxStorageBufferBindingSize: 128 * mebibyte
    });
    const estimate = {weightsBytes: 300 * mebibyte, peakActivationBytes: 0};
    const validate = (maxima: Partial<ReturnType<GPUModelCapability['estimateMemory']>>) =>
      validateGPUModelCapability(
        makeModel({estimateMemory: () => ({...estimate, ...maxima})}),
        device
      );
    expect(() => validate({})).toThrow('maximumAllocationBytes is required');
    expect(() => validate({maximumAllocationBytes: 150 * mebibyte})).toThrow(
      'maximumStorageBindingBytes is required'
    );
    expect(() =>
      validate({maximumAllocationBytes: 150 * mebibyte, maximumStorageBindingBytes: 75 * mebibyte})
    ).not.toThrow();
    expect(() => validate({maximumAllocationBytes: 100 * mebibyte})).not.toThrow();
    expect(() =>
      validateGPUModelCapability(
        makeModel({
          estimateMemory: () => ({weightsBytes: 150 * mebibyte, peakActivationBytes: 0})
        }),
        device
      )
    ).toThrow('maximumStorageBindingBytes is required');
  });

  it('matches the neural weight packer at the first rejected group size', () => {
    const device = createNullWebGPUDevice();
    const firstRejected = 0xffffffff - 255;
    for (const groupSize of [firstRejected - 1, firstRejected]) {
      const layout = {bits: 4, groupSize} as const;
      const capability = () =>
        validateGPUModelCapability(
          makeModel({weights: {format: 'safetensors', quantization: layout}}),
          device
        );
      const pack = () =>
        packNeuralQuantizedWeights(Uint8Array.of(0), Uint16Array.of(0), layout, 1, 1);
      if (groupSize === firstRejected) {
        expect(capability).toThrow(
          'model-capability model.weights.quantization.groupSize must be an integer in [1, 4294967039]'
        );
        expect(pack).toThrow(
          'neural-quantized-weights weights.groupSize must be an integer in [1, 4294967039]'
        );
      } else {
        expect(capability).not.toThrow();
        expect(pack()).toHaveLength(2);
      }
    }
  });

  it('validates explicit prediction placement and computes a leading crop', () => {
    const grid = {...ROTATED_GRID, width: 6, height: 1};
    const {output} = makeModel();
    const model = makeModel({
      output: {
        ...output,
        outputStride: 2,
        predictionGrid: {kind: 'explicit', origin: [-2, 0], extent: ([width]) => [width / 2, 1]}
      }
    });
    const geometry = getGPUModelTensorGeometry(grid, model);
    expect(geometry.predictionSize).toEqual([4, 1]);
    expect(geometry.predictionOrigin).toEqual([-2, 0]);
    expect(geometry.predictionCropOrigin).toEqual([1, 0]);
    expect(geometry.croppedPredictionSize).toEqual([3, 1]);
    expect(() =>
      getGPUModelTensorGeometry(
        grid,
        makeModel({
          output: {...output, predictionGrid: {kind: 'explicit', origin: [0.25, 0], extent: [3, 1]}}
        })
      )
    ).toThrow('model.output.predictionGrid.origin[0] must be a half-pixel increment');
    const disjointModel = makeModel({
      output: {...output, predictionGrid: {kind: 'explicit', origin: [99, 0], extent: [3, 1]}}
    });
    const noOverlap = 'model.output.predictionGrid width must overlap the model tile';
    expect(() => getGPUModelTensorGeometry(grid, disjointModel)).toThrow(noOverlap);
    expect(() => validateGPUModelCapability(disjointModel, createNullWebGPUDevice())).toThrow(
      noOverlap
    );
    const partialModel = makeModel({
      output: {...output, predictionGrid: {kind: 'explicit', origin: [7, 0], extent: () => [3, 1]}}
    });
    const device = createNullWebGPUDevice();
    expect(() => validateGPUModelCapability(partialModel, device, [8, 4])).not.toThrow();
    expect(() => validateGPUModelCapability(partialModel, device, [4, 4])).toThrow(noOverlap);
  });
});

describe('GPUModelTensorInput construction', () => {
  it.each<{
    message: string;
    patch: (fixture: ReturnType<typeof createFixture>) => Partial<GPUModelTensorInputProps>;
  }>([
    {
      message: 'sourceGrid dimensions[0] must be an integer',
      patch: ({input}) => ({sourceGrid: {...input.sourceGrid, width: 0}})
    },
    {
      message: 'sourceGrid.affine must contain six finite values',
      patch: ({input}) => ({sourceGrid: {...input.sourceGrid, affine: [1, 0, 0, 0, 1, Infinity]}})
    },
    {
      message: 'sourceGrid.affine must have a finite, nonzero determinant',
      patch: ({input}) => ({sourceGrid: {...input.sourceGrid, affine: [1, 2, 0, 2, 4, 0]}})
    },
    {
      message: 'sourceGrid.pixelInterpretation must be area or point',
      patch: ({input}) => ({
        sourceGrid: {...input.sourceGrid, pixelInterpretation: 'edge' as never}
      })
    },
    {message: 'modelSize[0] must be an integer', patch: () => ({modelSize: [0, 2]})},
    {message: 'padded modelSize[0] must be at most 32', patch: () => ({modelSize: [33, 2]})},
    {message: 'method must be nearest or bilinear', patch: () => ({method: 'bicubic' as never})},
    {message: 'bands must be an array', patch: () => ({bands: null!})},
    {
      message: 'bands[0].id must be a nonempty string',
      patch: ({band}) => ({bands: [{...band, id: ''}]})
    },
    {message: 'bands must supply "red"', patch: () => ({bands: []})},
    {message: 'bands must contain unique ids', patch: ({band}) => ({bands: [band, band]})},
    {
      message: 'bands[0].storage.kind must be buffer or texture',
      patch: ({band}) => ({bands: [{...band, storage: null!}]})
    },
    {
      message: 'bands["red"].scale must be a finite number',
      patch: ({band}) => ({bands: [{...band, scale: Infinity}]})
    },
    {
      message: 'bands["red"].offset must be a finite number',
      patch: ({band}) => ({bands: [{...band, offset: NaN}]})
    },
    {
      message: 'bands["red"].noDataValue must be a finite number',
      patch: ({band}) => ({bands: [{...band, noDataValue: Infinity}]})
    },
    {
      message: 'bands["red"].noDataValue must be an integer in [0, 4294967295]',
      patch: ({view}) => ({
        bands: [
          {
            id: 'red',
            format: 'uint32',
            noDataValue: -1,
            storage: {kind: 'buffer', values: view('uint32', 6)}
          }
        ]
      })
    },
    {
      message: 'bands["red"].storage.values must have 6 rows',
      patch: ({band, view}) => ({
        bands: [{...band, storage: {kind: 'buffer', values: view('float32', 5)}}]
      })
    },
    {
      message: 'bands["red"].validity must have 6 rows',
      patch: ({band, view}) => ({bands: [{...band, validity: view('uint32', 7)}]})
    },
    {message: 'fillValue must be a finite number', patch: () => ({fillValue: NaN})},
    {message: 'parameters must have 7 rows', patch: ({view}) => ({parameters: view('uint32', 6)})},
    {message: 'output must supply tensor', patch: () => ({output: null!})},
    {
      message: 'output.status must supply complete',
      patch: ({input}) => ({output: {...input.output, status: null!}})
    },
    {
      message: 'output.tensor must be packed',
      patch: ({input, view}) => ({output: {...input.output, tensor: view('uint32', 16)}})
    },
    {
      message: 'output.tensor must have 16 rows',
      patch: ({input, view}) => ({output: {...input.output, tensor: view('float32', 17)}})
    },
    {
      message: 'output.validity must have 16 rows',
      patch: ({input, view}) => ({output: {...input.output, validity: view('uint32', 15)}})
    },
    {
      message: 'output.status.complete must have 1 rows',
      patch: ({input, view}) => ({output: {...input.output, status: {complete: view('uint32', 2)}}})
    },
    {
      message: 'output.status.overflow',
      patch: ({input, view}) => ({
        output: {
          ...input.output,
          status: {...input.output.status, overflow: view('uint32', 1)} as never
        }
      })
    },
    {
      message: 'outputs must not share buffers with inputs',
      patch: ({input, graph}) => ({
        parameters: graph.createDataView(input.output.validity.buffer, {
          format: 'uint32',
          length: 7
        })
      })
    },
    {
      message: 'aligned binding byte ranges must not overlap',
      patch: ({input, graph}) => ({
        output: {
          ...input.output,
          status: {
            complete: graph.createDataView(input.output.validity.buffer, {
              format: 'uint32',
              length: 1
            })
          }
        }
      })
    },
    {
      message: 'views must belong to the target graph',
      patch: ({device}) => ({
        parameters: createTransientView(
          new GPUCommandGraph(device),
          'other-graph-parameters',
          'uint32',
          7
        )
      })
    },
    {
      message: 'parameters chunk 0 buffer usage must include Buffer.STORAGE',
      patch: ({graph}) => ({
        parameters: graph.createDataView(
          graph.createTransientBuffer({id: 'copy-only', byteLength: 28, usage: Buffer.COPY_DST}),
          {format: 'uint32', length: 7}
        )
      })
    }
  ])('refuses $message', ({patch, message}) => {
    const fixture = createFixture();
    expect(() => new GPUModelTensorInput({...fixture.input, ...patch(fixture)})).toThrow(message);
  });

  it('checks actual binding limits, dispatch limits, and graph identity before declaring work', () => {
    const {device, input, graph} = createFixture(
      makeModel({estimateMemory: () => ({weightsBytes: 0, peakActivationBytes: 0})})
    );
    const contributor = new GPUModelTensorInput(input);
    expect(() => contributor.getCommandNodes(new GPUCommandGraph(device))).toThrow(
      'model-tensor-input graph must match'
    );
    expect(contributor.getCommandNodes(graph)).toHaveLength(contributor.estimatedCommandNodeCount);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 32});
    expect(() => new GPUModelTensorInput(input)).toThrow(
      'model-tensor-input output.tensor chunk 0 needs 64 bytes in one binding (limit 32)'
    );
    Object.assign(device.limits, {
      maxStorageBufferBindingSize: 1024,
      maxStorageBuffersPerShaderStage: 3
    });
    expect(() => new GPUModelTensorInput(input)).toThrow(
      'model-tensor-input storage buffer count must be at most 3'
    );
  });

  it('reuses the published native texture gather pass inside the node budget', () => {
    const {device, input, graph} = createFixture();
    Object.assign(device.limits, {
      maxSampledTexturesPerShaderStage: 16,
      maxTextureDimension2D: 8192
    });
    const view = graph.createTextureView(
      graph.createTransientTexture({
        id: 'native-texture',
        format: 'r32uint',
        width: 3,
        height: 2,
        usage: Texture.SAMPLE
      })
    );
    const producer = new GPUModelTensorInput({
      ...input,
      bands: [
        {id: 'red', format: 'uint32', storage: {kind: 'texture', view}, noDataValue: 16777217}
      ]
    });
    const nodes = producer.getCommandNodes(graph);
    expect(nodes).toHaveLength(producer.estimatedCommandNodeCount);
    expect(nodes.map(node => node.id)).toEqual([
      'model-tensor-input-parameters-upload',
      'model-tensor-input-band-0-gather-texture',
      'model-tensor-input-band-0',
      'model-tensor-input-complete'
    ]);
    const kernel = getParsedKernelSources(nodes).get('model-tensor-input-band-0');
    expect(kernel).toContain('rasterValues: array<u32>');
    expect(kernel).toContain('bandValidity[bandValidityOffset + cell]');
  });

  it('validates overview metadata identically for buffer and texture bands', () => {
    const {device, input, graph, band} = createFixture();
    Object.assign(device.limits, {
      maxSampledTexturesPerShaderStage: 16,
      maxTextureDimension2D: 8192
    });
    const view = graph.createTextureView(
      graph.createTransientTexture({
        id: 'overview-texture',
        format: 'r32float',
        width: 3,
        height: 2,
        usage: Texture.SAMPLE
      })
    );
    const textureBand = {
      id: 'red',
      format: 'float32',
      storage: {kind: 'texture', view}
    } satisfies GPURasterBand;
    for (const selected of [band, textureBand]) {
      expect(
        () =>
          new GPUModelTensorInput({
            ...input,
            bands: [selected],
            sourceGrid: {...input.sourceGrid, level: -1}
          })
      ).toThrow('model-tensor-input sourceGrid.level must be an integer');
      expect(
        () =>
          new GPUModelTensorInput({
            ...input,
            bands: [selected],
            sourceGrid: {...input.sourceGrid, levelZeroOrigin: [NaN, 0]}
          })
      ).toThrow(
        'model-tensor-input sourceGrid.levelZeroOrigin must contain two finite coordinates'
      );
    }
  });

  it('snapshots grid, nested schema, bands and status while retaining the original graph views', () => {
    const {input, band, view, graph} = createFixture();
    const sourceGrid = {
      ...input.sourceGrid,
      affine: [...ROTATED_GRID.affine] as [number, number, number, number, number, number]
    };
    const options = {...input.model.input, padding: 'reflect' as const};
    const definition = {...input.model, input: options};
    const props = {
      ...input,
      model: definition,
      sourceGrid,
      bands: [{...band, storage: {...band.storage}}],
      output: {...input.output, status: {...input.output.status}}
    };
    const contributor = new GPUModelTensorInput(props);
    sourceGrid.affine[2] = 9;
    props.bands[0].storage.values = view('float32', 6);
    props.output.status.complete = view('uint32', 1);
    Object.assign(options, {padding: 'zero'});
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.geometry.sourceGrid.affine).toEqual(ROTATED_GRID.affine);
    expect(getParsedKernelSources(nodes).get('model-tensor-input-band-0')).toContain(
      'let period = 2u * (size - 1u)'
    );
    expect(
      nodes
        .find(node => node.id === 'model-tensor-input-band-0')
        ?.resources?.map(resource => 'buffer' in resource && resource.buffer)
    ).toContain(band.storage.values);
    expect(
      nodes.at(-1)?.resources?.map(resource => 'buffer' in resource && resource.buffer)
    ).toContain(input.output.status.complete);
  });

  it('packs native integer nodata without widening and validates stable binary16 limits', () => {
    const {device, input, view} = createFixture(makeModel({input: {dtype: 'float16'}}));
    vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'shader-f16');
    const band = {
      id: 'red',
      format: 'sint32',
      storage: {kind: 'buffer', values: view('sint32', 6)},
      noDataValue: -16777217
    } satisfies GPURasterBand;
    const words = getGPUModelTensorInputParameterValues({
      model: input.model.input,
      bands: [band],
      fillValue: -3
    });
    expect([...new Float32Array(words.buffer).slice(0, 5)]).toEqual([-3, 0, 1, 1, 0]);
    expect([...words.slice(5)]).toEqual([1, 4278190079]);
    expect(() => new GPUModelTensorInput({...input, fillValue: 70000})).toThrow(
      'model-tensor-input fillValue must be a finite number in [-65504, 65504]'
    );
  });

  it('executes the generated native centering and retains low bits across cancellation', () => {
    const {graph, input, view} = createFixture();
    const producer = new GPUModelTensorInput({
      ...input,
      bands: [{id: 'red', format: 'uint32', storage: {kind: 'buffer', values: view('uint32', 6)}}]
    });
    const shader = getParsedKernelSources(producer.getCommandNodes(graph)).get(
      'model-tensor-input-band-0'
    )!;
    const center = shader.slice(
      shader.indexOf('fn centerModelSample'),
      shader.indexOf('fn loadModelSample')
    );
    const probe = `
${center}
@group(0) @binding(0) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(1, 1, 1)
fn main() {
  result[0] = centerModelSample(16777217u, 16777216.0, 1.0, 0.0);
  result[1] = centerModelSample(4294967295u, 4294967296.0, 1.0, 0.0);
  result[2] = centerModelSample(16777217u, 33554432.0, 2.0, 1.0);
}`;
    const result = new Float32Array(3);
    new WgslExec(new WgslParser().parse(probe)).dispatchWorkgroups('main', [1, 1, 1], {
      0: {0: result}
    });
    expect([...result]).toEqual([1, -1, 3]);
  });

  it('executes the generated float centering and retains the calibrated residual', () => {
    const {graph, input} = createFixture();
    const shader = getParsedKernelSources(
      new GPUModelTensorInput(input).getCommandNodes(graph)
    ).get('model-tensor-input-band-0')!;
    const center = shader.slice(
      shader.indexOf('fn centerModelSample'),
      shader.indexOf('fn loadModelSample')
    );
    const probe = `
${center}
@group(0) @binding(0) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(1)
fn main() {
  result[0] = centerModelSample(1.0, 16777216.0, 1.0, 16777216.0);
  result[1] = centerModelSample(33554432.0, 33554432.0, 1.0, 1.0);
  result[2] = centerModelSample(3.0, 4.0, 2.0, 1.0);
}`;
    const result = new Float32Array(3);
    new WgslExec(new WgslParser().parse(probe)).dispatchWorkgroups('main', [1, 1, 1], {
      0: {0: result}
    });
    expect([...result]).toEqual([1, 1, 3]);
  });

  it('requires one imported handle for disjoint slices of a writable physical buffer', () => {
    const {device, graph, input} = createFixture();
    const physical = device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
    try {
      const tensorHandle = graph.importBuffer(
        {id: 'tensor', byteLength: 512, usage: Buffer.STORAGE},
        physical
      );
      const duplicate = graph.importBuffer(
        {id: 'duplicate', byteLength: 512, usage: Buffer.STORAGE},
        physical
      );
      const tensor = graph.createDataView(tensorHandle, {
        format: 'float32',
        length: input.output.tensor.length
      });
      const validityProps = {
        format: 'uint32',
        byteOffset: 256,
        length: input.output.validity.length
      } as const;
      const construct = (handle: typeof tensorHandle) =>
        new GPUModelTensorInput({
          ...input,
          output: {...input.output, tensor, validity: graph.createDataView(handle, validityProps)}
        });
      expect(() => construct(duplicate)).toThrow(
        /^model-tensor-input .*physical buffer.*one imported handle/
      );
      expect(() => construct(tensorHandle).getCommandNodes(graph)).not.toThrow();
    } finally {
      physical.destroy();
      device.destroy();
    }
  });

  it('executes the generated completeness check on malformed parameter replays', () => {
    const {device, graph, input} = createFixture(makeModel({input: {dtype: 'float16'}}));
    vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'shader-f16');
    const producer = new GPUModelTensorInput(input);
    const kernels = getParsedKernelSources(producer.getCommandNodes(graph));
    const kernelId = 'model-tensor-input-complete';
    const shader = kernels
      .get(kernelId)!
      .replace(/^\s*_ = .*;$/gm, '')
      .replace('@workgroup_size(64)', '@workgroup_size(1, 1, 1)');
    const words = getGPUModelTensorInputParameterValues({
      model: input.model.input,
      bands: input.bands
    });
    const parameters = new Float32Array(words.buffer);
    const complete = new Uint32Array(1);
    const check = () => {
      new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups(
        'main',
        [1, 1, 1],
        {0: {0: words, 1: complete}},
        {constants: kernels.constantsById.get(kernelId)}
      );
      return complete[0];
    };
    expect(check()).toBe(1);
    parameters[0] = 70000;
    expect(check()).toBe(0);
    parameters[0] = 0;
    parameters[2] = -1;
    expect(check()).toBe(0);
    parameters[2] = 1;
    expect(check()).toBe(1);
  });
});

describe('GPUModelTensorOutput construction', () => {
  it.each<{
    message: string;
    patch: (fixture: ReturnType<typeof createFixture>) => Partial<GPUModelTensorOutputProps>;
  }>([
    {message: 'geometry must supply sourceGrid and modelSize', patch: () => ({geometry: null!})},
    {message: 'method must be nearest or bilinear', patch: () => ({method: 'area' as never})},
    {message: 'softmax must be boolean', patch: () => ({softmax: 'yes' as never})},
    {message: 'output must supply raster destinations', patch: () => ({output: null!})},
    {
      message: 'output.status must supply complete',
      patch: ({output}) => ({output: {...output.output, status: null!}})
    },
    {
      message: 'output must supply values or classIds',
      patch: ({output}) => ({output: {...output.output, values: undefined}})
    },
    {
      message: 'output.classIds requires a class-id, logit or probability tensor',
      patch: ({output, view}) => ({output: {...output.output, classIds: view('uint32', 6)}})
    },
    {message: 'softmax requires a logit tensor and output.values', patch: () => ({softmax: true})},
    {message: 'predictionStatus must supply complete', patch: () => ({predictionStatus: null!})},
    {
      message: 'predictionStatus.complete must have 1 rows',
      patch: ({view}) => ({predictionStatus: {complete: view('uint32', 2)}})
    },
    {message: 'predictions must be packed', patch: ({view}) => ({predictions: view('uint32', 16)})},
    {
      message: 'predictions must have 16 rows',
      patch: ({view}) => ({predictions: view('float32', 6)})
    },
    {
      message: 'inputValidity must have 16 rows',
      patch: ({view}) => ({inputValidity: view('uint32', 6)})
    },
    {
      message: 'predictionValidity must have 16 rows',
      patch: ({view}) => ({predictionValidity: view('uint32', 6)})
    },
    {
      message: 'sourceValidity must have 6 rows',
      patch: ({view}) => ({sourceValidity: view('uint32', 16)})
    },
    {
      message: 'output.values must have 6 rows',
      patch: ({output, view}) => ({output: {...output.output, values: view('float32', 16)}})
    },
    {
      message: 'output.validity must have 6 rows',
      patch: ({output, view}) => ({output: {...output.output, validity: view('uint32', 16)}})
    },
    {
      message: 'outputs must not share buffers with inputs',
      patch: ({output}) => ({sourceValidity: output.output.validity})
    }
  ])('refuses $message', ({patch, message}) => {
    const fixture = createFixture();
    expect(() => new GPUModelTensorOutput({...fixture.output, ...patch(fixture)})).toThrow(message);
  });

  it('only accepts nearest and a correctly sized class raster for class ids', () => {
    const {output, view, graph} = createFixture(makeModel({output: CLASS_ID_SCHEMA}));
    expect(() => new GPUModelTensorOutput({...output, method: 'bilinear'})).toThrow(
      'model-tensor-output method must be nearest for a class-id tensor'
    );
    expect(
      () =>
        new GPUModelTensorOutput({
          ...output,
          output: {...output.output, values: view('float32', 6)}
        })
    ).toThrow('model-tensor-output output.values requires a floating-point prediction tensor');
    expect(
      () =>
        new GPUModelTensorOutput({
          ...output,
          output: {...output.output, classIds: view('uint32', 5)}
        })
    ).toThrow('model-tensor-output output.classIds must have 6 rows');
    const producer = new GPUModelTensorOutput(output);
    const source = getParsedKernelSources(producer.getCommandNodes(graph)).get(
      'model-tensor-output-rasterize'
    );
    expect(source).toContain('let classId = predictions[predictionsOffset + cell]');
    expect(source).toContain('select(0xffffffffu, classId, valid)');
    expect(producer.classIdBand?.validity).toBe(output.output.validity);
  });

  it('parses padded bilinear, half packing and unpacking, argmax, and completeness shaders', () => {
    const model = makeModel({
      input: {dtype: 'float16', layout: 'NHWC', padding: 'zero'},
      output: {
        kind: 'logit',
        dtype: 'float16',
        layout: 'NHWC',
        outputStride: 2,
        classNames: ['land', 'water']
      }
    });
    const {device, graph, input, output, view} = createFixture(model);
    vi.spyOn(device.features, 'has').mockImplementation(feature => feature === 'shader-f16');
    const prepare = new GPUModelTensorInput(input);
    const restore = new GPUModelTensorOutput({
      ...output,
      softmax: true,
      predictionStatus: input.output.status,
      sourceValidity: view('uint32', 6),
      predictionValidity: view('uint32', 4),
      output: {...output.output, values: view('float32', 12), classIds: view('uint32', 6)}
    });
    const inputNodes = prepare.getCommandNodes(graph);
    const outputNodes = restore.getCommandNodes(graph);
    expect(inputNodes).toHaveLength(prepare.estimatedCommandNodeCount);
    expect(outputNodes).toHaveLength(restore.estimatedCommandNodeCount);
    const sources = getParsedKernelSources([...inputNodes, ...outputNodes]);
    expect(sources.get('model-tensor-input-pack-float16')).toMatch(
      /enable f16;[\s\S]*pack2x16float/
    );
    expect(sources.get('model-tensor-input-complete')).toContain('abs(fillValue) <= 65504.0');
    expect(sources.get('model-tensor-input-band-0')).toContain('select(0.0, fillValue');
    expect(sources.get('model-tensor-output-rasterize')).toMatch(
      /enable f16;[\s\S]*unpack2x16float[\s\S]*prediction.value > highest[\s\S]*denominator/
    );
    const rasterConfigurations = sources.getConfigurations('model-tensor-output-rasterize');
    expect(rasterConfigurations.length).toBeGreaterThan(0);
    for (const {source} of rasterConfigurations) {
      expect(getStorageBindingCount(source)).toBe(8);
    }
    expect(sources.get('model-tensor-output-complete')).toContain(
      'predictionComplete[predictionCompleteOffset] == 1u'
    );
    expect(
      restore.bands.map(band => [
        band.id,
        band.storage.values.byteOffset,
        band.validity === output.output.validity
      ])
    ).toEqual([
      ['land', 0, true],
      ['water', 24, true]
    ]);
  });

  it('executes the generated axis arithmetic with both uint32 and wide products', () => {
    const {output, graph} = createFixture(makeModel({output: CLASS_ID_SCHEMA}));
    const producer = new GPUModelTensorOutput(output);
    const source = getParsedKernelSources(producer.getCommandNodes(graph)).get(
      'model-tensor-output-rasterize'
    )!;
    const coordinateFunctions = source.slice(
      source.indexOf('fn addUint64'),
      source.indexOf('fn validPredictionCell')
    );
    const probe = `
${coordinateFunctions}
@group(0) @binding(0) var<storage, read_write> result: array<u32>;
@compute @workgroup_size(1, 1, 1)
fn main() {
  let standard = getModelAxis(mapModelCenter(4097u, 8192u, 8193u), 0i, 1u, 0u, 8191u);
  let wide = getModelAxis(mapModelCenter(32769u, 65536u, 65537u), 0i, 1u, 0u, 65535u);
  let explicitCenter = getModelAxis(mapModelCenter(2u, 6u, 6u), 0i, 2u, 0u, 2u);
  let negativeOrigin = getModelAxis(mapModelCenter(1u, 6u, 6u), -3i, 2u, 1u, 3u);
  result[0] = standard.nearest;
  result[1] = wide.nearest;
  result[2] = explicitCenter.lower;
  result[3] = u32(explicitCenter.upperWeight * 8.0);
  result[4] = negativeOrigin.lower;
  result[5] = u32(negativeOrigin.upperWeight * 8.0);
}`;
    const result = new Uint32Array(6);
    new WgslExec(new WgslParser().parse(probe)).dispatchWorkgroups('main', [1, 1, 1], {
      0: {0: result}
    });
    expect([...result]).toEqual([4096, 32768, 1, 0, 1, 2]);
  });

  it('restores an exact constant probability on a nonintegral resize', () => {
    const model = makeModel({
      input: {paddingMultiple: 1},
      output: {
        kind: 'probability',
        dtype: 'float32',
        layout: 'NCHW',
        outputStride: 1,
        classNames: ['water']
      }
    });
    const geometry = getGPUModelTensorGeometry(
      {...ROTATED_GRID, width: 4, height: 14},
      model,
      [2, 2]
    );
    const {declarations} = getModelOutputKernel({
      geometry,
      outputStride: 1,
      channelCount: 1,
      layout: 'NCHW',
      dtype: 'float32',
      method: 'bilinear',
      probability: true,
      softmax: false,
      hasRasterValues: true,
      hasClassIds: false,
      hasSourceValidity: false,
      hasPredictionValidity: true,
      hasPredictionComplete: false
    });
    // WgslExec overlaps a bool member with the preceding f32 in this struct. Keep the predicate
    // semantics and give it a word in the probe.
    const probeDeclarations = declarations
      .replace('valid: bool,', 'valid: u32,')
      .replace('!tap.valid', 'tap.valid == 0u')
      .replaceAll('ModelSample(0.0, false)', 'ModelSample(0.0, 0u)')
      .replaceAll(/return ModelSample\(value, (.+)\);/g, 'return ModelSample(value, u32($1));');
    const probe = `
${probeDeclarations}
@group(0) @binding(0) var<storage, read> predictions: array<f32>;
@group(0) @binding(1) var<storage, read> predictionValidity: array<u32>;
@group(0) @binding(2) var<storage, read_write> rasterValues: array<f32>;
@group(0) @binding(3) var<storage, read_write> pixelValidity: array<u32>;
const predictionsOffset = 0u;
const predictionValidityOffset = 0u;
@compute @workgroup_size(1)
fn main() {
  // Use the exact half-pixel weights at column 1, row 7 to probe just the interpolation and taps.
  let horizontal = ModelAxis(0u, 0u, 0.75, 0.25);
  let vertical = ModelAxis(0u, 1u, 6.0 / 14.0, 8.0 / 14.0);
  let sample = sampleModelBilinear(horizontal, vertical, 2u, 0u);
  rasterValues[0] = sample.value;
  pixelValidity[0] = u32(sample.valid);
}`;
    const predictions = new Float32Array(4).fill(1);
    const predictionValidity = new Uint32Array(4).fill(1);
    const values = new Float32Array(1);
    const validity = new Uint32Array(1);
    const exec = new WgslExec(new WgslParser().parse(probe));
    const dispatch = () =>
      exec.dispatchWorkgroups('main', [1, 1, 1], {
        0: {0: predictions, 1: predictionValidity, 2: values, 3: validity}
      });
    dispatch();
    expect([values[0], validity[0]]).toEqual([1, 1]);
    predictionValidity[3] = 0;
    dispatch();
    expect(validity[0]).toBe(0);
  });
});

describe('native model adapter resize contracts', () => {
  it('uses the padded MobileSAM canvas at the image boundary before thresholding', () => {
    const grid = resolveMobileSAMGrid('mobile-sam-adapter', 1024, 512, 1024);
    const program = planMobileSAMDecoder(MOBILE_SAM_CONFIGURATION, grid, {
      pointCount: 1,
      box: false,
      multimask: false,
      inputComplete: false,
      promptEmbedding: false
    });
    const publish = program.steps.find(
      step => step.kind === 'kernel' && step.name === 'publish-grid-logits'
    );
    if (publish?.kind !== 'kernel') throw new Error('MobileSAM grid-logit kernel is missing');
    // WGSL truncates nonnegative coordinates on conversion to u32. WgslExec needs an explicit floor.
    const declarations = publish.declarations
      ?.replaceAll('u32(x)', 'u32(floor(x))')
      .replaceAll('u32(y)', 'u32(floor(y))');
    const probe = `
${declarations}
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
@compute @workgroup_size(1)
fn main() { result[0] = sampleCanvas(0u, 0u, 511u); }`;
    const logits = new Float32Array(256 * 256).fill(-1);
    logits.fill(3, 128 * 256, 129 * 256);
    const result = new Float32Array(1);
    new WgslExec(new WgslParser().parse(probe)).dispatchWorkgroups('main', [1, 1, 1], {
      0: {0: logits, 1: result}
    });
    expect(result[0]).toBe(0.5);
    const model = makeModel({
      input: {paddingMultiple: 1024, tileSize: [1024, 1024]},
      output: {
        kind: 'logit',
        dtype: 'float32',
        layout: 'NCHW',
        classNames: ['mask'],
        outputStride: 4
      }
    });
    const geometry = getGPUModelTensorGeometry({...ROTATED_GRID, width: 1024, height: 512}, model);
    expect(geometry.croppedPredictionSize[1]).toBe(128);
    expect(logits[(geometry.croppedPredictionSize[1] - 1) * 256]).toBe(-1);
  });

  it('keeps Depth Anything V2 cubic input and corner-aligned output resizing', () => {
    const probe = `
${DEPTH_BICUBIC_WGSL}
${DEPTH_BILINEAR_WGSL}
@group(0) @binding(0) var<storage, read> source: array<f32>;
@group(0) @binding(1) var<storage, read_write> result: array<f32>;
const sourceOffset = 0u;
@compute @workgroup_size(1)
fn main() {
  result[0] = sampleBicubic(vec2f(0.25, 0.0), vec2u(2, 1), 1u, 0u, 0u);
  result[1] = sampleAlignCorners(vec2u(1, 0), vec2u(14, 1), vec2u(28, 1), 1u, 0u);
}`;
    const ramp = Float32Array.from({length: 14}, (_, column) => column);
    const result = new Float32Array(2);
    new WgslExec(new WgslParser().parse(probe)).dispatchWorkgroups('main', [1, 1, 1], {
      0: {0: ramp, 1: result}
    });
    expect(result[0]).toBe(0.2265625);
    expect(result[1]).toBe(Math.fround(13 / 27));
    const shared = restoreModelTileOnCPU({
      model: makeModel({input: {paddingMultiple: 1}}),
      sourceSize: [28, 1],
      modelSize: [14, 1],
      predictions: ramp,
      inputValidity: new Uint32Array(14).fill(1)
    });
    expect(shared.values[1]).toBe(0.25);
  });
});

describe('float64 model tile reference', () => {
  it('uses named channel order, native nodata before calibration, and half-pixel centers', () => {
    const model = makeModel({
      input: {
        layout: 'NHWC',
        paddingMultiple: 1,
        bands: [
          {name: 'near-ir', normalization: {kind: 'min-max', minimum: 0, maximum: 8}},
          {name: 'red', normalization: {kind: 'mean-std', mean: 2, standardDeviation: 2}}
        ]
      }
    });
    const options = {
      model,
      sourceSize: [2, 1] as const,
      modelSize: [4, 1] as const,
      fillValue: -7,
      bands: [
        {name: 'red', values: [2, 10]},
        {name: 'unused', values: [0, 0]},
        {name: 'near-ir', values: [4, 9], scale: 2, noDataValue: 9}
      ]
    };
    const bilinear = prepareModelTileOnCPU(options);
    expect([...bilinear.values]).toEqual([1, 0, -7, 1, -7, 3, -7, 4]);
    expect([...bilinear.validity]).toEqual([1, 0, 0, 0]);
    const nearest = prepareModelTileOnCPU({...options, method: 'nearest'});
    expect([...nearest.values]).toEqual([1, 0, 1, 0, -7, 4, -7, 4]);
    expect([...nearest.validity]).toEqual([1, 1, 0, 0]);
  });

  it.each([
    ['zero', [1, 2, 3, 0], [0, 0, 0, 0]],
    ['edge', [1, 2, 3, 3], [1, 2, 3, 3]],
    ['reflect', [1, 2, 3, 2], [1, 2, 3, 2]]
  ] as const)('defines %s padding on a singleton height without expanding valid support', (padding, first, last) => {
    const result = prepareModelTileOnCPU({
      model: makeModel({input: {padding}}),
      sourceSize: [3, 1],
      modelSize: [3, 1],
      bands: [{name: 'red', values: [1, 2, 3]}]
    });
    expect([...result.values.slice(0, 4)]).toEqual(first);
    expect([...result.values.slice(12)]).toEqual(last);
    expect([...result.validity]).toEqual([1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  });

  it('crops stride-two predictions, keeps nearest class ids, and upsamples probabilities', () => {
    const options = {
      sourceSize: [4, 1] as const,
      modelSize: [4, 1] as const,
      inputValidity: new Uint32Array(64).fill(1)
    };
    const input = {paddingMultiple: 8};
    const probabilities = new Float64Array(32).fill(55);
    probabilities.set([0, 1, 1, 0]);
    const probabilityModel = makeModel({
      input,
      output: {...CLASS_ID_SCHEMA, kind: 'probability', dtype: 'float32'}
    });
    const scores = restoreModelTileOnCPU({
      ...options,
      model: probabilityModel,
      predictions: probabilities
    });
    expect([...scores.values]).toEqual([0, 0.25, 0.75, 1, 1, 0.75, 0.25, 0]);
    expect([...scores.classIds]).toEqual([1, 1, 0, 0]);
    const labels = restoreModelTileOnCPU({
      ...options,
      model: makeModel({input, output: CLASS_ID_SCHEMA}),
      predictions: [1, 0, 8, 8]
    });
    expect([...labels.classIds]).toEqual([1, 1, 0, 0]);
    const badLabel = restoreModelTileOnCPU({
      ...options,
      model: makeModel({input, output: CLASS_ID_SCHEMA}),
      predictions: [1, 3, 8, 8]
    });
    expect([...badLabel.classIds]).toEqual([1, 1, 0xffffffff, 0xffffffff]);
  });

  it('preserves the derived affine of a resized point grid and the original raster grid', () => {
    const pointGrid = {...ROTATED_GRID, pixelInterpretation: 'point' as const};
    const geometry = getGPUModelTensorGeometry(pointGrid, makeModel(), [6, 1]);
    expect(geometry.sourceGrid).toEqual(pointGrid);
    expect(geometry.tensorGrid.affine).toEqual([1, 6, 400000001, 2, -2, -100000001.5]);
    expect(geometry.tensorGrid.coordinateReferenceSystem).toEqual(
      pointGrid.coordinateReferenceSystem
    );
    expect(geometry.inputShape).toEqual([1, 1, 4, 8]);
  });

  it('places centered convolution samples on the source ramp and keeps half-pixel placement explicit', () => {
    const model = makeCenteredConvolutionModel();
    const source = [0, 1, 2, 3, 4, 5];
    const options = {
      sourceSize: [6, 1] as const,
      modelSize: [6, 1] as const,
      predictions: [source[0], source[2], source[4]],
      inputValidity: [1, 1, 1, 1, 1, 1]
    };
    const centered = restoreModelTileOnCPU({...options, model});
    expect([...centered.values]).toEqual([0, 1, 2, 3, 4, 4]);
    const halfPixel = restoreModelTileOnCPU({
      ...options,
      model: {
        ...model,
        output: {...model.output, predictionGrid: {kind: 'half-pixel'}}
      }
    });
    expect(halfPixel.values[2]).toBe(1.5);
  });

  it('rejects a mixed bilinear tap at the edge of a resized identity mask', () => {
    const model = makeModel({input: {paddingMultiple: 1}});
    const sizes = {sourceSize: [4, 1] as const, modelSize: [2, 1] as const};
    const tensor = prepareModelTileOnCPU({
      ...sizes,
      model,
      fillValue: -70,
      bands: [{name: 'red', values: [10, 10, NaN, NaN]}]
    });
    expect([...tensor.values]).toEqual([10, -70]);
    expect([...tensor.validity]).toEqual([1, 0]);
    const raster = restoreModelTileOnCPU({
      ...sizes,
      model,
      predictions: tensor.values,
      inputValidity: tensor.validity
    });
    expect([...raster.values]).toEqual([10, NaN, NaN, NaN]);
    expect([...raster.validity]).toEqual([1, 0, 0, 0]);
  });

  it('models float32 raw nodata, uint32 residuals and binary16 storage rounding', () => {
    const sizes = {sourceSize: [1, 1] as const, modelSize: [1, 1] as const};
    const model = makeModel({input: {paddingMultiple: 1}});
    const nodata = prepareModelTileOnCPU({
      ...sizes,
      model,
      fillValue: -3,
      bands: [{name: 'red', format: 'float32', values: Float32Array.of(0.1), noDataValue: 0.1}]
    });
    expect([...nodata.values]).toEqual([-3]);
    expect([...nodata.validity]).toEqual([0]);
    const integerModel = makeModel({
      input: {
        paddingMultiple: 1,
        bands: [
          {
            name: 'red',
            normalization: {kind: 'mean-std', mean: 16777216, standardDeviation: 1}
          }
        ]
      }
    });
    const integer = prepareModelTileOnCPU({
      ...sizes,
      model: integerModel,
      bands: [{name: 'red', format: 'uint32', values: Uint32Array.of(16777217)}]
    });
    expect([...integer.values]).toEqual([1]);
    expect([...integer.validity]).toEqual([1]);
    const halfModel = makeModel({
      input: {paddingMultiple: 1, dtype: 'float16'},
      output: {...model.output, dtype: 'float16'} as GPUModelCapability['output']
    });
    const inputValue = 1 + 2 ** -12;
    const half = prepareModelTileOnCPU({
      ...sizes,
      model: halfModel,
      bands: [{name: 'red', values: [inputValue]}]
    });
    expect([...half.values]).toEqual([1]);
    expect([
      ...restoreModelTileOnCPU({
        ...sizes,
        model: halfModel,
        predictions: [inputValue],
        inputValidity: [1]
      }).values
    ]).toEqual([1]);
  });
});
