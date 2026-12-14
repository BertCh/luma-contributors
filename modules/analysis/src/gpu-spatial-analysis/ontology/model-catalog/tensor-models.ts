// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  MAXIMUM_TRANSFORM_SIDE,
  MINIMUM_TRANSFORM_SIDE
} from '../../../analysis-core/kernels/analysis-spectral-limits';
import {
  DENSE_NETWORK_MAXIMUM_LAYERS,
  DENSE_NETWORK_MAXIMUM_WIDTH
} from '../../../analysis-core/dense-network/dense-network-parameters';
import {
  GPU_FITTING_MAXIMUM_BINDING_BYTES,
  GPU_FITTING_MAXIMUM_PARAMETER_COUNT,
  GPU_FITTING_MAXIMUM_ROW_COUNT,
  GPU_FITTING_MAXIMUM_WORK
} from '../../../analysis-core/kernels/fitting-utils';
import {
  MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT,
  MAXIMUM_FOURIER_NEURAL_OPERATOR_LAYER_COUNT,
  MAXIMUM_FOURIER_NEURAL_OPERATOR_SCRATCH_BYTES
} from '../../../raster-analysis/fourier-neural-operator/fourier-neural-operator-parameters';
import {
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH,
  MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS
} from '../../../raster-analysis/neural-cellular-automaton/neural-cellular-automaton-parameters';
import {
  NEURAL_FIELD_MAXIMUM_BATCH_SIZE,
  NEURAL_FIELD_MAXIMUM_CELL_COUNT,
  NEURAL_FIELD_MAXIMUM_ITERATIONS
} from '../../../raster-analysis/neural-field/neural-field-parameters';
import {NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS} from '../../../raster-analysis/neural-tile-codec/neural-tile-codec-parameters';
import type {ModelCatalogDefinitions, ModelPort} from './model-catalog-record';

const DENSE_GRADIENT_OUTPUTS = [
  {
    port: 'backward.parameterGradients',
    dtype: 'float32',
    shape: 'Gradient in packed parameter order'
  },
  {port: 'backward.inputGradients', dtype: 'float32', shape: '[batch row, input channel]'}
] as const satisfies readonly ModelPort[];

const CODEC_STATUS = [
  {port: 'status.complete', dtype: 'uint32', shape: 'One certificate for the selected codec route'},
  {
    port: 'status.approximation',
    dtype: 'uint32',
    shape: 'One approximation flag for the codec result'
  }
] as const satisfies readonly ModelPort[];

function describeCodecErrorTable(table: 'tiles' | 'global', rows: string): ModelPort[] {
  return [
    {
      port: `error.${table}.metrics`,
      dtype: 'float32x4',
      shape: `${rows}. Maximum absolute error, RMSE, PSNR and mean bias`
    },
    {
      port: `error.${table}.counts`,
      dtype: 'uint32x4',
      shape: `${rows}. Paired valid, both missing, reference only and reconstruction only counts`
    },
    {
      port: `error.${table}.diagnostics`,
      dtype: 'uint32x4',
      shape: `${rows}. Above tolerance count, infinite PSNR flag, validity and numeric failure count`
    }
  ];
}

export const CORE_TENSOR_MODELS = {
  GPUDenseNetwork: {
    task: 'Batched dense inference and optional differentiation',
    variants: ['Caller-defined dense network'],
    coordinateFrame:
      'Independent batch rows. The caller determines the meaning of feature columns.',
    bands: {},
    input: [
      {port: 'inputs', dtype: 'float32', shape: '[batch row, input channel]'},
      {port: 'controls', dtype: 'float32', shape: 'Packed activation and numerical controls'}
    ],
    output: [
      {port: 'predictions', dtype: 'float32', shape: '[batch row, output channel]'},
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the requested evaluation'
      }
    ],
    routes: {
      externalAdjoint: {
        selector: 'Supply backward.outputGradients alone as the backward signal.',
        input: [
          {port: 'backward.outputGradients', dtype: 'float32', shape: '[batch row, output channel]'}
        ],
        output: DENSE_GRADIENT_OUTPUTS
      },
      supervisedLoss: {
        selector: 'Supply backward.targets and backward.loss (mse or huber).',
        input: [{port: 'backward.targets', dtype: 'float32', shape: '[batch row, output channel]'}],
        output: [
          ...DENSE_GRADIENT_OUTPUTS,
          {port: 'backward.meanLoss', dtype: 'float32', shape: 'One supervised mean loss'}
        ]
      }
    },
    weights: {
      binding: 'packed-float32',
      layout:
        'parameters contains packed row-major weight matrices, biases and optional normalization parameters from getGPUDenseNetworkLayout.'
    },
    shapeLimits: {
      rowCount: [1, GPU_FITTING_MAXIMUM_ROW_COUNT],
      inputWidth: [1, DENSE_NETWORK_MAXIMUM_WIDTH],
      'layers.length': [1, DENSE_NETWORK_MAXIMUM_LAYERS],
      'layers[].width': [1, DENSE_NETWORK_MAXIMUM_WIDTH],
      parameterCount: [1, GPU_FITTING_MAXIMUM_PARAMETER_COUNT],
      multiplyAccumulateCount: [1, GPU_FITTING_MAXIMUM_WORK]
    },
    shapeRequirements:
      'Each selected port has the exact length implied by the batch and layer widths. Optional differentiation selects a supervised loss or an external adjoint.',
    memory: {
      maximumScratchBytes: 256 * 1024 * 1024,
      maximumBindingBytes: GPU_FITTING_MAXIMUM_BINDING_BYTES,
      checks:
        'Construction caps logical scratch and packed view sizes. Graph preflight applies device allocation and storage-binding limits.'
    }
  }
} as const satisfies ModelCatalogDefinitions;

export const RASTER_TENSOR_MODELS = {
  GPUFourierNeuralOperator: {
    task: 'Periodic raster surrogate inference',
    variants: ['Caller-defined 2D Fourier neural operator'],
    coordinateFrame:
      'Whole periodic raster in index space. Published predictions follow the source affine.',
    bands: {},
    input: [
      {
        port: 'input.values',
        dtype: 'float32',
        layout: 'NHWC',
        shape: '[row, column, input channel]'
      },
      {port: 'input.validity', dtype: 'uint32', shape: '[row, column]', optional: true}
    ],
    output: [
      {
        port: 'values',
        dtype: 'float32',
        layout: 'NHWC',
        shape: '[row, column, output channel]'
      },
      {port: 'validity', dtype: 'uint32', shape: '[row, column]'},
      {port: 'status.complete', dtype: 'uint32', shape: 'One whole-grid certificate'},
      {
        port: 'status.approximation',
        dtype: 'uint32',
        shape: 'One flag for usable surrogate output'
      }
    ],
    weights: {
      binding: 'named-float32-views',
      checkpointFormat: 'safetensors',
      layout:
        'Lifting, pointwise, complex spectral and projection tensors. The optional reader decodes F32/F16 checkpoint tensors.'
    },
    shapeLimits: {
      'grid.width': [MINIMUM_TRANSFORM_SIDE, MAXIMUM_TRANSFORM_SIDE],
      'grid.height': [MINIMUM_TRANSFORM_SIDE, MAXIMUM_TRANSFORM_SIDE],
      inputChannelCount: [1, MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT],
      hiddenChannelCount: [1, MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT],
      outputChannelCount: [1, MAXIMUM_FOURIER_NEURAL_OPERATOR_CHANNEL_COUNT],
      'layers.length': [1, MAXIMUM_FOURIER_NEURAL_OPERATOR_LAYER_COUNT]
    },
    shapeRequirements:
      'Axes must be powers of two. Each layer can retain at most width / 2 + 1 column modes and height / 2 + 1 row modes.',
    memory: {
      maximumScratchBytes: MAXIMUM_FOURIER_NEURAL_OPERATOR_SCRATCH_BYTES,
      checks:
        'Scratch includes logical FFT buffers and parameters. Graph preflight checks actual FFT support and device allocations and storage ranges.'
    }
  },
  GPUNeuralCellularAutomaton: {
    task: 'Growing neural cellular automaton inference',
    variants: ['Caller-defined two-layer residual update'],
    coordinateFrame: 'Source raster in pixel coordinates with a zero-padded perception stencil.',
    bands: {},
    input: [
      {
        port: 'state',
        dtype: 'float32',
        layout: 'NHWC',
        shape: '[row, column, channel], persistent in-place state'
      },
      {port: 'generation', dtype: 'uint32', shape: 'One persistent generation counter'},
      {port: 'parameters', dtype: 'uint32', shape: 'Packed runtime update controls'}
    ],
    output: [
      {port: 'status.iterationCount', dtype: 'uint32', shape: 'Committed step count'},
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the requested updates'
      }
    ],
    weights: {
      binding: 'packed-float32',
      layout:
        'modelParameters contains the two matrices and bias vectors in getGPUNeuralCellularAutomatonNetworkLayout order.'
    },
    shapeLimits: {
      channelCount: [1, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_CHANNELS],
      hiddenWidth: [1, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_HIDDEN_WIDTH],
      maximumSteps: [1, MAXIMUM_NEURAL_CELLULAR_AUTOMATON_STEPS]
    },
    shapeRequirements:
      'The step capacity, state shape and network shape jointly cap the run at 5 billion multiply-accumulates. The runtime request may use zero steps.',
    memory: {
      maximumScratchBytes: 256 * 1024 * 1024,
      checks:
        'Construction caps logical scratch. Graph preflight checks packed state and workspace against device limits.'
    }
  },
  GPURasterNeuralField: {
    task: 'Fit or decode a coordinate network for raster values',
    variants: ['Planar Fourier features with tanh', 'Planar or unit-sphere SIREN'],
    coordinateFrame:
      'Declared normalized planar coordinates, or WGS84 longitude/latitude converted to unit-sphere XYZ for SIREN.',
    bands: {},
    input: [
      {
        port: 'gridParameters',
        dtype: 'float32',
        shape: 'Six words encoding the cell-center affine'
      },
      {port: 'denseControls', dtype: 'float32', shape: 'Packed dense-network controls'},
      {
        port: 'frequencies',
        dtype: 'float32',
        shape: 'Fixed Fourier coefficients for Fourier mode',
        optional: true
      }
    ],
    output: [
      {
        port: 'status.complete',
        dtype: 'uint32',
        shape: 'One certificate for the selected route'
      },
      {
        port: 'status.approximation',
        dtype: 'uint32',
        shape: 'One coordinate-network approximation flag'
      }
    ],
    routes: {
      fit: {
        selector: "Set mode to 'fit' and supply batchSize and maximumIterations.",
        input: [
          {port: 'bands', dtype: 'float32', shape: 'One buffer band per target in model order'},
          {
            port: 'initialWeights',
            dtype: 'float32',
            shape: 'Packed initial model weights and biases'
          },
          {port: 'minibatchParameters', dtype: 'uint32', shape: '[seedLow, seedHigh, epoch]'},
          {port: 'adamParameters', dtype: 'float32', shape: 'Packed optimizer controls'}
        ],
        output: [
          {port: 'weights', dtype: 'float32', shape: 'Flat fitted weights and biases'},
          {port: 'lossHistory', dtype: 'float32', shape: '[maximumIterations + 1]'},
          {port: 'status.iterationCount', dtype: 'uint32', shape: 'One issued update count'},
          {port: 'status.converged', dtype: 'uint32', shape: 'One fit convergence flag'},
          {
            port: 'status.iterationLimitReached',
            dtype: 'uint32',
            shape: 'One iteration budget flag'
          },
          {
            port: 'status.invalidCount',
            dtype: 'uint32',
            shape: 'One scalar, set to one for an unusable fit'
          }
        ]
      },
      decode: {
        selector:
          "Set mode to 'decode'. Use the model and coordinate controls associated with the weights.",
        input: [
          {port: 'weights', dtype: 'float32', shape: 'Packed fitted weights and biases'},
          {
            port: 'fitComplete',
            dtype: 'uint32',
            shape: 'One upstream fit certificate',
            optional: true
          }
        ],
        output: [{port: 'values', dtype: 'float32', layout: 'NHWC', shape: '[row, column, band]'}]
      }
    },
    weights: {
      binding: 'packed-float32',
      layout:
        'Caller supplies packed initialWeights for fitting or trained weights for decoding. Reuse the controls and Fourier coefficients from initialization.'
    },
    shapeLimits: {
      cellCount: [1, NEURAL_FIELD_MAXIMUM_CELL_COUNT],
      'model.bandCount': [1, 16],
      'model.hiddenWidths.length': [0, 4],
      'model.hiddenWidths[]': [1, 512],
      storedParameterCount: [1, GPU_FITTING_MAXIMUM_PARAMETER_COUNT],
      batchSize: [1, NEURAL_FIELD_MAXIMUM_BATCH_SIZE],
      maximumIterations: [1, NEURAL_FIELD_MAXIMUM_ITERATIONS]
    },
    shapeRequirements:
      'SIREN requires at least one hidden layer. A Fourier readout may be linear. Stored parameter count includes Fourier coefficients. Fit batchSize cannot exceed the cell count.',
    memory: {
      maximumScratchBytes: 512 * 1024 * 1024,
      maximumBindingBytes: GPU_FITTING_MAXIMUM_BINDING_BYTES,
      checks:
        'The graph preflights logical scratch and device limits, with an additional 256 MiB bound on dense decode scratch.'
    }
  },
  GPURasterNeuralTileCodec: {
    task: 'Encode or reconstruct bounded raster tiles with coordinate networks',
    variants: ['Caller-defined planar Fourier or SIREN tile codec'],
    coordinateFrame:
      'An invertible planar source affine. Decode resolution may change while keeping the source footprint.',
    bands: {},
    input: [
      {
        port: 'denseControls',
        dtype: 'float32',
        shape: 'Controls shared between encoding and decoding'
      },
      {
        port: 'frequencies',
        dtype: 'float32',
        shape: 'Required basis for Fourier, omitted for SIREN',
        optional: true
      }
    ],
    output: CODEC_STATUS,
    routes: {
      encode: {
        selector:
          "Set mode to 'encode'. Use the same model and controls for reconstruction and any warm start.",
        input: [
          {port: 'band', dtype: 'float32', shape: 'One source raster band'},
          {port: 'initialWeights', dtype: 'float32', shape: 'Packed initial model weights'},
          {port: 'minibatchParameters', dtype: 'uint32', shape: '[seedLow, seedHigh, epoch]'},
          {
            port: 'adamParameters',
            dtype: 'float32',
            shape: 'Six packed optimizer words from getGPUAdamStepParameterValues'
          },
          {
            port: 'errorParameters',
            dtype: 'float32',
            shape: 'Two packed words from getGPURepresentationErrorReportParameterValues'
          },
          {
            port: 'warmStart.models',
            dtype: 'uint32',
            shape: 'Prior-slice models, required for warmStart.kind previous',
            optional: true
          }
        ],
        output: [
          {
            port: 'encoded.models',
            dtype: 'uint32',
            shape: 'One magnitude header then four int8 weights per word, per tile'
          },
          {
            port: 'encoded.validity',
            dtype: 'uint32',
            shape: 'One source validity bit per cell, low bit first'
          },
          {port: 'reconstruction.values', dtype: 'float32', shape: '[source row, source column]'},
          {port: 'reconstruction.validity', dtype: 'uint32', shape: '[source row, source column]'},
          ...describeCodecErrorTable('tiles', 'One row per source tile'),
          ...describeCodecErrorTable('global', 'One row for the whole grid'),
          {port: 'error.status.complete', dtype: 'uint32', shape: 'One error report certificate'},
          {
            port: 'error.status.validity',
            dtype: 'uint32',
            shape: 'One flag for paired cells in the completed report'
          },
          {
            port: 'error.status.invalidCount',
            dtype: 'uint32',
            shape: 'One count of unpaired cells and numeric failures'
          },
          {
            port: 'status.iterationCount',
            dtype: 'uint32',
            shape: 'Maximum updates performed by any tile'
          },
          {
            port: 'status.converged',
            dtype: 'uint32',
            shape: 'One convergence flag across nonempty fits'
          },
          {
            port: 'status.iterationLimitReached',
            dtype: 'uint32',
            shape: 'One flag for any exhausted usable tile'
          },
          {
            port: 'status.invalidCount',
            dtype: 'uint32',
            shape: 'One count of unusable nonempty fits'
          }
        ]
      },
      decode: {
        selector:
          "Set mode to 'decode'. Optional temporal interpolation requires an upper slice, temporal context and timing parameters.",
        input: [
          {
            port: 'encoded.models',
            dtype: 'uint32',
            shape: 'One magnitude header then four int8 weights per word, per tile'
          },
          {
            port: 'encoded.validity',
            dtype: 'uint32',
            shape: 'One source validity bit per cell, low bit first'
          },
          {
            port: 'temporal.upper.models',
            dtype: 'uint32',
            shape: 'Upper slice with the same model layout',
            optional: true
          },
          {
            port: 'temporal.upper.validity',
            dtype: 'uint32',
            shape: 'Upper source validity bitmap',
            optional: true
          },
          {
            port: 'temporal.parameters',
            dtype: 'float32',
            shape: '[lowerTime, upperTime, time] relative ticks',
            optional: true
          }
        ],
        output: [
          {port: 'values', dtype: 'float32', shape: '[output row, output column]'},
          {port: 'validity', dtype: 'uint32', shape: '[output row, output column]'}
        ]
      }
    },
    weights: {
      binding: 'packed-int8-tiles',
      layout:
        'Decode consumes caller-held encoded.models and the matching controls and Fourier coefficients. Encode consumes float32 initialWeights.'
    },
    shapeLimits: {
      tileSize: [2, 64],
      tileCount: [1, 64],
      'model.bandCount': [1, 1],
      'model.hiddenWidths.length': [0, 2],
      'model.hiddenWidths[]': [1, 32],
      'resolution.width': [1, 4096],
      'resolution.height': [1, 4096],
      'resolution cell count': [1, 2 ** 20],
      'resolution cells per halo window': [1, 2 ** 18],
      batchSize: [1, NEURAL_FIELD_MAXIMUM_BATCH_SIZE],
      maximumIterations: [1, NEURAL_TILE_CODEC_MAXIMUM_ITERATIONS]
    },
    shapeRequirements:
      'Halo is one through half of tileSize, rounded down. The 262,144-cell bound applies to each halo window at the requested decode resolution. Time interpolation requires matching footprints and model layouts.',
    memory: {
      checks:
        'Construction caps tiled training and decode work and preflights nested fit scratch. Graph preflight checks actual storage bindings and allocations.'
    }
  }
} as const satisfies ModelCatalogDefinitions;
