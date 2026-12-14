// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import {GPUAdamStep} from '../../analysis-core/kernels/gpu-adam-step';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUFittingGradientSums} from '../../analysis-core/kernels/gpu-fitting-gradient-sums';
import {GET_NAN_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {SplatTileLayout} from '../operations/splat-frame-port';
import type {GPUSplatTrainingStepOutput} from './gpu-splat-training-step';
import {
  BIN_SPLATS_BODY,
  BIN_SPLATS_WGSL,
  FORWARD_SPLATS_BODY,
  FORWARD_SPLATS_WGSL,
  PREPARE_SPLATS_BODY,
  PREPARE_SPLATS_WGSL,
  PROJECT_ADAM_WEIGHTS_BODY,
  PROJECT_ADAM_WEIGHTS_WGSL,
  PUBLISH_TRAINING_GRADIENTS_BODY,
  PUBLISH_TRAINING_GRADIENTS_WGSL,
  PUBLISH_TRAINING_STATUS_BODY,
  REVERSE_SPLATS_BODY,
  REVERSE_SPLATS_WGSL,
  TILE_GRADIENTS_BODY,
  TILE_GRADIENTS_WGSL
} from './splat-training-kernels';
import {
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  SPLAT_TRAINING_OPERATION,
  SPLAT_TRAINING_PARTIAL_LENGTH,
  SPLAT_TRAINING_PROJECTED_LENGTH,
  SPLAT_TRAINING_TAPE_LENGTH
} from './splat-training-parameters';

export type SplatTrainingPlan = SplatTileLayout & {
  id: string;
  width: number;
  height: number;
  pixelCount: number;
  splatCount: number;
  maximumTileSplats: number;
  maximumIterations: number;
  depths: GraphDataView<'float32'>;
  targetColors: GraphDataView<'float32x3'>;
  optimizerParameters: GraphDataView<'float32'>;
  output: GPUSplatTrainingStepOutput;
};

export function createSplatTrainingNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  plan: SplatTrainingPlan
): GPUCommandNode<Parameters>[] {
  const {
    id,
    width,
    height,
    tileCount,
    tileColumns,
    pixelCount,
    splatCount,
    maximumTileSplats,
    maximumIterations,
    depths,
    targetColors,
    optimizerParameters,
    output
  } = plan;
  const {status} = output;
  const tileRankCount = tileCount * splatCount;
  const partialTermCount = splatCount * SPLAT_TRAINING_PARTIAL_LENGTH;
  const weightCount = splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH;
  const adamWeights = createTransientView(graph, `${id}-adam-proposal`, 'float32', weightCount);
  const depthKeys = createTransientView(graph, `${id}-depth-keys`, 'uint32', splatCount);
  const indices = createTransientView(graph, `${id}-source-indices`, 'uint32', splatCount);
  const sortedDepthKeys = createTransientView(
    graph,
    `${id}-sorted-depth-keys`,
    'uint32',
    splatCount
  );
  const sortedRows = createTransientView(graph, `${id}-sorted-rows`, 'uint32', splatCount);
  const invalidSplats = createTransientView(graph, `${id}-invalid-splats`, 'uint32', splatCount);
  const projected = createTransientView(
    graph,
    `${id}-projected`,
    'float32',
    splatCount * SPLAT_TRAINING_PROJECTED_LENGTH
  );
  const tileCounts = createTransientView(graph, `${id}-tile-counts`, 'uint32', tileCount);
  const tileOverflow = createTransientView(graph, `${id}-tile-overflow`, 'uint32', tileCount);
  const tileRows = createTransientView(
    graph,
    `${id}-tile-rows`,
    'uint32',
    tileCount * maximumTileSplats
  );
  const rankSlots = createTransientView(graph, `${id}-rank-slots`, 'uint32', tileRankCount);
  // First plane: one invalidity word per pixel for the integer reduction. Second: L1 slope codes.
  const pixelAdjoints = createTransientView(
    graph,
    `${id}-pixel-adjoints`,
    'uint32',
    2 * pixelCount
  );
  const invalidPixels = graph.createDataView(pixelAdjoints.buffer, {
    format: 'uint32',
    length: pixelCount
  });
  const pixelLoss = createTransientView(graph, `${id}-pixel-loss`, 'float32', pixelCount);
  const pixelTape = createTransientView(
    graph,
    `${id}-pixel-tape`,
    'float32',
    pixelCount * maximumTileSplats * SPLAT_TRAINING_TAPE_LENGTH
  );
  const tilePartials = createTransientView(
    graph,
    `${id}-tile-partials`,
    'float32',
    tileCount * partialTermCount
  );
  const invalidSplatCount = createTransientView(graph, `${id}-invalid-splat-count`, 'uint32', 1);
  const invalidPixelCount = createTransientView(graph, `${id}-invalid-pixel-count`, 'uint32', 1);
  const overflowFlag = createTransientView(graph, `${id}-overflow-flag`, 'uint32', 1);
  const summedLoss = createTransientView(graph, `${id}-summed-loss`, 'float32', 1);
  const summedGradients = createTransientView(
    graph,
    `${id}-summed-gradients`,
    'float32',
    partialTermCount
  );
  const pixelWalkConstants = {
    IMAGE_WIDTH: width,
    TILE_COLUMNS: tileColumns,
    TILE_CAPACITY: maximumTileSplats
  };
  const pixelAdjointConstants = {...pixelWalkConstants, PIXEL_COUNT: pixelCount};
  const tileConstants = {...pixelWalkConstants, IMAGE_HEIGHT: height, SPLAT_COUNT: splatCount};
  const kernel = (
    variant: string,
    props: Omit<WGSLKernelProps<Parameters>, 'id' | 'operation' | 'variant'>
  ) =>
    createWGSLKernelNode(graph, {
      ...props,
      id: `${id}-${variant}`,
      operation: SPLAT_TRAINING_OPERATION,
      variant
    });
  const binding = getWGSLKernelBinding;
  const walkBindings = [
    binding('projected', projected),
    binding('tileCounts', tileCounts),
    binding('tileRows', tileRows),
    binding('pixelTape', pixelTape, 'read_write')
  ];
  const [adamControl, adamUpdate] = new GPUAdamStep({
    id: `${id}-adam`,
    gradients: output.optimizerGradients,
    loss: output.loss,
    parameters: optimizerParameters,
    maximumIterations,
    output: {...output.optimizer, weights: adamWeights}
  }).getCommandNodes(graph);
  validateRequirement(
    id,
    adamUpdate?.type === 'compute' && adamUpdate.condition?.source === 'gpu',
    'GPUAdamStep update must supply its indirect dispatch'
  );
  const adamDispatch = adamUpdate.condition;

  return [
    kernel('prepare', {
      invocationCount: splatCount,
      bindings: [
        binding('weights', output.optimizer.weights),
        binding('depths', depths),
        binding('projected', projected, 'read_write'),
        binding('depthKeys', depthKeys, 'read_write'),
        binding('indices', indices, 'read_write'),
        binding('invalidSplats', invalidSplats, 'read_write'),
        binding('adamWeights', adamWeights, 'read_write')
      ],
      declarations: PREPARE_SPLATS_WGSL,
      body: PREPARE_SPLATS_BODY
    }),
    ...new GPUSort({
      id: `${id}-depth-sort`,
      keys: depthKeys,
      values: indices,
      outputKeys: sortedDepthKeys,
      outputValues: sortedRows,
      algorithm: 'bitonic'
    }).getCommandNodes(graph),
    kernel('bin', {
      invocationCount: tileCount,
      bindings: [
        binding('projected', projected),
        binding('sortedRows', sortedRows),
        binding('invalidSplats', invalidSplats),
        binding('tileCounts', tileCounts, 'read_write'),
        binding('tileRows', tileRows, 'read_write'),
        binding('rankSlots', rankSlots, 'read_write'),
        binding('tileOverflow', tileOverflow, 'read_write')
      ],
      constants: tileConstants,
      declarations: BIN_SPLATS_WGSL,
      body: BIN_SPLATS_BODY
    }),
    kernel('forward', {
      invocationCount: pixelCount,
      bindings: [
        ...walkBindings,
        binding('targetColors', targetColors),
        binding('renderedColors', output.renderedColors, 'read_write'),
        binding('pixelAdjoints', pixelAdjoints, 'read_write'),
        binding('pixelLoss', pixelLoss, 'read_write')
      ],
      constants: pixelAdjointConstants,
      declarations: FORWARD_SPLATS_WGSL,
      body: FORWARD_SPLATS_BODY
    }),
    kernel('reverse', {
      invocationCount: pixelCount,
      bindings: [...walkBindings, binding('pixelAdjoints', pixelAdjoints)],
      constants: pixelAdjointConstants,
      declarations: REVERSE_SPLATS_WGSL,
      body: REVERSE_SPLATS_BODY
    }),
    kernel('tile-gradients', {
      invocationCount: tileRankCount,
      bindings: [
        binding('projected', projected),
        binding('sortedRows', sortedRows),
        binding('rankSlots', rankSlots),
        binding('pixelTape', pixelTape),
        binding('pixelAdjoints', pixelAdjoints),
        binding('tilePartials', tilePartials, 'read_write')
      ],
      constants: {...tileConstants, PIXEL_COUNT: pixelCount},
      declarations: TILE_GRADIENTS_WGSL,
      body: TILE_GRADIENTS_BODY
    }),
    ...new GPUReduction({
      id: `${id}-reduce-invalid-splats`,
      input: invalidSplats,
      output: invalidSplatCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-reduce-invalid-pixels`,
      input: invalidPixels,
      output: invalidPixelCount,
      operation: 'sum'
    }).getCommandNodes(graph),
    ...new GPUReduction({
      id: `${id}-reduce-overflow`,
      input: tileOverflow,
      output: overflowFlag,
      operation: 'max'
    }).getCommandNodes(graph),
    ...new GPUFittingGradientSums({
      id: `${id}-reduce-loss`,
      rowCount: pixelCount,
      parameterCount: 1,
      gradients: pixelLoss,
      output: {sums: summedLoss}
    }).getCommandNodes(graph),
    ...new GPUFittingGradientSums({
      id: `${id}-reduce-gradients`,
      rowCount: tileCount,
      parameterCount: partialTermCount,
      gradients: tilePartials,
      output: {sums: summedGradients}
    }).getCommandNodes(graph),
    kernel('publish-status', {
      invocationCount: 1,
      bindings: [
        binding('invalidSplatCount', invalidSplatCount),
        binding('invalidPixelCount', invalidPixelCount),
        binding('overflowFlag', overflowFlag),
        binding('summedLoss', summedLoss),
        binding('complete', status.complete, 'read_write'),
        binding('invalidCount', status.invalidCount, 'read_write'),
        binding('candidateOverflow', status.candidateOverflow, 'read_write'),
        binding('loss', output.loss, 'read_write')
      ],
      constants: {PIXEL_COUNT: pixelCount},
      declarations: `${GET_NAN_WGSL}\noverride PIXEL_COUNT: u32;`,
      body: PUBLISH_TRAINING_STATUS_BODY
    }),
    kernel('publish-gradients', {
      invocationCount: weightCount,
      bindings: [
        binding('sortedRows', sortedRows),
        binding('projected', projected),
        binding('summedGradients', summedGradients),
        binding('complete', status.complete),
        binding('approximation', status.approximation, 'read_write'),
        binding('gradients', output.gradients, 'read_write'),
        binding('optimizerGradients', output.optimizerGradients, 'read_write')
      ],
      constants: {PIXEL_COUNT: pixelCount},
      declarations: PUBLISH_TRAINING_GRADIENTS_WGSL,
      body: PUBLISH_TRAINING_GRADIENTS_BODY
    }),
    adamControl,
    adamUpdate,
    kernel('project-weights', {
      invocationCount: weightCount,
      // Match Adam's dispatch shape. The graph orders this read of adamWeights after its update.
      // When Adam declines a step, the indirect dispatch does not touch caller-owned weights.
      condition: {...adamDispatch, id: `${id}-project-weights-gate`},
      extraResources: [{buffer: adamDispatch.buffer, usage: 'indirect'}],
      bindings: [
        binding('adamWeights', adamWeights),
        binding('weights', output.optimizer.weights, 'read_write')
      ],
      declarations: PROJECT_ADAM_WEIGHTS_WGSL,
      body: PROJECT_ADAM_WEIGHTS_BODY
    })
  ];
}
