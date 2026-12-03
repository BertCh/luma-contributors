// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUVideoSegmentAnythingOutputSizes,
  GPUVideoSegmentAnything,
  type EfficientTAMConfiguration
} from '@luma-contributors/analysis/raster-analysis';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importBufferView} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunFormat} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './video-segment-anything.parameters';

const GRID = {width: 32, height: 32};
const RASTER = {columns: GRID.width, rows: GRID.height};
const INITIAL_PROMPT: readonly [number, number] = [8, 8];
const CONFIGURATION: EfficientTAMConfiguration = {
  imageSize: 32,
  encoderChannels: 4,
  encoderHeads: 1,
  encoderDepth: 2,
  windowSize: 3,
  windowLayers: [0],
  embeddingChannels: 8,
  decoderHeads: 1,
  decoderDepth: 1,
  memoryChannels: 4,
  memoryDepth: 1
};

// Sparse coefficients in the packed layout of the 32×32 headless fixture. The
// encoder reads red at each patch origin. The decoder and attention use a few
// channels so that the mask and the conditioning memory are visible at this size.
function createIllustrativeWeights() {
  const trunk = new Float32Array(4352);
  trunk.set([1, -1], 0);

  const neck = new Float32Array(640);
  for (const index of [0, 9, 80, 153]) neck[index] = 1;
  neck.fill(1, 32, 40);
  neck.fill(1, 624, 632);

  const decoder = new Float32Array(2980);
  for (const start of [336, 500, 1612, 1776, 1940]) decoder.fill(1, start, start + 8);
  decoder[2108] = 1; // Object presence bias.
  decoder.set([-1, -2, 1], 2285); // IoU head selects the third mask token.
  decoder[2747] = 3; // Selected token's hypernetwork bias.
  decoder.fill(0.001, 2901, 2905);
  decoder.fill(0.001, 2913, 2917);
  decoder.fill(1, 2967, 2969);
  decoder.set([1, 2, 3, 4], 2971);

  const memoryEncoder = new Float32Array(162420);
  // Use all four stride-two children so movement inside each patch enters the bank.
  for (const [center, normalization, channels] of [
    [16, 40, 4],
    [112, 640, 16],
    [928, 9952, 64],
    [11104, 157792, 256]
  ]) {
    for (const tap of [0, 1, 3, 4]) memoryEncoder[center + tap * channels] = 1;
    memoryEncoder.fill(1, normalization, normalization + channels);
  }
  memoryEncoder[158304] = 0.25;
  memoryEncoder[160360] = 1;
  memoryEncoder[162384] = 1;

  const attention = new Float32Array(1672);
  attention[384] = 1.5;
  attention[392] = 1;
  attention[424] = 0.25;
  attention[432] = 1;
  attention.set([1, -1], 472);
  attention.fill(1, 1656, 1664);

  const pointers = new Float32Array(216);
  pointers[208] = 0.5;
  pointers[212] = -0.25;
  const temporal = new Float32Array(28);
  temporal[0] = 0.75;
  temporal[4] = -0.25;
  temporal[24] = -0.5;

  return {
    'image_encoder.trunk': trunk,
    'image_encoder.neck': neck,
    no_mem_embed: new Float32Array(8),
    sam_prompt_encoder: new Float32Array(524),
    sam_mask_decoder: decoder,
    obj_ptr_proj: pointers,
    no_obj_ptr: Float32Array.of(-2, 0, 0, 0, 2, 0, 0, 0),
    memory_encoder: memoryEncoder,
    maskmem_tpos_enc: temporal,
    memory_attention: attention,
    mask_downsample: new Float32Array(17)
  };
}

function createFrame(patchSignals: readonly number[]) {
  const red = Float32Array.from({length: GRID.width * GRID.height}, (_, index) => {
    const column = index % GRID.width;
    const row = Math.floor(index / GRID.width);
    const patch = Math.floor(row / 16) * 2 + Math.floor(column / 16);
    return 0.485 + 0.229 * patchSignals[patch];
  });
  const green = red.map(value => 0.456 + 0.25 * (value - 0.485));
  const blue = red.map(value => 0.406 - 0.5 * (value - 0.485));
  const colors = new Float32Array(red.length * 4);
  for (let index = 0; index < red.length; index++) {
    colors.set([red[index] ** 2.2, green[index] ** 2.2, blue[index] ** 2.2, 1], index * 4);
  }
  return {red, green, blue, colors};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['stage'],
  caption: 'Synthetic RGB frames and illustrative weights. Place a mask, then switch to track.',
  createInputs() {
    return {
      anchor: createFrame([1.25, -0.75, -0.5, 1]),
      nextFrame: createFrame([-0.8, 0.485, 0.4, 0.7]),
      prompt: [...INITIAL_PROMPT] as [number, number]
    };
  },
  build(builder, inputs, values) {
    const {device, graph} = builder;
    const stage = values.stage === 0 ? 'initialize' : 'track';
    const sizes = getGPUVideoSegmentAnythingOutputSizes(GRID, CONFIGURATION);
    const memory = builder.allocate('memory', 'float32', sizes.memory);
    const memoryState = builder.allocate('memory-state', 'uint32', sizes.memoryState);
    const mask = builder.allocate('mask-prompt', 'uint32', CONFIGURATION.imageSize ** 2);
    const weightBuffers = Object.entries(createIllustrativeWeights()).map(([name, data]) =>
      builder.upload(name, 'float32', data)
    );
    const uploadFrame = (prefix: string, frame: typeof inputs.anchor) =>
      (['red', 'green', 'blue'] as const).map(channel =>
        builder.upload(`${prefix}-${channel}`, 'float32', frame[channel])
      );
    const anchor = uploadFrame('anchor', inputs.anchor);
    const nextFrame = stage === 'track' ? uploadFrame('next', inputs.nextFrame) : anchor;
    const maskLogits = builder.allocate('mask-logits', 'float32', sizes.maskLogits);
    const lowResolutionLogits = builder.allocate(
      'native-logits',
      'float32',
      sizes.lowResolutionLogits
    );
    const iou = builder.allocate('iou', 'float32', sizes.iou);
    const objectScoreLogit = builder.allocate('object-score', 'float32', sizes.objectScoreLogit);
    const complete = builder.allocate('complete', 'uint32', sizes.complete);

    const addFrame = (
      frameGraph: GPUCommandGraph<void>,
      frameStage: 'initialize' | 'track',
      [red, green, blue]: readonly RunBuffer<'float32'>[]
    ) => {
      const bind = <Format extends RunFormat>(buffer: RunBuffer<Format>) =>
        frameGraph === graph
          ? buffer.view
          : importBufferView(frameGraph, buffer.id, buffer.buffer, buffer.format, buffer.length);
      const band = (buffer: RunBuffer<'float32'>) =>
        ({
          id: buffer.id,
          format: 'float32',
          storage: {kind: 'buffer', values: bind(buffer)}
        }) as const;
      frameGraph.add(
        new GPUVideoSegmentAnything({
          device,
          grid: GRID,
          configuration: CONFIGURATION,
          stage: frameStage,
          image: [band(red), band(green), band(blue)],
          weights: Object.fromEntries(weightBuffers.map(buffer => [buffer.id, bind(buffer)])),
          memory: bind(memory),
          memoryState: bind(memoryState),
          maskPrompt: frameStage === 'initialize' ? bind(mask) : undefined,
          output: {
            maskLogits: bind(maskLogits),
            lowResolutionLogits: bind(lowResolutionLogits),
            iou: bind(iou),
            objectScoreLogit: bind(objectScoreLogit),
            status: {complete: bind(complete)}
          }
        })
      );
    };
    let initialize: CompiledGPUCommandGraph<void> | undefined;
    if (stage === 'track') {
      const anchorGraph = new GPUCommandGraph<void>(device, {id: 'video-mask-anchor'});
      addFrame(anchorGraph, 'initialize', anchor);
      initialize = builder.own(anchorGraph.compile());
    }
    addFrame(graph, stage, nextFrame);
    const maskValues = new Uint32Array(mask.length);
    return {
      outputs: {
        maskLogits,
        colors: builder.upload(
          'rgb',
          'float32x4',
          (stage === 'initialize' ? inputs.anchor : inputs.nextFrame).colors
        )
      },
      update(current) {
        const [column, row] = inputs.prompt;
        for (let index = 0; index < maskValues.length; index++) {
          maskValues[index] = Number(
            Math.hypot((index % GRID.width) - column, Math.floor(index / GRID.width) - row) <=
              current.maskPrompt
          );
        }
        mask.write(maskValues);
        if (initialize) {
          // Recondition before each tracking submission so revisiting a prompt
          // reproduces its result. Both frames bind the same physical bank.
          const encoder = device.createCommandEncoder({id: 'video-mask-anchor-commands'});
          try {
            initialize.encode(encoder, {parameters: undefined});
            device.submit(encoder.finish());
          } finally {
            encoder.destroy();
          }
        }
      }
    };
  },
  interaction: {
    kind: 'place',
    hint: 'move anchor mask',
    rest: [(INITIAL_PROMPT[0] + 0.5) / GRID.width, (INITIAL_PROMPT[1] + 0.5) / GRID.height],
    resolve(pointer, {inputs, values, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row} = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const rerun = column !== inputs.prompt[0] || row !== inputs.prompt[1];
      inputs.prompt = [column, row];
      return {
        rerun,
        glyphs: [
          {
            shape: 'crosshair',
            at: getRasterCellCenter(GRID.width, GRID.height, bounds, column, row)
          }
        ],
        readout: `maskPrompt (${column}, ${row}), r=${values.maskPrompt} px`
      };
    }
  },
  draw: ({outputs, values}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {
      layer: 'raster',
      values: outputs.maskLogits,
      ...RASTER,
      ramp: 'sequential',
      range: values.stage === 0 ? [0, 10] : [0, 5],
      fade: true,
      alpha: 0.85
    }
  ]
});
