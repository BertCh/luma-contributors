// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSAM2OutputSizes,
  getSAM2VideoFrameParameterValues,
  getSAM2VideoMemorySizes,
  getSAM2VideoWeightLayout,
  GPUVideoSegmentAnything2,
  type GPUVideoSegmentAnything2Props
} from '@luma-contributors/analysis/raster-analysis';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {importBufferView} from '../../../demos/kit';
import {defineOperationRun, type RunBuffer, type RunFormat} from '../../define-run';
import {getRasterCell, getRasterCellCenter} from '../../pick';
import {parameters} from './video-segment-anything-2.parameters';

const GRID = {width: 32, height: 24};
const SIZES = getSAM2OutputSizes(GRID, false);
const NATIVE_SIDE = 256;
const EMBEDDING_SIDE = 64;
const EMBEDDING_CHANNELS = 256;
const MASK_CHANNEL = 4;
const MEMORY_CAPACITY = 2;
const ANCHOR = [11, 12] as const;
const DECODER = 'sam_mask_decoder';
const MASK_DOWNSAMPLER = 'memory_encoder.mask_downsampler.encoder';
const DESCRIPTOR_CHANNELS = [0, 1, 2, 3];

// Adapt the headless fixture's sparse mask encoder, memory attention and upscaling
// path to the public model's fixed tensor shapes. All coefficients are illustrative.
function createIllustrativeWeights(stage: GPUVideoSegmentAnything2Props['stage']) {
  const {groupLengths, tensors} = getSAM2VideoWeightLayout(stage);
  const groups = Object.fromEntries(
    Object.entries(groupLengths).map(([name, length]) => [name, new Float32Array(length)])
  );
  const descriptors = new Map(tensors.map(tensor => [tensor.name, tensor]));
  const coefficient = (name: string, row: number, column: number, value: number) => {
    const tensor = descriptors.get(name);
    if (!tensor) throw new Error(`Missing SAM 2.1 preview tensor: ${name}`);
    const {group, offset, length, shape, transpose} = tensor;
    const index = transpose ? column * shape[0] + row : row * (length / shape[0]) + column;
    groups[group][offset + index] = value;
  };
  const fill = (name: string, value: number) => {
    const tensor = descriptors.get(name);
    if (!tensor) throw new Error(`Missing SAM 2.1 preview tensor: ${name}`);
    groups[tensor.group].fill(value, tensor.offset, tensor.offset + tensor.length);
  };

  if (stage === 'initialize') {
    for (const tap of [0, 1, 2, 3]) {
      coefficient('sam_prompt_encoder.mask_downscaling.0.weight', 0, tap, 0.25);
      coefficient('sam_prompt_encoder.mask_downscaling.3.weight', 0, tap, 0.25);
    }
    coefficient('sam_prompt_encoder.mask_downscaling.1.weight', 0, 0, 1);
    coefficient('sam_prompt_encoder.mask_downscaling.4.weight', 0, 0, 1);
    coefficient('sam_prompt_encoder.mask_downscaling.6.weight', MASK_CHANNEL, 0, 1.5);
  } else {
    const attention = 'memory_attention.layers.0';
    const cross = `${attention}.cross_attn_image`;
    for (const [channel, lane] of [124, 126, 252, 254].entries()) {
      coefficient(`${cross}.q_proj.weight`, lane, channel, 3);
      coefficient(`${cross}.k_proj.weight`, lane, channel, 5);
    }
    fill(`${attention}.norm2.weight`, 1);
    coefficient(`${cross}.v_proj.weight`, 0, MASK_CHANNEL, 1);
    coefficient(`${cross}.out_proj.weight`, MASK_CHANNEL, 0, 2);
    fill('memory_attention.norm.weight', 1);
  }
  for (const tensor of tensors) {
    if (/^sam_mask_decoder\.transformer\.layers\.\d+\.norm4\.weight$/.test(tensor.name)) {
      fill(tensor.name, 1);
    }
  }
  for (let tap = 0; tap < 4; tap++) {
    coefficient(`${DECODER}.output_upscaling.0.weight`, MASK_CHANNEL, tap, 1);
    coefficient(`${DECODER}.output_upscaling.0.weight`, MASK_CHANNEL, tap + 4, -1);
    coefficient(`${DECODER}.output_upscaling.3.weight`, 0, tap, 1);
    coefficient(`${DECODER}.output_upscaling.3.weight`, 1, tap + 4, 1);
  }
  coefficient(`${DECODER}.output_upscaling.1.weight`, 0, 0, 0.3);
  coefficient(`${DECODER}.output_upscaling.1.weight`, 0, 1, 0.3);
  coefficient(`${DECODER}.iou_prediction_head.layers.2.bias`, 0, 2, 2);
  coefficient(`${DECODER}.pred_obj_score_head.layers.2.bias`, 0, 0, 2);
  coefficient(`${DECODER}.output_hypernetworks_mlps.2.layers.2.bias`, 0, 0, 4);
  coefficient(`${DECODER}.output_hypernetworks_mlps.2.layers.2.bias`, 0, 1, -4);

  for (let layer = 0; layer < 4; layer++) {
    for (const tap of [4, 5, 7, 8]) {
      coefficient(`${MASK_DOWNSAMPLER}.${layer * 3}.weight`, 0, tap, 0.25);
    }
    coefficient(`${MASK_DOWNSAMPLER}.${layer * 3 + 1}.weight`, 0, 0, 0.3);
  }
  coefficient(`${MASK_DOWNSAMPLER}.12.weight`, MASK_CHANNEL, 0, 3);
  for (const channel of DESCRIPTOR_CHANNELS) {
    coefficient('memory_encoder.pix_feat_proj.weight', channel, channel, 1);
    coefficient('memory_encoder.out_proj.weight', channel, channel, 1);
  }
  coefficient('memory_encoder.out_proj.weight', MASK_CHANNEL, MASK_CHANNEL, 1);
  return groups;
}

function createFrame(shift: number) {
  const describePixel = (column: number, row: number, width: number, height: number) => {
    const phaseX = 2 * Math.PI * ((column + 0.5) / width - shift);
    const phaseY = 2 * Math.PI * ((row + 0.5) / height);
    return [Math.sin(phaseX), Math.cos(phaseX), Math.sin(phaseY), Math.cos(phaseY)];
  };
  const embedding = new Float32Array(SIZES.embedding);
  for (let index = 0; index < EMBEDDING_SIDE ** 2; index++) {
    embedding.set(
      describePixel(
        index % EMBEDDING_SIDE,
        Math.floor(index / EMBEDDING_SIDE),
        EMBEDDING_SIDE,
        EMBEDDING_SIDE
      ),
      index * EMBEDDING_CHANNELS
    );
  }
  const colors = new Float32Array(GRID.width * GRID.height * 4);
  for (let index = 0; index < GRID.width * GRID.height; index++) {
    const [horizontal, ridge, vertical, crest] = describePixel(
      index % GRID.width,
      Math.floor(index / GRID.width),
      GRID.width,
      GRID.height
    );
    colors.set(
      [0.1 + 0.05 * ridge, 0.21 + 0.1 * horizontal * vertical, 0.24 + 0.09 * crest, 1],
      index * 4
    );
  }
  return {embedding, colors};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['stage'],
  caption:
    'Synthetic frame features and sparse illustrative weights. Place a prior mask, then switch to track.',
  createInputs: () => ({
    anchor: createFrame(0),
    next: createFrame(0.14),
    center: [...ANCHOR] as [number, number]
  }),
  build(builder, inputs, values) {
    const {device, graph} = builder;
    const stage = values.stage === 0 ? 'initialize' : 'track';
    const sizes = getSAM2VideoMemorySizes(MEMORY_CAPACITY);
    const floats = (name: string, length: number) => builder.allocate(name, 'float32', length);
    const word = (name: string) => builder.allocate(name, 'uint32', 1);
    const memory = floats('memory', sizes.memory);
    const memoryState = builder.allocate('memory-state', 'uint32', sizes.memoryState);
    const prior = floats('prior-logits', SIZES.lowResolutionLogits);
    const fine = floats('fine', SIZES.highResolutionFeatures[0]);
    const middle = floats('middle', SIZES.highResolutionFeatures[1]);
    const certificate = builder.upload('feature-complete', 'uint32', Uint32Array.of(1));
    const maskLogits = floats('mask-logits', SIZES.maskLogits);
    const native = floats('native-logits', SIZES.lowResolutionLogits);
    const iou = floats('iou', 1);
    const objectScore = floats('object-score', 1);
    const complete = word('complete');
    const overflow = word('overflow');
    const inputIncomplete = word('input-incomplete');

    const addFrame = (target: GPUCommandGraph<void>, frameStage: typeof stage) => {
      const initializing = frameStage === 'initialize';
      const frame = initializing ? inputs.anchor : inputs.next;
      const bind = <Format extends RunFormat>(buffer: RunBuffer<Format>) =>
        target === graph
          ? buffer.view
          : importBufferView(target, buffer.id, buffer.buffer, buffer.format, buffer.length);
      const controls = builder.upload(
        `${frameStage}-parameters`,
        'uint32',
        getSAM2VideoFrameParameterValues(initializing ? 10 : 11, 17, 2)
      );
      const route = initializing
        ? {stage: 'initialize' as const, maskPrompt: bind(prior)}
        : {stage: 'track' as const};
      target.add(
        new GPUVideoSegmentAnything2({
          ...route,
          device,
          grid: GRID,
          memoryCapacity: MEMORY_CAPACITY,
          memory: bind(memory),
          memoryState: bind(memoryState),
          parameters: bind(controls),
          features: {
            embedding: bind(builder.upload(`${frameStage}-embedding`, 'float32', frame.embedding)),
            highResolutionFeatures: [bind(fine), bind(middle)],
            status: {complete: bind(certificate)}
          },
          weights: Object.fromEntries(
            Object.entries(createIllustrativeWeights(frameStage)).map(([name, data]) => [
              name,
              bind(builder.upload(`${frameStage}-${name}`, 'float32', data))
            ])
          ),
          output: {
            maskLogits: bind(maskLogits),
            lowResolutionLogits: bind(native),
            iou: bind(iou),
            objectScoreLogit: bind(objectScore),
            status: {
              complete: bind(complete),
              overflow: bind(overflow),
              inputIncomplete: bind(inputIncomplete)
            }
          }
        })
      );
    };
    let anchor: ReturnType<GPUCommandGraph<void>['compile']> | undefined;
    if (stage === 'track') {
      const anchorGraph = new GPUCommandGraph<void>(device, {id: 'sam2-anchor'});
      addFrame(anchorGraph, 'initialize');
      anchor = builder.own(anchorGraph.compile());
    }
    addFrame(graph, stage);
    const colors = builder.upload(
      'frame-colors',
      'float32x4',
      (stage === 'initialize' ? inputs.anchor : inputs.next).colors
    );
    const priorValues = new Float32Array(prior.length);
    return {
      outputs: {maskLogits, colors},
      update(current) {
        const [column, row] = inputs.center;
        for (let index = 0; index < priorValues.length; index++) {
          const horizontal = (((index % NATIVE_SIDE) + 0.5) * GRID.width) / NATIVE_SIDE;
          const vertical = ((Math.floor(index / NATIVE_SIDE) + 0.5) * GRID.height) / NATIVE_SIDE;
          priorValues[index] =
            current.maskPrompt - Math.hypot(horizontal - column - 0.5, vertical - row - 0.5);
        }
        prior.write(priorValues);
        if (anchor) {
          // Recommit the anchor before every replay so frame 11 is always the next frame.
          const encoder = device.createCommandEncoder({id: 'sam2-anchor-commands'});
          try {
            anchor.encode(encoder, {parameters: undefined});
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
    hint: 'move prior mask',
    rest: [(ANCHOR[0] + 0.5) / GRID.width, (ANCHOR[1] + 0.5) / GRID.height],
    resolve(pointer, {inputs, values, world}) {
      const bounds = [0, 0, world.width, world.height] as const;
      const {column, row} = getRasterCell(GRID.width, GRID.height, bounds, pointer.x, pointer.y);
      const rerun = column !== inputs.center[0] || row !== inputs.center[1];
      inputs.center = [column, row];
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
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, columns: GRID.width, rows: GRID.height},
    {
      layer: 'raster',
      values: outputs.maskLogits,
      columns: GRID.width,
      rows: GRID.height,
      ramp: 'sequential',
      range: [0, 10],
      fade: true,
      smoothing: true,
      alpha: 0.83
    }
  ]
});
