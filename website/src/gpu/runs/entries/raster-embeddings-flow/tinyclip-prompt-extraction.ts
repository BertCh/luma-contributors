// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  addTinyCLIPPromptExtractionRecipe,
  getGPUInstanceSegmentationParameterValues,
  getGPUTinyCLIPSelectionParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  INSTANCE_SEGMENTATION_PARAMETER_LENGTH,
  prepareMobileSAMWeights,
  type GPUTinyCLIPPromptExtractionRecipeProps,
  type MobileSAMConfiguration
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import {bindAxes} from '../../interaction';
import layout from './_lib/mobile-sam-synthetic-layout.json';
import {allocateTinyCLIPSelection} from './tinyclip-detection-selection';
import {addIllustrativeTinyCLIPText, TINYCLIP_DEMO_PROMPTS} from './tinyclip-encoder';
import {parameters} from './tinyclip-prompt-extraction.parameters';

const RASTER = {columns: 24, rows: 14};
const TILE_WIDTH = 9;
const TILE_HEIGHT = 8;
const TILE_OFFSETS = [
  [2, 3],
  [13, 3]
] as const;
const CELL_COUNT = RASTER.columns * RASTER.rows;
const CONFIGURATION: MobileSAMConfiguration = {
  imageSize: 32,
  stages: [
    {channels: 4, depth: 1, heads: 1, window: 1},
    {channels: 8, depth: 1, heads: 2, window: 3},
    {channels: 8, depth: 1, heads: 2, window: 3},
    {channels: 12, depth: 1, heads: 2, window: 2}
  ],
  embeddingChannels: 16,
  decoderHeads: 2,
  decoderDepth: 2,
  decoderFeedForwardChannels: 24
};

function createIllustrativeMaskWeights() {
  const weights = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    if (name.endsWith('.running_var')) weights.fill(1, offset, offset + shape[0]);
  }
  // The fixture mask has constant positive logits wherever a detector box prompts its tile.
  weights[layout.tensors['mask_decoder.output_upscaling.3.bias'].offset] = 1;
  weights[layout.tensors['mask_decoder.output_hypernetworks_mlps.0.layers.2.bias'].offset] = 1;
  weights[layout.tensors['mask_decoder.iou_prediction_head.layers.2.bias'].offset] = 0.625;
  return prepareMobileSAMWeights(weights, layout, CONFIGURATION);
}

export default defineOperationRun({
  parameters,
  caption:
    'Text selects between two supplied crop vectors. Illustrative TinyCLIP and MobileSAM weights.',
  createInputs({world}) {
    const grid: GPURasterMetadata = {
      width: RASTER.columns,
      height: RASTER.rows,
      affine: [world.width / RASTER.columns, 0, 0, 0, -world.height / RASTER.rows, world.height],
      pixelInterpretation: 'area'
    };
    const colors = new Float32Array(4 * CELL_COUNT);
    const channels = TILE_OFFSETS.map(([offsetX, offsetY], tile) =>
      [0, 1, 2].map(channel =>
        Float32Array.from({length: TILE_WIDTH * TILE_HEIGHT}, (_, cell) => {
          const column = offsetX + (cell % TILE_WIDTH);
          const row = offsetY + Math.floor(cell / TILE_WIDTH);
          const pixel = row * RASTER.columns + column;
          const base = tile === channel ? 150 : 40;
          const sample = base + ((13 * column + 17 * row + 3 * cell) % 64);
          colors[4 * pixel + channel] = (sample / 255) ** 2.2;
          colors[4 * pixel + 3] = 1;
          return sample;
        })
      )
    );
    return {grid, colors, channels};
  },
  build(builder, inputs) {
    const text = addIllustrativeTinyCLIPText(builder);
    const cutoff = builder.allocate('similarity-cutoff', 'float32', 1);
    const thresholds = builder.allocate(
      'mask-thresholds',
      'float32',
      INSTANCE_SEGMENTATION_PARAMETER_LENGTH
    );
    const box = builder.upload(
      'tile-box',
      'float32x4',
      Float32Array.of(0, 0, TILE_WIDTH, TILE_HEIGHT)
    );
    const cropComplete = builder.upload('crop-complete', 'uint32', Uint32Array.of(1));
    const tiles: GPUTinyCLIPPromptExtractionRecipeProps['tiles'] = TILE_OFFSETS.map(
      ([columnOffset, rowOffset], tile) => {
        const band = (channel: number) => {
          const id = `tile-${tile}-channel-${channel}`;
          const {view: values} = builder.upload(id, 'float32', inputs.channels[tile][channel]);
          return {id, format: 'float32', storage: {kind: 'buffer', values}} as const;
        };
        return {
          columnOffset,
          rowOffset,
          width: TILE_WIDTH,
          height: TILE_HEIGHT,
          image: [band(0), band(1), band(2)],
          detections: {boxes: box.view}
        };
      }
    );
    const selections = TILE_OFFSETS.map((_, tile) =>
      allocateTinyCLIPSelection(builder, `selected-${tile}`, 1)
    );
    const grounding = selections.map(({output}, tile) => ({
      embeddingWidth: 2,
      text: text.text,
      imageEmbeddings: builder.upload(
        `crop-${tile}`,
        'float32',
        tile === 0 ? Float32Array.of(0.8, 0.6) : Float32Array.of(-0.6, 0.8)
      ).view,
      imageComplete: cropComplete.view,
      objectIds: builder.upload(
        `detector-id-${tile}`,
        'uint32',
        Uint32Array.of(tile === 0 ? 91 : 434)
      ).view,
      parameters: cutoff.view,
      output
    }));
    const weights = Object.fromEntries(
      Object.entries(createIllustrativeMaskWeights()).map(([name, data]) => [
        name,
        builder.upload(name, 'float32', data).view
      ])
    );
    const polygonParameters = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'polygon-parameters',
        format: 'float32',
        length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
      })
    );
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const labels = builder.allocate('labels', 'uint32', CELL_COUNT);
    const polygonCapacity = 4;
    const ringCapacity = 8;
    addTinyCLIPPromptExtractionRecipe(builder.graph, {
      grid: inputs.grid,
      tiles,
      grounding,
      weights,
      configuration: CONFIGURATION,
      parameters: thresholds.view,
      polygonParameters,
      output: {
        labels: labels.view,
        lineage: {
          instanceIds: builder.allocate('instance-ids', 'uint32', tiles.length).view,
          scores: builder.allocate('prompt-scores', 'float32', tiles.length).view,
          validity: builder.allocate('lineage-validity', 'uint32', tiles.length).view,
          ownership: builder.allocate('lineage-ownership', 'uint32', tiles.length).view
        },
        polygons: {
          positions: builder.allocate('positions', 'float32x2', 4 * CELL_COUNT).view,
          ringOffsets: builder.allocate('ring-offsets', 'uint32', ringCapacity + 1).view,
          polygonOffsets: builder.allocate('polygon-offsets', 'uint32', polygonCapacity + 1).view,
          polygonClassValue: builder.allocate('polygon-ids', 'uint32', polygonCapacity).view,
          polygonArea: builder.allocate('polygon-areas', 'float32', polygonCapacity).view,
          sourceFeatureRows: builder.allocate('source-cells', 'uint32', polygonCapacity).view,
          scores: builder.allocate('polygon-scores', 'float32', polygonCapacity).view,
          status: {
            count: scalar('polygon-count'),
            requiredCount: scalar('required-polygons'),
            ringCount: scalar('ring-count'),
            requiredRingCount: scalar('required-rings'),
            vertexCount: scalar('vertex-count'),
            requiredVertexCount: scalar('required-vertices'),
            overflow: scalar('polygon-overflow'),
            complete: scalar('polygon-complete')
          }
        },
        status: {
          complete: scalar('recipe-complete'),
          labeling: {complete: scalar('labels-complete'), invalidCount: scalar('invalid-prompts')},
          deduplication: {
            candidateOverflow: scalar('candidate-overflow'),
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit'),
            complete: scalar('deduplication-complete'),
            invalidCount: scalar('deduplication-invalid')
          }
        }
      }
    });
    return {
      outputs: {labels, colors: builder.upload('rgb', 'float32x4', inputs.colors)},
      update(values) {
        text.update(values.tokenIds, 0.01);
        cutoff.write(getGPUTinyCLIPSelectionParameterValues(values.minimumSimilarity));
        thresholds.write(
          getGPUInstanceSegmentationParameterValues({
            maskLogitThreshold: values.maskLogitThreshold,
            intersectionOverUnionThreshold: 0.5
          })
        );
      }
    };
  },
  interaction: bindAxes(parameters, {
    kind: 'pad',
    hint: 'choose text and cutoff',
    x: 'tokenIds',
    y: 'minimumSimilarity',
    decorate: (values, pointer) => ({
      glyphs: [{shape: 'dot', at: [pointer.x, pointer.y]}],
      readout: `${TINYCLIP_DEMO_PROMPTS[values.tokenIds]} · cutoff ${values.minimumSimilarity.toFixed(2)}`
    })
  }),
  draw: ({outputs}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {layer: 'raster', values: outputs.labels, ...RASTER, alpha: 0.7}
  ]
});
