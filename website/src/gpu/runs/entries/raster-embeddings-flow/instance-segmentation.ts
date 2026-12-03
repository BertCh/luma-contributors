// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  addInstanceSegmentationRecipe,
  getGPUInstanceSegmentationParameterValues,
  GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH,
  INSTANCE_SEGMENTATION_PARAMETER_LENGTH,
  prepareMobileSAMWeights,
  type GPUInstanceSegmentationTile,
  type MobileSAMConfiguration
} from '@luma-contributors/analysis/raster-analysis';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {defineOperationRun} from '../../define-run';
import type {Point, RunGlyph} from '../../interaction';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {readFloat32, readUint32} from '../raster-bands-indices/support/labels';
import layout from './_lib/mobile-sam-synthetic-layout.json';
import {parameters} from './instance-segmentation.parameters';

const RASTER = {columns: 24, rows: 16};
const CELL_COUNT = RASTER.columns * RASTER.rows;
const TILE_WIDTH = 12;
const TILE_HEIGHT = 8;
const TILE_OFFSETS = [
  [2, 2],
  [10, 6]
] as const;
const PROMPT_CENTERS = [
  [6, 5],
  [17, 10]
] as const;
const MISSING_INSTANCE = 0xffffffff;

const configuration: MobileSAMConfiguration = {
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

function createIllustrativeWeights() {
  const weights = new Float32Array(layout.elementCount);
  for (const [name, {offset, shape}] of Object.entries(layout.tensors)) {
    if (name.endsWith('.running_var')) weights.fill(1, offset, offset + shape[0]);
  }
  // As in the headless fixture, make every tile logit GELU(1) and the IoU head report 0.625.
  // These deterministic weights isolate thresholding, deduplication and polygonization.
  weights[layout.tensors['mask_decoder.output_upscaling.3.bias'].offset] = 1;
  weights[layout.tensors['mask_decoder.output_hypernetworks_mlps.0.layers.2.bias'].offset] = 1;
  weights[layout.tensors['mask_decoder.iou_prediction_head.layers.2.bias'].offset] = 0.625;
  return prepareMobileSAMWeights(weights, layout, configuration);
}

export default defineOperationRun({
  parameters,
  caption: 'Two overlapping RGB tiles with deterministic illustrative MobileSAM weights.',
  createInputs({world}) {
    const {columns, rows} = RASTER;
    const bounds = [0, 0, world.width, world.height] as const;
    const grid: GPURasterMetadata = {
      width: columns,
      height: rows,
      affine: [world.width / columns, 0, 0, 0, -world.height / rows, world.height],
      pixelInterpretation: 'area'
    };
    const colors = new Float32Array(CELL_COUNT * 4);
    const centers = new Float32Array(CELL_COUNT * 2);
    const tileChannels = TILE_OFFSETS.map(([columnOffset, rowOffset]) =>
      [0, 1, 2].map(channel =>
        Float32Array.from({length: TILE_WIDTH * TILE_HEIGHT}, (_, cell) => {
          const column = columnOffset + (cell % TILE_WIDTH);
          const row = rowOffset + Math.floor(cell / TILE_WIDTH);
          const pixel = row * columns + column;
          const sample = 56 + ((17 * column + 11 * row + 23 * channel + column * row) % 144);
          colors[4 * pixel + channel] = (sample / 255) ** 2.2;
          colors[4 * pixel + 3] = 1;
          return sample;
        })
      )
    );
    for (let cell = 0; cell < CELL_COUNT; cell++) {
      centers.set(
        getRasterCellCenter(columns, rows, bounds, cell % columns, Math.floor(cell / columns)),
        2 * cell
      );
    }
    const prompts = PROMPT_CENTERS.map(([column, row]) =>
      getRasterCellCenter(columns, rows, bounds, column, row)
    );
    return {
      grid,
      colors,
      tileChannels,
      centers,
      index: createPointIndex(centers),
      prompts,
      probeCell: -1
    };
  },
  build(builder, inputs) {
    const weights = Object.fromEntries(
      Object.entries(createIllustrativeWeights()).map(([name, data]) => [
        name,
        builder.upload(name, 'float32', data).view
      ])
    );
    const tiles: GPUInstanceSegmentationTile[] = TILE_OFFSETS.map(
      ([columnOffset, rowOffset], tileIndex) => {
        const band = (channel: number) => {
          const id = `tile-${tileIndex}-channel-${channel}`;
          const {view: values} = builder.upload(
            id,
            'float32',
            inputs.tileChannels[tileIndex][channel]
          );
          return {id, format: 'float32', storage: {kind: 'buffer', values}} as const;
        };
        return {
          columnOffset,
          rowOffset,
          width: TILE_WIDTH,
          height: TILE_HEIGHT,
          image: [band(0), band(1), band(2)]
        };
      }
    );
    tiles[0].prompts = [
      {
        points: {
          count: 1,
          coordinates: builder.upload(
            'point',
            'float32',
            Float32Array.of(
              PROMPT_CENTERS[0][0] - TILE_OFFSETS[0][0],
              PROMPT_CENTERS[0][1] - TILE_OFFSETS[0][1]
            )
          ).view,
          labels: builder.upload('point-label', 'uint32', Uint32Array.of(1)).view
        }
      }
    ];
    const [boxColumn, boxRow] = PROMPT_CENTERS[1];
    const [secondColumn, secondRow] = TILE_OFFSETS[1];
    tiles[1].detections = {
      boxes: builder.upload(
        'detector-box',
        'float32x4',
        Float32Array.of(
          boxColumn - secondColumn - 2,
          boxRow - secondRow - 2,
          boxColumn - secondColumn + 3,
          boxRow - secondRow + 3
        )
      ).view
    };

    const thresholds = builder.allocate(
      'thresholds',
      'float32',
      INSTANCE_SEGMENTATION_PARAMETER_LENGTH
    );
    const polygonParameters = builder.own(
      new GPUParameterBuffer(builder.device, {
        id: 'instance-polygon-parameters',
        format: 'float32',
        length: GPU_RASTER_MASK_POLYGONS_PARAMETER_LENGTH
      })
    );
    const scalar = (name: string) => builder.allocate(name, 'uint32', 1).view;
    const labels = builder.allocate('labels', 'uint32', CELL_COUNT);
    const instanceIds = builder.allocate('instance-ids', 'uint32', tiles.length);
    const promptScores = builder.allocate('prompt-scores', 'float32', tiles.length);
    const positions = builder.allocate('positions', 'float32x2', 4 * CELL_COUNT);
    const polygonCapacity = 4;
    const ringCapacity = 8;
    const ringOffsets = builder.allocate('ring-offsets', 'uint32', ringCapacity + 1);
    const polygonOffsets = builder.allocate('polygon-offsets', 'uint32', polygonCapacity + 1);
    const ringCount = builder.allocate('ring-count', 'uint32', 1);
    addInstanceSegmentationRecipe(builder.graph, {
      grid: inputs.grid,
      tiles,
      weights,
      configuration,
      parameters: thresholds.view,
      polygonParameters,
      output: {
        labels: labels.view,
        lineage: {
          instanceIds: instanceIds.view,
          scores: promptScores.view,
          validity: builder.allocate('lineage-validity', 'uint32', tiles.length).view,
          ownership: builder.allocate('lineage-ownership', 'uint32', tiles.length).view
        },
        polygons: {
          positions: positions.view,
          ringOffsets: ringOffsets.view,
          polygonOffsets: polygonOffsets.view,
          polygonClassValue: builder.allocate('polygon-ids', 'uint32', polygonCapacity).view,
          polygonArea: builder.allocate('polygon-area', 'float32', polygonCapacity).view,
          sourceFeatureRows: builder.allocate('source-cells', 'uint32', polygonCapacity).view,
          scores: builder.allocate('polygon-scores', 'float32', polygonCapacity).view,
          status: {
            count: scalar('polygon-count'),
            requiredCount: scalar('required-polygon-count'),
            ringCount: ringCount.view,
            requiredRingCount: scalar('required-ring-count'),
            vertexCount: scalar('vertex-count'),
            requiredVertexCount: scalar('required-vertex-count'),
            overflow: scalar('polygon-overflow'),
            complete: scalar('polygon-complete')
          }
        },
        status: {
          complete: scalar('complete'),
          labeling: {
            complete: scalar('labeling-complete'),
            invalidCount: scalar('invalid-prompts')
          },
          deduplication: {
            candidateOverflow: scalar('candidate-overflow'),
            iterationCount: scalar('iteration-count'),
            converged: scalar('converged'),
            iterationLimitReached: scalar('iteration-limit-reached'),
            complete: scalar('deduplication-complete'),
            invalidCount: scalar('invalid-deduplication-input')
          }
        }
      }
    });
    return {
      outputs: {
        colors: builder.upload('rgb', 'float32x4', inputs.colors),
        labels,
        positions,
        ringOffsets,
        ringCount,
        instanceIds,
        promptScores
      },
      update(values) {
        thresholds.write(
          getGPUInstanceSegmentationParameterValues({
            maskLogitThreshold: values.maskLogitThreshold,
            intersectionOverUnionThreshold: values.intersectionOverUnionThreshold
          })
        );
      }
    };
  },
  async afterRun({outputs, upload}) {
    const [positions, offsets, [ringCount]] = await Promise.all([
      readFloat32(outputs.positions),
      readUint32(outputs.ringOffsets),
      readUint32(outputs.ringCount)
    ]);
    const segments = new Float32Array(4 * (offsets[ringCount] - ringCount));
    let segment = 0;
    for (let ring = 0; ring < ringCount; ring++) {
      const start = offsets[ring];
      const end = offsets[ring + 1];
      for (let vertex = start; vertex + 1 < end; vertex++) {
        segments.set(positions.subarray(2 * vertex, 2 * vertex + 2), 4 * segment);
        segments.set(positions.subarray(2 * vertex + 2, 2 * vertex + 4), 4 * segment + 2);
        segment++;
      }
    }
    return segment ? upload('instance-outlines', 'float32x4', segments) : null;
  },
  interaction: {
    kind: 'probe',
    hint: 'trace instance prompts',
    rest: [12.5 / RASTER.columns, 7.5 / RASTER.rows],
    resolve(pointer, {inputs, outputs, peek}) {
      const cell = chooseSticky(inputs.index, pointer.x, pointer.y, inputs.probeCell);
      inputs.probeCell = cell;
      const at: Point = [inputs.centers[2 * cell], inputs.centers[2 * cell + 1]];
      const glyphs: RunGlyph[] = [{shape: 'crosshair', at}];
      const label = peek(outputs.labels)?.[cell];
      const instanceIds = peek(outputs.instanceIds);
      const scores = peek(outputs.promptScores);
      if (label === undefined || !instanceIds || !scores)
        return {glyphs, readout: 'Tracing prompts'};
      if (label === MISSING_INSTANCE) return {glyphs, readout: 'Background'};
      let promptCount = 0;
      let score = -Infinity;
      for (let prompt = 0; prompt < instanceIds.length; prompt++) {
        if (instanceIds[prompt] !== label) continue;
        const center = inputs.prompts[prompt];
        glyphs.push({shape: 'line', from: at, to: center}, {shape: 'dot', at: center});
        promptCount++;
        score = Math.max(score, scores[prompt]);
      }
      const promptLabel = promptCount === 1 ? 'prompt' : 'prompts';
      return {
        glyphs,
        readout: `ID ${label} · ${promptCount} ${promptLabel} · IoU ${score.toFixed(2)}`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {layer: 'image', context: true, colors: outputs.colors, ...RASTER},
    {layer: 'raster', values: outputs.labels, ...RASTER, alpha: 0.65},
    ...(extra
      ? [{layer: 'lines' as const, segments: extra, color: [...theme.ink, 0.9] as const}]
      : [])
  ]
});
