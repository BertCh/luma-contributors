// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createWGSLKernelNode} from '@luma-contributors/analysis/analysis-core';
import {
  getBootsTapirWeightLayout,
  GPUVideoPointTracking
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun, type RunBuilder} from '../../define-run';
import {parameters} from './video-point-tracking.parameters';

const GRID = {width: 32, height: 16};
const MODEL_GRID = {width: 16, height: 16};
const FRAME_COUNT = 3;
const COLUMNS = GRID.width * FRAME_COUNT;
const DEFAULT_QUERIES = [0, 5.5, 9.5, 2, 10.5, 21.5, 1, 3.5, 24.5];
const REST = [DEFAULT_QUERIES[2] / COLUMNS, DEFAULT_QUERIES[1] / GRID.height] as const;

function uploadIllustrativeWeights(builder: RunBuilder) {
  // As in the sparse GPU fixture, all unused tensors share one read-only zero slab.
  const tensors = Object.entries(getBootsTapirWeightLayout().tensors).map(([name, shape]) => ({
    name,
    length: shape.reduce((product, axis) => product * axis, 1)
  }));
  const zeroWeights = builder.allocate(
    'zero-weights',
    'float32',
    Math.max(...tensors.map(tensor => tensor.length))
  );
  const coefficients: Record<string, readonly (readonly [number, number])[]> = {
    'resnet_torch.initial_conv.weight': [
      [24, 1],
      [220, 1]
    ],
    'torch_cost_volume_track_mods.hid1.bias': [[0, 2]],
    'torch_cost_volume_track_mods.hid1.weight': [[4, 1]],
    'torch_cost_volume_track_mods.hid2.weight': [[4, 0.125]],
    'torch_cost_volume_track_mods.hid3.weight': [[4, 1]],
    'torch_cost_volume_track_mods.hid4.weight': [[0, 1]],
    'torch_cost_volume_track_mods.occ_out.weight': [
      [0, 0.25],
      [16, -0.5]
    ],
    'torch_pips_mixer.linear_1.bias': [
      [0, 0.75],
      [1, 0.6],
      [2, 0.25],
      [3, -0.2]
    ]
  };
  // The synthetic PyTorch fixture carries two stem channels and a constant through the shortcuts.
  for (const [group, channelCount] of [64, 64, 128, 256].entries()) {
    const prefix = `resnet_torch.block_groups.${group}.blocks.0`;
    coefficients[`${prefix}.bn_0.weight`] = [
      [0, 1],
      [1, 1]
    ];
    coefficients[`${prefix}.bn_0.bias`] = [
      [0, 1.1],
      [1, 1.1],
      [2, 0.25]
    ];
    coefficients[`${prefix}.proj_conv.weight`] = [
      [0, 1],
      [channelCount + 1, 1],
      [2 * (channelCount + 1), 1]
    ];
  }
  for (let block = 0; block < 5; block++) {
    const prefix = `extra_convs.blocks.${block}.layer_norm`;
    coefficients[`${prefix}.weight`] = [
      [0, 1],
      [1, 1],
      [2, 1]
    ];
    coefficients[`${prefix}.bias`] = [[2, 0.3]];
  }
  return Object.fromEntries(
    tensors.map(({name, length}) => {
      const entries = coefficients[name];
      if (entries) {
        const words = new Float32Array(length);
        for (const [index, value] of entries) words[index] = value;
        return [name, builder.upload(name, 'float32', words).view];
      }
      return [
        name,
        builder.graph.createDataView(zeroWeights.view.buffer, {format: 'float32', length})
      ];
    })
  );
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'queryCount'],
  caption: 'Three synthetic RGB frames with tracks from deterministic illustrative weights.',
  createInputs: ({world}) => {
    const video = new Float32Array(COLUMNS * GRID.height * 3);
    const strip = new Float32Array(COLUMNS * GRID.height * 3);
    for (let frame = 0; frame < FRAME_COUNT; frame++) {
      for (let row = 0; row < GRID.height; row++) {
        for (let column = 0; column < GRID.width; column++) {
          const hill = Math.exp(-((column - 9 - 5 * frame) ** 2 + (row - 6 - frame) ** 2) / 28);
          const texture = ((13 * column + 9 * row + column * row + 31 * frame) % 73) / 72;
          const color = [0.08 + 0.67 * hill, 0.13 + 0.24 * texture, 0.22 + 0.23 * texture];
          const pixel = (frame * GRID.height + row) * GRID.width + column;
          video.set(
            color.map(channel => 2 * channel - 1),
            3 * pixel
          );
          const displayColumn = frame * GRID.width + column;
          strip.set(
            column === 0 && frame > 0 ? [0.03, 0.03, 0.04] : color,
            3 * (row * COLUMNS + displayColumn)
          );
        }
      }
    }
    return {video, strip, queries: Float32Array.from(DEFAULT_QUERIES), worldWidth: world.width};
  },
  build(builder, inputs, {maximumIterations, queryCount}) {
    const rowCount = queryCount * FRAME_COUNT;
    const queries = builder.allocate('queries', 'float32', queryCount * 3);
    const positions = builder.allocate('positions', 'float32', rowCount * 2);
    const occlusion = builder.allocate('occlusion', 'float32', rowCount);
    const expectedDistance = builder.allocate('expected-distance', 'float32', rowCount);
    const validity = builder.allocate('validity', 'uint32', rowCount);
    const statusWord = (name: string) => builder.allocate(name, 'uint32', 1).view;
    builder.graph.add(
      new GPUVideoPointTracking({
        device: builder.device,
        grid: GRID,
        initialGrid: MODEL_GRID,
        frameCount: FRAME_COUNT,
        queryCount,
        maximumIterations,
        video: builder.upload('video', 'float32', inputs.video).view,
        queries: queries.view,
        weights: uploadIllustrativeWeights(builder),
        output: {
          positions: positions.view,
          occlusion: occlusion.view,
          expectedDistance: expectedDistance.view,
          validity: validity.view,
          status: {
            complete: statusWord('complete'),
            iterationCount: statusWord('iteration-count'),
            iterationLimitReached: statusWord('iteration-limit-reached')
          }
        }
      })
    );

    const nodes = builder.allocate('track-nodes', 'float32x2', rowCount);
    const visibility = builder.allocate('track-visibility', 'float32', rowCount);
    const edges = new Uint32Array(2 * queryCount * (FRAME_COUNT - 1));
    for (let query = 0; query < queryCount; query++) {
      for (let frame = 0; frame < FRAME_COUNT - 1; frame++) {
        const row = query * FRAME_COUNT + frame;
        edges.set([row, row + 1], 2 * (query * (FRAME_COUNT - 1) + frame));
      }
    }
    builder.graph.add({
      getCommandNodes: graph => [
        createWGSLKernelNode(graph, {
          id: 'draw-video-tracks',
          operation: 'draw-video-tracks',
          bindings: [
            {name: 'positions', view: positions.view, type: 'f32', access: 'read'},
            {name: 'occlusion', view: occlusion.view, type: 'f32', access: 'read'},
            {name: 'distanceLogits', view: expectedDistance.view, type: 'f32', access: 'read'},
            {name: 'validity', view: validity.view, type: 'u32', access: 'read'},
            {name: 'nodes', view: nodes.view, type: 'f32', access: 'read_write'},
            {name: 'visibility', view: visibility.view, type: 'f32', access: 'read_write'}
          ],
          invocationCount: rowCount,
          body: `let x = positions[positionsOffset + index * 2u];
  let y = positions[positionsOffset + index * 2u + 1u];
  let frame = f32(index % ${FRAME_COUNT}u);
  let inFrame = validity[validityOffset + index] == 1u && x >= 0.0 && x < ${GRID.width}.0 && y >= 0.0 && y < ${GRID.height}.0;
  // WGSL rejects NaN in constant expressions.
  var missingBits = 0x7fc00000u;
  let missing = bitcast<f32>(missingBits);
  nodes[nodesOffset + index * 2u] = select(missing, (frame * ${GRID.width}.0 + x) * ${inputs.worldWidth.toFixed(8)} / ${COLUMNS}.0, inFrame);
  nodes[nodesOffset + index * 2u + 1u] = select(missing, 1.0 - y / ${GRID.height}.0, inFrame);
  visibility[visibilityOffset + index] = 1.0 / (1.0 + exp(occlusion[occlusionOffset + index])) / (1.0 + exp(distanceLogits[distanceLogitsOffset + index]));`
        })
      ]
    });
    return {
      outputs: {
        strip: builder.upload('frame-strip', 'float32x3', inputs.strip),
        nodes,
        edges: builder.upload('track-edges', 'uint32x2', edges),
        visibility
      },
      update: () => queries.write(inputs.queries.subarray(0, queryCount * 3))
    };
  },
  interaction: {
    kind: 'place',
    hint: 'place a query',
    rest: REST,
    resolve(pointer, {inputs, world}) {
      const column = Math.min(COLUMNS - 1, Math.floor(pointer.unitX * COLUMNS));
      const row = Math.min(GRID.height - 1, Math.floor(pointer.unitY * GRID.height));
      const frame = Math.floor(column / GRID.width);
      const x = (column % GRID.width) + 0.5;
      const y = row + 0.5;
      const rerun =
        frame !== inputs.queries[0] || y !== inputs.queries[1] || x !== inputs.queries[2];
      if (rerun) inputs.queries.set([frame, y, x]);
      return {
        rerun,
        glyphs: [
          {shape: 'crosshair', at: [((column + 0.5) / COLUMNS) * world.width, 1 - y / GRID.height]}
        ],
        readout: `Query frame ${frame} · ${x}, ${y} px`
      };
    }
  },
  draw: ({outputs}) => [
    {
      layer: 'image',
      context: true,
      colors: outputs.strip,
      columns: COLUMNS,
      rows: GRID.height,
      smoothing: true
    },
    {
      layer: 'segments',
      nodes: outputs.nodes,
      edges: outputs.edges,
      radius: 4,
      color: [0.97, 0.89, 0.57, 0.92]
    },
    {
      layer: 'dots',
      positions: outputs.nodes,
      values: outputs.visibility,
      range: [0, 0.5],
      radius: 4
    }
  ]
});
