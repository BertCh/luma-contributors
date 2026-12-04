// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_EMPTY_SPACE_SKIP_MISSING,
  GPU_EMPTY_SPACE_SKIP_TICKS_PER_CELL,
  GPU_NESTED_EMPTY_SPACE_SKIP_BRICK_KIND as BRICK,
  GPU_NESTED_EMPTY_SPACE_SKIP_CELL_STATE as CELL,
  GPUNestedEmptySpaceSkipTraversal
} from '@luma-contributors/analysis/raster-analysis';
import {defineOperationRun} from '../../define-run';
import {chooseSticky, createPointIndex, getRasterCellCenter} from '../../pick';
import {parameters, resultColors} from './nested-empty-space-skip.parameters';

const SIDE = 16;
const DIMENSIONS = [SIDE, SIDE, 1] as const;
const RAY_STARTS = [2 * SIDE, 0, 5 * SIDE];
const RAY_ENDS = [2 * SIDE + 14, 14 * SIDE + 14, 14 * SIDE + 7];
const REST = [14.5 / SIDE, 2.5 / SIDE] as const;

function packEndpoints(cells: readonly number[]): Int32Array {
  const ticks = GPU_EMPTY_SPACE_SKIP_TICKS_PER_CELL;
  return Int32Array.from(
    cells.flatMap(cell => [
      ((cell % SIDE) + 0.5) * ticks,
      (Math.floor(cell / SIDE) + 0.5) * ticks,
      0
    ])
  );
}

function createBricks() {
  // The headless fixture's empty-brick jump, nested octet and corner crossing in a depth-1 slice.
  const bricks = new Uint32Array(17 * 2);
  const brickCells = new Uint32Array(6);
  for (let row = 0; row < 17; row++) bricks[2 * row] = BRICK.empty;
  bricks.set([BRICK.branch, 1], 0);
  bricks.set([BRICK.branch, 9], 2 * 2);
  bricks.set([BRICK.unknown, 0], 2 * 3);
  const occupancy = new Uint32Array(SIDE * SIDE).fill(CELL.empty);
  const dense = new Set<number>();
  for (let row = 8; row < SIDE; row++) occupancy.fill(CELL.unknown, row * SIDE, row * SIDE + 8);
  const blockers = [
    [11, 1],
    [11, 2],
    [10, 3],
    [13, 4],
    [13, 5],
    [13, 6],
    [13, 7],
    [10, 10],
    [11, 11],
    [12, 12]
  ];
  const occupied = new Set(blockers.map(([column, row]) => column + row * SIDE));
  for (const [record, column, row, side, offset] of [
    [9, 8, 0, 4, 0],
    [12, 12, 4, 4, 1],
    [4, 8, 8, 8, 2]
  ]) {
    bricks.set([BRICK.cells, offset], 2 * record);
    for (let localIndex = 0; localIndex < side * side; localIndex++) {
      const cell = column + (localIndex % side) + (row + Math.floor(localIndex / side)) * SIDE;
      const state = cell === 9 ? CELL.unknown : occupied.has(cell) ? CELL.occupied : CELL.empty;
      occupancy[cell] = state;
      dense.add(cell);
      brickCells[offset + Math.floor(localIndex / 16)] |= state << (2 * (localIndex % 16));
    }
  }
  return {bricks, brickCells, occupancy, dense};
}

export default defineOperationRun({
  parameters,
  rebuildOn: ['maximumIterations', 'input.brickCells'],
  caption: 'Aim the ray across synthetic bricks. Unresolved rays are marked at their target.',
  createInputs({world}) {
    const bounds = [0, 0, world.width, world.height] as const;
    const center = (cell: number) =>
      getRasterCellCenter(SIDE, SIDE, bounds, cell % SIDE, Math.floor(cell / SIDE));
    const centers = Float32Array.from(
      Array.from({length: SIDE * SIDE}, (_, cell) => center(cell)).flat()
    );
    return {...createBricks(), center, pointIndex: createPointIndex(centers), ends: [...RAY_ENDS]};
  },
  build(builder, inputs, values) {
    const bricks = builder.upload('bricks', 'uint32x2', inputs.bricks);
    const brickCells = values['input.brickCells']
      ? builder.upload('brick-cells', 'uint32', inputs.brickCells)
      : undefined;
    const submittedEnds = [...inputs.ends];
    const starts = builder.upload('starts', 'sint32', packEndpoints(RAY_STARTS));
    const ends = builder.upload('ends', 'sint32', packEndpoints(submittedEnds));
    // The run builder owns the scalar buffers. The contributor reads packed signed triples.
    const rayView = (words: typeof starts) =>
      builder.graph.createDataView(words.view.buffer, {
        format: 'sint32x3',
        length: RAY_STARTS.length
      });
    const hits = builder.allocate('hits', 'uint32x4', RAY_STARTS.length);
    builder.graph.add(
      new GPUNestedEmptySpaceSkipTraversal({
        input: {dimensions: DIMENSIONS, bricks: bricks.view, brickCells: brickCells?.view},
        rayStarts: rayView(starts),
        rayEnds: rayView(ends),
        maximumIterations: values.maximumIterations,
        output: {hits: hits.view}
      })
    );
    const occupancy = builder.upload(
      'occupancy',
      'uint32',
      inputs.occupancy.map((state, cell) =>
        !brickCells && inputs.dense.has(cell) ? CELL.unknown : state
      )
    );
    const guide = builder.upload(
      'guide',
      'float32x4',
      Float32Array.from(
        RAY_STARTS.slice(1).flatMap((cell, index) => [
          ...inputs.center(cell),
          ...inputs.center(RAY_ENDS[index + 1])
        ])
      )
    );
    return {
      outputs: {occupancy, guide, hits, submittedEnds},
      update() {
        submittedEnds[0] = inputs.ends[0];
        ends.write(packEndpoints(submittedEnds));
      }
    };
  },
  async afterRun({inputs, outputs, read, upload}) {
    const endpoints = [...outputs.submittedEnds];
    const bytes = await read(outputs.hits);
    const hits = new Uint32Array(bytes.buffer, bytes.byteOffset, endpoints.length * 4);
    const categories = new Uint32Array(endpoints.length);
    const positions = new Float32Array(2 * endpoints.length);
    for (const [index, endpoint] of endpoints.entries()) {
      const hit = hits[4 * index];
      const complete = hits[4 * index + 2];
      const budget = hits[4 * index + 3];
      categories[index] = budget ? 3 : !complete ? 2 : hit === GPU_EMPTY_SPACE_SKIP_MISSING ? 1 : 0;
      positions.set(inputs.center(categories[index] === 0 ? hit : endpoint), 2 * index);
    }
    return {
      positions: upload('result-positions', 'float32x2', positions),
      categories: upload('result-categories', 'uint32', categories)
    };
  },
  interaction: {
    kind: 'aim',
    hint: 'aim the ray',
    rest: REST,
    resolve(pointer, {inputs}) {
      const endpoint = chooseSticky(inputs.pointIndex, pointer.x, pointer.y, inputs.ends[0]);
      const rerun = endpoint !== inputs.ends[0];
      inputs.ends[0] = endpoint;
      const target = inputs.center(endpoint);
      return {
        rerun,
        glyphs: [
          {shape: 'line', from: inputs.center(RAY_STARTS[0]), to: target},
          {shape: 'crosshair', at: target}
        ],
        readout: `Target (${endpoint % SIDE}, ${Math.floor(endpoint / SIDE)})`
      };
    }
  },
  draw: ({outputs, extra, theme}) => [
    {
      layer: 'raster',
      context: true,
      values: outputs.occupancy,
      columns: SIDE,
      rows: SIDE,
      categories: [
        [...theme.muted, 0.9],
        [0, 0, 0, 0],
        [...theme.ink, 0.7]
      ]
    },
    {layer: 'lines', context: true, segments: outputs.guide, color: [...theme.ink, 0.45]},
    ...(extra
      ? [
          {
            layer: 'dots' as const,
            positions: extra.positions,
            values: extra.categories,
            categories: resultColors,
            radius: 8
          }
        ]
      : [])
  ]
});
