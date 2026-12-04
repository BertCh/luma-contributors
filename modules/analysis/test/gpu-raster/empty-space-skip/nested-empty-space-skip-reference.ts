// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {tracePlainGridDDA, type GridRay} from './empty-space-skip-oracle';

const MISSING = 0xffffffff;
const ENDPOINT_LIMIT = 4_194_304;
const DIMENSIONS = [13, 11, 9] as const;

type Cell = readonly [number, number, number];
type Hit = [
  cellIndex: number,
  iterationCount: number,
  complete: number,
  iterationLimitReached: number
];

export function traceNestedSkipDenseReference(
  occupied: Uint32Array,
  known: Uint32Array,
  ray: GridRay
): Hit {
  if (ray.some(point => point.some(coordinate => Math.abs(coordinate) > ENDPOINT_LIMIT))) {
    return [MISSING, 0, 0, 0];
  }
  // An unknown cell acts as a stopping surface but cannot certify an occupied first hit.
  // The plain DDA oracle sorts all fine-grid face events and never reads brick records.
  const blockers = occupied.map((value, index) => (known[index] === 0 ? 1 : value));
  const hit = tracePlainGridDDA(DIMENSIONS, blockers, ray);
  return hit.cellIndex !== MISSING && known[hit.cellIndex] === 0
    ? [MISSING, hit.iterationCount, 0, 0]
    : [hit.cellIndex, hit.iterationCount, 1, 0];
}

export function createNestedSkipScene() {
  const [width, height, depth] = DIMENSIONS;
  const indexOf = ([x, y, z]: Cell) => x + width * (y + height * z);
  const occupied = new Uint32Array(width * height * depth);
  const known = new Uint32Array(occupied.length).fill(1);
  const occupiedCells: Cell[] = [
    [11, 1, 1],
    [12, 1, 1],
    [8, 2, 1],
    [8, 8, 8],
    [12, 10, 8],
    [12, 4, 0],
    [12, 4, 4]
  ];
  for (const cell of occupiedCells) occupied[indexOf(cell)] = 1;

  // Four branch octets. Unspecified children are explicitly certified empty.
  const bricks = new Uint32Array(2 * 33);
  for (let row = 0; row < 33; row++) bricks[2 * row] = 1;
  bricks.set([2, 1], 2 * 0);
  bricks.set([2, 9], 2 * 2);
  bricks.set([2, 17], 2 * 16);
  bricks.set([2, 25], 2 * 17);
  bricks.set([3, 8], 2 * 8); // [8, 8, 8], clipped to 5 by 3 by 1.
  bricks.set([3, 2], 2 * 9); // [8, 0, 0], 4 by 4 by 4.
  bricks.set([3, 6], 2 * 10); // [12, 0, 0], clipped to 1 by 4 by 4.
  bricks.set([3, 7], 2 * 12); // [12, 4, 0], clipped to 1 by 4 by 4.
  bricks.set([3, 9], 2 * 25); // [12, 4, 4], a single cell at the fourth descent.

  // Code 1 fills all cells. Place code 2 at independently counted local slots.
  const brickCells = new Uint32Array(10).fill(0x5555_5555);
  const setCell = (words: Uint32Array, word: number, slot: number, state: number) => {
    const shift = 2 * slot;
    words[word] = (words[word] & ~(3 << shift)) | (state << shift);
  };
  setCell(brickCells, 3, 7, 2); // Local index 23 of [8, 0, 0].
  setCell(brickCells, 3, 8, 2); // Local index 24 of [8, 0, 0].
  setCell(brickCells, 6, 5, 2);
  setCell(brickCells, 7, 0, 2);
  setCell(brickCells, 8, 0, 2);
  setCell(brickCells, 8, 14, 2);
  setCell(brickCells, 9, 0, 2);

  const partialBricks = bricks.slice();
  partialBricks[2 * 3] = 0; // Off the positive corner ray, touches that ray at one point.
  partialBricks[2 * 11] = 0;
  const partialBrickCells = brickCells.slice();
  setCell(partialBrickCells, 3, 5, 0); // A hole at [9, 1, 1] before two hits.
  const partialKnown = known.slice();
  for (let z = 0; z < 8; z++) {
    for (let y = 8; y < height; y++) {
      for (let x = 0; x < 8; x++) partialKnown[indexOf([x, y, z])] = 0;
    }
  }
  for (let z = 0; z < 4; z++) {
    for (let y = 4; y < 8; y++) {
      for (let x = 8; x < 12; x++) partialKnown[indexOf([x, y, z])] = 0;
    }
  }
  partialKnown[indexOf([9, 1, 1])] = 0;

  const rays: readonly GridRay[] = [
    [
      [0, 384, 384],
      [3328, 384, 384]
    ], // Empty-root-child jump, then a hit in the first dense brick.
    [
      [3328, 384, 384],
      [0, 384, 384]
    ], // Hits the clipped neighbor before any unknown cells.
    [
      [-128, -128, -128],
      [2304, 2304, 2304]
    ], // Enters through the grid and brick corners.
    [
      [-128, -128, -128],
      [2048, 2048, 2048]
    ], // Ends at the occupied brick corner.
    [
      [0, 0, 384],
      [3072, 768, 384]
    ], // Jumps to x = 8 at exactly the fine y = 2 crossing.
    [
      [0, 1152, 128],
      [3328, 1152, 128]
    ], // Becomes blocked by an unknown intermediate brick.
    [
      [2816, 768, 768],
      [3328, 1280, 1280]
    ], // Three-axis entry into a unit brick.
    [
      [3200, 2688, 2176],
      [3200, 2688, 2176]
    ], // Last atlas cell of a clipped brick.
    [
      [0, 0, 2304],
      [3328, 2816, 2304]
    ], // Stationary at the excluded upper z face.
    [
      [0, 384, 384],
      [2816, 384, 384]
    ], // Ends before the occupied x = 11 cell.
    [
      [128, 128, 128],
      [128, 128, 128]
    ], // A stationary segment in an empty brick.
    [
      [2560, 2560, 2560],
      [0, 0, 0]
    ], // Reverse through the upper z face at a voxel corner.
    [
      [2560, 2560, 1408],
      [0, 0, 1408]
    ], // Negative tie at two brick faces.
    [
      [ENDPOINT_LIMIT + 1, 128, 128],
      [0, 128, 128]
    ],
    [
      [0, 128, 128],
      [3328, 128, 128]
    ], // Empty through two densely stored bricks.
    [
      [3328, 640, 384],
      [0, 640, 384]
    ], // Negative fine-cell steps from a clipped brick.
    // At the brick corner, y crosses first. The products differ by one, so row 3
    // contains a positive-length ray interval even though the f32 times would tie.
    [
      [-63488, -63487, 128],
      [67585, 67584, 128]
    ]
  ];

  return {
    dimensions: DIMENSIONS,
    bricks,
    brickCells,
    occupied,
    known,
    partialBricks,
    partialBrickCells,
    partialKnown,
    rays
  };
}
