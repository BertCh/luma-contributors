// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Clockwise from east. Most fixtures use 3-by-4 cells with exact D8 step lengths.
const MOVES = [
  [1, 0],
  [1, 1],
  [0, 1],
  [-1, 1],
  [-1, 0],
  [-1, -1],
  [0, -1],
  [1, -1]
] as const;
const NO_LINK = 0xffffffff;

export type RepairSurface = {
  width: number;
  height: number;
  friction: Float32Array;
  validity: Uint32Array;
  source: number;
  sources?: readonly {cell: number; cost: number}[];
  cellSize?: readonly [number, number];
};

export type RepairFixture = {
  name: string;
  before: RepairSurface;
  after: RepairSurface;
  bounds: Uint32Array;
};

/** Full Dijkstra followed by an independent breadth-first traversal of equal-cost tight edges. */
export function solveRepairSurface(surface: RepairSurface): {
  costs: number[];
  backLinks: number[];
} {
  const {width, height, friction, validity, source, cellSize = [3, 4]} = surface;
  const cellCount = width * height;
  const costs = new Array<number>(cellCount).fill(Infinity);
  const backLinks = new Array<number>(cellCount).fill(NO_LINK);
  const visited = new Uint8Array(cellCount);
  const passable = (cell: number) =>
    validity[cell] !== 0 && Number.isFinite(friction[cell]) && friction[cell] >= 0;
  const neighbors = Array.from({length: cellCount}, (_, cell) =>
    MOVES.flatMap(([columnOffset, rowOffset], direction) => {
      const column = (cell % width) + columnOffset;
      const row = Math.floor(cell / width) + rowOffset;
      if (column < 0 || column >= width || row < 0 || row >= height) return [];
      const neighbor = row * width + column;
      const length = Math.hypot(columnOffset * cellSize[0], rowOffset * cellSize[1]);
      return passable(neighbor)
        ? [
            {
              cell: neighbor,
              direction,
              weight: (length * (friction[cell] + friction[neighbor])) / 2
            }
          ]
        : [];
    })
  );
  const seedCosts = new Float64Array(cellCount).fill(Infinity);
  for (const {cell, cost} of surface.sources ?? [{cell: source, cost: 0}]) {
    if (passable(cell)) seedCosts[cell] = costs[cell] = Math.min(costs[cell], cost);
  }
  for (;;) {
    let next = -1;
    let best = Infinity;
    for (const [cell, cost] of costs.entries()) {
      if (!visited[cell] && cost < best) {
        next = cell;
        best = cost;
      }
    }
    if (next < 0) break;
    visited[next] = 1;
    for (const {cell, weight} of neighbors[next])
      costs[cell] = Math.min(costs[cell], best + weight);
  }

  const levels = new Int32Array(cellCount).fill(-1);
  const frontier: number[] = [];
  for (const [cell, cost] of costs.entries()) {
    if (cost === Infinity) continue;
    const strict = neighbors[cell].find(
      neighbor => costs[neighbor.cell] < cost && costs[neighbor.cell] + neighbor.weight === cost
    );
    if (strict || seedCosts[cell] === cost) {
      levels[cell] = 0;
      frontier.push(cell);
      backLinks[cell] = strict ? 1 << strict.direction : 0;
    }
  }
  for (let cursor = 0; cursor < frontier.length; cursor++) {
    const cell = frontier[cursor];
    for (const neighbor of neighbors[cell]) {
      if (
        levels[neighbor.cell] < 0 &&
        neighbor.weight === 0 &&
        costs[neighbor.cell] === costs[cell]
      ) {
        levels[neighbor.cell] = levels[cell] + 1;
        frontier.push(neighbor.cell);
      }
    }
  }
  for (const [cell, level] of levels.entries()) {
    if (level <= 0) continue;
    const parent = neighbors[cell].find(
      neighbor =>
        levels[neighbor.cell] === level - 1 &&
        neighbor.weight === 0 &&
        costs[neighbor.cell] === costs[cell]
    );
    if (parent) backLinks[cell] = 1 << parent.direction;
  }
  return {costs, backLinks};
}

function createSurface(width: number, height: number, source: number, friction = 1): RepairSurface {
  return {
    width,
    height,
    source,
    friction: new Float32Array(width * height).fill(friction),
    validity: new Uint32Array(width * height).fill(1)
  };
}

export function createRepairFixtures(): RepairFixture[] {
  const gateOpen = createSurface(35, 1, 0);
  const gateClosed = {...gateOpen, validity: gateOpen.validity.slice()};
  gateClosed.validity[16] = 0;
  const direct = createSurface(5, 3, 5);
  const blocked = {...direct, validity: direct.validity.slice()};
  blocked.validity[7] = 0;
  const expensive = {...direct, friction: direct.friction.slice()};
  expensive.friction[7] = 17;
  const plateau = createSurface(7, 1, 0, 0);
  const isolated = {...plateau, validity: plateau.validity.slice()};
  isolated.validity[3] = 0;
  const widePlateau = createSurface(35, 1, 0, 0);
  const splitPlateau = {...widePlateau, validity: widePlateau.validity.slice()};
  splitPlateau.validity[16] = 0;
  const rightSource = createSurface(35, 1, 34);
  const twoIncreases = {...rightSource, friction: rightSource.friction.slice()};
  twoIncreases.friction[15] = 3;
  twoIncreases.friction[16] = 5;
  return [
    {
      name: 'opening a gate at a tile boundary',
      before: gateClosed,
      after: gateOpen,
      bounds: Uint32Array.of(16, 0, 1, 1)
    },
    {
      name: 'blocking a corridor with two equal detours',
      before: direct,
      after: blocked,
      bounds: Uint32Array.of(2, 1, 1, 1)
    },
    {
      name: 'raising friction on a passable corridor cell',
      before: direct,
      after: expensive,
      bounds: Uint32Array.of(2, 1, 1, 1)
    },
    {
      name: 'isolating a zero-cost component',
      before: plateau,
      after: isolated,
      bounds: Uint32Array.of(3, 0, 1, 1)
    },
    {
      name: 'lowering friction where the old detour was still reachable',
      before: expensive,
      after: direct,
      bounds: Uint32Array.of(2, 1, 1, 1)
    },
    {
      name: 'invalidating a zero-cost plateau across a tile boundary',
      before: widePlateau,
      after: splitPlateau,
      bounds: Uint32Array.of(16, 0, 1, 1)
    },
    {
      name: 'raising friction at both cells of a non-square rectangle',
      before: rightSource,
      after: twoIncreases,
      bounds: Uint32Array.of(15, 0, 2, 1)
    }
  ];
}

/** After each edit the west candidate is one float32 word above the surviving right seed. */
export function createLegacyPredecessorFixtures(): (RepairFixture & {seedCosts: number[]})[] {
  return [
    {name: 'unit friction', leftFriction: 1, rightFriction: 1, seedCosts: [0, 1 - 2 ** -24]},
    {name: 'friction [2, 0]', leftFriction: 2, rightFriction: 0, seedCosts: [1, 2 - 2 ** -23]}
  ].map(({name, leftFriction, rightFriction, seedCosts}) => {
    const before: RepairSurface = {
      ...createSurface(2, 1, 0, 2),
      cellSize: [1, 1],
      friction: Float32Array.of(leftFriction, 2),
      sources: seedCosts.map((cost, cell) => ({cell, cost}))
    };
    return {
      name,
      before,
      after: {...before, friction: Float32Array.of(leftFriction, rightFriction)},
      bounds: Uint32Array.of(1, 0, 1, 1),
      seedCosts
    };
  });
}

export function createRoundedPlateauFixture(): RepairFixture {
  const epsilon = 2 ** -25;
  const before = {
    ...createSurface(7, 1, 0, epsilon),
    friction: Float32Array.of(1, 1, epsilon, epsilon, epsilon, epsilon, epsilon)
  };
  const after = {...before, validity: before.validity.slice()};
  after.validity[5] = 0;
  return {
    name: 'cutting a rounded equal-cost plateau',
    before,
    after,
    bounds: Uint32Array.of(5, 0, 1, 1)
  };
}

export function createSuccessiveRepairFixtures(): [RepairFixture, RepairFixture] {
  const open = createSurface(81, 1, 0);
  const initiallyClosed = {...open, validity: open.validity.slice()};
  initiallyClosed.validity[16] = 0;
  const finallyClosed = {...open, validity: open.validity.slice()};
  finallyClosed.validity[64] = 0;
  return [
    {
      name: 'opening the first gate',
      before: initiallyClosed,
      after: open,
      bounds: Uint32Array.of(16, 0, 1, 1)
    },
    {
      name: 'closing the second gate',
      before: open,
      after: finallyClosed,
      bounds: Uint32Array.of(64, 0, 1, 1)
    }
  ];
}

/** A one-tile serpent reaches beyond one 32-step inner pass, even with diagonal shortcuts. */
export function createInvalidationBudgetFixture(): RepairFixture {
  const before = createSurface(16, 16, 0);
  for (let row = 1; row < 16; row += 2) {
    for (let column = 0; column < 16; column++) {
      if (row === 15 || column !== (row % 4 === 1 ? 15 : 0)) {
        before.validity[row * 16 + column] = 0;
      }
    }
  }
  const after = {...before, validity: before.validity.slice()};
  after.validity[0] = 0;
  return {name: 'blocking the only source', before, after, bounds: Uint32Array.of(0, 0, 1, 1)};
}
