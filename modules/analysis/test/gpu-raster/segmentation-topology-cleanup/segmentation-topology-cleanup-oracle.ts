// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING = 0xffffffff;

type Adjacency = {name: string; firstClass: number; secondClass: number};

export type CleanupOracleInput = {
  width: number;
  height: number;
  probabilities: readonly number[];
  validity?: readonly number[];
  noDataValue?: number;
  classes: readonly number[];
  instances: readonly number[];
  instanceCount: number;
  rules?: readonly Adjacency[];
  probabilityThreshold?: number;
  persistenceThreshold?: number;
};

type Neighbors = (cell: number) => Iterable<number>;

function flood(start: number, neighbors: Neighbors, include: (cell: number) => boolean): number[] {
  const visited = new Set([start]);
  const queue = [start];
  for (const cell of queue) {
    for (const neighbor of neighbors(cell)) {
      if (!visited.has(neighbor) && include(neighbor)) {
        visited.add(neighbor);
        queue.push(neighbor);
      }
    }
  }
  return queue;
}

function getComponents(
  cellCount: number,
  neighbors: Neighbors,
  include: (cell: number) => boolean,
  sameComponent = (_first: number, _second: number) => true
): number[][] {
  const seen = new Set<number>();
  const components: number[][] = [];
  for (let cell = 0; cell < cellCount; cell++) {
    if (seen.has(cell) || !include(cell)) continue;
    const component = flood(
      cell,
      neighbors,
      neighbor => include(neighbor) && sameComponent(cell, neighbor)
    );
    for (const member of component) seen.add(member);
    components.push(component);
  }
  return components;
}

/**
 * Zero-dimensional persistence by threshold connectivity. Starting at a component's elder,
 * raise the filtration level until a flood finds an older vertex. This computes the same
 * interval endpoints as GUDHI-style H0 with vertex activation and max-endpoint edge values.
 * It uses neither a union-find merge schedule nor GPU pair scattering.
 */
function getLifetime(
  component: readonly number[],
  costs: readonly number[],
  neighbors: Neighbors
): number {
  const compare = (first: number, second: number) => costs[first] - costs[second] || first - second;
  const birth = [...component].sort(compare)[0];
  const levels = [
    ...new Set(costs.filter(value => Number.isFinite(value) && value >= costs[birth]))
  ];
  levels.sort((first, second) => first - second);
  for (const level of levels) {
    const connected = flood(birth, neighbors, cell => costs[cell] <= level);
    if (connected.some(cell => compare(cell, birth) < 0)) {
      return Math.fround(level - costs[birth]);
    }
  }
  return Infinity;
}

function getLevelBelowCut(cut: number): number {
  const minimumNormal = 2 ** -126;
  if (cut === 0) return -minimumNormal;
  if (cut === minimumNormal) return 0;
  const sample = new Float32Array([cut]);
  new Uint32Array(sample.buffer)[0] -= 1;
  return sample[0];
}

/** Small-mask oracle using flood fills and a single virtual exterior vertex. */
export function computeTopologyCleanupOracle(input: CleanupOracleInput) {
  const {width, height, instanceCount} = input;
  const cellCount = width * height;
  const samples = input.probabilities.map(Math.fround);
  const probabilityThreshold = Math.fround(input.probabilityThreshold ?? 0.5);
  const persistenceThreshold = Math.fround(input.persistenceThreshold ?? 0);
  const noData = Math.fround(input.noDataValue ?? NaN);
  const isProbability = (value: number) => value === 0 || (value >= 2 ** -126 && value <= 1);
  const usable = isProbability(probabilityThreshold) && isProbability(persistenceThreshold);
  const validity = samples.map((value, cell) =>
    Number(
      usable &&
        (input.validity?.[cell] ?? 1) !== 0 &&
        isProbability(value) &&
        value !== noData &&
        (value < probabilityThreshold ||
          (input.classes[cell] > 0 &&
            input.classes[cell] < MISSING &&
            input.instances[cell] > 0 &&
            input.instances[cell] <= instanceCount))
    )
  );
  const inside = samples.map(
    (value, cell) => validity[cell] !== 0 && value >= probabilityThreshold
  );

  function* adjacent(cell: number, diagonal: boolean) {
    const column = cell % width;
    const row = Math.floor(cell / width);
    for (let rowDelta = -1; rowDelta <= 1; rowDelta++) {
      for (let columnDelta = -1; columnDelta <= 1; columnDelta++) {
        const distance = Math.abs(rowDelta) + Math.abs(columnDelta);
        if (distance === 0 || (!diagonal && distance === 2)) continue;
        const nextColumn = column + columnDelta;
        const nextRow = row + rowDelta;
        if (nextColumn >= 0 && nextColumn < width && nextRow >= 0 && nextRow < height) {
          yield nextRow * width + nextColumn;
        }
      }
    }
  }
  const fourNeighbors = (cell: number) => adjacent(cell, false);
  const exterior = cellCount;
  const border = samples
    .map((_, cell) => cell)
    .filter(cell => {
      const column = cell % width;
      const row = Math.floor(cell / width);
      return column === 0 || column === width - 1 || row === 0 || row === height - 1;
    });
  const borderSet = new Set(border);
  function* withExterior(cell: number) {
    if (cell === exterior) {
      yield* border;
    } else {
      yield* adjacent(cell, true);
      if (borderSet.has(cell)) yield exterior;
    }
  }

  const owners = new Array<number>(cellCount).fill(MISSING);
  const foregroundCosts = samples.map((value, cell) => (validity[cell] ? -value : Infinity));
  for (const component of getComponents(cellCount, fourNeighbors, cell => inside[cell])) {
    if (getLifetime(component, foregroundCosts, fourNeighbors) >= persistenceThreshold) {
      for (const cell of component) owners[cell] = cell;
    }
  }

  const classes = owners.map((owner, cell) =>
    validity[cell] === 0 ? MISSING : owner === MISSING ? 0 : input.classes[owner]
  );
  const instanceIds = owners.map((owner, cell) =>
    validity[cell] === 0 ? MISSING : owner === MISSING ? 0 : input.instances[owner]
  );
  const removed = new Set<number>();
  for (let first = 0; first < cellCount; first++) {
    if (owners[first] === MISSING) continue;
    for (const second of fourNeighbors(first)) {
      if (second <= first || owners[second] === MISSING) continue;
      const forbidden = (input.rules ?? []).some(
        ({firstClass, secondClass}) =>
          (firstClass === classes[first] && secondClass === classes[second]) ||
          (secondClass === classes[first] && firstClass === classes[second])
      );
      if (forbidden) removed.add(samples[first] < samples[second] ? first : second);
    }
  }
  for (const cell of removed) classes[cell] = instanceIds[cell] = 0;

  const pieces = getComponents(
    cellCount,
    fourNeighbors,
    cell => instanceIds[cell] > 0 && instanceIds[cell] !== MISSING,
    (first, second) => instanceIds[first] === instanceIds[second]
  );
  const best = new Map<number, number[]>();
  for (const piece of pieces) {
    const instance = instanceIds[piece[0]];
    if (piece.length > (best.get(instance)?.length ?? 0)) best.set(instance, piece);
  }
  for (const piece of pieces) {
    if (piece !== best.get(instanceIds[piece[0]])) {
      for (const cell of piece) classes[cell] = instanceIds[cell] = 0;
    }
  }

  const demotedLevel = usable ? getLevelBelowCut(probabilityThreshold) : 0;
  const backgroundCosts = [
    ...samples.map((value, cell) => {
      if (!validity[cell]) return Infinity;
      return classes[cell] === 0 && value >= probabilityThreshold ? demotedLevel : value;
    }),
    -1
  ];
  const background = getComponents(
    cellCount + 1,
    withExterior,
    cell => cell === exterior || classes[cell] === 0
  );
  const fillable = new Set<number>();
  for (const component of background) {
    if (
      component.includes(exterior) ||
      component.some(cell => [...adjacent(cell, true)].some(neighbor => validity[neighbor] === 0))
    )
      continue;
    if (getLifetime(component, backgroundCosts, withExterior) < persistenceThreshold) {
      for (const cell of component) fillable.add(cell);
    }
  }

  const survivingClasses = [...classes];
  const survivingInstances = [...instanceIds];
  let complete = usable;
  for (const piece of getComponents(cellCount, fourNeighbors, cell => fillable.has(cell))) {
    const contacts = new Set(
      piece
        .flatMap(cell => [...fourNeighbors(cell)])
        .filter(cell => survivingClasses[cell] !== 0 && survivingClasses[cell] !== MISSING)
    );
    const donor = [...contacts]
      .sort((first, second) => first - second)
      .find(cell =>
        [...contacts].every(
          contact =>
            !(input.rules ?? []).some(
              ({firstClass, secondClass}) =>
                (firstClass === survivingClasses[cell] &&
                  secondClass === survivingClasses[contact]) ||
                (secondClass === survivingClasses[cell] && firstClass === survivingClasses[contact])
            )
        )
      );
    if (donor === undefined) {
      complete = false;
      continue;
    }
    for (const cell of piece) {
      classes[cell] = survivingClasses[donor];
      instanceIds[cell] = survivingInstances[donor];
    }
  }
  return {classes, instanceIds, validity, complete};
}
