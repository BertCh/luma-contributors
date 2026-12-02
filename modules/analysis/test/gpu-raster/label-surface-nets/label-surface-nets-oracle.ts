// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

type Point = [number, number, number];
type Pair = [number, number];
type Grid = {nx: number; ny: number; nz: number};
type Volume = {grid: Grid; labels: Uint32Array; validity?: Uint32Array};
type Quad = {cells: [number, number, number, number]; axis: number; direction: number; pair: Pair};

export function sampleLabelVolume(
  grid: Grid,
  getLabel: (x: number, y: number, z: number) => number
): Volume {
  const {nx, ny, nz} = grid;
  return {
    grid,
    labels: Uint32Array.from({length: nx * ny * nz}, (_, index) =>
      getLabel(index % nx, Math.floor(index / nx) % ny, Math.floor(index / (nx * ny)))
    )
  };
}

export function makeLabelBall() {
  return sampleLabelVolume({nx: 7, ny: 7, nz: 7}, (x, y, z) =>
    (x - 3) ** 2 + (y - 3) ** 2 + (z - 3) ** 2 <= 4 ? 7 : 0
  );
}

export function makeLabelJunction() {
  return sampleLabelVolume({nx: 5, ny: 4, nz: 4}, (x, y, z) => {
    if (x === 0 || x === 4 || y === 0 || y === 3 || z === 0 || z === 3) {
      return 0;
    }
    return x === 1 ? 0xfffffffe : 7;
  });
}

export function makeLabelClampCase() {
  return sampleLabelVolume({nx: 3, ny: 2, nz: 2}, (x, y, z) =>
    x === 2 || (x === 1 && y === 0 && z === 0) ? 1 : 0
  );
}

export function makeMaskedLabelPlane() {
  const grid = {nx: 2, ny: 4, nz: 4};
  const volume = sampleLabelVolume(grid, x => x);
  const validity = sampleLabelVolume(grid, (_x, y, z) =>
    Number(!((y === 2 && z === 0) || (y === 3 && z === 1)))
  ).labels;
  return {...volume, validity};
}

export function makeLabelCheckerboardFace() {
  return sampleLabelVolume({nx: 4, ny: 4, nz: 4}, (x, y, z) =>
    x === 1 && y === z && (y === 1 || y === 2) ? 7 : 0
  );
}

export function makeLabelScanCarryCase(includeEarlyComponent = false) {
  return sampleLabelVolume({nx: 5, ny: 5, nz: 21}, (x, y, z) =>
    x === 2 && y === 2 && (z === 18 || (includeEarlyComponent && z === 2)) ? 7 : 0
  );
}

/**
 * Enumerate primal sample edges once. Accumulate their midpoints into eligible incident cells.
 * Collect quads and face adjacency from those same incident-cell sets. The shader instead
 * evaluates cell-local edge and face masks and publishes directly into scanned rows.
 */
export function traceLabelSurfaceNets(volume: Volume, maximumIterations = 0) {
  const {
    labels,
    validity,
    grid: {nx, ny, nz}
  } = volume;
  const cellShape: Point = [nx - 1, ny - 1, nz - 1];
  const cellCount = cellShape[0] * cellShape[1] * cellShape[2];
  const cellRow = ([x, y, z]: Point) => x + cellShape[0] * (y + cellShape[1] * z);
  const sampleRow = ([x, y, z]: Point) => x + nx * (y + ny * z);
  const sampleLabel = (sample: Point) => labels[sampleRow(sample)];
  const samplePresent = (sample: Point) => {
    const row = sampleRow(sample);
    return labels[row] !== 0xffffffff && (validity?.[row] ?? 1) !== 0;
  };
  const cells = Array.from({length: cellCount}, (_, index) => {
    const lower: Point = [
      index % cellShape[0],
      Math.floor(index / cellShape[0]) % cellShape[1],
      Math.floor(index / (cellShape[0] * cellShape[1]))
    ];
    const eligible = [0, 1].every(depth =>
      [0, 1].every(row =>
        [0, 1].every(column => samplePresent([lower[0] + column, lower[1] + row, lower[2] + depth]))
      )
    );
    return {lower, eligible, crossings: [] as Point[], neighbors: new Set<number>()};
  });
  const sampleShape = [nx, ny, nz];
  // Counterclockwise around each positive sample axis, starting with the highest cell row.
  const incidentOffsets: [Point, Point, Point, Point][] = [
    [
      [0, 0, 0],
      [0, -1, 0],
      [0, -1, -1],
      [0, 0, -1]
    ],
    [
      [0, 0, 0],
      [0, 0, -1],
      [-1, 0, -1],
      [-1, 0, 0]
    ],
    [
      [0, 0, 0],
      [-1, 0, 0],
      [-1, -1, 0],
      [0, -1, 0]
    ]
  ];
  const quads: Quad[] = [];
  for (let z = 0; z < nz; z++) {
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const sample: Point = [x, y, z];
        if (!samplePresent(sample)) continue;
        const lowEndpointLabel = sampleLabel(sample);
        for (const [axis, offsets] of incidentOffsets.entries()) {
          if (sample[axis] + 1 >= sampleShape[axis]) continue;
          const otherSample: Point = [...sample];
          otherSample[axis]++;
          if (!samplePresent(otherSample)) continue;
          const highEndpointLabel = sampleLabel(otherSample);
          if (lowEndpointLabel === highEndpointLabel) continue;
          const midpoint: Point = [...sample];
          midpoint[axis] += 0.5;
          const incident = offsets.map(([column, row, layer]) => {
            const candidate: Point = [x + column, y + row, z + layer];
            if (
              candidate.some((value, coordinate) => value < 0 || value >= cellShape[coordinate])
            ) {
              return -1;
            }
            const index = cellRow(candidate);
            return cells[index].eligible ? index : -1;
          });
          for (const [corner, incidentCell] of incident.entries()) {
            if (incidentCell < 0) continue;
            cells[incidentCell].crossings.push(midpoint);
            const neighbor = incident[(corner + 1) % 4];
            if (neighbor >= 0) {
              cells[incidentCell].neighbors.add(neighbor);
              cells[neighbor].neighbors.add(incidentCell);
            }
          }
          const [owner, first, diagonal, last] = incident;
          if (incident.every(index => index >= 0)) {
            const forward = lowEndpointLabel < highEndpointLabel;
            quads.push({
              cells: forward ? [owner, first, diagonal, last] : [owner, last, diagonal, first],
              axis,
              direction: forward ? 1 : -1,
              pair: [
                Math.min(lowEndpointLabel, highEndpointLabel),
                Math.max(lowEndpointLabel, highEndpointLabel)
              ]
            });
          }
        }
      }
    }
  }
  const vertexCellRows: number[] = [];
  const vertexByCell = new Map<number, number>();
  let positions: Point[] = [];
  for (const [row, cell] of cells.entries()) {
    if (!cell.crossings.length) continue;
    vertexByCell.set(row, positions.length);
    vertexCellRows.push(row);
    positions.push(
      [0, 1, 2].map(axis =>
        Math.fround(
          cell.crossings.reduce((sum, midpoint) => sum + midpoint[axis], 0) / cell.crossings.length
        )
      ) as Point
    );
  }
  const triangles: Point[] = [];
  const labelPairs: Pair[] = [];
  const sourceCellRows: number[] = [];
  quads.sort((left, right) => left.cells[0] - right.cells[0] || left.axis - right.axis);
  for (const {
    cells: [owner, first, diagonal, last],
    pair
  } of quads) {
    triangles.push(
      [vertexByCell.get(owner)!, vertexByCell.get(first)!, vertexByCell.get(diagonal)!],
      [vertexByCell.get(owner)!, vertexByCell.get(diagonal)!, vertexByCell.get(last)!]
    );
    labelPairs.push(pair, pair);
    sourceCellRows.push(owner, owner);
  }

  let iterationCount = 0;
  let converged = maximumIterations > 0 && positions.length === 0;
  while (!converged && iterationCount < maximumIterations) {
    const proposed = positions.map((position, vertex): Point => {
      const cell = cells[vertexCellRows[vertex]];
      const neighbors = Array.from(cell.neighbors, row => positions[vertexByCell.get(row)!]);
      if (!neighbors.length) return position;
      return position.map((coordinate, axis) => {
        const mean =
          neighbors.reduce((sum, neighbor) => sum + neighbor[axis], 0) / neighbors.length;
        return Math.fround(
          Math.max(cell.lower[axis], Math.min(cell.lower[axis] + 1, (coordinate + mean) / 2))
        );
      }) as Point;
    });
    const rejected = new Set<number>();
    for (const [face, triangle] of triangles.entries()) {
      const {axis, direction} = quads[Math.floor(face / 2)];
      const firstAxis = (axis + 1) % 3;
      const secondAxis = (axis + 2) % 3;
      // Enumerate each mixed configuration once per face and reject the moves it contains.
      for (let moved = 1; moved < 8; moved++) {
        const [first, second, third] = triangle.map((vertex, corner) =>
          moved & (1 << corner) ? proposed[vertex] : positions[vertex]
        );
        const normal =
          (second[firstAxis] - first[firstAxis]) * (third[secondAxis] - first[secondAxis]) -
          (second[secondAxis] - first[secondAxis]) * (third[firstAxis] - first[firstAxis]);
        if (normal * direction < 0) {
          for (const [corner, vertex] of triangle.entries()) {
            if (moved & (1 << corner)) rejected.add(vertex);
          }
        }
      }
    }
    const next = proposed.map((position, vertex) =>
      rejected.has(vertex) ? positions[vertex] : position
    );
    converged = next.every((position, vertex) =>
      position.every((coordinate, axis) => coordinate === positions[vertex][axis])
    );
    positions = next;
    iterationCount++;
  }
  return {
    positions,
    triangles,
    labelPairs,
    sourceCellRows,
    vertexCellRows,
    iterationCount,
    converged: Number(converged),
    iterationLimitReached: Number(maximumIterations > 0 && !converged)
  };
}

/** Exact incidence, signed orientation balance and Euler characteristic for labelled triangles. */
export function getLabelPairTopology(triangles: readonly Point[], labelPairs: readonly Pair[]) {
  const topology = new Map<
    string,
    {
      vertices: Set<number>;
      edges: Map<string, {count: number; direction: number}>;
      faceCount: number;
      euler: number;
    }
  >();
  for (const [face, triangle] of triangles.entries()) {
    const key = labelPairs[face].join(',');
    let entry = topology.get(key);
    if (!entry) {
      entry = {vertices: new Set(), edges: new Map(), faceCount: 0, euler: 0};
      topology.set(key, entry);
    }
    entry.faceCount++;
    for (const [corner, vertex] of triangle.entries()) {
      entry.vertices.add(vertex);
      const next = triangle[(corner + 1) % 3];
      const edgeKey = [Math.min(vertex, next), Math.max(vertex, next)].join(',');
      const edge = entry.edges.get(edgeKey) ?? {count: 0, direction: 0};
      edge.count++;
      edge.direction += vertex < next ? 1 : -1;
      entry.edges.set(edgeKey, edge);
    }
  }
  for (const result of topology.values()) {
    result.euler = result.vertices.size - result.edges.size + result.faceCount;
  }
  return topology;
}
