// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const MISSING_CLASS = 0xffffffff;

type RegionEdge = readonly [
  firstRegion: number,
  secondRegion: number,
  weight: number,
  ownerCell: number
];

export type RefinementScene = {
  width: number;
  height: number;
  seedSpacing: number;
  classCount: number;
  features: Float32Array;
  validity: Uint32Array;
  sourceLabels: number[];
  seeds: Uint32Array;
  weights: Float32Array;
  edges: RegionEdge[];
};

export function makeSeparatedRefinementScene(
  mode: 'tie' | 'resolved' | 'invalid' | 'disabled' = 'tie'
): RefinementScene {
  const width = 8;
  const height = 2;
  // The two rows below have this directly enumerated region graph:
  //
  // 0 -- 1 -- 2 -- 3 -- 4  |mask|  6 -- 7
  // |         |                   |    |
  // 8         10                  14 --15
  //
  // Every live cell is its own region at seed spacing one and positive compactness.
  const sourceLabels = [
    0,
    1,
    2,
    3,
    4,
    MISSING_CLASS,
    6,
    7,
    8,
    MISSING_CLASS,
    10,
    MISSING_CLASS,
    MISSING_CLASS,
    MISSING_CLASS,
    14,
    15
  ];
  const middleLeftWeight = mode === 'invalid' ? NaN : 3;
  const middleRightWeight = mode === 'resolved' ? 2 : 3;
  // If class 1 could pass through the class 0 seed at cell 0, both classes would tie at cell 8.
  const lowerSeedWeight = mode === 'disabled' ? -0 : 3;
  const disconnectedWeight = mode === 'invalid' ? -1 : 2;
  const seeds = new Uint32Array(16).fill(MISSING_CLASS);
  seeds[0] = 0;
  seeds[4] = 1;
  seeds[5] = 17; // Masked, regardless of its contents.
  if (mode === 'resolved') seeds[7] = 1;
  if (mode === 'invalid') seeds[1] = 2;

  // Row-major [right, down] faces. Nonzero entries on masked faces and outside the
  // raster deliberately contradict an implementation that connects them.
  const weights = Float32Array.of(
    8,
    lowerSeedWeight,
    middleLeftWeight,
    11,
    middleRightWeight,
    9,
    4,
    11,
    20,
    11,
    20,
    11,
    8,
    6,
    20,
    5,
    11,
    20,
    11,
    20,
    11,
    20,
    11,
    20,
    11,
    20,
    11,
    20,
    disconnectedWeight,
    20,
    20,
    20
  );
  const edges: RegionEdge[] = [
    [0, 1, 8, 0],
    [0, 8, lowerSeedWeight, 0],
    [1, 2, middleLeftWeight, 1],
    [2, 3, middleRightWeight, 2],
    [2, 10, 9, 2],
    [3, 4, 4, 3],
    [6, 7, 8, 6],
    [6, 14, 6, 6],
    [7, 15, 5, 7],
    [14, 15, disconnectedWeight, 14]
  ];
  return {
    width,
    height,
    seedSpacing: 1,
    classCount: 2,
    features: new Float32Array(16),
    validity: Uint32Array.from(sourceLabels, label => Number(label !== MISSING_CLASS)),
    sourceLabels,
    seeds,
    weights,
    edges
  };
}

export function makeMulticellRefinementScene(conflict = false): RefinementScene {
  const sourceLabels = [0, 0, 2, 2, 4, 4, 0, 0, 2, 2, 4, 4];
  const seeds = new Uint32Array(12).fill(MISSING_CLASS);
  seeds[1] = 0;
  seeds[5] = 1;
  if (conflict) seeds[6] = 1;
  const weights = new Float32Array(24).fill(NaN);
  weights[2] = 1; // Top 0 -> 2 contact, owned by cell 1.
  weights[14] = 7; // Bottom 0 -> 2 contact, owned by cell 7.
  weights[6] = 6; // Top 2 -> 4 contact, owned by cell 3.
  weights[18] = 5; // Bottom 2 -> 4 contact, owned by cell 9.
  return {
    width: 6,
    height: 2,
    seedSpacing: 2,
    classCount: 2,
    features: Float32Array.of(0, 0, 10, 10, 20, 20, 0, 0, 10, 10, 20, 20),
    validity: new Uint32Array(12).fill(1),
    sourceLabels,
    seeds,
    weights,
    edges: [
      [0, 2, 1, 1],
      [0, 2, 7, 7],
      [2, 4, 6, 3],
      [2, 4, 5, 9]
    ]
  };
}

export function makeLastClassRefinementScene(): RefinementScene {
  const seeds = new Uint32Array(16).fill(MISSING_CLASS);
  seeds[14] = 7;
  const weights = new Float32Array(32);
  weights[28] = 1;
  return {
    width: 8,
    height: 2,
    seedSpacing: 1,
    classCount: 8,
    features: new Float32Array(16),
    validity: new Uint32Array(16).fill(1),
    sourceLabels: Array.from({length: 16}, (_, cell) => cell),
    seeds,
    weights,
    edges: [[14, 15, 1, 14]]
  };
}

export function makeSingleFaceRefinementScene(weight: number): RefinementScene {
  return {
    width: 2,
    height: 1,
    seedSpacing: 1,
    classCount: 2,
    features: new Float32Array(2),
    validity: Uint32Array.of(1, 1),
    sourceLabels: [0, 1],
    seeds: Uint32Array.of(0, MISSING_CLASS),
    weights: Float32Array.of(weight, 0, 0, 0),
    edges: [[0, 1, weight, 0]]
  };
}

export function makeConnectivityBudgetScene(joined: boolean): RefinementScene {
  // One SLIC tile. The first snapshot hooks 3 to 0, 4 to 3, and 5 to 2. Flattening
  // gives two groups, with the face 4 -> 5 between them. Further rounds join them.
  return {
    width: 3,
    height: 2,
    seedSpacing: 3,
    classCount: 2,
    features: new Float32Array(6),
    validity: Uint32Array.of(1, 0, 1, 1, 1, 1),
    sourceLabels: joined ? [0, MISSING_CLASS, 0, 0, 0, 0] : [0, MISSING_CLASS, 2, 0, 0, 2],
    seeds: Uint32Array.of(0, MISSING_CLASS, 1, MISSING_CLASS, MISSING_CLASS, MISSING_CLASS),
    weights: Float32Array.of(0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0),
    edges: joined ? [] : [[0, 2, 1, 4]]
  };
}

/** Tiny-graph oracle that enumerates simple paths from each seed for every tested hop budget. */
export function enumerateRefinement(
  scene: RefinementScene,
  maximumIterations: number,
  sourceComplete = true
) {
  const {classCount} = scene;
  const regions = [...new Set(scene.sourceLabels)].filter(region => region !== MISSING_CLASS);
  const seedsByRegion = new Map(regions.map(region => [region, new Set<number>()]));
  const invalidCells = new Set<number>();
  for (const [cell, region] of scene.sourceLabels.entries()) {
    const seed = scene.seeds[cell];
    if (region === MISSING_CLASS || seed === MISSING_CLASS) continue;
    seedsByRegion.get(region)!.add(seed);
    if (seed >= classCount) invalidCells.add(cell);
  }
  const neighbors = new Map(regions.map(region => [region, new Map<number, number>()]));
  for (const [first, second, weight, owner] of scene.edges) {
    if (!Number.isFinite(weight) || weight < 0) {
      invalidCells.add(owner);
    } else if (weight > 0) {
      neighbors.get(first)!.set(second, Math.max(weight, neighbors.get(first)!.get(second) ?? 0));
      neighbors.get(second)!.set(first, Math.max(weight, neighbors.get(second)!.get(first) ?? 0));
    }
  }

  const strengthsWithin = (hopCount: number) => {
    const scores = new Map(regions.map(region => [region, new Array<number>(classCount).fill(0)]));
    const walk = (
      region: number,
      seed: number,
      strength: number,
      remaining: number,
      visited: ReadonlySet<number>
    ) => {
      const result = scores.get(region)!;
      result[seed] = Math.max(result[seed], strength);
      if (remaining === 0) return;
      for (const [neighbor, weight] of neighbors.get(region)!) {
        if (!visited.has(neighbor) && seedsByRegion.get(neighbor)!.size === 0) {
          walk(
            neighbor,
            seed,
            Math.min(strength, weight),
            remaining - 1,
            new Set([...visited, neighbor])
          );
        }
      }
    };
    for (const [region, seedSet] of seedsByRegion) {
      const [seed] = seedSet;
      if (seedSet.size === 1 && seed < classCount) {
        walk(region, seed, Infinity, hopCount, new Set([region]));
      }
    }
    return scores;
  };

  let iterationCount = 0;
  let converged = 0;
  let strengths = strengthsWithin(0);
  while (iterationCount < maximumIterations && !converged) {
    const next = strengthsWithin(++iterationCount);
    converged = Number(
      regions.every(region =>
        next.get(region)!.every((score, classIndex) => score === strengths.get(region)![classIndex])
      )
    );
    strengths = next;
  }

  const diagnosticsByRegion = new Map<number, number>();
  const classByRegion = new Map<number, number>();
  for (const region of regions) {
    const seedSet = seedsByRegion.get(region)!;
    const regionStrengths = strengths.get(region)!;
    const best = Math.max(...regionStrengths);
    const winners = regionStrengths.flatMap((strength, index) =>
      strength === best ? [index] : []
    );
    // Wire codes are literal so changing publication values in production breaks parity.
    if ([...seedSet].some(seed => seed >= classCount)) diagnosticsByRegion.set(region, 5);
    else if (seedSet.size > 1) diagnosticsByRegion.set(region, 4);
    else if (best === 0) diagnosticsByRegion.set(region, 2);
    else if (winners.length > 1) diagnosticsByRegion.set(region, 3);
    else {
      diagnosticsByRegion.set(region, 1);
      classByRegion.set(region, winners[0]);
    }
  }
  const unresolvedCount = regions.length - classByRegion.size;
  const invalidCount = invalidCells.size;
  const classLabels = scene.sourceLabels.map(region => classByRegion.get(region) ?? MISSING_CLASS);
  return {
    classLabels,
    diagnostics: scene.sourceLabels.map(region => diagnosticsByRegion.get(region) ?? 0),
    validity: classLabels.map(label => Number(label !== MISSING_CLASS)),
    status: {
      iterationCount,
      converged,
      iterationLimitReached: 1 - converged,
      complete: Number(sourceComplete && converged && unresolvedCount === 0 && invalidCount === 0),
      unresolvedCount,
      invalidCount
    }
  };
}
