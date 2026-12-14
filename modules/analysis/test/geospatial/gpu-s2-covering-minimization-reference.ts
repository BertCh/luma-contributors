// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CPUS2CoveringMinimizationOperationProps,
  S2CoveringMinimizationResult
} from '../../src/geospatial-analysis/s2-adaptive/cpu-s2-covering-minimization-operation';
import {fixtureS2Key, fixtureS2Words} from './s2-adaptive-reference';

type CoveringFixture = {
  name: string;
  inputKeys: readonly bigint[];
  outputKeys: readonly bigint[];
  maximumCellCount: number;
  mode?: 'interior' | 'exterior';
  minimumLevel?: number;
  requiredCount?: number;
  approximation?: number;
  inputIncomplete?: number;
  invalidCount?: number;
  coverageLevel?: number;
  addedLeafCount?: number;
  omittedLeafCount?: number;
};

const PRIORITY_CELLS = [
  fixtureS2Key(5, 3, 2),
  fixtureS2Key(0, 2),
  fixtureS2Key(2, 0, 2),
  fixtureS2Key(0, 0),
  fixtureS2Key(5, 3, 0),
  fixtureS2Key(2, 0, 0)
];
const CASCADE_OTHER_FACE = [fixtureS2Key(5, 2, 0, 0), fixtureS2Key(5, 2, 0, 2)];
const CASCADE_CELLS = [
  fixtureS2Key(0, 1, 1, 0),
  ...[0, 2, 3].map(child => fixtureS2Key(0, 1, child)),
  ...CASCADE_OTHER_FACE,
  ...[0, 2, 3].map(child => fixtureS2Key(0, child)),
  fixtureS2Key(0, 1, 1, 2)
];
const WORD_BOUNDARY_PREFIX = Array<number>(13).fill(3);
const WORD_BOUNDARY_NEIGHBOR = fixtureS2Key(5, ...WORD_BOUNDARY_PREFIX, 2, 3);
const LEAF_PARENT_PREFIX = Array<number>(29).fill(3);

export const S2_MINIMIZATION_FIXTURES: readonly CoveringFixture[] = [
  {
    name: 'a deeper singleton survives a shallower promotion after an empty level',
    inputKeys: [fixtureS2Key(2, 1, 0), fixtureS2Key(0, 2, 1, 3), fixtureS2Key(2, 1, 3)],
    outputKeys: [fixtureS2Key(0, 2, 1, 3), fixtureS2Key(2, 1)],
    maximumCellCount: 2,
    minimumLevel: 1,
    approximation: 1,
    coverageLevel: 3,
    addedLeafCount: 8
  },
  {
    name: 'one promotion covers mixed-depth descendants of the same parent',
    inputKeys: [fixtureS2Key(1, 2, 3, 1), fixtureS2Key(3, 1), fixtureS2Key(1, 2, 0)],
    outputKeys: [fixtureS2Key(1, 2), fixtureS2Key(3, 1)],
    maximumCellCount: 2,
    approximation: 1,
    coverageLevel: 3,
    addedLeafCount: 11
  },
  {
    name: 'deepest parent first, then ascending unsigned ID across faces',
    inputKeys: PRIORITY_CELLS,
    outputKeys: [
      fixtureS2Key(0, 0),
      fixtureS2Key(0, 2),
      fixtureS2Key(2, 0),
      fixtureS2Key(5, 3, 0),
      fixtureS2Key(5, 3, 2)
    ],
    maximumCellCount: 5,
    approximation: 1,
    coverageLevel: 2,
    addedLeafCount: 2
  },
  {
    name: 'level-30 sibling positions preserve the least significant bits',
    inputKeys: [3, 0].map(child => fixtureS2Key(5, ...LEAF_PARENT_PREFIX, child)),
    outputKeys: [fixtureS2Key(5, ...LEAF_PARENT_PREFIX)],
    maximumCellCount: 1,
    approximation: 1,
    coverageLevel: 30,
    addedLeafCount: 2
  },
  {
    name: 'lossy promotion resumes at the same level and continues at the next level',
    inputKeys: [1n, 5n, 17n, 21n],
    outputKeys: [16n],
    maximumCellCount: 1,
    minimumLevel: 28,
    requiredCount: 1,
    approximation: 1,
    coverageLevel: 30,
    addedLeafCount: 12
  },
  {
    name: 'two exact cascades through siblings on both sides after the budget is reached',
    inputKeys: CASCADE_CELLS,
    outputKeys: [fixtureS2Key(0), ...CASCADE_OTHER_FACE],
    maximumCellCount: 9,
    approximation: 1,
    coverageLevel: 3,
    addedLeafCount: 2
  },
  {
    name: 'minimum level stops the second exact cascade',
    inputKeys: CASCADE_CELLS,
    outputKeys: [...[0, 1, 2, 3].map(child => fixtureS2Key(0, child)), ...CASCADE_OTHER_FACE],
    maximumCellCount: 9,
    minimumLevel: 1,
    approximation: 1,
    coverageLevel: 3,
    addedLeafCount: 2
  },
  {
    name: 'normalized mixed-level union already fits',
    inputKeys: PRIORITY_CELLS,
    outputKeys: [
      fixtureS2Key(0, 0),
      fixtureS2Key(0, 2),
      fixtureS2Key(2, 0, 0),
      fixtureS2Key(2, 0, 2),
      fixtureS2Key(5, 3, 0),
      fixtureS2Key(5, 3, 2)
    ],
    maximumCellCount: 8,
    coverageLevel: 2,
    addedLeafCount: 0
  },
  {
    name: 'exact normalization of covered cells, duplicates and an unsorted sibling quartet',
    inputKeys: [
      fixtureS2Key(2, 1, 3),
      ...[3, 0, 2, 1].map(child => fixtureS2Key(4, 2, child)),
      fixtureS2Key(2, 1, 0),
      fixtureS2Key(2, 1),
      fixtureS2Key(2, 1, 0),
      fixtureS2Key(2, 1, 2)
    ],
    outputKeys: [fixtureS2Key(2, 1), fixtureS2Key(4, 2)],
    maximumCellCount: 4,
    mode: 'interior',
    coverageLevel: 2,
    addedLeafCount: 0
  },
  {
    name: 'parent marker crosses the 32-bit word boundary and both output words stay exact',
    inputKeys: [
      fixtureS2Key(5, ...WORD_BOUNDARY_PREFIX, 3, 3),
      WORD_BOUNDARY_NEIGHBOR,
      fixtureS2Key(5, ...WORD_BOUNDARY_PREFIX, 3, 0)
    ],
    outputKeys: [WORD_BOUNDARY_NEIGHBOR, fixtureS2Key(5, ...WORD_BOUNDARY_PREFIX, 3)],
    maximumCellCount: 2,
    approximation: 1,
    coverageLevel: 15,
    addedLeafCount: 2
  },
  {
    name: 'a budget below the number of live faces reports overflow',
    inputKeys: [fixtureS2Key(5), fixtureS2Key(0)],
    outputKeys: [fixtureS2Key(0)],
    maximumCellCount: 1,
    requiredCount: 2,
    coverageLevel: 1,
    omittedLeafCount: 4
  },
  {
    name: 'exterior overflow keeps the promoted face zero and drops face five',
    inputKeys: [fixtureS2Key(0, 0), fixtureS2Key(0, 2), fixtureS2Key(5)],
    outputKeys: [fixtureS2Key(0)],
    maximumCellCount: 1,
    requiredCount: 2,
    approximation: 1,
    coverageLevel: 1,
    addedLeafCount: 2,
    omittedLeafCount: 4
  },
  {
    name: 'interior overflow truncates an unchanged normalized union',
    inputKeys: PRIORITY_CELLS,
    outputKeys: [fixtureS2Key(0, 0), fixtureS2Key(0, 2)],
    maximumCellCount: 2,
    requiredCount: 6,
    mode: 'interior',
    coverageLevel: 2,
    omittedLeafCount: 4
  },
  {
    name: 'zero output capacity still reports the required count after all allowed merges',
    inputKeys: [fixtureS2Key(0, 0), fixtureS2Key(0, 2)],
    outputKeys: [],
    maximumCellCount: 0,
    requiredCount: 1,
    approximation: 1
  },
  {
    name: 'empty written prefix is complete and preserves zero padding',
    inputKeys: [],
    outputKeys: [],
    maximumCellCount: 4,
    coverageLevel: 2,
    addedLeafCount: 0
  },
  {
    name: 'invalid all-ones live key, zero, odd marker and cell below the level floor',
    inputKeys: [0xffffffffffffffffn, 0n, 2n, fixtureS2Key(0), fixtureS2Key(2, 3)],
    outputKeys: [],
    maximumCellCount: 2,
    minimumLevel: 1,
    invalidCount: 4
  },
  {
    name: 'incomplete upstream cover suppresses cells and takes precedence over invalid keys',
    inputKeys: [0n, fixtureS2Key(0, 2)],
    outputKeys: [],
    maximumCellCount: 2,
    inputIncomplete: 1
  }
];

export function getCoveringMinimizationFixtureInput(fixture: CoveringFixture) {
  // Both physical padding rows are valid level-30 cells. If either takes the place of a live
  // all-ones key in the sorted prefix, the exact invalid count decreases.
  const paddedKeys = [...fixture.inputKeys, 0x2000000000000001n, 0x2000000000000003n];
  return {
    inputCapacity: paddedKeys.length,
    maximumCellCount: fixture.maximumCellCount,
    mode: fixture.mode ?? 'exterior',
    minimumLevel: fixture.minimumLevel ?? 0,
    data: {
      cells: fixtureS2Words(paddedKeys),
      counts: Uint32Array.of(fixture.inputKeys.length, fixture.inputKeys.length),
      status: Uint32Array.of(fixture.inputIncomplete ? 2 : 0)
    }
  };
}

export function getExpectedCoveringMinimization(
  fixture: CoveringFixture
): S2CoveringMinimizationResult {
  const count = fixture.outputKeys.length;
  const requiredCount = fixture.requiredCount ?? count;
  const overflow = Number(requiredCount > count);
  const inputIncomplete = fixture.inputIncomplete ?? 0;
  const invalidCount = fixture.invalidCount ?? 0;
  return {
    cells: fixtureS2Words(fixture.outputKeys, fixture.maximumCellCount),
    status: {
      count,
      requiredCount,
      overflow,
      complete: Number(!overflow && !inputIncomplete && !invalidCount),
      approximation: fixture.approximation ?? 0,
      inputIncomplete,
      invalidCount
    }
  };
}

export function getCoveringMinimizationOutputNames(
  prefix: string
): CPUS2CoveringMinimizationOperationProps['output'] {
  return {
    cells: `${prefix}Cells`,
    status: {
      count: `${prefix}Count`,
      requiredCount: `${prefix}RequiredCount`,
      overflow: `${prefix}Overflow`,
      complete: `${prefix}Complete`,
      approximation: `${prefix}Approximation`,
      inputIncomplete: `${prefix}InputIncomplete`,
      invalidCount: `${prefix}InvalidCount`
    }
  };
}

export function unpackCoveringMinimizationKeys(words: Uint32Array, count: number): bigint[] {
  return Array.from(
    {length: count},
    (_, row) => BigInt(words[2 * row]) + BigInt(words[2 * row + 1]) * 2n ** 32n
  );
}

/** Enumerates covered fixed-level Hilbert positions using the base-four fixture encoding. */
export function enumerateCoveringMinimizationLeaves(
  keys: readonly bigint[],
  level: number
): bigint[] {
  const leafStride = 2n * 4n ** BigInt(30 - level);
  const leaves = new Set<bigint>();
  for (const key of keys) {
    let oddPrefix = key;
    let scale = 1n;
    while (oddPrefix > 0n && oddPrefix % 4n === 0n) {
      oddPrefix /= 4n;
      scale *= 4n;
    }
    const first = ((oddPrefix - 1n) * scale) / leafStride;
    const end = ((oddPrefix + 1n) * scale) / leafStride;
    for (let leaf = first; leaf < end; leaf++) leaves.add(leaf);
  }
  return [...leaves].sort((first, second) => (first < second ? -1 : first > second ? 1 : 0));
}
