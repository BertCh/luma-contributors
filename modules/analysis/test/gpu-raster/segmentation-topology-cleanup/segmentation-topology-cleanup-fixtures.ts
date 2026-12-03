// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {CleanupOracleInput} from './segmentation-topology-cleanup-oracle';

export const componentScene: CleanupOracleInput = {
  width: 9,
  height: 1,
  probabilities: [0.875, 0.375, 0.625, 0.375, 0.75, 0.75, 0.25, 0.875, 0.875],
  classes: [1, 0, 2, 0, 3, 3, 0, 1, 1],
  instances: [1, 0, 2, 0, 3, 3, 0, 1, 1],
  instanceCount: 3
};

const holeProbabilities = [
  0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.625, 0.625, 0.625, 0.625, 0.625, 0.375,
  0.375, 0.625, 0.375, 0.625, 0, 0.625, 0.375, 0.375, 0.625, 0.625, 0.625, 0.625, 0.625, 0.375,
  0.375, 0.375, 0.375, 0.375, 0.375, 0.375, 0.375
];
export const holeScene: CleanupOracleInput = {
  width: 7,
  height: 5,
  probabilities: holeProbabilities,
  classes: holeProbabilities.map(value => (value >= 0.5 ? 7 : 0)),
  instances: holeProbabilities.map(value => (value >= 0.5 ? 1 : 0)),
  instanceCount: 1
};

export const adjacencyScene: CleanupOracleInput = {
  width: 10,
  height: 1,
  probabilities: [0.875, 0.625, 0.75, 0.75, 0.25, 0.875, 0.875, 0.25, 0.875, 0.875],
  classes: [10, 20, 30, 40, 0, 50, 50, 0, 50, 50],
  instances: [1, 3, 2, 4, 0, 1, 1, 0, 1, 1],
  instanceCount: 4,
  rules: [
    {name: 'land water', firstClass: 10, secondClass: 20},
    {name: 'water road', firstClass: 20, secondClass: 30},
    {name: 'road building', firstClass: 40, secondClass: 30}
  ]
};

const reopenedHoleProbabilities = Array<number>(35).fill(0.75);
reopenedHoleProbabilities[16] = 0.375;
const reopenedHoleInstances = Array<number>(35).fill(1);
for (const cell of [6, 9, 13, 20]) reopenedHoleInstances[cell] = 2;
reopenedHoleInstances[16] = 0;

/** The initial earliest donor at cell 9 loses its instance's size contest. */
export const reopenedHoleScene: CleanupOracleInput = {
  width: 7,
  height: 5,
  probabilities: reopenedHoleProbabilities,
  classes: Array<number>(35).fill(1),
  instances: reopenedHoleInstances,
  instanceCount: 2,
  persistenceThreshold: 0.5
};

/** Two surviving contacts offer different classes and instances for cell 16. */
export const twoDonorScene: CleanupOracleInput = {
  ...holeScene,
  instanceCount: 2,
  classes: holeScene.classes.map((value, cell) => (cell === 9 ? 10 : value)),
  instances: holeScene.instances.map((value, cell) => (cell === 9 ? 2 : value)),
  persistenceThreshold: 0.375
};

const incompatibleClasses = [...holeScene.classes];
for (const cell of [9, 23]) incompatibleClasses[cell] = 10;
for (const cell of [15, 17]) incompatibleClasses[cell] = 20;
/** Both donor classes contact the same piece, and the only rule forbids them from touching. */
export const incompatibleHoleScene: CleanupOracleInput = {
  ...holeScene,
  classes: incompatibleClasses,
  rules: [{name: 'incompatible boundary', firstClass: 10, secondClass: 20}],
  persistenceThreshold: 0.375
};
