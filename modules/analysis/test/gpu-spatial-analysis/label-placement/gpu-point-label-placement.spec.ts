// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  GPUPointLabelPlacement,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  getGPUPointLabelPlacementParameterValues,
  type GPUPointLabelPlacementProps
} from '../../../src/gpu-spatial-analysis/label-placement/index';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  createGeometryFixture,
  type FixtureFormat,
  type FixtureInput,
  type FixtureOutput
} from '../outline-geometry/geometry-fixture';
import {
  BOUNDED_POSITION_SCENE,
  comparePriority,
  getReferenceCandidates,
  isUsableBox,
  isUsableLabel,
  MISSING_POSITION,
  OBSTACLE_PRECISION_SCENE,
  overlaps,
  placeLabelsOnCPU,
  PRIORITY_CARDINALITY_SCENE,
  PRIORITY_PATH_SCENE,
  PRIORITY_SCENE,
  REFINEMENT_CROSSING_SCENE,
  REFINEMENT_SCENE,
  type Box,
  type PlacementScene
} from './label-placement-oracle';
import {LABEL_PLACEMENT_STATUS_FIELDS, mapPlacementStatus} from './label-placement-status-fixture';

function createPlacementFixture(
  device: Device,
  scene: PlacementScene,
  options: Pick<GPUPointLabelPlacementProps, 'maximumIterations' | 'maximumCellOccupancy'> = {}
) {
  const inputs: Record<string, FixtureInput> = {
    anchors: {
      values: new Float32Array(scene.labels.flatMap(label => label.anchor)),
      format: 'float32x2'
    },
    sizes: {
      values: new Float32Array(scene.labels.flatMap(label => label.size)),
      format: 'float32x2'
    },
    priorities: {
      values: new Float32Array(scene.labels.map(label => label.priority)),
      format: 'float32'
    }
  };
  if (scene.labels.some(label => label.mask !== undefined)) {
    inputs['mask'] = {
      values: new Uint32Array(scene.labels.map(label => label.mask ?? 1)),
      format: 'uint32'
    };
  }
  if (scene.obstacleBoxes?.length) {
    inputs['obstacles'] = {
      values: new Float32Array(scene.obstacleBoxes.flat()),
      format: 'float32x4'
    };
  }
  const outputs: Record<string, FixtureOutput> = {
    choices: {format: 'uint32', length: scene.labels.length},
    boxes: {format: 'float32x4', length: scene.labels.length},
    ...mapPlacementStatus(() => ({format: 'uint32', length: 1}))
  };
  return createGeometryFixture(device, {
    inputs,
    outputs,
    parameterLength: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
    create: views => {
      const input = <Format extends FixtureFormat>(name: string) =>
        views.inputs[name] as GraphDataView<Format>;
      return new GPUPointLabelPlacement({
        coordinateUnits: scene.coordinateUnits,
        candidatePositions: scene.candidatePositions,
        gridSize: 16,
        anchors: input<'float32x2'>('anchors'),
        labelSizes: input<'float32x2'>('sizes'),
        priorities: input<'float32'>('priorities'),
        mask: input<'uint32'>('mask'),
        obstacleBoxes: input<'float32x4'>('obstacles'),
        parameters: views.parameters,
        ...options,
        output: {
          chosenPositions: views.outputs['choices'] as GraphDataView<'uint32'>,
          boxes: views.outputs['boxes'] as GraphDataView<'float32x4'>,
          status: mapPlacementStatus(name => views.outputs[name] as GraphDataView<'uint32'>)
        }
      });
    }
  });
}

type Result = Awaited<ReturnType<ReturnType<typeof createPlacementFixture>['run']>>;
type Status = Record<(typeof LABEL_PLACEMENT_STATUS_FIELDS)[number], number>;

const FINISHED: Status = {
  count: 0,
  unplacedCount: 0,
  unresolvedCount: 0,
  invalidCount: 0,
  validity: 1,
  candidateOverflow: 0,
  iterationCount: 0,
  converged: 1,
  iterationLimitReached: 0,
  complete: 1,
  approximation: 0
};

function expectStatus(result: Result, expected: Status): void {
  for (const field of LABEL_PLACEMENT_STATUS_FIELDS)
    expect(result[field], field).toEqual([expected[field]]);
}

function expectMatchesCPU(scene: PlacementScene, result: Result): void {
  const expected = placeLabelsOnCPU(scene);
  expect(result['choices']).toEqual(expected.chosenPositions);
  expect(result['count']).toEqual([expected.count]);
  expect(result['unplacedCount']).toEqual([scene.labels.length - expected.count]);
  expect(result['invalidCount']).toEqual([expected.invalidCount]);
  for (const [row, expectedBox] of expected.boxes.entries()) {
    const actualBox = result['boxes'].slice(row * 4, row * 4 + 4);
    if (expectedBox === undefined) {
      expect(actualBox.every(Number.isNaN), `unplaced row ${row}`).toBe(true);
      continue;
    }
    for (const [axis, coordinate] of expectedBox.entries()) {
      expect(Number.isFinite(actualBox[axis]), `finite row ${row} component ${axis}`).toBe(true);
      expect(
        Math.abs(actualBox[axis] - coordinate),
        `row ${row} component ${axis}`
      ).toBeLessThanOrEqual(1e-6);
    }
  }

  const placed = new Map<number, Box>();
  for (const [row, choice] of result['choices'].entries()) {
    if (choice === MISSING_POSITION) continue;
    const [minX, minY, maxX, maxY] = result['boxes'].slice(row * 4, row * 4 + 4);
    const box: Box = [minX, minY, maxX, maxY];
    for (const [otherRow, other] of placed)
      expect(overlaps(other, box), `rows ${otherRow} and ${row}`).toBe(false);
    for (const obstacle of scene.obstacleBoxes ?? [])
      expect(overlaps(obstacle, box), `obstacle at row ${row}`).toBe(false);
    placed.set(row, box);
  }
  for (const [row, label] of scene.labels.entries()) {
    if (placed.has(row) || !isUsableLabel(scene, label)) continue;
    const blockers = [...(scene.obstacleBoxes ?? [])];
    for (const [otherRow, box] of placed) {
      if (comparePriority(scene.labels, otherRow, row) < 0) blockers.push(box);
    }
    for (const candidate of getReferenceCandidates(scene, label)) {
      if (!isUsableBox(candidate, scene.cellSize)) continue;
      expect(
        blockers.some(blocker => overlaps(blocker, candidate)),
        `unplaced row ${row} must have a blocker`
      ).toBe(true);
    }
  }
}

it('matches greedy across grid cells and resets priority, obstacle and input validity evidence on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPlacementFixture(device, PRIORITY_SCENE);
  const parameters = getGPUPointLabelPlacementParameterValues(PRIORITY_SCENE);
  try {
    const result = await fixture.run(parameters);
    expectMatchesCPU(PRIORITY_SCENE, result);
    expectStatus(result, {...FINISHED, count: 4, unplacedCount: 2, iterationCount: 2});

    fixture.writeInput('obstacles', new Float32Array([0, 0, 10, 2]));
    const invalid = await fixture.run();
    expect(invalid['choices']).toEqual(new Array(6).fill(MISSING_POSITION));
    expect(invalid['boxes'].every(Number.isNaN)).toBe(true);
    expectStatus(invalid, {
      ...FINISHED,
      unplacedCount: 6,
      unresolvedCount: 5,
      invalidCount: 1,
      validity: 0,
      converged: 0,
      complete: 0
    });

    fixture.writeInput('obstacles', new Float32Array(PRIORITY_SCENE.obstacleBoxes.flat()));
    const replayScene: PlacementScene = {
      ...PRIORITY_SCENE,
      gridOrigin: [0, 0],
      labels: PRIORITY_SCENE.labels.map((label, row) => ({
        ...label,
        priority: row === 4 ? 15 : label.priority,
        mask: 1
      }))
    };
    fixture.writeInput(
      'priorities',
      new Float32Array(replayScene.labels.map(label => label.priority))
    );
    fixture.writeInput('mask', new Uint32Array(replayScene.labels.map(label => label.mask ?? 1)));
    const replayed = await fixture.run(getGPUPointLabelPlacementParameterValues(replayScene));
    expectMatchesCPU(replayScene, replayed);
    expectStatus(replayed, {
      ...FINISHED,
      count: 4,
      unplacedCount: 2,
      invalidCount: 1,
      iterationCount: 2,
      complete: 0
    });
    expect(await fixture.run()).toEqual(replayed);
    expect(fixture.getCompileCount()).toBe(0);
  } finally {
    fixture.destroy();
  }
});

it.each([
  0, 1
])('publishes only safe placements at budget %i and defers a live preferred candidate', async maximumIterations => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    ...PRIORITY_SCENE,
    obstacleBoxes: [],
    labels: [{anchor: [-1, -3], size: [2, 2], priority: 1}, PRIORITY_SCENE.labels[1]]
  };
  const fixture = createPlacementFixture(device, scene, {maximumIterations});
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(result['choices']).toEqual([
      MISSING_POSITION,
      maximumIterations === 0 ? MISSING_POSITION : 0
    ]);
    expect(result['boxes']).toEqual([
      NaN,
      NaN,
      NaN,
      NaN,
      ...(maximumIterations === 0 ? [NaN, NaN, NaN, NaN] : [0, 0, 2, 2])
    ]);
    expectStatus(result, {
      ...FINISHED,
      count: maximumIterations,
      unplacedCount: 2 - maximumIterations,
      unresolvedCount: 2 - maximumIterations,
      iterationCount: maximumIterations,
      converged: 0,
      iterationLimitReached: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('publishes all eight screen positions in preference order and stops after the final rejection', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    coordinateUnits: 'screen',
    cellSize: 4,
    gap: 4,
    labels: Array.from({length: 9}, (_, row) => ({anchor: [10, 20], size: [4, 2], priority: -row}))
  };
  const fixture = createPlacementFixture(device, scene);
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(result['choices']).toEqual([0, 1, 2, 3, 4, 5, 6, 7, MISSING_POSITION]);
    expectMatchesCPU(scene, result);
    expectStatus(result, {...FINISHED, count: 8, unplacedCount: 1, iterationCount: 8});
  } finally {
    fixture.destroy();
  }
});

it('reports cell overflow without losing witnesses and recovers with the same graph', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    coordinateUnits: 'map',
    candidatePositions: ['right'],
    cellSize: 4,
    labels: [0, 1, 2].map((coordinate, row) => ({
      anchor: [coordinate, 0],
      size: [2, 2],
      priority: 3 - row
    }))
  };
  const fixture = createPlacementFixture(device, scene, {maximumCellOccupancy: 2});
  const parameters = getGPUPointLabelPlacementParameterValues(scene);
  try {
    const crowded = await fixture.run(parameters);
    expect(crowded['choices']).toEqual(new Array(3).fill(MISSING_POSITION));
    expect(crowded['boxes'].every(Number.isNaN)).toBe(true);
    expectStatus(crowded, {
      ...FINISHED,
      unplacedCount: 3,
      unresolvedCount: 3,
      candidateOverflow: 1,
      converged: 0,
      complete: 0
    });

    const badParameters = parameters.slice();
    badParameters[2] = 0;
    const malformed = await fixture.run(badParameters);
    expect(malformed['choices']).toEqual(crowded['choices']);
    expectStatus(malformed, {
      ...FINISHED,
      unplacedCount: 3,
      unresolvedCount: 3,
      validity: 0,
      converged: 0,
      complete: 0
    });

    const spacedScene: PlacementScene = {
      ...scene,
      labels: scene.labels.map((label, row) => (row === 2 ? {...label, anchor: [12, 0]} : label))
    };
    fixture.writeInput(
      'anchors',
      new Float32Array(spacedScene.labels.flatMap(label => label.anchor))
    );
    const spaced = await fixture.run(parameters);
    expectMatchesCPU(spacedScene, spaced);
    expectStatus(spaced, {...FINISHED, count: 2, unplacedCount: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('refines using spring and obstacle pressure while preserving rejected candidates’ blockers', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPlacementFixture(device, REFINEMENT_SCENE);
  try {
    const discreteScene = {...REFINEMENT_SCENE, refinementStep: 0};
    const discrete = await fixture.run(getGPUPointLabelPlacementParameterValues(discreteScene));
    expectMatchesCPU(discreteScene, discrete);
    const refined = await fixture.run(getGPUPointLabelPlacementParameterValues(REFINEMENT_SCENE));
    expectMatchesCPU(REFINEMENT_SCENE, refined);
    expect(refined['choices']).toEqual(discrete['choices']);
    expect(refined['boxes'].slice(0, 4)).toEqual(discrete['boxes'].slice(0, 4));
    expect(refined['boxes'].slice(8)).toEqual([36.5, -2, 40.5, 2, 67, -2, 71, 2]);
    expectStatus(refined, {...FINISHED, count: 3, unplacedCount: 1, iterationCount: 1});
    expect(await fixture.run(getGPUPointLabelPlacementParameterValues(discreteScene))).toEqual(
      discrete
    );
  } finally {
    fixture.destroy();
  }
});

it('keeps a right-only label on the right when repulsion would push it past the anchor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = REFINEMENT_CROSSING_SCENE;
  const fixture = createPlacementFixture(device, scene);
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(result['choices']).toEqual([4]);
    expect(result['boxes'][0]).toBeGreaterThanOrEqual(scene.labels[0].anchor[0] + scene.gap);
    expect(result['boxes']).toEqual([0, -0.5, 1, 0.5]);
    expectStatus(result, {...FINISHED, count: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('lets only the higher-priority of two colliding force proposals move', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    coordinateUnits: 'map',
    candidatePositions: ['right'],
    cellSize: 8,
    refinementStep: 0.25,
    obstacleBoxes: [
      [0, -2, 2, -1],
      [0, 5, 2, 6],
      [-1, -1, 0, 5]
    ],
    labels: [
      {anchor: [0, 0], size: [2, 2], priority: 7},
      {anchor: [0, 4], size: [2, 2], priority: 2}
    ]
  };
  const fixture = createPlacementFixture(device, scene);
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expectMatchesCPU(scene, result);
    expect(result['boxes']).toEqual([1.75, 1, 3.75, 3, 0, 3, 2, 5]);
    expectStatus(result, {...FINISHED, count: 2, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('retires the middle candidate after round one so both endpoints of a path place in two rounds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPlacementFixture(device, PRIORITY_PATH_SCENE, {maximumIterations: 2});
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(PRIORITY_PATH_SCENE));
    expect(result['choices']).toEqual([4, MISSING_POSITION, 4]);
    expectMatchesCPU(PRIORITY_PATH_SCENE, result);
    expectStatus(result, {...FINISHED, count: 2, unplacedCount: 1, iterationCount: 2});
  } finally {
    fixture.destroy();
  }
});

it('chooses the six highest-priority labels in a scene with a cardinality optimum of twelve', async () => {
  const scene = PRIORITY_CARDINALITY_SCENE;
  const candidates = scene.labels.map(label => getReferenceCandidates(scene, label)[0]);
  const selected: Box[] = [];
  let optimum = 0;
  function enumerate(row: number): void {
    if (row === candidates.length) {
      optimum = Math.max(optimum, selected.length);
      return;
    }
    enumerate(row + 1);
    const candidate = candidates[row];
    if (selected.some(box => overlaps(box, candidate))) return;
    selected.push(candidate);
    enumerate(row + 1);
    selected.pop();
  }
  enumerate(0);
  expect(optimum).toBe(12);

  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPlacementFixture(device, scene);
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(result['choices']).toEqual(
      scene.labels.map((_, row) => (row % 3 === 1 ? 4 : MISSING_POSITION))
    );
    expectStatus(result, {
      ...FINISHED,
      count: 6,
      unplacedCount: 12,
      iterationCount: 1
    });
  } finally {
    fixture.destroy();
  }
});

it('keeps the left candidate when the preferred right candidate exceeds the coordinate range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createPlacementFixture(device, BOUNDED_POSITION_SCENE);
  try {
    const result = await fixture.run(
      getGPUPointLabelPlacementParameterValues(BOUNDED_POSITION_SCENE)
    );
    expect(result['choices']).toEqual([5]);
    expectMatchesCPU(BOUNDED_POSITION_SCENE, result);
    expectStatus(result, {...FINISHED, count: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('suppresses a distant eligible label when an obstacle span rounds down to the cell size', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    coordinateUnits: 'map',
    candidatePositions: ['right'],
    cellSize: 1,
    labels: [{anchor: [8, 8], size: [1, 1], priority: 1}],
    obstacleBoxes: [[0, 0, 1, 1]]
  };
  const fixture = createPlacementFixture(device, scene);
  try {
    const valid = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(valid['choices']).toEqual([4]);
    expectStatus(valid, {...FINISHED, count: 1, iterationCount: 1});

    fixture.writeInput('obstacles', Float32Array.of(-(2 ** -25), 0, 1, 1));
    const invalid = await fixture.run();
    expect(invalid['choices']).toEqual([MISSING_POSITION]);
    expect(invalid['boxes']).toEqual([NaN, NaN, NaN, NaN]);
    expectStatus(invalid, {
      ...FINISHED,
      unplacedCount: 1,
      unresolvedCount: 1,
      invalidCount: 1,
      validity: 0,
      converged: 0,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('uses outward bounds at a large origin and preserves both dimensions during refinement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const origin = 2 ** 24;
  const fixture = createPlacementFixture(device, OBSTACLE_PRECISION_SCENE);
  try {
    const blocked = await fixture.run(
      getGPUPointLabelPlacementParameterValues(OBSTACLE_PRECISION_SCENE)
    );
    expectMatchesCPU(OBSTACLE_PRECISION_SCENE, blocked);
    expectStatus(blocked, {...FINISHED, unplacedCount: 1, approximation: 1, complete: 0});

    fixture.writeInput('obstacles', Float32Array.of(origin + 8, -1, origin + 10, 1));
    const conservative = await fixture.run();
    expect(conservative['choices']).toEqual([4]);
    expect(conservative['boxes']).toEqual([origin, -1, origin + 4, 1]);
    expectStatus(conservative, {
      ...FINISHED,
      count: 1,
      iterationCount: 1,
      approximation: 1,
      complete: 0
    });

    fixture.writeInput('sizes', Float32Array.of(2, 2));
    const refined = await fixture.run(
      getGPUPointLabelPlacementParameterValues({
        ...OBSTACLE_PRECISION_SCENE,
        gap: 2,
        refinementStep: 0.25
      })
    );
    expect(refined['choices']).toEqual([4]);
    expect(refined['boxes']).toEqual([origin + 2, -1, origin + 4, 1]);
    expectStatus(refined, {...FINISHED, count: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('orders the stored priority words for subnormals and ties both signs of zero', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const priorityWords = Uint32Array.of(0, 1);
  const priorities = new Float32Array(priorityWords.buffer);
  const scene: PlacementScene = {
    coordinateUnits: 'map',
    candidatePositions: ['right'],
    cellSize: 4,
    labels: [...priorities].map(priority => ({anchor: [0, 0], size: [4, 2], priority}))
  };
  const fixture = createPlacementFixture(device, scene);
  try {
    const positive = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(positive['choices']).toEqual([MISSING_POSITION, 4]);
    expectMatchesCPU(scene, positive);
    expectStatus(positive, {...FINISHED, count: 1, unplacedCount: 1, iterationCount: 1});

    priorityWords.set([0x80000001, 0]);
    fixture.writeInput('priorities', priorities);
    expect((await fixture.run())['choices']).toEqual([MISSING_POSITION, 4]);

    priorityWords.set([0x80000000, 0]);
    fixture.writeInput('priorities', priorities);
    const tied = await fixture.run();
    expect(tied['choices']).toEqual([4, MISSING_POSITION]);
    expectStatus(tied, {...FINISHED, count: 1, unplacedCount: 1, iterationCount: 1});
  } finally {
    fixture.destroy();
  }
});

it('reduces the sole remaining row from the second pending workgroup', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PlacementScene = {
    coordinateUnits: 'map',
    candidatePositions: ['right', 'left'],
    cellSize: 4,
    labels: Array.from({length: 257}, (_, row) => ({
      anchor: [0, 0],
      size: [4, 2],
      priority: 0,
      mask: row >= 255 ? 1 : 0
    }))
  };
  const fixture = createPlacementFixture(device, scene, {maximumIterations: 2});
  try {
    const result = await fixture.run(getGPUPointLabelPlacementParameterValues(scene));
    expect(result['choices'].slice(255)).toEqual([4, 5]);
    expectMatchesCPU(scene, result);
    expectStatus(result, {...FINISHED, count: 2, unplacedCount: 255, iterationCount: 2});
  } finally {
    fixture.destroy();
  }
});

it('overwrites every prefilled status word when there are no labels or obstacles', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const graph = new GPUCommandGraph(device);
  const statusBuffers = mapPlacementStatus(() =>
    device.createBuffer({
      data: Uint32Array.of(99),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    })
  );
  const parameters = new GPUParameterBuffer(device, {
    id: 'empty-parameters',
    format: 'float32',
    length: GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH
  });
  const status = mapPlacementStatus(name =>
    importGraphBuffer(graph, name, statusBuffers[name], 'uint32', 1)
  );
  graph.add(
    new GPUPointLabelPlacement({
      coordinateUnits: 'map',
      gridSize: 4,
      maximumIterations: 0,
      anchors: createTransientView(graph, 'empty-anchors', 'float32x2', 0),
      labelSizes: createTransientView(graph, 'empty-sizes', 'float32x2', 0),
      priorities: createTransientView(graph, 'empty-priorities', 'float32', 0),
      parameters: parameters.importToGraph(graph),
      output: {
        chosenPositions: createTransientView(graph, 'empty-choices', 'uint32', 0),
        boxes: createTransientView(graph, 'empty-boxes', 'float32x4', 0),
        status
      }
    })
  );
  const compiled = graph.compile();
  try {
    parameters.write(getGPUPointLabelPlacementParameterValues({cellSize: 1}));
    submitGraph(device, compiled, undefined);
    for (const name of LABEL_PLACEMENT_STATUS_FIELDS) {
      expect(await readUint32(statusBuffers[name], 1), name).toEqual([FINISHED[name]]);
    }
  } finally {
    compiled.destroy();
    parameters.destroy();
    for (const buffer of Object.values(statusBuffers)) buffer.destroy();
  }
});
