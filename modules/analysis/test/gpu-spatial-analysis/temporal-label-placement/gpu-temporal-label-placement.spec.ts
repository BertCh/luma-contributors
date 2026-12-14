// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Buffer, Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUTemporalLabelPlacement,
  getGPUTemporalLabelPlacementParameterValues,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
  type GPUTemporalLabelPlacementProps
} from '../../../src/gpu-spatial-analysis/temporal-label-placement/index';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {MISSING_POSITION} from '../label-placement/label-placement-oracle';
import {
  createTemporalOutput,
  mapTemporalStatus,
  type TemporalFixtureFormat
} from './temporal-label-placement-fixture';
import {
  createEmptyHistory,
  getTemporalEncodedColumns,
  MOVING_LABEL_SCENE,
  placeTemporalLabelsOnCPU,
  type LabelHistory,
  type TemporalScene
} from './temporal-label-placement-oracle';

type FixtureOptions = Pick<
  GPUTemporalLabelPlacementProps,
  'maximumCellOccupancy' | 'maximumIterations'
> & {useVisibilityFractions?: boolean};

function createFixture(
  device: Device,
  initialScene: TemporalScene,
  {useVisibilityFractions = true, ...options}: FixtureOptions = {}
) {
  const graph = new GPUCommandGraph(device);
  const buffers = new Map<string, Buffer>();
  const rowCount = initialScene.labels.length;
  const obstacleCount = initialScene.obstacleBoxes?.length ?? 0;
  function bind<Format extends TemporalFixtureFormat>(
    name: string,
    format: Format,
    length: number
  ): GraphDataView<Format> {
    const components = format === 'float32x2' ? 2 : format.endsWith('x4') ? 4 : 1;
    const buffer = createOutputBuffer(device, Math.max(1, length) * components);
    buffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  }
  let ownedParameters: GPUParameterBuffer | undefined;
  function destroyOwnedBuffers(): void {
    try {
      ownedParameters?.destroy();
    } finally {
      for (const buffer of buffers.values()) buffer.destroy();
    }
  }

  function buildFixture() {
    const anchors = bind('anchors', 'float32x2', rowCount);
    const labelSizes = bind('sizes', 'float32x2', rowCount);
    const priorityTiers = bind('tiers', 'uint32', rowCount);
    const mask = bind('mask', 'uint32', rowCount);
    const visibilityFractions = useVisibilityFractions
      ? bind('visibility', 'float32', rowCount)
      : undefined;
    const obstacleBoxes = initialScene.obstacleBoxes
      ? bind('obstacles', 'float32x4', obstacleCount)
      : undefined;
    const stateStorage = bind('state', 'uint32x4', rowCount + 2);
    const state = graph.createDataView(stateStorage.buffer, {
      format: 'uint32x4',
      byteOffset: 16,
      length: rowCount
    });
    const guard = [123, 234, 345, 456];
    const stateBuffer = buffers.get('state')!;
    const initialState = new Uint32Array((rowCount + 2) * 4);
    initialState.set(guard);
    initialState.set(guard, (rowCount + 1) * 4);
    stateBuffer.write(initialState);
    const output = createTemporalOutput(rowCount, bind);
    const parameterBuffer = new GPUParameterBuffer(device, {
      id: 'temporal-parameters',
      format: 'float32',
      length: GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH
    });
    ownedParameters = parameterBuffer;
    graph.add(
      new GPUTemporalLabelPlacement({
        anchors,
        labelSizes,
        priorityTiers,
        mask,
        visibilityFractions,
        obstacleBoxes,
        parameters: parameterBuffer.importToGraph(graph),
        state,
        output,
        candidatePositions: initialScene.candidatePositions,
        gridSize: 16,
        maximumIterations: 6,
        ...options
      })
    );
    const compiled = graph.compile();
    return {
      async run(
        scene: TemporalScene,
        parameters = getGPUTemporalLabelPlacementParameterValues(scene)
      ) {
        expect(scene.labels).toHaveLength(rowCount);
        expect(scene.obstacleBoxes ?? []).toHaveLength(obstacleCount);
        const columns = getTemporalEncodedColumns(scene);
        if (rowCount > 0) {
          buffers.get('anchors')!.write(columns.anchors);
          buffers.get('sizes')!.write(columns.sizes);
          buffers.get('tiers')!.write(columns.tiers);
          buffers.get('mask')!.write(columns.mask);
          if (useVisibilityFractions) buffers.get('visibility')!.write(columns.visibility);
        }
        if (obstacleCount > 0) buffers.get('obstacles')!.write(columns.obstacles);
        parameterBuffer.write(parameters);
        submitGraph(device, compiled, undefined);
        const stateWords = await readUint32(stateBuffer, initialState.length);
        expect(stateWords.slice(0, 4)).toEqual(guard);
        expect(stateWords.slice(-4)).toEqual(guard);
        const statusReads = mapTemporalStatus(
          async name => (await readUint32(buffers.get(`status-${name}`)!, 1))[0]
        );
        const status = mapTemporalStatus(() => 0);
        for (const name of Object.keys(statusReads) as (keyof typeof statusReads)[]) {
          status[name] = await statusReads[name];
        }
        return {
          history: stateWords.slice(4, -4),
          choices: await readUint32(buffers.get('chosen-positions')!, rowCount),
          boxes: await readFloat32(buffers.get('boxes')!, rowCount * 4),
          opacity: await readFloat32(buffers.get('opacity')!, rowCount),
          validity: await readUint32(buffers.get('draw-validity')!, rowCount),
          status
        };
      },
      poisonStatus() {
        mapTemporalStatus(name => buffers.get(`status-${name}`)!.write(Uint32Array.of(0xdeadcafe)));
      },
      seedHistory(words: readonly number[]) {
        expect(words).toHaveLength(rowCount * 4);
        const guarded = initialState.slice();
        guarded.set(words, 4);
        stateBuffer.write(guarded);
      },
      destroy() {
        try {
          compiled.destroy();
        } finally {
          destroyOwnedBuffers();
        }
      }
    };
  }

  try {
    return buildFixture();
  } catch (error) {
    destroyOwnedBuffers();
    throw error;
  }
}

function expectFrame(
  actual: Awaited<ReturnType<ReturnType<typeof createFixture>['run']>>,
  expected: ReturnType<typeof placeTemporalLabelsOnCPU>,
  previous: readonly LabelHistory[],
  scene: TemporalScene
): void {
  expect(actual.choices).toEqual(
    expected.draw.map(candidate => candidate?.position ?? MISSING_POSITION)
  );
  expect(actual.boxes).toEqual(
    expected.draw.flatMap(candidate => candidate?.box ?? [NaN, NaN, NaN, NaN])
  );
  expect(actual.opacity).toEqual(expected.history.map(row => row.opacity));
  expect(actual.validity).toEqual(expected.draw.map(candidate => Number(Boolean(candidate))));
  expect(actual.history).toEqual(
    expected.history.flatMap(row => [
      row.position === MISSING_POSITION ? 0 : row.position + 1,
      Number(row.admitted),
      row.opacity * 2 ** 24,
      Number(row.visible)
    ])
  );
  expect(actual.status).toMatchObject({
    count: expected.draw.filter(Boolean).length,
    appearanceCount: expected.appearanceCount,
    disappearanceCount: expected.disappearanceCount,
    unresolvedCount: expected.unresolvedCount,
    invalidCount: expected.invalidCount,
    validity: expected.validity,
    converged: expected.validity,
    candidateOverflow: 0,
    iterationLimitReached: 0,
    approximation: 0,
    complete: Number(
      expected.validity !== 0 && expected.unresolvedCount === 0 && expected.invalidCount === 0
    )
  });
  let appearances = 0;
  let departures = 0;
  for (const [row, opacity] of actual.opacity.entries()) {
    expect(Number.isFinite(opacity)).toBe(true);
    expect(opacity - previous[row].opacity).toBeLessThanOrEqual(
      Math.fround(scene.opacityIncrease ?? 0.25)
    );
    expect(previous[row].opacity - opacity).toBeLessThanOrEqual(
      Math.fround(scene.opacityDecrease ?? 0.25)
    );
    const admitted = actual.history[row * 4 + 1] !== 0;
    appearances += Number(admitted && !previous[row].admitted);
    departures += Number(!admitted && previous[row].admitted);
    if (actual.validity[row] === 0) continue;
    const box = actual.boxes.slice(row * 4, row * 4 + 4);
    for (let other = 0; other < row; other++) {
      if (actual.validity[other] === 0) continue;
      const otherBox = actual.boxes.slice(other * 4, other * 4 + 4);
      expect(
        box[0] < otherBox[2] && otherBox[0] < box[2] && box[1] < otherBox[3] && otherBox[1] < box[3]
      ).toBe(false);
    }
  }
  expect(appearances).toBe(actual.status.appearanceCount);
  expect(departures).toBe(actual.status.disappearanceCount);
}

async function compareReplay(device: Device, frames: readonly TemporalScene[]) {
  const fixture = createFixture(device, frames[0]);
  let history = createEmptyHistory(frames[0].labels.length);
  try {
    const results: Awaited<ReturnType<typeof fixture.run>>[] = [];
    for (const scene of frames) {
      const expected = placeTemporalLabelsOnCPU(scene, history);
      const result = await fixture.run(scene);
      expectFrame(result, expected, history, scene);
      results.push(result);
      history = expected.history;
    }
    return results;
  } finally {
    fixture.destroy();
  }
}

it('replays camera motion with stable slots, tier preemption, and a settled unchanged frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const moved: TemporalScene = {
    ...MOVING_LABEL_SCENE,
    labels: [
      MOVING_LABEL_SCENE.labels[0],
      {...MOVING_LABEL_SCENE.labels[1], anchor: [20, 0]},
      {...MOVING_LABEL_SCENE.labels[2], anchor: [2, 0]}
    ]
  };
  const preempted: TemporalScene = {
    ...moved,
    labels: [{...moved.labels[0], tier: 2, mask: 1}, ...moved.labels.slice(1)]
  };
  const [first, motion, unchanged, highest] = await compareReplay(device, [
    MOVING_LABEL_SCENE,
    moved,
    moved,
    preempted
  ]);
  expect(first.choices).toEqual([MISSING_POSITION, 4, 5]);
  expect(motion.choices).toEqual([MISSING_POSITION, 4, 5]);
  expect(motion.boxes.slice(8)).toEqual([-2, -1, 2, 1]);
  expect(unchanged).toEqual(motion);
  expect(highest.choices).toEqual([4, 4, 4]);
  expect(highest.boxes.slice(8)).toEqual([2, -1, 6, 1]);
});

it('applies separate ranked budgets and keeps a visibility latch between the two thresholds', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    showThreshold: 0.75,
    hideThreshold: 0.25,
    maximumAppearances: 1,
    maximumDisappearances: 1,
    labels: [2, 1, 2].map((tier, row) => ({tier, anchor: [8 * row, 0], size: [4, 2]}))
  };
  const occluded: TemporalScene = {
    ...scene,
    labels: scene.labels.map((label, row) => ({
      ...label,
      visibilityFraction: row === 0 ? 0.25 : 0.125
    }))
  };
  const halfway: TemporalScene = {
    ...scene,
    labels: scene.labels.map(label => ({...label, visibilityFraction: 0.5}))
  };
  const visibleAgain: TemporalScene = {
    ...halfway,
    labels: halfway.labels.map((label, row) => ({
      ...label,
      visibilityFraction: row === 2 ? 0.75 : label.visibilityFraction
    }))
  };
  const frames = await compareReplay(device, [
    scene,
    scene,
    scene,
    occluded,
    halfway,
    visibleAgain
  ]);
  expect(frames.map(frame => frame.status.appearanceCount)).toEqual([1, 1, 1, 0, 0, 1]);
  expect(frames.map(frame => frame.status.disappearanceCount)).toEqual([0, 0, 0, 1, 1, 0]);
  expect(frames[3].validity).toEqual([1, 0, 0]);
  expect(frames[3].opacity).toEqual([1, 0, 0.75]);
  expect(frames[4].validity).toEqual([1, 0, 0]);
  expect(frames[5].validity).toEqual([1, 0, 1]);
});

it('keeps a drawable incumbent when either budget forbids its replacement', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    opacityIncrease: 1,
    opacityDecrease: 0.25,
    labels: [
      {anchor: [0, 0], size: [4, 2], tier: 0},
      {anchor: [0, 0], size: [4, 2], tier: 1, mask: 0}
    ]
  };
  const challenger: TemporalScene = {
    ...scene,
    labels: [scene.labels[0], {...scene.labels[1], mask: 1}]
  };
  const noAppearances = {...challenger, maximumAppearances: 0};
  const noDepartures = {...challenger, maximumDisappearances: 0};
  const frames = await compareReplay(device, [
    scene,
    noAppearances,
    noAppearances,
    noAppearances,
    noDepartures,
    noDepartures,
    challenger
  ]);
  for (const frame of frames.slice(1, -1)) {
    expect(frame.validity).toEqual([1, 0]);
    expect(frame.choices).toEqual([4, MISSING_POSITION]);
    expect(frame.opacity).toEqual([1, 0]);
    expect([frame.history[1], frame.history[5]]).toEqual([1, 0]);
    expect(frame.status).toMatchObject({appearanceCount: 0, disappearanceCount: 0});
  }
  const replaced = frames[6];
  expect(replaced.validity).toEqual([0, 1]);
  expect(replaced.choices).toEqual([MISSING_POSITION, 4]);
  expect(replaced.opacity).toEqual([0.75, 1]);
  expect([replaced.history[1], replaced.history[5]]).toEqual([0, 1]);
  expect(replaced.status).toMatchObject({appearanceCount: 1, disappearanceCount: 1});
});

it('switches sides when an obstacle moves into the historical footprint, then keeps the new side', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 8,
    gap: 1,
    candidatePositions: ['upper-right', 'lower-right'],
    labels: [{anchor: [10, 10], size: [4, 2], tier: 1}],
    obstacleBoxes: [[15, 7, 17, 9]]
  };
  const obstructed: TemporalScene = {...scene, obstacleBoxes: [[11, 7, 15, 9]]};
  const [upper, lower, retained] = await compareReplay(device, [scene, obstructed, scene]);
  expect(upper.boxes).toEqual([11, 7, 15, 9]);
  expect(lower.choices).toEqual([1]);
  expect(retained.choices).toEqual([1]);
  expect(retained.boxes).toEqual([11, 11, 15, 13]);
});

it('reports an exhausted round budget and overwrites every status for an empty frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    labels: [{anchor: [0, 0], size: [4, 2], tier: 2}]
  };
  const bounded = createFixture(device, scene, {
    maximumIterations: 0,
    useVisibilityFractions: false
  });
  try {
    const pending = await bounded.run(scene);
    expect(pending.choices).toEqual([MISSING_POSITION]);
    expect(pending.history).toEqual([0, 0, 0, 1]);
    expect(pending.status).toEqual({
      count: 0,
      appearanceCount: 0,
      disappearanceCount: 0,
      unresolvedCount: 1,
      invalidCount: 0,
      validity: 1,
      candidateOverflow: 0,
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 1,
      approximation: 0,
      complete: 0
    });
    const empty = {...scene, labels: []};
    const emptyFixture = createFixture(device, empty, {maximumIterations: 0});
    try {
      emptyFixture.poisonStatus();
      const emptyResult = await emptyFixture.run(empty);
      expect(emptyResult.status).toEqual({
        count: 0,
        appearanceCount: 0,
        disappearanceCount: 0,
        unresolvedCount: 0,
        invalidCount: 0,
        validity: 1,
        candidateOverflow: 0,
        iterationCount: 0,
        converged: 1,
        iterationLimitReached: 0,
        approximation: 0,
        complete: 1
      });
    } finally {
      emptyFixture.destroy();
    }

    const available = createFixture(device, scene, {maximumIterations: 1});
    try {
      const result = await available.run(scene);
      expect(result.validity).toEqual([1]);
      expect(result.status.iterationCount).toBe(2);
    } finally {
      available.destroy();
    }
  } finally {
    bounded.destroy();
  }
});

it('freezes the history on unusable parameters and on grid overflow, then recovers on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    labels: [
      {anchor: [0, 0], size: [4, 2], tier: 0},
      {anchor: [8, 0], size: [4, 2], tier: 1}
    ]
  };
  const fixture = createFixture(device, scene, {maximumCellOccupancy: 1});
  try {
    const first = await fixture.run(scene);
    const invalidParameters = getGPUTemporalLabelPlacementParameterValues(scene);
    invalidParameters[10] = NaN;
    const invalid = await fixture.run(scene, invalidParameters);
    expect(invalid.history).toEqual(first.history);
    expect(invalid.status).toMatchObject({
      count: 0,
      validity: 0,
      complete: 0,
      unresolvedCount: 2,
      candidateOverflow: 0
    });
    const overflow = await fixture.run({
      ...scene,
      labels: [scene.labels[0], {...scene.labels[1], anchor: [0, 0]}]
    });
    expect(overflow.history).toEqual(first.history);
    expect(overflow.status).toMatchObject({
      count: 0,
      validity: 1,
      complete: 0,
      unresolvedCount: 2,
      candidateOverflow: 1
    });
    const recovered = await fixture.run(scene);
    expect(recovered.choices).toEqual([4, 4]);
    expect(recovered.opacity).toEqual([0.5, 0.5]);
    expect(recovered.status).toMatchObject({count: 2, complete: 1, candidateOverflow: 0});
  } finally {
    fixture.destroy();
  }
});

it('sorts transition keys across the bitonic cutoff while retaining the full stable row tie-break', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    maximumAppearances: 2,
    labels: Array.from({length: 257}, (_, row) => ({
      anchor: [(row % 16) * 4, Math.floor(row / 16) * 4],
      size: [4, 2],
      tier: row === 1 || row === 255 || row === 256 ? 255 : 0
    }))
  };
  const [first, second] = await compareReplay(device, [scene, {...scene, maximumAppearances: 1}]);
  expect(first.validity.flatMap((valid, row) => (valid ? [row] : []))).toEqual([1, 255]);
  expect(second.validity.flatMap((valid, row) => (valid ? [row] : []))).toEqual([1, 255, 256]);
});

it('rejects invalid tier and visibility rows and quantizes the opacity step downward', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    opacityIncrease: 0.1,
    labels: [
      {anchor: [0, 0], size: [4, 2], tier: 0, visibilityFraction: 1 + 2 ** -25},
      {anchor: [8, 0], size: [4, 2], tier: 256},
      {anchor: [16, 0], size: [4, 2], tier: 1, visibilityFraction: NaN},
      {anchor: [24, 0], size: [4, 2], tier: 256, visibilityFraction: NaN, mask: 0}
    ]
  };
  const [result] = await compareReplay(device, [scene]);
  expect(result.validity).toEqual([1, 0, 0, 0]);
  expect(result.status.invalidCount).toBe(2);
  expect(result.opacity).toEqual([1677721 / 16777216, 0, 0, 0]);
});

it('gives the only free side to the incumbent when a same-tier newcomer has a lower slot', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right', 'left'],
    opacityIncrease: 1,
    labels: [
      {anchor: [0, 0], size: [4, 2], tier: 1, mask: 0},
      {anchor: [0, 0], size: [4, 2], tier: 1}
    ],
    obstacleBoxes: [[0, 3, 4, 5]]
  };
  const changed: TemporalScene = {
    ...scene,
    labels: [{...scene.labels[0], mask: 1}, scene.labels[1]],
    obstacleBoxes: [[0, -1, 4, 1]]
  };
  const [first, next] = await compareReplay(device, [scene, changed]);
  expect(first.choices).toEqual([MISSING_POSITION, 4]);
  expect(next.choices).toEqual([MISSING_POSITION, 5]);
  expect(next.boxes.slice(4)).toEqual([-4, -1, 0, 1]);
  expect(next.status).toMatchObject({appearanceCount: 0, disappearanceCount: 0, complete: 1});
});

it('releases an isolated, masked incumbent while an unrelated position remains pending', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right', 'left'],
    opacityIncrease: 1,
    opacityDecrease: 0.25,
    labels: [
      {anchor: [20, 0], size: [4, 2], tier: 1},
      {anchor: [0, 0], size: [4, 2], tier: 1, mask: 0},
      {anchor: [0, 0], size: [4, 2], tier: 1, mask: 0}
    ]
  };
  const fixture = createFixture(device, scene, {maximumIterations: 1});
  try {
    const first = await fixture.run(scene);
    expect(first.validity).toEqual([1, 0, 0]);
    const changed = {
      ...scene,
      labels: scene.labels.map((label, row) => ({
        ...label,
        mask: Number(row !== 0)
      }))
    };
    const next = await fixture.run(changed);
    expect(next.validity).toEqual([0, 1, 0]);
    expect(next.history[1]).toBe(0);
    expect(next.opacity[0]).toBe(0.75);
    expect(next.status).toMatchObject({
      disappearanceCount: 1,
      unresolvedCount: 1,
      iterationLimitReached: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('counts disjoint rows pending placement and waiting for admission exactly once each', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right', 'left'],
    maximumAppearances: 0,
    labels: [0, 1].map(() => ({anchor: [0, 0], size: [4, 2], tier: 1}))
  };
  const fixture = createFixture(device, scene, {maximumIterations: 1});
  try {
    const result = await fixture.run(scene);
    expect(result.validity).toEqual([0, 0]);
    expect(result.status).toMatchObject({
      unresolvedCount: 2,
      appearanceCount: 0,
      iterationLimitReached: 1,
      complete: 0
    });
  } finally {
    fixture.destroy();
  }
});

it('discards obstacle-blocked fades before they can suppress another fading label', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    maximumAppearances: 0,
    labels: [0, 3].map(coordinate => ({anchor: [coordinate, 0], size: [4, 2], tier: 1})),
    obstacleBoxes: [[-1, -1, 1, 1]]
  };
  const previous: LabelHistory[] = createEmptyHistory(2).map(row => ({
    ...row,
    position: 4,
    opacity: 1,
    visible: true
  }));
  const fixture = createFixture(device, scene);
  try {
    fixture.seedHistory([5, 0, 2 ** 24, 1, 5, 0, 2 ** 24, 1]);
    const result = await fixture.run(scene);
    expectFrame(result, placeTemporalLabelsOnCPU(scene, previous), previous, scene);
    expect(result.validity).toEqual([0, 1]);
    expect(result.boxes.slice(4)).toEqual([3, -1, 7, 1]);
  } finally {
    fixture.destroy();
  }
});

it('measures GPU direction changes only for labels drawn in both adjacent frames', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right', 'left'],
    opacityIncrease: 1,
    labels: [0, 12, 24, 36].map((coordinate, row) => ({
      anchor: [coordinate, 0],
      size: [4, 2],
      tier: 1,
      mask: Number(row !== 2)
    })),
    obstacleBoxes: [[0, 3, 4, 5]]
  };
  const changed: TemporalScene = {
    ...scene,
    obstacleBoxes: [[0, -1, 4, 1]],
    labels: scene.labels.map((label, row) => ({...label, mask: Number(row !== 3)}))
  };
  const [first, second] = await compareReplay(device, [scene, changed]);
  let sharedCount = 0;
  let changedDirectionCount = 0;
  for (const [row, shown] of first.validity.entries()) {
    if (shown === 0 || second.validity[row] === 0) continue;
    sharedCount++;
    changedDirectionCount += Number(first.choices[row] !== second.choices[row]);
  }
  expect(sharedCount).toBe(2);
  expect(changedDirectionCount / sharedCount).toBe(0.5);
  expect(second.status).toMatchObject({appearanceCount: 1, disappearanceCount: 1});
});

it.each([
  'add',
  'compile'
] as const)('releases fixture-owned buffers when graph.%s throws', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const createBuffer = device.createBuffer.bind(device);
  const destroyCallCounts: (() => number)[] = [];
  const bufferSpy = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    const destroy = vi.spyOn(buffer, 'destroy');
    destroyCallCounts.push(() => destroy.mock.calls.length);
    return buffer;
  });
  const fail = () => {
    throw new Error('forced fixture failure');
  };
  const failure =
    method === 'add'
      ? vi.spyOn(GPUCommandGraph.prototype, 'add').mockImplementationOnce(fail)
      : vi.spyOn(GPUCommandGraph.prototype, 'compile').mockImplementationOnce(fail);
  try {
    expect(() => createFixture(device, MOVING_LABEL_SCENE)).toThrow('forced fixture failure');
    expect(destroyCallCounts.length).toBeGreaterThan(0);
    expect(destroyCallCounts.every(count => count() === 1)).toBe(true);
  } finally {
    failure.mockRestore();
    bufferSpy.mockRestore();
  }
});

it('tries a remaining legal side when historical placement consumes another label’s fresh choice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right', 'left'],
    opacityIncrease: 1,
    labels: [
      {anchor: [0, 0], size: [4, 2], tier: 1},
      {anchor: [0, 0], size: [4, 2], tier: 1, mask: 0}
    ],
    obstacleBoxes: [[0, -1, 4, 1]]
  };
  const changed: TemporalScene = {
    ...scene,
    labels: [scene.labels[0], {...scene.labels[1], mask: 1}],
    obstacleBoxes: [[0, 3, 4, 5]]
  };
  const [first, next] = await compareReplay(device, [scene, changed]);
  expect(first.choices).toEqual([5, MISSING_POSITION]);
  expect(next.choices).toEqual([5, 4]);
  expect(next.boxes).toEqual([-4, -1, 0, 1, 0, -1, 4, 1]);
  expect(next.status).toMatchObject({appearanceCount: 1, disappearanceCount: 0, complete: 1});
});
