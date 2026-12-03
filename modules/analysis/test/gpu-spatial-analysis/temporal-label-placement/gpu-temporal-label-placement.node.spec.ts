// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUTemporalLabelPlacement,
  getGPUTemporalLabelPlacementParameterValues,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH,
  type GPUTemporalLabelPlacementParameters,
  type GPUTemporalLabelPlacementProps
} from '../../../src/gpu-spatial-analysis/temporal-label-placement/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {MISSING_POSITION, placeLabelsOnCPU} from '../label-placement/label-placement-oracle';
import {createTemporalOutput} from './temporal-label-placement-fixture';
import {
  createEmptyHistory,
  MOVING_LABEL_SCENE,
  placeTemporalLabelsOnCPU,
  type TemporalScene
} from './temporal-label-placement-oracle';

function createProps(graph: GPUCommandGraph): GPUTemporalLabelPlacementProps {
  const rowCount = 3;
  const state = graph.importBuffer({id: 'state', byteLength: rowCount * 16, usage: Buffer.STORAGE});
  return {
    id: 'temporal-labels',
    anchors: createTransientView(graph, 'anchors', 'float32x2', rowCount),
    labelSizes: createTransientView(graph, 'label-sizes', 'float32x2', rowCount),
    priorityTiers: createTransientView(graph, 'tiers', 'uint32', rowCount),
    visibilityFractions: createTransientView(graph, 'visibility', 'float32', rowCount),
    mask: createTransientView(graph, 'mask', 'uint32', rowCount),
    obstacleBoxes: createTransientView(graph, 'obstacles', 'float32x4', 1),
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_TEMPORAL_LABEL_PLACEMENT_PARAMETER_LENGTH
    ),
    maximumIterations: 3,
    gridSize: 4,
    maximumCellOccupancy: 16,
    candidatePositions: ['right', 'left'],
    state: graph.createDataView(state, {format: 'uint32x4', length: rowCount}),
    output: createTemporalOutput(rowCount, (name, format, length) =>
      createTransientView(graph, name, format, length)
    )
  };
}

it('validates shapes, fixed limits, ownership, and each written status destination', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const invalidCases: [Partial<GPUTemporalLabelPlacementProps>, RegExp][] = [
    [{maximumIterations: 65}, /maximumIterations must be an integer in \[0, 64\]/],
    [{gridSize: 0}, /gridSize must be an integer in \[1, 256\]/],
    [{maximumCellOccupancy: 257}, /maximumCellOccupancy must be an integer in \[1, 256\]/],
    [{candidatePositions: []}, /candidatePositions length must be an integer in \[1, 8\]/],
    [
      {candidatePositions: ['right', 'right']},
      /candidatePositions must be a unique ordered subset/
    ],
    [
      {candidatePositions: 4 as unknown as readonly []},
      /candidatePositions must be an ordered array/
    ],
    [
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}},
      /spatialContext does not support longitude-latitude coordinates/
    ],
    [
      {spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'}},
      /spatialContext must be native and unframed for screen pixels/
    ],
    [
      {
        anchors: createTransientView(
          graph,
          'too-many-anchors',
          'float32x2',
          GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT + 1
        )
      },
      /anchors length must be an integer in \[0, 16384\]/
    ],
    [
      {labelSizes: createTransientView(graph, 'short-sizes', 'float32x2', 2)},
      /labelSizes must have 3 rows/
    ],
    [
      {priorityTiers: props.visibilityFractions as unknown as typeof props.priorityTiers},
      /priorityTiers must be packed, uint32-aligned uint32 GPU data/
    ],
    [{mask: createTransientView(graph, 'short-mask', 'uint32', 1)}, /mask must have 3 rows/],
    [
      {visibilityFractions: createTransientView(graph, 'short-visibility', 'float32', 2)},
      /visibilityFractions must have 3 rows/
    ],
    [
      {
        obstacleBoxes: createTransientView(
          graph,
          'too-many-obstacles',
          'float32x4',
          GPU_TEMPORAL_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT + 1
        )
      },
      /obstacleBoxes length must be an integer in \[0, 16384\]/
    ],
    [{parameters: props.visibilityFractions}, /parameters must have 11 rows/],
    [
      {state: graph.createDataView(props.state.buffer, {format: 'uint32x4', length: 2})},
      /state must have 3 rows/
    ],
    [
      {state: createTransientView(graph, 'transient-history', 'uint32x4', 3)},
      /state must be a caller-owned imported buffer/
    ],
    [
      {output: undefined},
      /output must be an object with chosenPositions, boxes, opacity, validity and status/
    ],
    [
      {output: false as unknown as typeof props.output},
      /output must be an object with chosenPositions, boxes, opacity, validity and status/
    ],
    [
      {
        output: {
          ...props.output,
          chosenPositions: createTransientView(graph, 'short-output', 'uint32', 2)
        }
      },
      /output.chosenPositions must have 3 rows/
    ],
    [
      {output: {...props.output, status: undefined as unknown as typeof props.output.status}},
      /output.status must be an object with the named uint32 scalar views/
    ],
    [
      {output: {...props.output, status: 7 as unknown as typeof props.output.status}},
      /output.status must be an object with the named uint32 scalar views/
    ],
    [
      {output: {...props.output, status: {...props.output.status, complete: props.priorityTiers}}},
      /output.status.complete must have 1 rows/
    ],
    [
      {output: {...props.output, validity: props.priorityTiers}},
      /output.validity conflicts with priorityTiers/
    ],
    [
      {output: {...props.output, validity: props.output.chosenPositions}},
      /output.validity must use a distinct writable buffer from output.chosenPositions/
    ]
  ];
  for (const [overrides, expected] of invalidCases) {
    expect(() => new GPUTemporalLabelPlacement({...props, ...overrides})).toThrow(
      new RegExp(`^temporal-labels .*${expected.source}`)
    );
  }
  const unsupportedStatus = {...props.output.status, overflow: props.output.status.count};
  expect(
    () =>
      new GPUTemporalLabelPlacement({
        ...props,
        output: {...props.output, status: unsupportedStatus}
      })
  ).toThrow(/^temporal-labels .*output.status.overflow.*supported/);
});

it('packs frame parameters in point and temporal word order and refuses invalid bounds', () => {
  const values = getGPUTemporalLabelPlacementParameterValues({
    gridOrigin: [-8, 4],
    cellSize: 8,
    gap: 2,
    opacityIncrease: 0.5,
    opacityDecrease: 0.125,
    showThreshold: 0.75,
    hideThreshold: 0.25,
    maximumAppearances: 2,
    maximumDisappearances: 1
  });
  expect([...values]).toEqual([-8, 4, 8, 2, 0, 0.5, 0.125, 0.75, 0.25, 2, 1]);

  const invalidCases: [Partial<GPUTemporalLabelPlacementParameters>, string][] = [
    [{gridOrigin: [Infinity, 0]}, 'gridOrigin[0]'],
    [{gridOrigin: [0, NaN]}, 'gridOrigin[1]'],
    [{cellSize: 0}, 'cellSize'],
    [{gap: 5}, 'gap'],
    [{opacityIncrease: -1}, 'opacityIncrease'],
    [{opacityDecrease: Infinity}, 'opacityDecrease'],
    [{hideThreshold: -0.1}, 'hideThreshold'],
    [{showThreshold: 0.25, hideThreshold: 0.75}, 'showThreshold'],
    [{maximumAppearances: 0.5}, 'maximumAppearances'],
    [{maximumDisappearances: 16_385}, 'maximumDisappearances']
  ];
  for (const [overrides, prop] of invalidCases) {
    expect(() => getGPUTemporalLabelPlacementParameterValues({cellSize: 4, ...overrides})).toThrow(
      `GPUTemporalLabelPlacement ${prop} must be`
    );
  }
});

it('snapshots construction fields, composes the existing solver, and gates both temporal row passes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const positions: NonNullable<GPUTemporalLabelPlacementProps['candidatePositions']>[number][] = [
    'right',
    'left'
  ];
  props.candidatePositions = positions;
  const originalBoxes = props.output.boxes;
  const originalComplete = props.output.status.complete;
  const contributor = new GPUTemporalLabelPlacement(props);
  positions[0] = 'above';
  props.maximumIterations = 0;
  props.output.boxes = props.obstacleBoxes!;
  props.output.status.complete = props.output.status.converged;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('temporal-labels-fresh-prepare-labels')).toContain(
    'array<u32, CANDIDATE_COUNT>(4u, 5u)'
  );
  expect(sources.get('temporal-labels-index-temporal-candidates')).toContain(
    'array<u32, CANDIDATE_COUNT>(4u, 5u)'
  );
  expect(sources.get('temporal-labels-update-history')).toContain(
    'var<storage, read_write> history'
  );
  expect(sources.get('temporal-labels-retire-temporal-candidates-2')).toContain('retireCandidates');
  expect(sources.get('temporal-labels-prepare-ghost-candidates')).toContain('ghostHasClearPrimary');
  expect(
    nodes.find(node => node.id === 'temporal-labels-choose-temporal-position-2')?.condition
  ).toBeDefined();
  expect(
    nodes.find(node => node.id === 'temporal-labels-retire-temporal-candidates-2')?.condition
  ).toBeDefined();
  const boxPublication = nodes.find(node => node.id === 'temporal-labels-publish-boxes');
  const statusPublication = nodes.find(node => node.id === 'temporal-labels-publish-completeness');
  expect(
    boxPublication?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalBoxes &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  expect(
    statusPublication?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === originalComplete &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(true);
  expect(
    boxPublication?.resources?.some(
      resource => 'buffer' in resource && resource.buffer === props.output.boxes
    )
  ).toBe(false);
  expect(
    statusPublication?.resources?.some(
      resource =>
        'buffer' in resource &&
        resource.buffer === props.output.status.complete &&
        resource.usage === 'storage-read-write'
    )
  ).toBe(false);
});

it('retains the historical compass position on motion and yields to a higher tier', () => {
  const choices = (result: ReturnType<typeof placeTemporalLabelsOnCPU>) =>
    result.draw.map(candidate => candidate?.position ?? MISSING_POSITION);
  const first = placeTemporalLabelsOnCPU(MOVING_LABEL_SCENE, createEmptyHistory(3));
  expect(choices(first)).toEqual([MISSING_POSITION, 4, 5]);
  const moved: TemporalScene = {
    ...MOVING_LABEL_SCENE,
    labels: [
      MOVING_LABEL_SCENE.labels[0],
      {...MOVING_LABEL_SCENE.labels[1], anchor: [20, 0]},
      {...MOVING_LABEL_SCENE.labels[2], anchor: [2, 0]}
    ]
  };
  const sameTier = placeTemporalLabelsOnCPU(moved, first.history);
  expect(choices(sameTier)).toEqual([MISSING_POSITION, 4, 5]);
  expect(sameTier.draw[2]?.box).toEqual([-2, -1, 2, 1]);
  expect(sameTier.appearanceCount).toBe(0);
  expect(placeTemporalLabelsOnCPU(moved, sameTier.history)).toEqual(sameTier);
  const higherTier = placeTemporalLabelsOnCPU(
    {...moved, labels: [{...moved.labels[0], tier: 2, mask: 1}, ...moved.labels.slice(1)]},
    sameTier.history
  );
  expect(choices(higherTier)).toEqual([4, 4, 4]);
  expect(higherTier.draw[0]?.box).toEqual([-2, -1, 2, 1]);
  expect(higherTier.draw[2]?.box).toEqual([2, -1, 6, 1]);
  expect(higherTier.disappearanceCount).toBe(0);
});

it('caps transitions in priority order and uses different thresholds for hidden and visible labels', () => {
  const scene: TemporalScene = {
    cellSize: 4,
    candidatePositions: ['right'],
    showThreshold: 0.75,
    hideThreshold: 0.25,
    maximumAppearances: 1,
    maximumDisappearances: 1,
    labels: [2, 1, 2].map((tier, row) => ({tier, anchor: [8 * row, 0], size: [4, 2]}))
  };
  const first = placeTemporalLabelsOnCPU(scene, createEmptyHistory(3));
  const second = placeTemporalLabelsOnCPU(scene, first.history);
  const third = placeTemporalLabelsOnCPU(scene, second.history);
  expect(first.history.map(row => row.opacity)).toEqual([0.25, 0, 0]);
  expect(second.history.map(row => row.opacity)).toEqual([0.5, 0, 0.25]);
  expect(third.history.map(row => row.opacity)).toEqual([0.75, 0.25, 0.5]);
  const obscured: TemporalScene = {
    ...scene,
    labels: scene.labels.map((label, row) => ({
      ...label,
      visibilityFraction: row === 0 ? 0.25 : 0.125
    }))
  };
  const fourth = placeTemporalLabelsOnCPU(obscured, third.history);
  expect(fourth.history.map(row => row.admitted)).toEqual([true, false, true]);
  expect(fourth.history.map(row => row.opacity)).toEqual([1, 0, 0.75]);
  expect(fourth.draw.map(Boolean)).toEqual([true, false, false]);
  expect(fourth.disappearanceCount).toBe(1);
  expect(fourth.unresolvedCount).toBe(1);

  const halfway: TemporalScene = {
    ...scene,
    labels: scene.labels.map(label => ({...label, visibilityFraction: 0.5}))
  };
  const fifth = placeTemporalLabelsOnCPU(halfway, fourth.history);
  expect(fifth.history.map(row => row.visible)).toEqual([true, false, false]);
  expect(fifth.history.map(row => row.admitted)).toEqual([true, false, false]);
  expect(fifth.history.map(row => row.opacity)).toEqual([1, 0, 0.5]);
});

it('keeps the incumbent side through repeated camera motion that alternates the fresh side', () => {
  let history = createEmptyHistory(2);
  const freshPositions: number[] = [];
  const temporalPositions: number[] = [];
  for (const blockerX of [2, 10, 2, 10, 2]) {
    const frame: TemporalScene = {
      cellSize: 4,
      candidatePositions: ['right', 'left'],
      labels: [
        {anchor: [blockerX, 0], size: [4, 2], tier: 2},
        {anchor: [2, 0], size: [4, 2], tier: 1}
      ]
    };
    const fresh = placeLabelsOnCPU({
      ...frame,
      coordinateUnits: 'screen',
      labels: frame.labels.map(label => ({...label, priority: label.tier}))
    });
    const temporal = placeTemporalLabelsOnCPU(frame, history);
    freshPositions.push(fresh.chosenPositions[1]);
    temporalPositions.push(temporal.draw[1]?.position ?? MISSING_POSITION);
    history = temporal.history;
  }
  expect(freshPositions).toEqual([5, 4, 5, 4, 5]);
  expect(temporalPositions).toEqual([5, 5, 5, 5, 5]);
});
