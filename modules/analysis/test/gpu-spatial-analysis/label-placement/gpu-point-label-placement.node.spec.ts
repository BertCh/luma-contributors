// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPUPointLabelPlacement,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
  GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT,
  GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH,
  getGPUPointLabelPlacementParameterValues,
  type GPUPointLabelPlacementProps,
  type GPUPointLabelPosition
} from '../../../src/gpu-spatial-analysis/label-placement/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  BOUNDED_POSITION_SCENE,
  getReferenceCandidates,
  MISSING_POSITION,
  OBSTACLE_PRECISION_SCENE,
  placeLabelsOnCPU,
  PRIORITY_CARDINALITY_SCENE,
  PRIORITY_PATH_SCENE,
  PRIORITY_SCENE,
  REFINEMENT_SCENE,
  type PlacementScene
} from './label-placement-oracle';
import {mapPlacementStatus} from './label-placement-status-fixture';

function createProps(
  graph: GPUCommandGraph,
  rowCount = 2,
  obstacleCount = 0
): GPUPointLabelPlacementProps {
  return {
    id: 'labels',
    coordinateUnits: 'map',
    anchors: createTransientView(graph, 'anchors', 'float32x2', rowCount),
    labelSizes: createTransientView(graph, 'sizes', 'float32x2', rowCount),
    priorities: createTransientView(graph, 'priorities', 'float32', rowCount),
    mask: createTransientView(graph, 'mask', 'uint32', rowCount),
    obstacleBoxes: createTransientView(graph, 'obstacles', 'float32x4', obstacleCount),
    parameters: createTransientView(
      graph,
      'parameters',
      'float32',
      GPU_POINT_LABEL_PLACEMENT_PARAMETER_LENGTH
    ),
    gridSize: 4,
    maximumIterations: 3,
    output: {
      chosenPositions: createTransientView(graph, 'chosen', 'uint32', rowCount),
      boxes: createTransientView(graph, 'placed-boxes', 'float32x4', rowCount),
      status: mapPlacementStatus(name => createTransientView(graph, name, 'uint32', 1))
    }
  };
}

it('uses the first available preferred box, immutable obstacles, strict touching and row tie-breaks', () => {
  const result = placeLabelsOnCPU(PRIORITY_SCENE);
  expect(result.chosenPositions).toEqual([0, 3, 0, 3, MISSING_POSITION, MISSING_POSITION]);
  expect(result.boxes).toEqual([
    [0, -3, 2, 1],
    [-2, -2, 0, 0],
    [4, 0, 6, 2],
    [2, -2, 4, 0],
    undefined,
    undefined
  ]);
  expect(result.count).toBe(4);
  expect(result.invalidCount).toBe(0);
  expect(
    getReferenceCandidates(
      {...PRIORITY_SCENE, coordinateUnits: 'screen', candidatePositions: undefined, gap: 1},
      {anchor: [10, 20], size: [6, 4], priority: 1}
    )
  ).toEqual([
    [11, 15, 17, 19],
    [11, 21, 17, 25],
    [3, 15, 9, 19],
    [3, 21, 9, 25],
    [11, 18, 17, 22],
    [3, 18, 9, 22],
    [7, 15, 13, 19],
    [7, 21, 13, 25]
  ]);
});

it('checks force displacement, obstacle repulsion and a maximality-preserving refusal', () => {
  const result = placeLabelsOnCPU(REFINEMENT_SCENE);
  expect(result.chosenPositions).toEqual([4, MISSING_POSITION, 4, 4]);
  expect(result.boxes).toEqual([[4, -2, 8, 2], undefined, [36.5, -2, 40.5, 2], [67, -2, 71, 2]]);
});

function executeLabelKernel(
  sources: ReturnType<typeof getParsedKernelSources>,
  name: string,
  bindings: readonly (Float32Array | Uint32Array)[]
): void {
  // The interpreter lacks phony assignment and ldexp. The latter scales by an exact, normal
  // power of two for the rounding helper's supported exponent interval.
  const source = sources
    .get(name)!
    .replace(/^\s*_ = [^;]+;$/gm, '')
    // The interpreter reads a single workgroup dimension as one dimension per digit.
    .replace(/@workgroup_size\((\d+)\)/, '@workgroup_size($1, 1, 1)')
    .replace(
      'ldexp(f32(errorUnits), i32(smallerExponent) - 150)',
      'f32(errorUnits) * exp2(f32(i32(smallerExponent) - 150))'
    );
  new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
    'main',
    1,
    {0: Object.fromEntries(bindings.map((binding, index) => [index, binding]))},
    {constants: sources.constantsById.get(name)}
  );
}

it.each([
  {
    name: 'all compass positions with an anchor gap',
    scene: {
      coordinateUnits: 'screen',
      cellSize: 6,
      gap: 1,
      labels: [{anchor: [10, 20], size: [6, 4], priority: 1}]
    } satisfies PlacementScene,
    eligibility: Array<boolean>(8).fill(true)
  },
  {
    name: 'the conservative obstacle footprint',
    scene: OBSTACLE_PRECISION_SCENE,
    eligibility: [true]
  },
  {
    name: 'a position with a valid lower-preference alternative',
    scene: BOUNDED_POSITION_SCENE,
    eligibility: [false, true]
  }
])('prepares eligible geometry for $name', ({scene, eligibility}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const label = scene.labels[0];
    const candidatePositions = 'candidatePositions' in scene ? scene.candidatePositions : undefined;
    const contributor = new GPUPointLabelPlacement({
      ...createProps(graph, 1),
      coordinateUnits: scene.coordinateUnits,
      candidatePositions,
      maximumIterations: 0
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const candidateBoxes = new Float32Array(eligibility.length * 4);
    const gridPositions = new Float32Array(eligibility.length * 2).fill(NaN);
    executeLabelKernel(sources, 'labels-prepare-labels', [
      Float32Array.from(label.anchor),
      Float32Array.from(label.size),
      new Uint32Array(Float32Array.of(label.priority).buffer),
      getGPUPointLabelPlacementParameterValues(scene),
      Uint32Array.of(1),
      candidateBoxes,
      gridPositions,
      new Uint32Array(1)
    ]);
    const requested = getReferenceCandidates(scene, label);
    const expected =
      scene === OBSTACLE_PRECISION_SCENE ? [[2 ** 24, -1, 2 ** 24 + 4, 1]] : requested;
    expect([...candidateBoxes]).toEqual(expected.flat());
    expect(
      eligibility.map((_, slot) => gridPositions[2 * slot] > 0 && gridPositions[2 * slot] < 1)
    ).toEqual(eligibility);
  } finally {
    device.destroy();
  }
});

it.each([
  {
    name: 'retires the middle candidate before the next priority round',
    scene: PRIORITY_PATH_SCENE,
    pendingRows: [[2], []],
    choices: [4, MISSING_POSITION, 4]
  },
  {
    name: 'commits only the higher-priority middle row in each of six paths',
    scene: PRIORITY_CARDINALITY_SCENE,
    pendingRows: [[]],
    choices: PRIORITY_CARDINALITY_SCENE.labels.map((_, row) =>
      row % 3 === 1 ? 4 : MISSING_POSITION
    )
  }
])('$name', ({scene, pendingRows, choices}) => {
  const device = createNullWebGPUDevice();
  try {
    const labelCount = scene.labels.length;
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUPointLabelPlacement({
      ...createProps(graph, labelCount),
      gridSize: 1,
      candidatePositions: scene.candidatePositions,
      maximumIterations: pendingRows.length
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const parameters = getGPUPointLabelPlacementParameterValues(scene);
    const priorityWords = new Uint32Array(
      Float32Array.from(scene.labels.map(label => label.priority)).buffer
    );
    const boxes = new Float32Array(labelCount * 4);
    const states = new Uint32Array(labelCount);
    const decisions = new Uint32Array(labelCount);
    const rowFlags = new Uint32Array(labelCount);
    executeLabelKernel(sources, 'labels-prepare-labels', [
      Float32Array.from(scene.labels.flatMap(label => label.anchor)),
      Float32Array.from(scene.labels.flatMap(label => label.size)),
      priorityWords,
      parameters,
      new Uint32Array(labelCount).fill(1),
      boxes,
      new Float32Array(labelCount * 2),
      decisions
    ]);
    executeLabelKernel(sources, 'labels-initial-candidates', [decisions, states, rowFlags]);
    const cellOffsets = Uint32Array.of(0, labelCount);
    const indexedRows = Uint32Array.from({length: labelCount}, (_, row) => row);
    for (const [round, pending] of pendingRows.entries()) {
      executeLabelKernel(sources, `labels-resolve-candidates-${round}`, [
        parameters,
        priorityWords,
        states,
        boxes,
        cellOffsets,
        indexedRows,
        decisions
      ]);
      executeLabelKernel(sources, `labels-retire-candidates-${round}`, [
        parameters,
        priorityWords,
        decisions,
        boxes,
        cellOffsets,
        indexedRows,
        states,
        rowFlags
      ]);
      expect([...rowFlags]).toEqual(scene.labels.map((_, row) => Number(pending.includes(row))));
    }
    const outputChoices = new Uint32Array(labelCount);
    executeLabelKernel(sources, 'labels-publish-discrete', [
      states,
      boxes,
      outputChoices,
      new Float32Array(labelCount * 4),
      rowFlags
    ]);
    expect([...outputChoices]).toEqual(choices);
  } finally {
    device.destroy();
  }
});

it('keeps the stored dimensions when a proposed translation would round edges differently', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const origin = 2 ** 24;
    const contributor = new GPUPointLabelPlacement({
      ...createProps(graph, 1),
      candidatePositions: ['right'],
      gridSize: 1
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const original = Float32Array.of(origin + 2, -1, origin + 4, 1);
    const proposal = new Float32Array(4);
    executeLabelKernel(sources, 'labels-propose-refinement', [
      getGPUPointLabelPlacementParameterValues({cellSize: 8, gap: 2, refinementStep: 0.25}),
      Float32Array.of(origin, 0),
      Uint32Array.of(0),
      original,
      Uint32Array.of(0, 1),
      Uint32Array.of(0),
      proposal
    ]);
    expect([...proposal]).toEqual([...original]);
  } finally {
    device.destroy();
  }
});

it.each([
  {position: 'right', edges: [2, -0.5, 3, 0.5]},
  {position: 'above', edges: [-0.5, -3, 0.5, -2]},
  {position: 'upper-right', edges: [2, -3, 3, -2]}
] as const)('preserves the gap of a screen label placed $position', ({position, edges}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUPointLabelPlacement({
      ...createProps(graph, 1),
      coordinateUnits: 'screen',
      candidatePositions: [position],
      gridSize: 1
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const box = Float32Array.from(edges);
    const proposal = new Float32Array(4);
    executeLabelKernel(sources, 'labels-propose-refinement', [
      getGPUPointLabelPlacementParameterValues({cellSize: 16, gap: 2, refinementStep: 0.25}),
      Float32Array.of(0, 0),
      Uint32Array.of(0),
      box,
      Uint32Array.of(0, 1),
      Uint32Array.of(0),
      proposal
    ]);
    expect(proposal).toEqual(box);
  } finally {
    device.destroy();
  }
});

it.each([
  {box: [0, 0, 1, 1], invalid: 0},
  {box: [2 ** -25, 0, 1, 1], invalid: 0},
  {box: [-(2 ** -25), 0, 1, 1], invalid: 1},
  {box: [-(0.25 - 2 ** -26), 0, 0.75, 1], invalid: 0},
  {box: [-0.25, 0, 0.75 + 2 ** -24, 1], invalid: 1},
  {box: [0, -(2 ** -110), 1, 1], invalid: 1},
  {box: [-1, 0, 2 ** -110, 1], invalid: 1}
])('validates the exact span of obstacle $box', ({box, invalid}) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUPointLabelPlacement(createProps(graph, 0, 1));
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    const obstacleFlags = new Uint32Array(1);
    executeLabelKernel(sources, 'labels-prepare-obstacles', [
      Float32Array.from(box),
      getGPUPointLabelPlacementParameterValues({cellSize: 1}),
      new Float32Array(4),
      new Float32Array(2),
      obstacleFlags
    ]);
    expect(obstacleFlags[0]).toBe(invalid);
  } finally {
    device.destroy();
  }
});

it('checks negative priorities and refuses to certify input with invalid obstacles', () => {
  const scene = {
    coordinateUnits: 'map',
    candidatePositions: ['right'],
    cellSize: 4,
    labels: [
      {anchor: [0, 0], size: [4, 4], priority: -9},
      {anchor: [3, 0], size: [4, 4], priority: -1},
      {anchor: [8, 0], size: [0, 4], priority: 5}
    ]
  } as const;
  expect(placeLabelsOnCPU(scene)).toEqual({
    chosenPositions: [MISSING_POSITION, 4, MISSING_POSITION],
    boxes: [undefined, [3, -2, 7, 2], undefined],
    count: 1,
    invalidCount: 1
  });
  expect(placeLabelsOnCPU({...scene, obstacleBoxes: [[0, 0, 12, 1]]})).toEqual({
    chosenPositions: [MISSING_POSITION, MISSING_POSITION, MISSING_POSITION],
    boxes: [undefined, undefined, undefined],
    count: 0,
    invalidCount: 2
  });
});

it('validates the float32 parameter ranges and preserves their word order', () => {
  const pack = getGPUPointLabelPlacementParameterValues;
  expect([...pack({gridOrigin: [-3, 9], cellSize: 4, gap: 2, refinementStep: 0.25})]).toEqual([
    -3, 9, 4, 2, 0.25
  ]);
  const equalDecimal = pack({cellSize: 0.7, gap: 0.7});
  expect([...equalDecimal]).toEqual([0, 0, Math.fround(0.7), Math.fround(0.7), 0]);
  for (const [options, field] of [
    [{gridOrigin: [Infinity, 0]}, 'gridOrigin\\[0\\]'],
    [{gridOrigin: [0, NaN]}, 'gridOrigin\\[1\\]'],
    [{cellSize: 0}, 'cellSize'],
    [{gap: -1}, 'gap'],
    [{gap: 5}, 'gap'],
    [{refinementStep: 0.5}, 'refinementStep']
  ] as const) {
    expect(() => pack({cellSize: 4, ...options})).toThrow(
      new RegExp(`^GPUPointLabelPlacement ${field} must be a finite number in`)
    );
  }
});

it('refuses incompatible context, preferences, limits, and packed view layouts during construction', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph);
    const {output} = props;
    const short = createTransientView(graph, 'short', 'uint32', 1);
    const wide = createTransientView(graph, 'wide', 'uint32', 2);
    const wrong = createTransientView(graph, 'wrong', 'float32', 1);
    const invalid: [Partial<GPUPointLabelPlacementProps>, RegExp][] = [
      [{coordinateUnits: 'meters' as never}, /^labels coordinateUnits must be 'screen' or 'map'/],
      [
        {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
        /^labels spatialContext does not support longitude-latitude/
      ],
      [
        {
          coordinateUnits: 'screen',
          spatialContext: {coordinateSpace: 'planar', metric: 'native', units: 'meters'}
        },
        /^labels spatialContext must be native and unframed/
      ],
      [{candidatePositions: null as never}, /^labels candidatePositions must be an ordered array/],
      [
        {candidatePositions: []},
        /^labels candidatePositions length must be an integer in \[1, 8\]/
      ],
      [
        {candidatePositions: ['left', 'left']},
        /^labels candidatePositions must be a unique ordered subset/
      ],
      [
        {candidatePositions: ['north' as never]},
        /^labels candidatePositions must be a unique ordered subset/
      ],
      [{gridSize: 257}, /^labels gridSize must be an integer in \[1, 256\]/],
      [{maximumCellOccupancy: 0}, /^labels maximumCellOccupancy must be an integer in \[1, 256\]/],
      [{maximumIterations: 257}, /^labels maximumIterations must be an integer in \[0, 256\]/],
      [
        {
          anchors: createTransientView(
            graph,
            'long-anchors',
            'float32x2',
            GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT + 1
          )
        },
        /^labels anchors length must be an integer in \[0, 131072\]/
      ],
      [
        {
          obstacleBoxes: createTransientView(
            graph,
            'long-obstacles',
            'float32x4',
            GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT + 1
          )
        },
        /^labels obstacleBoxes length must be an integer in \[0, 131072\]/
      ],
      [{anchors: wide as never}, /^labels anchors must be packed, uint32-aligned float32x2/],
      [{labelSizes: short as never}, /^labels labelSizes must be packed, uint32-aligned float32x2/],
      [
        {labelSizes: createTransientView(graph, 'short-sizes', 'float32x2', 1)},
        /^labels labelSizes must have 2 rows/
      ],
      [{priorities: wrong}, /^labels priorities must have 2 rows/],
      [{mask: short}, /^labels mask must have 2 rows/],
      [
        {obstacleBoxes: wide as never},
        /^labels obstacleBoxes must be packed, uint32-aligned float32x4/
      ],
      [{parameters: wrong}, /^labels parameters must have 5 rows/],
      [{output: undefined as never}, /^labels output must contain boxes/],
      [{output: {...output, status: undefined as never}}, /^labels output.status must contain/],
      [
        {output: {...output, status: {...output.status, overflow: short} as never}},
        /^labels output\.status\.overflow is unsupported/
      ],
      [
        {output: {...output, chosenPositions: short}},
        /^labels output.chosenPositions must have 2 rows/
      ],
      [
        {output: {...output, boxes: wide as never}},
        /^labels output.boxes must be packed, uint32-aligned float32x4/
      ],
      [
        {output: {...output, status: {...output.status, count: wide}}},
        /^labels output.status.count must have 1 rows/
      ],
      [
        {output: {...output, status: {...output.status, count: wrong as never}}},
        /^labels output.status.count must be packed, uint32-aligned uint32/
      ],
      [
        {output: {...output, chosenPositions: props.mask!}},
        /^labels outputs must not share buffers with inputs/
      ],
      [
        {output: {...output, status: {...output.status, validity: output.status.count}}},
        /^labels output.status.validity must use a distinct output buffer/
      ]
    ];
    const hiddenStatus = Object.defineProperty({...output.status}, 'overflow', {value: short});
    const getOverflow = vi.fn(() => short);
    const inheritedStatus = Object.assign(
      Object.create(
        Object.defineProperty({}, 'overflow', {get: getOverflow})
      ) as typeof output.status,
      output.status
    );
    for (const status of [hiddenStatus, inheritedStatus]) {
      expect(() => new GPUPointLabelPlacement({...props, output: {...output, status}})).toThrow(
        /^labels output\.status\.overflow is unsupported/
      );
    }
    expect(getOverflow).not.toHaveBeenCalled();

    for (const [patch, message] of invalid) {
      expect(() => new GPUPointLabelPlacement({...props, ...patch}), message.source).toThrow(
        message
      );
    }
  } finally {
    device.destroy();
  }
});

it('checks graph ownership and actual device bindings before allocating scratch', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = createProps(graph, 2);
    const externalGraph = new GPUCommandGraph(device);
    const badUsage = graph.createTransientBuffer({
      id: 'non-storage',
      byteLength: 16,
      usage: Buffer.COPY_SRC
    });
    const badAnchors = graph.createDataView(badUsage, {format: 'float32x2', length: 2});
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    const rejectedUsage = new GPUPointLabelPlacement({...props, anchors: badAnchors});
    expect(() => rejectedUsage.getCommandNodes(graph)).toThrow(
      /labels anchors.*buffer usage must include Buffer.STORAGE/
    );
    const rejectedGraph = new GPUPointLabelPlacement({
      ...props,
      anchors: createProps(externalGraph).anchors
    });
    expect(() => rejectedGraph.getCommandNodes(graph)).toThrow(
      /labels views must belong to the target graph/
    );
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBufferBindingSize: 128}
    });
    const rejectedScratch = new GPUPointLabelPlacement(props);
    expect(() => rejectedScratch.getCommandNodes(graph)).toThrow(
      /labels candidate and obstacle boxes needs 256 bytes in one binding \(limit 128\)/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('snapshots nested outputs and preferences, parses WGSL, and gates all per-row round work', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const candidates: GPUPointLabelPosition[] = ['below', 'upper-right'];
    const props = {...createProps(graph, 257, 1), candidatePositions: candidates};
    const originalCount = props.output.status.count;
    const originalChoices = props.output.chosenPositions;
    const contributor = new GPUPointLabelPlacement(props);
    candidates[0] = 'right';
    props.maximumIterations = 1;
    props.output.status.count = createTransientView(graph, 'replacement-count', 'uint32', 1);
    props.output.chosenPositions = createTransientView(graph, 'replacement-choices', 'uint32', 257);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(() => graph.add(nodes)).not.toThrow();
    expect(nodes.filter(node => node.id.startsWith('labels-resolve-candidates-'))).toHaveLength(3);
    const gated = nodes.filter(node =>
      /resolve-candidates|retire-candidates|remaining-/.test(node.id)
    );
    expect(gated).toHaveLength(15);
    expect(gated.every(node => node.condition?.source === 'gpu')).toBe(true);
    expect(
      nodes
        .find(node => node.id === 'labels-placed-reduction-finalize')
        ?.resources?.some(use => 'buffer' in use && use.buffer === originalCount)
    ).toBe(true);
    expect(
      nodes
        .find(node => node.id === 'labels-publish-discrete')
        ?.resources?.some(use => 'buffer' in use && use.buffer === originalChoices)
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    // WGSL template discovery can combine opposing comparisons inside a call into a template list.
    expect(sources.get('labels-prepare-labels')).toContain(
      'let inwardError = select(-error, error, upper);'
    );
    const publicationSource = sources.get('labels-publish-discrete');
    expect(publicationSource).toContain('var box = vec4f(getNaN());');
    expect(publicationSource).toContain('var bits = 0x7fc00000u;');
    expect(sources.get('labels-resolve-candidates-0')).toContain(
      'const POSITIONS = array<u32, CANDIDATE_COUNT>(7u, 0u)'
    );
    expect(sources.get('labels-resolve-candidates-0')).toContain(
      'if (waitsForHigherPriority(row, loadBox(row * CANDIDATE_COUNT + slot), lattice)) {'
    );
    expect(sources.get('labels-resolve-candidates-0')).toBe(
      sources.get('labels-resolve-candidates-2')
    );
    expect(sources.get('labels-accept-refinement')).toContain('!boxesOverlap(proposal, otherBox)');
    expect(sources.get('labels-begin-frame')).toContain(
      'largestCell[largestCellOffset] > MAXIMUM_CELL_OCCUPANCY'
    );
  } finally {
    device.destroy();
  }
});

it('keeps the command count estimate above the largest configured graph and accepts empty inputs', () => {
  const device = createNullWebGPUDevice();
  try {
    const maximalGraph = new GPUCommandGraph(device);
    const maximal = new GPUPointLabelPlacement({
      ...createProps(
        maximalGraph,
        GPU_POINT_LABEL_PLACEMENT_MAXIMUM_LABEL_COUNT,
        GPU_POINT_LABEL_PLACEMENT_MAXIMUM_OBSTACLE_COUNT
      ),
      gridSize: 256,
      maximumIterations: 256
    });
    expect(maximal.getCommandNodes(maximalGraph).length).toBeLessThanOrEqual(
      maximal.estimatedCommandNodeCount
    );

    const emptyGraph = new GPUCommandGraph(device);
    const empty = new GPUPointLabelPlacement({...createProps(emptyGraph, 0), maximumIterations: 0});
    const emptyNodes = empty.getCommandNodes(emptyGraph);
    expect(emptyNodes.some(node => node.id.includes('resolve-candidates'))).toBe(false);
    expect(emptyNodes.some(node => node.id === 'labels-placed-reduction-clear')).toBe(true);
    expect(() => emptyGraph.add(emptyNodes)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('publishes an eligible row as unresolved with maximumIterations set to zero', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const contributor = new GPUPointLabelPlacement({
      ...createProps(graph, 1),
      candidatePositions: ['right'],
      maximumIterations: 0
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.some(node => node.id.startsWith('labels-resolve-candidates-'))).toBe(false);
    const sources = getParsedKernelSources(nodes);
    const decisions = new Uint32Array(1);
    const states = new Uint32Array(1);
    const rowFlags = new Uint32Array(1);
    const boxes = new Float32Array(4);
    executeLabelKernel(sources, 'labels-prepare-labels', [
      Float32Array.of(0, 0),
      Float32Array.of(1, 1),
      new Uint32Array(Float32Array.of(1).buffer),
      getGPUPointLabelPlacementParameterValues({cellSize: 1}),
      Uint32Array.of(1),
      boxes,
      new Float32Array(2),
      decisions
    ]);
    executeLabelKernel(sources, 'labels-initial-candidates', [decisions, states, rowFlags]);
    expect([...rowFlags]).toEqual([1]);

    const choices = new Uint32Array(1);
    const outputBoxes = new Float32Array(4);
    executeLabelKernel(sources, 'labels-publish-discrete', [
      states,
      boxes,
      choices,
      outputBoxes,
      rowFlags
    ]);
    expect([...choices]).toEqual([MISSING_POSITION]);
    expect([...outputBoxes]).toEqual([NaN, NaN, NaN, NaN]);
  } finally {
    device.destroy();
  }
});
