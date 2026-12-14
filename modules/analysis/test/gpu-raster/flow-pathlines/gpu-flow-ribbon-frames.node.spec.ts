// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  GPUGraphDataView as GraphDataView,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphBufferUsage
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getGPUFlowRibbonFramesParameterValues,
  GPUFlowRibbonFrames,
  GPU_FLOW_RIBBON_FRAMES_MAXIMUM_VERTEX_COUNT,
  GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH,
  type GPUFlowRibbonFramesProps,
  type GPUFlowRibbonFramesSettings
} from '../../../src/raster-analysis/flow-pathlines/ribbon-frames/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computeRibbonFramesReference,
  makeQuarterTurnTrajectory
} from './flow-ribbon-frames-reference';

function makeProps(vertexCount = 10, samplesPerTrajectory = 5) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice(), {id: 'ribbon-frames-node-test'});
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props: GPUFlowRibbonFramesProps = {
    positions: view('positions', 'float32x3', vertexCount),
    mask: view('mask', 'uint32', vertexCount),
    samplesPerTrajectory,
    inputLayout: 'sample-major',
    parameters: view('parameters', 'float32', 4),
    output: {
      frames: view('frames', 'float32x3', vertexCount * 3),
      ribbonEdges: view('ribbon-edges', 'float32x3', vertexCount * 2),
      validity: view('validity', 'uint32', vertexCount),
      status: {
        uncertainCount: view('uncertain-count', 'uint32', 1),
        unresolvedCount: view('unresolved-count', 'uint32', 1),
        approximation: view('approximation', 'uint32', 1)
      }
    }
  };
  return {graph, view, props};
}

function expectVector(actual: ArrayLike<number>, expected: readonly number[]) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, component) => {
    expect(Number.isFinite(actual[component])).toBe(true);
    expect(actual[component]).toBeCloseTo(value, 6);
  });
}

function getNodeViews(
  node: GPUCommandNode | undefined,
  usage: GPUGraphBufferUsage
): GraphDataView[] {
  return (node?.resources ?? []).flatMap(resource =>
    resource.usage === usage && 'buffer' in resource && resource.buffer instanceof GraphDataView
      ? [resource.buffer]
      : []
  );
}

function expectPrefixResources(
  nodes: readonly GPUCommandNode[],
  initialName: string,
  prefixName: string
) {
  const initial = nodes.find(node => node.id.endsWith(initialName));
  // Both initial kernels declare their scratch destination as the first writable binding.
  let previousDestination = getNodeViews(initial, 'storage-read-write')[0];
  expect(previousDestination).toBeInstanceOf(GraphDataView);
  for (const pass of nodes.filter(node => node.id.includes(prefixName))) {
    const source = getNodeViews(pass, 'storage-read');
    const destination = getNodeViews(pass, 'storage-read-write');
    expect(source).toHaveLength(1);
    expect(destination).toHaveLength(1);
    expect(source[0].buffer).toBe(previousDestination.buffer);
    expect(destination[0].buffer).not.toBe(source[0].buffer);
    previousDestination = destination[0];
  }
}

it('matches hand-computed straight, circular, and noncommuting right-angle turns', () => {
  const straight = computeRibbonFramesReference(
    [
      {
        positions: [
          [2, 4, 5],
          [3, 4, 5],
          [6, 4, 5]
        ]
      }
    ],
    2
  );
  expect(Array.from(straight.validity)).toEqual([1, 1, 1]);
  expectVector(straight.frames.slice(0, 9), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  expectVector(straight.ribbonEdges.slice(12), [6, 3, 5, 6, 5, 5]);

  const circle = computeRibbonFramesReference([makeQuarterTurnTrajectory(5, 0)], 2, [1, 1, 0]);
  const inverseRootTwo = Math.SQRT1_2;
  expectVector(circle.frames.slice(9, 18), [
    -inverseRootTwo,
    -inverseRootTwo,
    0,
    -inverseRootTwo,
    inverseRootTwo,
    0,
    0,
    0,
    -1
  ]);
  expectVector(circle.ribbonEdges.slice(6, 12), [
    inverseRootTwo,
    1 - inverseRootTwo,
    0,
    -inverseRootTwo,
    1 + inverseRootTwo,
    0
  ]);

  const corners = computeRibbonFramesReference(
    [
      {
        positions: [
          [0, 0, 0],
          [1, 0, 0],
          [1, 1, 0],
          [1, 1, 1],
          [2, 1, 1]
        ]
      }
    ],
    2,
    [0, 1, 0]
  );
  expectVector(corners.frames.slice(27, 36), [1, 0, 0, 0, 0, 1, 0, -1, 0]);
  expect(corners.uncertainCount).toBe(0);
});

it('shares a frame on repeats, preserves sides across a cusp, and restarts after a mask gap', () => {
  const result = computeRibbonFramesReference(
    [
      {
        positions: [
          [0, 0, 0],
          [1, 0, 0],
          [1, 0, 0],
          [0, 0, 0],
          [1, 0, 0],
          [1, 0, 0],
          [1, 0, 0]
        ],
        mask: [1, 1, 1, 1, 1, 0, 1]
      }
    ],
    2
  );
  expect(Array.from(result.validity)).toEqual([1, 1, 1, 1, 1, 0, 0]);
  expectVector(result.frames.slice(9, 18), [-1, 0, 0, 0, 1, 0, 0, 0, -1]);
  expect(result.frames.slice(9, 18)).toEqual(result.frames.slice(18, 27));
  expectVector(result.frames.slice(27, 36), [1, 0, 0, 0, 1, 0, 0, 0, 1]);
  expect(result.uncertainCount).toBe(2);
  expect(result.approximation).toBe(1);
  expect(result.unresolvedCount).toBe(1);
  expect(result.ribbonEdges.slice(30).every(Number.isNaN)).toBe(true);
});

it('uses the signed tiny turn for a near reversal outside the cusp interval', () => {
  const rise = 1 / 8192;
  const result = computeRibbonFramesReference(
    [
      {
        positions: [
          [0, 0, 0],
          [1, 0, 0],
          [0, rise, 0]
        ]
      }
    ],
    2,
    [0, 1, 0]
  );
  const divisor = Math.hypot(1, rise);
  expectVector(result.frames.slice(9, 18), [
    -1 / divisor,
    rise / divisor,
    0,
    -rise / divisor,
    -1 / divisor,
    0,
    0,
    0,
    1
  ]);
  expect(result.uncertainCount).toBe(0);
  expect(result.approximation).toBe(0);
});

it('distinguishes opposite sides of the cusp threshold before rounding the chords', () => {
  const quantum = 2 ** -26;
  for (const [height, statuses] of [
    [quantum, [1, 0, 1]],
    [-quantum, [0, 0, 0]]
  ] as const) {
    const result = computeRibbonFramesReference(
      [
        {
          positions: [
            [0, 0, 0],
            [1, 1, 1],
            [136 * quantum, 0, height]
          ]
        }
      ],
      2
    );
    expect([result.uncertainCount, result.unresolvedCount, result.approximation]).toEqual(statuses);
  }
});

it('uses the least-aligned chord axis before normalization and gives X priority in a true tie', () => {
  const axisY = computeRibbonFramesReference(
    [
      {
        positions: [
          [-(2 ** -26), 0, 0],
          [1, 1, 2]
        ]
      }
    ],
    2
  );
  const axisX = computeRibbonFramesReference(
    [
      {
        positions: [
          [0, 0, 0],
          [1, 1, 2]
        ]
      }
    ],
    2
  );
  expectVector(
    axisY.frames.slice(3, 6),
    [-1, 5, -2].map(value => value / Math.sqrt(30))
  );
  expectVector(
    axisX.frames.slice(3, 6),
    [5, -1, -2].map(value => value / Math.sqrt(30))
  );
});

it('pins the hint and edge offset limits independently of GPU denormal handling', () => {
  const minimumNormal = 2 ** -126;
  const path = [
    {
      positions: [
        [0, 0, 0],
        [1, 0, 0]
      ]
    } as const
  ];
  const rejected = computeRibbonFramesReference(path, 2, [0, 0, minimumNormal / 2]);
  expect(Array.from(rejected.validity)).toEqual([0, 0]);
  expect(rejected.unresolvedCount).toBe(2);
  const normalZ = computeRibbonFramesReference(path, 2, [0, 0, minimumNormal]);
  expectVector(normalZ.frames.slice(3, 6), [0, 0, 1]);

  const smallWidth = computeRibbonFramesReference(
    [
      {
        positions: [
          [0, 3 * minimumNormal, 3 * minimumNormal],
          [1, 3 * minimumNormal, 3 * minimumNormal]
        ]
      }
    ],
    2 * minimumNormal,
    [0, 1, 1]
  );
  expect(Array.from(smallWidth.validity)).toEqual([0, 0]);
  expect(smallWidth.unresolvedCount).toBe(2);
});

it('packs replay parameters and refuses nonrepresentable values or malformed records', () => {
  const destination = new Float32Array(4);
  expect(
    getGPUFlowRibbonFramesParameterValues({ribbonWidth: 3, initialNormal: [0, -2, 4]}, destination)
  ).toBe(destination);
  expect(Array.from(destination)).toEqual([3, 0, -2, 4]);
  expect(Array.from(getGPUFlowRibbonFramesParameterValues({ribbonWidth: 1}))).toEqual([1, 0, 0, 0]);
  expect(() =>
    getGPUFlowRibbonFramesParameterValues({ribbonWidth: 1}, new Float32Array(3))
  ).toThrow(/^GPUFlowRibbonFrames destination must have exactly 4 rows/);
  for (const ribbonWidth of [0, GPU_FLOW_RIBBON_FRAMES_MINIMUM_WIDTH / 2, Infinity]) {
    expect(() => getGPUFlowRibbonFramesParameterValues({ribbonWidth})).toThrow(
      /^GPUFlowRibbonFrames ribbonWidth must be a finite number in/
    );
  }
  expect(() =>
    getGPUFlowRibbonFramesParameterValues({
      ribbonWidth: 1,
      initialNormal: [1, 2] as unknown as GPUFlowRibbonFramesSettings['initialNormal']
    })
  ).toThrow(/^GPUFlowRibbonFrames initialNormal must have three components/);
  for (const component of [0, 1, 2]) {
    const hint: [number, number, number] = [1, 2, 3];
    hint[component] = NaN;
    expect(() =>
      getGPUFlowRibbonFramesParameterValues({ribbonWidth: 1, initialNormal: hint})
    ).toThrow(
      new RegExp(`^GPUFlowRibbonFrames initialNormal\\[${component}\\] must be a finite number`)
    );
  }
  expect(() =>
    getGPUFlowRibbonFramesParameterValues({ribbonWidth: 2, initialNormal: [0, 0, 2 ** -127]})
  ).toThrow(/^GPUFlowRibbonFrames initialNormal must be zero or have a normal float32 component/);
  expect(
    getGPUFlowRibbonFramesParameterValues({ribbonWidth: 2, initialNormal: [0, 0, 2 ** -126]})[3]
  ).toBe(2 ** -126);
});

it('refuses wrong input shapes, output shapes, coordinate models, and storage aliasing', () => {
  const {graph, view, props} = makeProps();
  const {output} = props;
  const refuse = (change: Partial<GPUFlowRibbonFramesProps>, message: RegExp) => {
    expect(() => new GPUFlowRibbonFrames({...props, ...change})).toThrow(message);
  };
  try {
    refuse(
      {spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}},
      /^GPUFlowRibbonFrames spatialContext does not support longitude-latitude coordinates/
    );
    refuse(
      {spatialContext: {coordinateSpace: 'planar', metric: 'none'}},
      /^GPUFlowRibbonFrames spatialContext does not support the none metric/
    );
    refuse(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'split', kind: 'crs', precision: 'float64-split'}
        }
      },
      /^GPUFlowRibbonFrames spatialContext.frame must describe float32 Cartesian linear coordinates/
    );
    refuse(
      {
        spatialContext: {
          coordinateSpace: 'planar',
          metric: 'native',
          frame: {id: 'wgs84-3d', kind: 'crs', crs: 'EPSG:4979'}
        }
      },
      /^GPUFlowRibbonFrames spatialContext\.frame\.crs .*must identify planar linear coordinates/
    );
    refuse(
      {inputLayout: 'unordered' as GPUFlowRibbonFramesProps['inputLayout']},
      /^GPUFlowRibbonFrames inputLayout must be 'trajectory-major' or 'sample-major'/
    );
    refuse(
      {
        positions: view(
          'wrong-positions',
          'float32',
          10
        ) as unknown as GPUFlowRibbonFramesProps['positions']
      },
      /^GPUFlowRibbonFrames positions must be packed, uint32-aligned/
    );
    refuse(
      {positions: view('over-cap', 'float32x3', GPU_FLOW_RIBBON_FRAMES_MAXIMUM_VERTEX_COUNT + 1)},
      /^GPUFlowRibbonFrames positions.length must be an integer in/
    );
    refuse(
      {samplesPerTrajectory: 0},
      /^GPUFlowRibbonFrames samplesPerTrajectory must be an integer in \[1, 10\]/
    );
    refuse(
      {samplesPerTrajectory: 3},
      /^GPUFlowRibbonFrames samplesPerTrajectory must divide positions.length exactly/
    );
    refuse({mask: view('short-mask', 'uint32', 9)}, /^GPUFlowRibbonFrames mask must have 10 rows/);
    refuse(
      {parameters: view('short-record', 'float32', 3)},
      /^GPUFlowRibbonFrames parameters must have 4 rows/
    );
    refuse(
      {output: undefined as unknown as GPUFlowRibbonFramesProps['output']},
      /^GPUFlowRibbonFrames output must supply caller-owned destinations/
    );
    refuse(
      {output: {...output, status: undefined as unknown as typeof output.status}},
      /^GPUFlowRibbonFrames output.status must supply uncertainCount, unresolvedCount and approximation/
    );
    refuse(
      {output: {...output, frames: view('short-frames', 'float32x3', 29)}},
      /^GPUFlowRibbonFrames output.frames must have 30 rows/
    );
    refuse(
      {output: {...output, ribbonEdges: view('short-edges', 'float32x3', 19)}},
      /^GPUFlowRibbonFrames output.ribbonEdges must have 20 rows/
    );
    refuse(
      {output: {...output, validity: view('short-validity', 'uint32', 9)}},
      /^GPUFlowRibbonFrames output.validity must have 10 rows/
    );
    for (const field of ['uncertainCount', 'unresolvedCount', 'approximation'] as const) {
      refuse(
        {
          output: {
            ...output,
            status: {...output.status, [field]: view(`long-${field}`, 'uint32', 2)}
          }
        },
        new RegExp(`^GPUFlowRibbonFrames output\\.status\\.${field} must have 1 rows`)
      );
    }
    const unsupported = {...output.status, complete: output.status.approximation};
    refuse(
      {output: {...output, status: unsupported}},
      /^GPUFlowRibbonFrames output.status.complete has no writer/
    );
    refuse(
      {mask: output.validity},
      /^GPUFlowRibbonFrames output\[2\].*logical byte ranges must not overlap/
    );
  } finally {
    graph.device.destroy();
  }
});

it('accepts disjoint status views on one imported buffer when their dispatches are separate', () => {
  const {graph, props} = makeProps();
  const storage = graph.device.createBuffer({byteLength: 512, usage: Buffer.STORAGE});
  try {
    const uncertainCount = importGraphBuffer(graph, 'shared-status', storage, 'uint32', 1);
    const unresolvedCount = graph.createDataView(uncertainCount.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    const status = {...props.output.status, uncertainCount, unresolvedCount};
    const output = {...props.output, status};
    const contributor = new GPUFlowRibbonFrames({...props, output});
    expect(contributor.getCommandNodes(graph).length).toBeGreaterThan(0);
    expect(
      () =>
        new GPUFlowRibbonFrames({
          ...props,
          output: {...output, status: {...status, unresolvedCount: uncertainCount}}
        })
    ).toThrow(/^GPUFlowRibbonFrames output\[4\].*logical byte ranges must not overlap/);
  } finally {
    storage.destroy();
    graph.device.destroy();
  }
});

it('captures the validated shape and declares race-free prefix passes within the node budget', () => {
  const {graph, view, props} = makeProps();
  try {
    const originalPositions = props.positions;
    const originalFrames = props.output.frames;
    const originalApproximation = props.output.status.approximation;
    const contributor = new GPUFlowRibbonFrames(props);
    props.samplesPerTrajectory = 2;
    props.inputLayout = 'trajectory-major';
    props.positions = view('replacement', 'float32x2', 4);
    props.output.frames = view('replacement-frames', 'float32x3', 8);
    props.output.status.approximation = view('replacement-status', 'uint32', 2);
    const nodes = contributor.getCommandNodes(graph);
    expect(contributor.trajectoryCount).toBe(2);
    expect(contributor.samplesPerTrajectory).toBe(5);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('-extend-spans-'))).toHaveLength(2);
    expect(nodes.filter(node => node.id.includes('-prefix-transport-'))).toHaveLength(3);
    const publishNode = nodes.find(node => node.id.endsWith('-publish-ribbon'));
    const approximationNode = nodes.find(node => node.id.endsWith('-publish-approximation'));
    expect(getNodeViews(publishNode, 'storage-read').some(view => view === originalPositions)).toBe(
      true
    );
    expect(
      getNodeViews(publishNode, 'storage-read-write').some(view => view === originalFrames)
    ).toBe(true);
    expect(getNodeViews(approximationNode, 'storage-read-write')[0]).toBe(originalApproximation);
    expectPrefixResources(nodes, '-initial-spans', '-extend-spans-');
    expectPrefixResources(nodes, '-local-transport', '-prefix-transport-');
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const publish = kernels.find(kernel => kernel.id.includes('-publish-ribbon'));
    expect(publish?.source).toContain('SAMPLES_PER_TRAJECTORY: u32 = 5u');
    expect(publish?.source).toContain('row % SAMPLES_PER_TRAJECTORY * 2u');
    expect(publish?.source).toContain('framesOffset + 9u * index');
    expect(publish?.source).toContain('ribbonEdgesOffset + 6u * index');
    expect(publish?.source).toMatch(
      /if \(supportsRibbonOffset\(currentNormal, halfWidth\)\) \{\s+let offset = halfWidth \* currentNormal/
    );
    const localTransport = kernels.find(kernel => kernel.id.includes('-local-transport'))?.source;
    expect(localTransport).toContain('sine / (2.0 * halfSine)');
    expect(localTransport).toContain('orientExactDeterminant(start.yz, corner.yz, end.yz)');
    const prefix = kernels.find(kernel => kernel.id.includes('-prefix-transport-2'));
    expect(prefix?.source).toContain('index % SAMPLES_PER_TRAJECTORY >= 4u');
    expect(prefix?.source).toContain('multiplyRibbonRotations(later.rotation, earlier.rotation)');
    for (const {id, source, operation} of kernels) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
      if (operation === 'GPUFlowRibbonFrames') {
        // The local pass includes the shared fixed-word integer determinant implementation.
        const contributorSource = id.includes('-local-transport')
          ? source.slice(source.indexOf('fn getRibbonCornerCoordinate'))
          : source;
        expect(contributorSource).not.toMatch(/\b(?:for|while|loop)\s*[(\{]/);
      }
    }
  } finally {
    graph.device.destroy();
  }
});

it('declares a one-slot route without either prefix and rejects views from another graph', () => {
  const {graph, props} = makeProps(1, 1);
  try {
    const contributor = new GPUFlowRibbonFrames(props);
    const otherGraph = new GPUCommandGraph(graph.device, {id: 'foreign-graph'});
    expect(() => contributor.getCommandNodes(otherGraph)).toThrow(
      /^GPUFlowRibbonFrames views must belong to the target graph/
    );
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => /-(?:extend-spans|prefix-transport)-/.test(node.id))).toBe(false);
  } finally {
    graph.device.destroy();
  }
});
