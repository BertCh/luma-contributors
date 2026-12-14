// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {addRoadExtractionCostMatrix} from '../../../src/gpu-network/road-extraction/index';
import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {GPUElementwise} from '@luma.gl/graph/gpu-primitives';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {GPUNetworkCostMatrix} from '../../../src/gpu-network/network-accessibility/gpu-network-cost-matrix';
import {GPUNetworkNoding} from '../../../src/gpu-network/network-noding/gpu-network-noding';
import {
  addRoadExtractionRecipe,
  getGPURoadExtractionThresholdValues
} from '../../../src/raster-analysis/road-extraction/index';
import {getGPURasterSkeletonNetworkParameterValues} from '../../../src/raster-analysis/skeleton-network/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {
  extractRoadsOnCPU,
  makeRoadScene,
  ROAD_TEST_NODATA,
  roadThresholds
} from './road-extraction-oracle';
import {makeRoadOutput, type RoadTestFormat} from './road-extraction-test-ports';

function makeHarness(device: Device) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputs = new Map<string, {buffer: Buffer; words: number; integer: boolean}>();
  let compiled: ReturnType<typeof graph.compile> | undefined;
  function allocate<Format extends RoadTestFormat>(
    name: string,
    format: Format,
    values: ArrayLike<number>
  ) {
    const components = format.endsWith('x2') ? 2 : 1;
    const integer = format.startsWith('uint32');
    const buffer = device.createBuffer({
      data: integer ? Uint32Array.from(values) : Float32Array.from(values),
      usage: Buffer.STORAGE | Buffer.COPY_SRC | Buffer.COPY_DST
    });
    buffers.push(buffer);
    return {
      buffer,
      view: importGraphBuffer(graph, name, buffer, format, values.length / components)
    };
  }
  return {
    graph,
    input: allocate,
    output<Format extends RoadTestFormat>(name: string, format: Format, length: number) {
      const words = length * (format.endsWith('x2') ? 2 : 1);
      const {view, buffer} = allocate(name, format, new Array<number>(words).fill(12345));
      outputs.set(name, {buffer, words, integer: format.startsWith('uint32')});
      return view;
    },
    async submit() {
      compiled ??= graph.compile();
      submitGraph(device, compiled, undefined);
      return Object.fromEntries(
        await Promise.all(
          [...outputs].map(
            async ([name, {buffer, words, integer}]) =>
              [name, await (integer ? readUint32 : readFloat32)(buffer, words)] as const
          )
        )
      );
    },
    destroy() {
      compiled?.destroy();
      for (const buffer of buffers) buffer.destroy();
    }
  };
}

type RoadCase = {
  kind: Parameters<typeof makeRoadScene>[0];
  maximumHysteresisIterations?: number;
  maximumThinningIterations?: number;
  maximumIterations?: number;
  edgeCapacity?: number;
  withNoding?: boolean;
};

function declareRoads(
  harness: ReturnType<typeof makeHarness>,
  {
    kind,
    maximumHysteresisIterations = 8,
    maximumThinningIterations = 4,
    maximumIterations = 4,
    edgeCapacity = 6,
    withNoding = false
  }: RoadCase
) {
  const {graph} = harness;
  const scene = makeRoadScene(kind);
  const closingRadius = kind === 'gap' || kind === 'masked-gap' ? 1 : 0;
  const minimumSpurLength = kind === 'junction' ? 3.25 : 0;
  const capacity = {nodeCapacity: kind === 'diagonal' ? 4 : 8, edgeCapacity, vertexCapacity: 24};
  const thresholds = harness.input(
    'thresholds',
    'float32',
    getGPURoadExtractionThresholdValues(roadThresholds)
  );
  const output = makeRoadOutput(harness.output, capacity);
  const recipe = addRoadExtractionRecipe(graph, {
    grid: scene.grid,
    input: {
      id: 'road-probability',
      format: 'float32',
      storage: {
        kind: 'buffer',
        values: harness.input('probabilities', 'float32', scene.probabilities).view
      },
      noDataValue: ROAD_TEST_NODATA,
      validity: harness.input('domain-validity', 'uint32', scene.validity).view
    },
    thresholds: thresholds.view,
    parameters: harness.input(
      'parameters',
      'float32',
      getGPURasterSkeletonNetworkParameterValues({grid: scene.grid, minimumSpurLength})
    ).view,
    closingRadius,
    maximumHysteresisIterations,
    maximumThinningIterations,
    maximumIterations,
    output
  });
  for (const [name, source] of [
    ['hysteresis-mask', recipe.intermediates.hysteresis.storage.values],
    ['closed-mask', recipe.intermediates.closed.storage.values],
    [
      'threshold-complete',
      recipe.status.stages.find(stage => stage.stage === 'thresholds')!.status.complete!
    ],
    [
      'hysteresis-converged',
      recipe.status.stages.find(stage => stage.stage === 'hysteresis')!.status.converged!
    ],
    [
      'hysteresis-limit',
      recipe.status.stages.find(stage => stage.stage === 'hysteresis')!.status
        .iterationLimitReached!
    ]
  ] as const) {
    graph.add(
      new GPUElementwise({
        id: `read-${name}`,
        operation: 'copy',
        input: source,
        output: harness.output(name, 'uint32', source.length)
      })
    );
  }
  const startNodes =
    kind === 'junction' && withNoding
      ? [0, capacity.nodeCapacity - 1, 2]
      : [0, capacity.nodeCapacity - 1];
  addRoadExtractionCostMatrix(graph, recipe.outputs.routing, {
    startNodes: harness.input('start-node', 'uint32', startNodes).view,
    maximumIterations: 8,
    output: {
      costs: harness.output('costs', 'float32', startNodes.length * capacity.nodeCapacity),
      status: {sourceComplete: harness.output('source-complete', 'uint32', 1)}
    }
  });
  if (withNoding) addNoding(harness, recipe.outputs.lines);
  return {
    thresholds: thresholds.buffer,
    reference(nextThresholds = roadThresholds) {
      return extractRoadsOnCPU({
        ...scene,
        ...nextThresholds,
        ...capacity,
        closingRadius,
        minimumSpurLength,
        maximumHysteresisIterations,
        maximumThinningIterations,
        maximumIterations
      });
    }
  };
}

function addNoding(
  harness: ReturnType<typeof makeHarness>,
  lines: ConstructorParameters<typeof GPUNetworkNoding>[0]['lines']
) {
  const {graph, output} = harness;
  const pieceCapacity = 8;
  const nodeCapacity = 8;
  const word = (name: string) => output(name, 'uint32', 1);
  const noding = new GPUNetworkNoding({
    id: 'road-noding',
    lines,
    intersectionCapacity: 32,
    tolerance: harness.input('snap-tolerance', 'float32', [0]).view,
    output: {
      pieces: {
        geometry: {
          kind: 'lines',
          positions: output('noded-vertices', 'float32x2', 32),
          lineOffsets: output('noded-lines', 'uint32', pieceCapacity + 1)
        },
        sourceFeatureRows: output('noded-sources', 'uint32', pieceCapacity),
        status: {count: word('noded-edges'), overflow: word('noded-piece-overflow')}
      },
      nodes: {
        positions: output('noded-nodes', 'float32x2', nodeCapacity),
        status: {count: word('noded-node-count')}
      },
      edges: {
        fromNodes: output('noded-from', 'uint32', pieceCapacity),
        toNodes: output('noded-to', 'uint32', pieceCapacity),
        lengths: output('noded-lengths', 'float32', pieceCapacity)
      },
      topology: {
        offsets: output('noded-offsets', 'uint32', nodeCapacity + 1),
        neighbors: output('noded-neighbors', 'uint32', 2 * pieceCapacity),
        weights: output('noded-weights', 'float32', 2 * pieceCapacity)
      },
      status: {overflow: word('noded-overflow'), uncertainCount: word('noded-uncertain')}
    }
  });
  graph.add(noding);
  graph.add(
    new GPUNetworkCostMatrix({
      id: 'noded-road-cost-matrix',
      nodedTopology: noding.outputTopology,
      startNodes: harness.input('noded-road-start', 'uint32', [0, 2]).view,
      maximumIterations: 8,
      output: {
        costs: output('noded-costs', 'float32', 2 * nodeCapacity),
        status: {sourceComplete: word('noded-source-complete')}
      }
    })
  );
}

function expectRoadResult(
  gpu: Record<string, number[]>,
  cpu: ReturnType<typeof extractRoadsOnCPU>
) {
  expect(gpu['threshold-complete']).toEqual([Number(cpu.thresholdComplete)]);
  expect(gpu['hysteresis-converged']).toEqual([Number(cpu.converged)]);
  expect(gpu['hysteresis-limit']).toEqual([Number(!cpu.converged)]);
  expect(gpu['complete']).toEqual([Number(cpu.complete)]);
  expect(gpu['overflow']).toEqual([Number(cpu.overflow)]);
  expect(gpu['source-complete']).toEqual([Number(cpu.complete)]);
  expect(gpu['skeleton-converged']).toEqual([Number(cpu.skeletonConverged)]);
  expect(gpu['skeleton-limit']).toEqual([Number(!cpu.skeletonConverged)]);
  expect(gpu['hysteresis-mask']).toEqual(cpu.hysteresis);
  expect(gpu['closed-mask']).toEqual(cpu.closed);
  expect(gpu['nodes-count']).toEqual([cpu.nodeCount]);
  expect(gpu['edges-count']).toEqual([cpu.edgeCount]);
  expect(gpu['edges-required']).toEqual([cpu.requiredEdgeCount]);
  expect(gpu['edges-overflow']).toEqual([Number(cpu.edgeCount < cpu.requiredEdgeCount)]);
  expect(gpu['vertex-count']).toEqual([cpu.vertexCount]);
  expect(gpu['count']).toEqual([cpu.count]);
  expect(gpu['offsets']).toEqual(cpu.offsets);
  expect(gpu['neighbors']).toEqual(cpu.neighbors);
  expect(gpu['endpoints'].slice(0, cpu.endpoints.length)).toEqual(cpu.endpoints);
  expect(gpu['nodes'].slice(0, cpu.nodes.length)).toEqual(cpu.nodes);
  expect(gpu['vertices'].slice(0, cpu.vertices.length)).toEqual(cpu.vertices);
  expect(gpu['lines']).toEqual(cpu.lineOffsets);
  expect(gpu['noding-lines']).toEqual(cpu.nodingOffsets);
  expect(gpu['noding-positions'].slice(0, cpu.nodingVertices.length)).toEqual(cpu.nodingVertices);
  for (const [slot, weight] of cpu.weights.entries()) {
    if (slot < cpu.count) {
      expect(Number.isFinite(gpu['weights'][slot])).toBe(true);
      expect(gpu['weights'][slot]).toBeCloseTo(weight, 5);
    } else {
      expect(Number.isNaN(gpu['weights'][slot])).toBe(true);
    }
  }
}

it('extracts a traversable gap-closed road and clears stale state on graph replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const harness = makeHarness(device);
  try {
    const {thresholds, reference} = declareRoads(harness, {kind: 'gap', withNoding: true});
    const first = await harness.submit();
    expectRoadResult(first, reference());
    expect(first['costs'][0]).toBe(0);
    expect(first['costs'][1]).toBeCloseTo(9 * Math.hypot(2, 0.25), 5);
    expect(first['costs'].slice(2, 8)).toEqual(new Array(6).fill(Infinity));
    // The second start lies in the CSR's spare capacity, including its own column.
    expect(first['costs'].slice(8)).toEqual(new Array(8).fill(Infinity));
    expect(first['noded-edges']).toEqual([1]);
    expect(first['noded-node-count']).toEqual([2]);
    expect(first['noded-offsets'][8]).toBe(2);
    expect(first['noded-overflow']).toEqual([0]);
    expect(first['noded-lengths'][0]).toBeCloseTo(9 * Math.hypot(2, 0.25), 5);

    const strongOnly = {lowThreshold: 0.75, highThreshold: 0.75};
    thresholds.write(getGPURoadExtractionThresholdValues(strongOnly));
    const second = await harness.submit();
    expectRoadResult(second, reference(strongOnly));
    expect(second['costs'][1]).toBe(Infinity);
    expect(second['noded-edges']).toEqual([0]);

    // Direct GPU writes can bypass the CPU packer.
    thresholds.write(Float32Array.of(0.75, 0.5));
    const malformed = await harness.submit();
    expectRoadResult(malformed, reference({lowThreshold: 0.75, highThreshold: 0.5}));
    expect(malformed['costs']).toEqual(new Array(16).fill(Infinity));
  } finally {
    harness.destroy();
  }
});

for (const options of [
  {kind: 'masked-gap'},
  {kind: 'junction', withNoding: true},
  {kind: 'junction', edgeCapacity: 1},
  {kind: 'junction', maximumIterations: 0},
  {kind: 'loop'},
  {kind: 'corridor', maximumHysteresisIterations: 1},
  {kind: 'solid', maximumThinningIterations: 1},
  {kind: 'diagonal', maximumHysteresisIterations: 1}
] satisfies RoadCase[]) {
  it(`matches the CPU network for ${JSON.stringify(options)}`, async () => {
    const device = await getWebGPUTestDevice();
    requireTestDevice(device);
    const harness = makeHarness(device);
    try {
      const {reference} = declareRoads(harness, options);
      const expected = reference();
      const result = await harness.submit();
      expectRoadResult(result, expected);
      if (options.kind === 'junction' && options.withNoding) {
        expect(result['nodes'].slice(0, 2)).toEqual(result['noded-nodes'].slice(0, 2));
        expect(result['nodes'].slice(4, 6)).toEqual(result['noded-nodes'].slice(4, 6));
        expect(result['costs'][2]).toBeCloseTo(8 * Math.hypot(2, 0.25), 5);
        expect(result['costs'][16]).toBeCloseTo(8 * Math.hypot(2, 0.25), 5);
        expect(result['noded-node-count']).toEqual([3]);
        expect(result['noded-source-complete']).toEqual([1]);
        expect(result['noded-costs'][2]).toBeCloseTo(10 * Math.hypot(2, 0.25), 5);
        expect(result['noded-costs'][8]).toBeCloseTo(10 * Math.hypot(2, 0.25), 5);
      }
      if (options.kind === 'masked-gap') expect(result['costs'][2]).toBe(Infinity);
      if (options.kind === 'diagonal') expect(result['hysteresis-mask']).toEqual([1, 0, 0, 1]);
      if (options.kind === 'junction' && options.maximumIterations === 0) {
        expect(result['edges-count']).toEqual([3]);
        expect(result['skeleton-iterations']).toEqual([0]);
      }
    } finally {
      harness.destroy();
    }
  });
}
