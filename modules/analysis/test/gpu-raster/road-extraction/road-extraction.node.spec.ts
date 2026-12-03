// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, expectTypeOf, it} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addRoadExtractionRecipe,
  getGPURoadExtractionThresholdValues,
  type GPURoadExtractionRecipeProps
} from '../../../src/raster-analysis/road-extraction/index';
import type {GPUNetworkNodingProps} from '../../../src/gpu-network/network-noding/gpu-network-noding';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  extractRoadsOnCPU,
  makeRoadScene,
  MISSING_NODE,
  roadCell,
  roadGrid,
  roadThresholds
} from './road-extraction-oracle';
import {makeRoadOutput} from './road-extraction-test-ports';

function makeProps(graph: GPUCommandGraph): GPURoadExtractionRecipeProps {
  return {
    grid: {...roadGrid},
    input: {
      id: 'probability',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'input', 'float32', 195)}
    },
    thresholds: createTransientView(graph, 'thresholds', 'float32', 2),
    parameters: createTransientView(graph, 'parameters', 'float32', 10),
    maximumHysteresisIterations: 4,
    maximumThinningIterations: 2,
    maximumIterations: 2,
    output: makeRoadOutput(
      (name, format, length) => createTransientView(graph, name, format, length),
      {nodeCapacity: 8, edgeCapacity: 6, vertexCapacity: 24}
    )
  };
}

const refusals: [string, (props: GPURoadExtractionRecipeProps, graph: GPUCommandGraph) => void][] =
  [
    ['grid.affine must contain six finite values', props => Object.assign(props, {grid: {}})],
    [
      'grid.width must be an integer in [1, 262144]',
      props => {
        props.grid.width = 0;
      }
    ],
    [
      'grid.height must be an integer in [1, 262144]',
      props => {
        props.grid.height = 0;
      }
    ],
    [
      'grid cells must be an integer in [1, 262144]',
      props => Object.assign(props.grid, {width: 600, height: 600})
    ],
    [
      'closingRadius must be an integer in [0, 8]',
      props => {
        props.closingRadius = 9;
      }
    ],
    [
      'maximumHysteresisIterations must be an integer in [1, 1024]',
      props => {
        props.maximumHysteresisIterations = 0;
      }
    ],
    [
      'input must be a buffer-backed float32 raster band',
      props => Object.assign(props.input, {format: 'uint32'})
    ],
    [
      'input.storage.values must be packed, uint32-aligned float32 GPU data',
      (props, graph) => {
        Object.assign(props.input.storage, {
          values: createTransientView(graph, 'integer-input', 'uint32', 195)
        });
      }
    ],
    [
      'input.storage.values must have 195 rows',
      (props, graph) => {
        props.input.storage.values = createTransientView(graph, 'short-input', 'float32', 194);
      }
    ],
    [
      'input.validity must have 195 rows',
      (props, graph) => {
        props.input.validity = createTransientView(graph, 'short-mask', 'uint32', 194);
      }
    ],
    [
      'input.noDataValue must be a finite number',
      props => {
        props.input.noDataValue = Infinity;
      }
    ],
    [
      'input.scale must be a finite number',
      props => {
        props.input.scale = NaN;
      }
    ],
    [
      'input.offset must be a finite number',
      props => {
        props.input.offset = Infinity;
      }
    ],
    [
      'thresholds must be packed, uint32-aligned float32 GPU data',
      (props, graph) => {
        Object.assign(props, {
          thresholds: createTransientView(graph, 'integer-thresholds', 'uint32', 2)
        });
      }
    ],
    [
      'thresholds must have 2 rows',
      (props, graph) => {
        props.thresholds = createTransientView(graph, 'short-thresholds', 'float32', 1);
      }
    ],
    [
      'parameters must have 10 rows',
      (props, graph) => {
        props.parameters = createTransientView(graph, 'short-affine-parameters', 'float32', 9);
      }
    ],
    [
      'output must contain skeleton, csrStorage, noding and status',
      props => Object.assign(props, {output: undefined})
    ],
    [
      'output.skeleton must contain nodes, edges and status',
      props => {
        Object.assign(props.output, {skeleton: undefined});
      }
    ],
    [
      'output.csrStorage must contain offsets, neighbors and weights',
      props => {
        Object.assign(props.output, {csrStorage: undefined});
      }
    ],
    [
      'output.noding must contain positions and lineOffsets',
      props => {
        Object.assign(props.output, {noding: undefined});
      }
    ],
    [
      'output.status must contain count, complete and overflow',
      props => {
        Object.assign(props.output, {status: undefined});
      }
    ],
    [
      'output.skeleton must contain nodes and edges',
      props => {
        Object.assign(props.output.skeleton, {edges: undefined});
      }
    ],
    [
      'output.skeleton.edges.status must be a status record',
      props => {
        Object.assign(props.output.skeleton.edges, {status: undefined});
      }
    ],
    [
      'output.skeleton.nodes.positions.length must be an integer in [1, 195]',
      (props, graph) => {
        props.output.skeleton.nodes.positions = createTransientView(
          graph,
          'too-many-nodes',
          'float32x2',
          196
        );
      }
    ],
    [
      'output.skeleton.edges.endpoints.length must be an integer in [1, 780]',
      (props, graph) => {
        props.output.skeleton.edges.endpoints = createTransientView(
          graph,
          'too-many-edges',
          'uint32x2',
          781
        );
      }
    ],
    [
      'output.skeleton.edges.vertices.length must be an integer in [1, 1560]',
      (props, graph) => {
        props.output.skeleton.edges.vertices = createTransientView(
          graph,
          'too-many-vertices',
          'float32x2',
          1561
        );
      }
    ],
    [
      'output.csrStorage.offsets must have 9 rows',
      (props, graph) => {
        props.output.csrStorage.offsets = createTransientView(graph, 'short-offsets', 'uint32', 8);
      }
    ],
    [
      'output.csrStorage.neighbors must have 12 rows',
      (props, graph) => {
        props.output.csrStorage.neighbors = createTransientView(
          graph,
          'short-neighbors',
          'uint32',
          11
        );
      }
    ],
    [
      'output.csrStorage.weights must have 12 rows',
      (props, graph) => {
        props.output.csrStorage.weights = createTransientView(
          graph,
          'short-weights',
          'float32',
          11
        );
      }
    ],
    [
      'output.noding.positions must have 36 rows',
      (props, graph) => {
        props.output.noding.positions = createTransientView(
          graph,
          'short-noding-positions',
          'float32x2',
          35
        );
      }
    ],
    [
      'output.noding.lineOffsets must have 7 rows',
      (props, graph) => {
        props.output.noding.lineOffsets = createTransientView(
          graph,
          'short-noding-offsets',
          'uint32',
          6
        );
      }
    ],
    [
      'output.status.count must have 1 rows',
      (props, graph) => {
        props.output.status.count = createTransientView(graph, 'long-count', 'uint32', 2);
      }
    ],
    [
      'output.status.complete must have 1 rows',
      (props, graph) => {
        props.output.status.complete = createTransientView(graph, 'long-complete', 'uint32', 2);
      }
    ],
    [
      'output.status.overflow must have 1 rows',
      (props, graph) => {
        props.output.status.overflow = createTransientView(graph, 'long-overflow', 'uint32', 2);
      }
    ]
  ];

it.each(refusals)('refuses %s before scheduling work', (message, change) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    change(props, graph);
    const declaration = () => addRoadExtractionRecipe(graph, props);
    const prefix = message.startsWith('parameters')
      ? 'road-extraction-recipe-skeleton'
      : 'road-extraction-recipe';
    const nodes = captureGraphCommandNodes(graph, () =>
      expect(declaration).toThrow(`${prefix} ${message}`)
    );
    expect(nodes).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('refuses a late road status view before scheduling work on the caller graph', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const unwritten = createTransientView(graph, 'unwritten-status', 'uint32', 1);
    const {count, ...fields} = props.output.status;
    let reads = 0;
    const status = {
      ...fields,
      get count() {
        reads++;
        Object.assign(status, {sumOverflow: unwritten});
        return count;
      }
    };
    const nodes = captureGraphCommandNodes(graph, () => {
      expect(() =>
        addRoadExtractionRecipe(graph, {...props, output: {...props.output, status}})
      ).toThrow('road-extraction-recipe output.status.sumOverflow was added or removed');
    });
    expect(reads).toBe(1);
    expect(nodes).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('leaves the caller graph reusable after a late output-alias refusal', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const safeWeights = props.output.csrStorage.weights;
    props.output.csrStorage.weights = graph.createDataView(props.input.storage.values.buffer, {
      format: 'float32',
      length: safeWeights.length
    });
    const nodes = captureGraphCommandNodes(graph, () => {
      expect(() => addRoadExtractionRecipe(graph, props)).toThrow(
        'road-extraction-recipe outputs must not share buffers with inputs: output.csrStorage.weights conflicts with input.storage.values'
      );
    });
    expect(nodes).toEqual([]);
    props.output.csrStorage.weights = safeWeights;
    expect(addRoadExtractionRecipe(graph, props).outputs.csrStorage.weights).toBe(safeWeights);
  } finally {
    device.destroy();
  }
});

it('packs ordered inclusive thresholds and rejects each out-of-domain value', () => {
  expect(Array.from(getGPURoadExtractionThresholdValues(roadThresholds))).toEqual([0.5, 0.75]);
  expect(
    Array.from(getGPURoadExtractionThresholdValues({lowThreshold: 1, highThreshold: 1}))
  ).toEqual([1, 1]);
  expect(() => getGPURoadExtractionThresholdValues({lowThreshold: NaN, highThreshold: 1})).toThrow(
    /^road-extraction-recipe lowThreshold must be a finite number in \[0, 1\]/
  );
  expect(() => getGPURoadExtractionThresholdValues({lowThreshold: 0, highThreshold: 1.5})).toThrow(
    /^road-extraction-recipe highThreshold must be a finite number in \[0, 1\]/
  );
  expect(() =>
    getGPURoadExtractionThresholdValues({lowThreshold: 0.75, highThreshold: 0.5})
  ).toThrow(/^road-extraction-recipe highThreshold must be greater than or equal to lowThreshold/);
});

it('declares bounded graph passes in dependency order and returns borrowed output views', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    recordWGSLKernelNodes(graph);
    const props = makeProps(graph);
    let estimatedCommandNodeCount = 0;
    const nodes = captureGraphCommandNodes(graph, () => {
      const recipe = addRoadExtractionRecipe(graph, props);
      estimatedCommandNodeCount = recipe.estimatedCommandNodeCount;
      expectTypeOf(recipe.outputs.lines).toExtend<GPUNetworkNodingProps['lines']>();
      expect(recipe.outputs.lines.lineOffsets).toBe(props.output.noding.lineOffsets);
      expect(recipe.outputs.routing.topology.nodePositions).toBe(
        props.output.skeleton.nodes.positions
      );
      expect(recipe.outputs.routing.nodes.status.count).toBe(
        props.output.skeleton.nodes.status.count
      );
      expect(recipe.outputs.routing.status.complete).toBe(props.output.status.complete);
      expect(recipe.outputs.routing.status.overflow).toBe(props.output.status.overflow);
    });
    expect(nodes.length).toBeLessThanOrEqual(estimatedCommandNodeCount);
    const names = nodes.map(node => node.id);
    expect(new Set(names).size).toBe(names.length);
    const inOrder = [
      'domain',
      'low-threshold',
      'high-threshold',
      'prepare-hysteresis',
      'binary-mask',
      'closing-erode',
      'skeleton-publish-network-status',
      'csr-orient-edges',
      'csr-gather',
      'csr-convert-offsets-0-0',
      'pad-line-offsets',
      'publish-status',
      'publish-capacity-status',
      'count-connectors',
      'noding-offsets',
      'copy-attachment-vertices',
      'write-connector-vertices'
    ];
    let previous = -1;
    for (const pass of inOrder) {
      const position = names.indexOf(`road-extraction-recipe-${pass}`);
      expect(position, pass).toBeGreaterThan(previous);
      previous = position;
    }
    const records = nodes.flatMap(node => {
      const record = getWGSLKernelNodeRecord(graph, node.id);
      return record?.operation === 'addRoadExtractionRecipe' ? [record] : [];
    });
    expect(records).toHaveLength(11);
    for (const record of records) {
      expect(() => new WgslParser().parse(record.source)).not.toThrow();
      expect(record.source.match(/@binding\(/g)?.length).toBeLessThanOrEqual(8);
    }
    expect(
      getWGSLKernelNodeRecord(graph, 'road-extraction-recipe-csr-orient-edges')?.invocationCount
    ).toBe(12);
    expect(
      getWGSLKernelNodeRecord(graph, 'road-extraction-recipe-pad-line-offsets')?.invocationCount
    ).toBe(7);
  } finally {
    device.destroy();
  }
});

function oracle(
  kind: Parameters<typeof makeRoadScene>[0],
  overrides: Partial<Parameters<typeof extractRoadsOnCPU>[0]> = {}
) {
  return extractRoadsOnCPU({
    ...makeRoadScene(kind),
    ...roadThresholds,
    closingRadius: kind === 'gap' || kind === 'masked-gap' ? 1 : 0,
    maximumHysteresisIterations: 8,
    maximumThinningIterations: 4,
    maximumIterations: 4,
    minimumSpurLength: kind === 'junction' ? 3.25 : 0,
    nodeCapacity: kind === 'diagonal' ? 4 : 8,
    edgeCapacity: 6,
    vertexCapacity: 24,
    ...overrides
  });
}

it('fills a one-pixel gap between seeded weak paths and rejects invalid seeds', () => {
  const result = oracle('gap');
  expect(result.hysteresis[roadCell(6, 5)]).toBe(1);
  expect(result.hysteresis[roadCell(7, 5)]).toBe(0);
  expect(result.hysteresis[roadCell(8, 5)]).toBe(1);
  expect(result.closed[roadCell(7, 5)]).toBe(1);
  expect(result.closed.slice(roadCell(2, 10), roadCell(7, 10))).toEqual([0, 0, 0, 0, 0]);
  expect(result.nodes).toEqual([17.75, 32.875, 35.75, 30.625]);
  expect(result.offsets).toEqual([0, 1, 2, 2, 2, 2, 2, 2, 2]);
  expect(result.neighbors).toEqual([1, 0, ...new Array(10).fill(MISSING_NODE)]);
  expect(result.weights[0]).toBeCloseTo(9 * Math.hypot(2, 0.25), 10);
  expect(result.lineOffsets).toEqual([0, 10, 10, 10, 10, 10, 10]);
  const masked = oracle('masked-gap');
  expect(masked.closed[roadCell(7, 5)]).toBe(0);
  expect(masked.endpoints).toEqual([0, 1, 2, 3]);
});

it('contracts a multi-cell junction and prunes its short terminal spur', () => {
  const result = oracle('junction');
  expect(result.complete).toBe(true);
  expect(result.nodeCount).toBe(3);
  expect(result.edgeCount).toBe(2);
  expect(result.endpoints).toEqual([0, 1, 1, 2]);
  expect(result.offsets).toEqual([0, 1, 3, 4, 4, 4, 4, 4, 4]);
  expect(result.weights.slice(0, 4)).toEqual(new Array(4).fill(4 * Math.hypot(2, 0.25)));
  expect(result.lineOffsets.slice(0, 3)).toEqual([0, 5, 10]);
  expect(result.nodingOffsets.slice(0, 3)).toEqual([0, 5, 11]);
  expect(result.nodingVertices.slice(8, 10)).toEqual(result.nodingVertices.slice(10, 12));
  expect(result.nodingVertices.slice(12, 14)).toEqual(result.vertices.slice(10, 12));
  const unpruned = oracle('junction', {minimumSpurLength: 0});
  expect(unpruned.edgeCount).toBe(3);
  expect(unpruned.weights[unpruned.neighbors.indexOf(3)]).toBeCloseTo(Math.hypot(0.5, 3), 10);
});

it('emits one slot for a cycle and publishes a partial path at the hysteresis limit', () => {
  const loop = oracle('loop');
  expect(loop.endpoints).toEqual([0, 0]);
  expect(loop.count).toBe(1);
  expect(loop.neighbors[0]).toBe(0);
  expect(loop.weights[0]).toBeCloseTo(4 * (Math.hypot(2.5, 3.25) + Math.hypot(1.5, 2.75)), 10);
  const limited = oracle('corridor', {maximumHysteresisIterations: 1});
  expect(limited.converged).toBe(false);
  expect(limited.complete).toBe(false);
  expect(limited.overflow).toBe(false);
  expect(limited.edgeCount).toBe(1);
  expect(limited.weights[0]).toBeCloseTo(Math.hypot(2, 0.25), 10);
});

it('retains a diagonally connected weak cell after exactly one round', () => {
  const result = oracle('diagonal', {maximumHysteresisIterations: 1});
  expect(result.hysteresis).toEqual([1, 0, 0, 1]);
  expect(result.complete).toBe(true);
  expect(result.endpoints).toEqual([0, 1]);
});

it('uses the budgeted skeleton and probes for pending thinning and pruning without mutating it', () => {
  const partial = oracle('solid', {maximumThinningIterations: 1});
  const stable = oracle('solid', {maximumThinningIterations: 8});
  expect(partial.thinning.cells.indexOf(1)).toBe(roadCell(4, 3));
  expect(partial.skeletonConverged).toBe(false);
  expect(partial.complete).toBe(false);
  expect(partial.overflow).toBe(false);
  expect(partial.nodes).not.toEqual(stable.nodes);
  expect(stable.complete).toBe(true);

  const pendingSpur = oracle('junction', {maximumIterations: 0});
  expect(pendingSpur.edgeCount).toBe(3);
  expect(pendingSpur.skeletonConverged).toBe(false);
  expect(pendingSpur.complete).toBe(false);
  expect(pendingSpur.overflow).toBe(false);
  const truncated = oracle('junction', {edgeCapacity: 1});
  expect(truncated.skeletonConverged).toBe(true);
  expect(truncated.complete).toBe(false);
  expect(truncated.overflow).toBe(true);
});

it('records the inherited loss of an isolated two-by-two foreground block', () => {
  const result = oracle('diagonal', {
    probabilities: Float32Array.of(1, 1, 1, 1),
    maximumThinningIterations: 1
  });
  expect(result.thinning.cells).toEqual([0, 0, 0, 0]);
  expect(result.skeletonConverged).toBe(true);
  expect(result.nodeCount).toBe(0);
});
