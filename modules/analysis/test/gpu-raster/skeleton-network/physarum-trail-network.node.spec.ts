// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {GPUParameterBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addPhysarumTrailNetworkRecipe,
  type GPUPhysarumTrailNetworkRecipeProps
} from '../../../src/raster-analysis/skeleton-network/physarum-trail-network/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  BRANCH_AND_LOOP_CELLS,
  classifyTrailOnCPU,
  makeContractedTrailFixture,
  makePhysarumTrailFixture,
  THICK_BLOCK_CELLS,
  tracePhysarumTrailFixtureOnCPU,
  TRAIL_GRID,
  TRAIL_LOCAL_ORIGIN,
  TRAIL_THRESHOLD
} from './physarum-trail-network-oracle';
import {makeTrailNetworkOutput} from './physarum-trail-network-test-utils';
import {traceSkeletonOnCPU} from './skeleton-network-oracle';

const ID = 'test-physarum-trail';
const CELL_COUNT = TRAIL_GRID.width * TRAIL_GRID.height;

function makeProps(graph: GPUCommandGraph): GPUPhysarumTrailNetworkRecipeProps {
  const word = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    id: ID,
    grid: {...TRAIL_GRID},
    localOrigin: TRAIL_LOCAL_ORIGIN,
    input: {
      id: 'trail',
      format: 'float32',
      storage: {kind: 'buffer', values: createTransientView(graph, 'trail', 'float32', CELL_COUNT)},
      validity: createTransientView(graph, 'validity', 'uint32', CELL_COUNT)
    },
    inputStatus: {
      iterationCount: word('upstream-steps'),
      iterationLimitReached: word('upstream-limit'),
      invalidCount: word('upstream-invalid'),
      complete: word('upstream-complete')
    },
    threshold: createTransientView(graph, 'threshold', 'float32', 1),
    parameters: new GPUParameterBuffer(graph.device, {id: 'affine', format: 'float32', length: 10}),
    maximumIterations: 0,
    maximumThinningIterations: 3,
    output: makeTrailNetworkOutput((name, format, length) =>
      createTransientView(graph, name, format, length)
    )
  };
}

it('derives the branch, closed cycle and source attachments from pixel adjacency', () => {
  const {concentrations, validity} = makePhysarumTrailFixture();
  const selected = [...classifyTrailOnCPU(concentrations, validity, TRAIL_THRESHOLD)];
  expect(selected.sort((first, second) => first - second)).toEqual([
    ...BRANCH_AND_LOOP_CELLS,
    ...THICK_BLOCK_CELLS
  ]);
  expect(classifyTrailOnCPU(concentrations, validity, NaN).size).toBe(0);
  expect(classifyTrailOnCPU(concentrations, validity, -Infinity).size).toBe(0);

  const oracle = tracePhysarumTrailFixtureOnCPU();
  expect(oracle.nodes).toEqual([49, 56, 79, 107, 111]);
  expect(oracle.edges.map(({start, end, cells}) => [start, end, cells])).toEqual([
    [49, 79, [49, 64, 79]],
    [56, 56, [56, 72, 88, 102, 116, 100, 84, 70, 56]],
    [79, 111, [79, 95, 111]],
    [79, 107, [79, 93, 107]]
  ]);
  expect(oracle.centre(49)).toEqual([117, 188.5]);
  expect(oracle.edges[1].length).toBeCloseTo(20 + 4 * Math.sqrt(5), 10);
});

it('distinguishes a contracted junction representative from its west edge attachment', () => {
  const {grid, foreground} = makeContractedTrailFixture();
  const oracle = traceSkeletonOnCPU(foreground, grid);
  expect(oracle.nodes).toEqual([3, 17, 21, 27, 45]);
  expect(oracle.edges.find(edge => edge.start === 21)).toEqual({
    start: 21,
    end: 17,
    cells: [21, 22, 23],
    length: 2
  });
});

type PropChange = (props: GPUPhysarumTrailNetworkRecipeProps, graph: GPUCommandGraph) => void;

const refusals: [string, PropChange][] = [
  [
    'grid.affine must contain six finite values',
    props => Object.assign(props.grid, {affine: null})
  ],
  ['grid.width must be an integer in [1, 262144]', props => Object.assign(props.grid, {width: 0})],
  [
    'grid.height must be an integer in [1, 262144]',
    props => Object.assign(props.grid, {height: 0})
  ],
  [
    'grid cells must be an integer in [1, 262144]',
    props => Object.assign(props.grid, {width: 513, height: 512})
  ],
  [
    'grid.affine must be invertible',
    props => {
      props.grid.affine = [1, 1, 0, 1, 1, 0];
    }
  ],
  [
    'input must be a buffer-backed float32 raster band',
    props => Object.assign(props.input, {format: 'uint32'})
  ],
  [
    'input.scale, input.offset and input.noDataValue must be omitted',
    props => Object.assign(props.input, {scale: 2})
  ],
  [
    'input.storage.values must have 165 rows',
    (props, graph) => {
      props.input.storage.values = createTransientView(graph, 'short-trail', 'float32', 164);
    }
  ],
  [
    'input.validity must have 165 rows',
    (props, graph) => {
      props.input.validity = createTransientView(graph, 'short-validity', 'uint32', 164);
    }
  ],
  [
    'inputStatus must contain iterationCount, iterationLimitReached and invalidCount',
    props => Object.assign(props, {inputStatus: undefined})
  ],
  [
    'inputStatus.iterationCount must be one packed view',
    props => Object.assign(props.inputStatus, {iterationCount: undefined})
  ],
  [
    'inputStatus.iterationLimitReached must be one packed view',
    props => Object.assign(props.inputStatus, {iterationLimitReached: undefined})
  ],
  [
    'inputStatus.invalidCount must be packed, uint32-aligned uint32 GPU data',
    props => Object.assign(props.inputStatus, {invalidCount: props.threshold})
  ],
  [
    'inputStatus.complete must have 1 rows',
    (props, graph) => {
      props.inputStatus.complete = createTransientView(graph, 'long-certificate', 'uint32', 2);
    }
  ],
  [
    'threshold must have 1 rows',
    (props, graph) => {
      props.threshold = createTransientView(graph, 'long-threshold', 'float32', 2);
    }
  ],
  [
    'threshold must be packed, uint32-aligned float32 GPU data',
    props => Object.assign(props, {threshold: props.inputStatus.invalidCount})
  ],
  [
    'threshold must belong to the target graph',
    (props, graph) => {
      const foreignGraph = new GPUCommandGraph(graph.device);
      props.threshold = createTransientView(foreignGraph, 'foreign-threshold', 'float32', 1);
    }
  ],
  [
    'parameters must be a caller-owned float32 GPUParameterBuffer',
    props => Object.assign(props, {parameters: props.threshold})
  ],
  [
    'parameters must have 10 rows',
    (props, graph) => {
      props.parameters = new GPUParameterBuffer(graph.device, {
        id: 'short',
        format: 'float32',
        length: 9
      });
    }
  ],
  [
    'minimumSpurLength must be a finite number in [0, Infinity]',
    props => Object.assign(props, {minimumSpurLength: -1})
  ],
  [
    'maximumThinningIterations must be an integer in [1, 1024]',
    props => Object.assign(props, {maximumThinningIterations: 0})
  ],
  [
    'output must contain nodes, edges and status',
    props => Object.assign(props, {output: undefined})
  ],
  [
    'output.nodes must contain positions and status',
    props => Object.assign(props.output, {nodes: undefined})
  ],
  [
    'output.edges must contain edge geometry, provenance and status',
    props => Object.assign(props.output, {edges: undefined})
  ],
  [
    'output.status must be a status record',
    props => Object.assign(props.output, {status: undefined})
  ],
  [
    'output.nodes.status must be a status record',
    props => Object.assign(props.output.nodes, {status: undefined})
  ],
  [
    'output.edges.status must be a status record',
    props => Object.assign(props.output.edges, {status: undefined})
  ],
  [
    'output.status.count has no writer',
    props => Object.assign(props.output.status, {count: props.output.nodes.status.count})
  ],
  [
    'output.status.complete must have 1 rows',
    (props, graph) => {
      props.output.status.complete = createTransientView(graph, 'long-output-status', 'uint32', 2);
    }
  ],
  [
    'output.edges.sourceFeatureRows must have 16 rows',
    (props, graph) => {
      props.output.edges.sourceFeatureRows = createTransientView(
        graph,
        'short-start-cells',
        'uint32',
        15
      );
    }
  ],
  [
    'outputs must not share buffers with inputs: output.status.complete conflicts with inputStatus.invalidCount',
    props => {
      props.output.status.complete = props.inputStatus.invalidCount;
    }
  ],
  [
    'output.status.complete chunk 0 and output.status.converged chunk 0 logical byte ranges must not overlap',
    props => {
      props.output.status.converged = props.output.status.complete;
    }
  ],
  [
    'outputs must not share buffers with inputs: parameters conflicts with threshold',
    (props, graph) => {
      const parameters = props.parameters.importToGraph(graph, 'parameter-alias');
      props.threshold = graph.createDataView(parameters.buffer, {format: 'float32', length: 1});
    }
  ]
];

it.each(refusals)('refuses %s before writing affine or declaring stages', (message, change) => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const originalParameters = props.parameters;
  const add = vi.spyOn(graph, 'add');
  const write = vi.spyOn(originalParameters, 'write');
  try {
    change(props, graph);
    expect(() => addPhysarumTrailNetworkRecipe(graph, props)).toThrow(`${ID} ${message}`);
    expect(add).not.toHaveBeenCalled();
    expect(write).not.toHaveBeenCalled();
  } finally {
    write.mockRestore();
    add.mockRestore();
    if (props.parameters instanceof GPUParameterBuffer && props.parameters !== originalParameters) {
      props.parameters.destroy();
    }
    originalParameters.destroy();
    graph.device.destroy();
  }
});

it.each([
  false,
  true
])('validates packed output statuses with separate handles %s', separateHandles => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  const buffer = graph.device.createBuffer({byteLength: 260, usage: Buffer.STORAGE});
  const completeHandle = graph.importBuffer(
    {id: 'packed-status', byteLength: buffer.byteLength, usage: buffer.usage},
    buffer
  );
  const approximationHandle = separateHandles
    ? graph.importBuffer(
        {id: 'status-alias', byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      )
    : completeHandle;
  props.output.status.complete = graph.createDataView(completeHandle, {
    format: 'uint32',
    length: 1
  });
  props.output.status.approximation = graph.createDataView(approximationHandle, {
    format: 'uint32',
    length: 1,
    byteOffset: 256
  });
  const add = vi.spyOn(graph, 'add');
  const write = vi.spyOn(props.parameters, 'write');
  try {
    if (separateHandles) {
      expect(() => addPhysarumTrailNetworkRecipe(graph, props)).toThrow(
        `${ID} output.status.approximation and output.status.complete must use one graph handle`
      );
      expect(add).not.toHaveBeenCalled();
      expect(write).not.toHaveBeenCalled();
    } else {
      const result = addPhysarumTrailNetworkRecipe(graph, props);
      expect(result.outputs.status.complete).toBe(props.output.status.complete);
      expect(result.outputs.status.approximation).toBe(props.output.status.approximation);
    }
  } finally {
    write.mockRestore();
    add.mockRestore();
    buffer.destroy();
    props.parameters.destroy();
    graph.device.destroy();
  }
});

it.each([
  true,
  false
])('declares four ordered stages with optional certificate %s', useCertificate => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = makeProps(graph);
  if (!useCertificate) delete props.inputStatus.complete;
  const write = vi.spyOn(props.parameters, 'write');
  try {
    recordWGSLKernelNodes(graph);
    const result = addPhysarumTrailNetworkRecipe(graph, props);
    expect(result.outputs.status.complete).toBe(props.output.status.complete);
    expect(result.intermediates.thresholded.validity).toBe(props.input.validity);
    expect(result.status.stages.map(({stage}) => stage)).toEqual([
      'physarum',
      'threshold',
      'skeleton-network',
      'nodes',
      'edges',
      'trail-network'
    ]);
    expect(result.status.stages.find(({stage}) => stage === 'physarum')?.status.invalidCount).toBe(
      props.inputStatus.invalidCount
    );
    const skeletonStatus = result.status.stages.find(
      ({stage}) => stage === 'skeleton-network'
    )?.status;
    expect(skeletonStatus?.complete).toBeDefined();
    expect(skeletonStatus?.complete).not.toBe(result.outputs.status.complete);
    expect(result.contributors).toHaveLength(4);
    expect(write).toHaveBeenCalledTimes(1);
    expect(write).toHaveBeenCalledWith(Float32Array.of(0, 0, 3, 1, -1, -2, -5, 0, 0, 0));
    const publication = getWGSLKernelNodeRecord(graph, `${ID}-recipe-status`);
    expect(publication?.invocationCount).toBe(1);
    const source = publication?.source ?? '';
    expect(() => new WgslParser().parse(source)).not.toThrow();
    expect(source).toContain('invalidAgents[invalidAgentsOffset] == 0u');
    expect(source).toContain('stepLimit[stepLimitOffset] == 0u');
    expect(source.includes('inputComplete[inputCompleteOffset] == 1u')).toBe(useCertificate);
    expect(source.includes('stepsExecuted[stepsExecutedOffset] > 0u')).toBe(!useCertificate);
    expect(source).toContain('thresholdComplete[thresholdCompleteOffset] == 1u');
    expect(source).toContain('skeletonComplete[skeletonCompleteOffset] == 1u');
    expect(source.match(/var<storage,/g)).toHaveLength(7);

    const guard = getWGSLKernelNodeRecord(graph, `${ID}-guard-threshold`);
    expect(guard?.invocationCount).toBe(CELL_COUNT);
    const guardSource = guard?.source ?? '';
    expect(() => new WgslParser().parse(guardSource)).not.toThrow();
    expect(guardSource).toContain('trailBits: array<u32>');
    expect(guardSource).toContain('thresholdBits: array<u32>');
    expect(guardSource).toContain('0x7f800000u');
    expect(guardSource).toContain('mask[maskOffset + index] = 0u');
  } finally {
    write.mockRestore();
    props.parameters.destroy();
    graph.device.destroy();
  }
});
