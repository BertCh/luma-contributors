// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {WgslParser} from 'wgsl_reflect';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  addPreparedRoadExtractionRecipe,
  GPURoadTilePreparation,
  type GPUPreparedRoadExtractionRecipeProps,
  type GPURoadTilePreparationProps
} from '../../../src/raster-analysis/road-extraction/tiled-preparation/index';
import {captureGraphCommandNodes} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  cornerGrid,
  decimalNoDataGrid,
  makeCornerCrossings,
  makeDecimalNoDataCore,
  makeSeparatedHaloCores,
  makeSideCrossings,
  prepareRoadCoresOnCPU,
  separatedHaloGrid,
  sideGrid
} from './road-tile-preparation-oracle';
import {makeRoadOutput} from './road-extraction-test-ports';

function makeProps(graph: GPUCommandGraph): GPURoadTilePreparationProps {
  const plane = (name: string) => createTransientView(graph, name, 'uint32', 4);
  const scalar = (name: string) => createTransientView(graph, name, 'uint32', 1);
  return {
    id: 'test-road-preparation',
    grid: {width: 4, height: 2},
    tiles: [0, 2].map(left => ({
      pixelBounds: [left, 0, left + 2, 2] as const,
      input: {
        id: `input-${left}`,
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: createTransientView(graph, `samples-${left}`, 'float32', 4)
        },
        validity: plane(`domain-${left}`)
      }
    })),
    thresholds: createTransientView(graph, 'thresholds', 'float32', 2),
    maximumIterations: 3,
    output: {
      tiles: [0, 1].map(index => ({
        hysteresis: plane(`hysteresis-${index}`),
        values: plane(`closed-${index}`),
        validity: plane(`validity-${index}`)
      })),
      status: {
        complete: scalar('complete'),
        validity: scalar('threshold-validity'),
        converged: scalar('converged'),
        iterationLimitReached: scalar('iteration-limit'),
        iterationCount: scalar('iteration-count')
      }
    }
  };
}

const refusals: [string, (props: GPURoadTilePreparationProps, graph: GPUCommandGraph) => void][] = [
  [
    'closingRadius must be an integer in [0, 8]',
    props => {
      props.closingRadius = 9;
    }
  ],
  [
    'maximumIterations must be an integer in [1, 1024]',
    props => {
      props.maximumIterations = 0;
    }
  ],
  ['grid must contain positive width and height', props => Object.assign(props, {grid: null})],
  [
    'grid.width must be an integer in [1, 4294967295]',
    props => {
      props.grid.width = 0;
    }
  ],
  [
    'grid.height must be an integer in [1, 4294967295]',
    props => {
      props.grid.height = 0;
    }
  ],
  [
    'grid cells must be an integer in [1, 4294967295]',
    props => Object.assign(props.grid, {width: 65536, height: 65536})
  ],
  ['tiles must be an array of resident cores', props => Object.assign(props, {tiles: {}})],
  [
    'tiles.length must be an integer in [1, 64]',
    props => {
      props.tiles = [];
    }
  ],
  [
    'tiles.length must be an integer in [1, 64]',
    props => {
      props.tiles = Array(65).fill(props.tiles[0]);
    }
  ],
  ['tiles[0] must describe a road tile core', props => Object.assign(props, {tiles: [undefined]})],
  [
    'tiles[0].pixelBounds must contain four cell coordinates',
    props => Object.assign(props.tiles[0], {pixelBounds: []})
  ],
  [
    'tiles[0].pixelBounds[0] must be an integer in [0, 3]',
    props => {
      props.tiles[0].pixelBounds = [-1, 0, 2, 2];
    }
  ],
  [
    'tiles[0].pixelBounds[1] must be an integer in [0, 1]',
    props => {
      props.tiles[0].pixelBounds = [0, -1, 2, 2];
    }
  ],
  [
    'tiles[0].pixelBounds[2] must be an integer in [1, 4]',
    props => {
      props.tiles[0].pixelBounds = [0, 0, 5, 2];
    }
  ],
  [
    'tiles[0].pixelBounds[3] must be an integer in [1, 2]',
    props => {
      props.tiles[0].pixelBounds = [0, 0, 2, 0];
    }
  ],
  [
    'tiles[1].pixelBounds must not overlap tiles[0].pixelBounds at the same grade',
    props => {
      props.tiles[1].pixelBounds = [1, 0, 3, 2];
    }
  ],
  [
    'tiles[1].grade must be an integer in [0, 4294967294]',
    props => {
      props.tiles[1].grade = -1;
    }
  ],
  [
    'tiles padded window cell count must be an integer in [1, 262144]',
    props => {
      Object.assign(props.grid, {width: 513, height: 513});
      props.tiles[0].pixelBounds = [0, 0, 512, 513];
      props.tiles[1].pixelBounds = [512, 0, 513, 513];
    }
  ],
  [
    'tiles[0].input must be a buffer-backed float32 raster band',
    props => Object.assign(props.tiles[0], {input: null})
  ],
  [
    'tiles[0].input must be a buffer-backed float32 raster band',
    props => Object.assign(props.tiles[0].input, {format: 'uint32'})
  ],
  [
    'tiles[0].input.id must be a nonempty band identifier',
    props => {
      props.tiles[0].input.id = '';
    }
  ],
  [
    'tiles[0].input.scale must be a finite number',
    props => {
      props.tiles[0].input.scale = NaN;
    }
  ],
  [
    'tiles[0].input.offset must be a finite number',
    props => {
      props.tiles[0].input.offset = Infinity;
    }
  ],
  [
    'tiles[0].input.noDataValue must be a finite number',
    props => {
      props.tiles[0].input.noDataValue = Infinity;
    }
  ],
  [
    'tiles[0].input.storage.values must have 4 rows',
    (props, graph) => {
      props.tiles[0].input.storage.values = createTransientView(
        graph,
        'short-source',
        'float32',
        3
      );
    }
  ],
  [
    'tiles[0].input.validity must have 4 rows',
    (props, graph) => {
      props.tiles[0].input.validity = createTransientView(graph, 'short-validity', 'uint32', 3);
    }
  ],
  [
    'thresholds must be packed, uint32-aligned float32 GPU data',
    (props, graph) => {
      Object.assign(props, {
        thresholds: createTransientView(graph, 'wrong-threshold-format', 'uint32', 2)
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
    'output must contain tile destinations and status',
    props => Object.assign(props, {output: null})
  ],
  [
    'output.tiles must be an array of core destinations',
    props => Object.assign(props.output, {tiles: {}})
  ],
  [
    'output.tiles.length must be an integer in [2, 2]',
    props => {
      props.output.tiles = [];
    }
  ],
  [
    'output.tiles[1] must contain hysteresis, values and validity',
    props => {
      Object.assign(props.output, {tiles: [props.output.tiles[0], null]});
    }
  ],
  [
    'output.tiles[1].values must have 4 rows',
    (props, graph) => {
      props.output.tiles[1].values = createTransientView(graph, 'short-output', 'uint32', 3);
    }
  ],
  [
    'output.tiles[1].validity must use a separate buffer from hysteresis and values',
    props => {
      props.output.tiles[1].validity = props.output.tiles[1].values;
    }
  ],
  [
    'output.status must contain five uint32 scalars',
    props => Object.assign(props.output, {status: null})
  ],
  [
    'output.status.overflow has no writer',
    (props, graph) => {
      Object.assign(props.output.status, {
        overflow: createTransientView(graph, 'overflow', 'uint32', 1)
      });
    }
  ],
  [
    'output.status.iterationCount must have 1 rows',
    (props, graph) => {
      props.output.status.iterationCount = createTransientView(graph, 'long-count', 'uint32', 2);
    }
  ],
  [
    'outputs must not share buffers with inputs: output.tiles[0].values conflicts with tiles[0].input.validity',
    props => {
      props.output.tiles[0].values = props.tiles[0].input.validity!;
    }
  ],
  [
    'output.tiles[0].values chunk 0 and output.tiles[1].values chunk 0 logical byte ranges must not overlap',
    props => {
      props.output.tiles[1].values = props.output.tiles[0].values;
    }
  ]
];

it.each(refusals)('refuses %s at construction', (message, change) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    change(props, graph);
    expect(() => new GPURoadTilePreparation(props)).toThrow(`test-road-preparation ${message}`);
  } finally {
    device.destroy();
  }
});

it('captures the layout, emits a bounded node schedule and parses the adapter WGSL', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const preparation = new GPURoadTilePreparation(props);
    props.tiles[1].pixelBounds = [0, 0, 1, 1];
    props.closingRadius = 0;
    props.maximumIterations = 64;
    const capturedValues = props.output.tiles[1].values;
    const replacementValues = props.output.tiles[0].values;
    props.output.tiles[1].values = replacementValues;

    recordWGSLKernelNodes(graph);
    const nodes = preparation.getCommandNodes(graph);
    const ids = nodes.map(node => node.id);
    expect(nodes.length).toBeLessThanOrEqual(preparation.estimatedCommandNodeCount);
    expect(ids.filter(id => id.includes('-reconstruction-iterate-round-'))).toHaveLength(4);
    expect(ids.filter(id => id.includes('-closing-'))).toHaveLength(2);
    const placement = ids.findIndex(id => id.endsWith('-tile-1-place-core'));
    const initialize = ids.findIndex(id => id.endsWith('-reconstruction-init'));
    const publish = ids.findIndex(id => id.endsWith('-reconstruction-publish'));
    const binary = ids.findIndex(id => id.endsWith('-publish-binary'));
    expect(placement).toBeGreaterThanOrEqual(0);
    expect(initialize).toBeGreaterThan(placement);
    expect(publish).toBeGreaterThan(initialize);
    expect(binary).toBeGreaterThan(publish);
    const extract = nodes.find(node => node.id.endsWith('-tile-1-extract-closed'));
    const writableViews = extract?.resources?.flatMap(use =>
      'buffer' in use && use.usage === 'storage-write' ? [use.buffer] : []
    );
    expect(writableViews?.includes(capturedValues)).toBe(true);
    expect(writableViews?.includes(replacementValues)).toBe(false);
    expect(ids.at(-1)).toBe('test-road-preparation-internal-publish-status');
    const records = nodes.flatMap(node => {
      const record = getWGSLKernelNodeRecord(graph, node.id);
      return record?.operation === 'GPURoadTilePreparation' ? [record] : [];
    });
    expect(records).toHaveLength(9);
    for (const {source} of records) {
      expect(() => new WgslParser().parse(source)).not.toThrow();
    }
  } finally {
    device.destroy();
  }
});

it('floods thirteen weak steps and closes a two-cell seam gap using a two-pixel dependency', () => {
  const cores = makeSideCrossings();
  const result = prepareRoadCoresOnCPU(sideGrid, cores, 1);
  const rightChain = 2;
  expect(result[rightChain].hysteresis.slice(8, 12)).toEqual([1, 1, 1, 0]);
  expect(result[3].hysteresis[7 * 4 + 3]).toBe(0);
  expect(result[3].values[7 * 4 + 3]).toBe(1);
  expect(result[0].values.slice(7 * 4, 8 * 4)).toEqual([1, 1, 1, 0]);
  expect(result[0].validity.slice(9 * 4, 10 * 4)).toEqual([0, 0, 0, 0]);
  expect(result[3].hysteresis[9 * 4]).toBe(0);
  const truncated = cores.map(core => ({
    ...core,
    probabilities: core.probabilities.slice()
  }));
  truncated[0].probabilities[7 * 4 + 1] = 0;
  expect(prepareRoadCoresOnCPU(sideGrid, truncated, 1)[3].values[7 * 4 + 3]).toBe(0);
});

it('joins a diagonal corner and keeps an overlapping unseeded grade empty', () => {
  const result = prepareRoadCoresOnCPU(cornerGrid, makeCornerCrossings(), 0);
  expect(result[0].values).toEqual([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
  expect(result[2].values).toEqual(new Array(16).fill(0));
  expect(result[2].validity).toEqual(new Array(16).fill(1));
});

it('closes across an unowned column without admitting background to hysteresis', () => {
  const result = prepareRoadCoresOnCPU(separatedHaloGrid, makeSeparatedHaloCores(), 2);
  expect(result).toEqual([
    {hysteresis: [0], values: [1], validity: [1]},
    {hysteresis: [1], values: [1], validity: [1]}
  ]);
});

it('treats a float32 sample equal to the encoded decimal sentinel as missing', () => {
  const result = prepareRoadCoresOnCPU(decimalNoDataGrid, [makeDecimalNoDataCore()], 0);
  expect(result).toEqual([{hysteresis: [0], values: [0], validity: [0]}]);
});

it.each(['scale', 'offset'] as const)('rejects null %s before a same-ID retry', field => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    Object.assign(props.tiles[0].input, {[field]: null});
    expect(() => new GPURoadTilePreparation(props)).toThrow(
      `test-road-preparation tiles[0].input.${field} must be a finite number in [-Infinity, Infinity]; received null`
    );
    delete props.tiles[0].input[field];
    expect(() => graph.add(new GPURoadTilePreparation(props))).not.toThrow();
  } finally {
    device.destroy();
  }
});

function makePreparedTraceProps(graph: GPUCommandGraph): GPUPreparedRoadExtractionRecipeProps {
  const {output} = makeProps(graph);
  return {
    id: 'prepared-trace',
    grid: {...cornerGrid, width: 2, height: 2},
    parameters: createTransientView(graph, 'trace-parameters', 'float32', 10),
    preparation: {...output.tiles[0], status: output.status},
    output: makeRoadOutput(
      (name, format, length) => createTransientView(graph, `trace-${name}`, format, length),
      {nodeCapacity: 4, edgeCapacity: 4, vertexCapacity: 16}
    )
  };
}

const preparedTraceRefusals: [string, (props: GPUPreparedRoadExtractionRecipeProps) => void][] = [
  [
    'preparation must contain tile masks and batch status',
    props => Object.assign(props, {preparation: null})
  ],
  [
    'preparation.status must contain five uint32 scalars',
    props => Object.assign(props.preparation, {status: null})
  ],
  [
    'preparation.values must have 4 rows',
    props => {
      props.preparation.values = props.preparation.status.complete;
    }
  ],
  [
    'preparation.status.complete must have 1 rows',
    props => {
      props.preparation.status.complete = props.preparation.values;
    }
  ]
];

it.each(preparedTraceRefusals)('refuses a prepared trace when %s', (message, change) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makePreparedTraceProps(graph);
    change(props);
    const nodes = captureGraphCommandNodes(graph, () => {
      expect(() => addPreparedRoadExtractionRecipe(graph, props)).toThrow(
        `prepared-trace ${message}`
      );
    });
    expect(nodes).toEqual([]);
  } finally {
    device.destroy();
  }
});

it('refuses two writable imports of one physical buffer and accepts two views of one import', () => {
  const device = createNullWebGPUDevice();
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
  const buffer = device.createBuffer(descriptor);
  try {
    const graph = new GPUCommandGraph(device);
    const props = makePreparedTraceProps(graph);
    const handle = graph.importBuffer({id: 'trace-status', ...descriptor}, buffer);
    const alias = graph.importBuffer({id: 'trace-status-alias', ...descriptor}, buffer);
    const count = graph.createDataView(handle, {format: 'uint32', length: 1});
    const overflowLayout = {format: 'uint32', byteOffset: 256, length: 1} as const;
    props.output.status.count = count;
    props.output.status.overflow = graph.createDataView(alias, overflowLayout);

    const refusedNodes = captureGraphCommandNodes(graph, () => {
      expect(() => addPreparedRoadExtractionRecipe(graph, props)).toThrow(
        'prepared-trace output.status.overflow and output.status.count must use one graph handle for the same writable physical buffer'
      );
    });
    expect(refusedNodes).toEqual([]);

    const overflow = graph.createDataView(handle, overflowLayout);
    props.output.status.overflow = overflow;
    const recipe = addPreparedRoadExtractionRecipe(graph, props);
    expect(recipe.outputs.status.count).toBe(count);
    expect(recipe.outputs.status.overflow).toBe(overflow);
  } finally {
    buffer.destroy();
    device.destroy();
  }
});
