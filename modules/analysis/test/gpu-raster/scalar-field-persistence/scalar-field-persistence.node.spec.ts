// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

/// <reference types="vite/client" />

import {Texture} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it, vi} from 'vitest';
import {
  defineOperationRun,
  type RunAfterState
} from '../../../../../website/src/gpu/runs/define-run';
import {importGraphBuffer} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUScalarFieldPersistence,
  type GPUScalarFieldPersistenceProps
} from '../../../src/raster-analysis/scalar-field-persistence/gpu-scalar-field-persistence';
import {
  GPUScalarFieldPersistenceOperation,
  type GPUScalarFieldPersistenceOperationProps
} from '../../../src/raster-analysis/scalar-field-persistence/gpu-scalar-field-persistence-operation';
import {
  getGPUScalarFieldPersistenceParameterValues,
  GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT
} from '../../../src/raster-analysis/scalar-field-persistence/scalar-field-persistence-parameters';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  createNullWebGPUDevice,
  createOutputBuffer,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  computePersistenceOracle,
  getDisconnectedLabelCells,
  MAXIMUM_FINITE_FLOAT32
} from './scalar-field-persistence-oracle';

const MISSING_CELL = 0xffffffff;

vi.mock('../../../../../website/src/gpu/runs/define-run', () => ({
  defineOperationRun: vi.fn()
}));

function createFixture(width = 3, height = 2, capacity = 3) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const grid = makeGPURasterMetadata({width, height});
  const cellCount = width * height;
  const props = {
    grid,
    scalarField: {
      id: 'samples',
      format: 'float32' as const,
      storage: {
        kind: 'buffer' as const,
        values: createTransientView(graph, 'input', 'float32', cellCount)
      },
      validity: createTransientView(graph, 'validity', 'uint32', cellCount)
    },
    parameters: createTransientView(graph, 'parameters', 'float32', 1),
    output: {
      labels: createTransientView(graph, 'labels', 'uint32', cellCount),
      pairs: {
        ids: createTransientView(graph, 'birth-cells', 'uint32', capacity),
        deathCells: createTransientView(graph, 'death-cells', 'uint32', capacity),
        values: createTransientView(graph, 'pair-values', 'float32x2', capacity),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1),
          complete: createTransientView(graph, 'complete', 'uint32', 1)
        }
      }
    }
  };
  return {graph, props};
}

it('checks hand-computable birth and saddle cells, including threshold equality', () => {
  const input = {width: 5, height: 1, values: new Float32Array([0, 5, 2, 6, 1]), capacity: 5};
  expect(computePersistenceOracle({...input, threshold: 3})).toEqual({
    pairs: [
      {birthCell: 0, deathCell: MISSING_CELL, birthValue: 0, deathValue: Infinity},
      {birthCell: 2, deathCell: 1, birthValue: 2, deathValue: 5},
      {birthCell: 4, deathCell: 3, birthValue: 1, deathValue: 6}
    ],
    labels: [0, 0, 2, 2, 4],
    status: {count: 3, requiredCount: 3, overflow: 0, complete: 1}
  });
  expect(computePersistenceOracle({...input, threshold: 4}).labels).toEqual([0, 0, 0, 0, 4]);
  expect(
    computePersistenceOracle({
      ...input,
      values: new Float32Array([0, 8, 2, 5, 3]),
      threshold: 7
    }).labels
  ).toEqual([0, 0, 0, 0, 0]);
});

it('reports the same death cell for simultaneous losers and labels through adjacent saddles', () => {
  const result = computePersistenceOracle({
    width: 3,
    height: 3,
    values: new Float32Array([NaN, 3, NaN, 2, 4, 1, NaN, 0, NaN]),
    threshold: 1.5,
    capacity: 3
  });
  expect(result.pairs).toEqual([
    {birthCell: 3, deathCell: 4, birthValue: 2, deathValue: 4},
    {birthCell: 5, deathCell: 4, birthValue: 1, deathValue: 4},
    {birthCell: 7, deathCell: MISSING_CELL, birthValue: 0, deathValue: Infinity}
  ]);
  expect(result.labels).toEqual([
    MISSING_CELL,
    3,
    MISSING_CELL,
    3,
    3,
    5,
    MISSING_CELL,
    7,
    MISSING_CELL
  ]);
});

it('floods only equal labels from each birth and detects the originally disconnected tail', () => {
  const input = {width: 4, height: 1, values: new Float32Array([0, 5, 1, 6]), capacity: 2};
  expect(getDisconnectedLabelCells([0, 0, 2, 0], 4, 1)).toEqual([3]);
  const unsimplified = computePersistenceOracle(input);
  expect(unsimplified.labels).toEqual([0, 0, 2, 2]);
  expect(getDisconnectedLabelCells(unsimplified.labels, 4, 1)).toEqual([]);
  expect(computePersistenceOracle({...input, threshold: 5}).labels).toEqual([0, 0, 0, 0]);
});

it.each([
  'sublevel',
  'superlevel'
] as const)('retains the opposite-sign extreme pair in %s', filtration => {
  const maximum = MAXIMUM_FINITE_FLOAT32;
  const birthValue = filtration === 'sublevel' ? -maximum : maximum;
  expect(
    computePersistenceOracle({
      width: 3,
      height: 1,
      values: new Float32Array([birthValue, -birthValue, birthValue]),
      filtration,
      threshold: maximum,
      capacity: 2
    })
  ).toEqual({
    pairs: [
      {
        birthCell: 0,
        deathCell: MISSING_CELL,
        birthValue,
        deathValue: filtration === 'sublevel' ? Infinity : -Infinity
      },
      {birthCell: 2, deathCell: 1, birthValue, deathValue: -birthValue}
    ],
    labels: [0, 0, 2],
    status: {count: 2, requiredCount: 2, overflow: 0, complete: 1}
  });
});

it('distinguishes equal values, diagonal links and disconnected components', () => {
  const plateau = {
    width: 3,
    height: 2,
    values: new Float32Array([0, 0, -0, -0, 0, 0]),
    validity: new Uint32Array([1, 0, 1, 1, 1, 1]),
    capacity: 6
  };
  expect(computePersistenceOracle(plateau).pairs).toEqual([
    {birthCell: 0, deathCell: MISSING_CELL, birthValue: 0, deathValue: Infinity},
    {birthCell: 2, deathCell: 5, birthValue: 0, deathValue: 0}
  ]);
  expect(computePersistenceOracle({...plateau, connectivity: 8}).pairs[1]?.deathCell).toBe(4);
  expect(computePersistenceOracle({...plateau, threshold: 0.25}).labels).toEqual([
    0,
    MISSING_CELL,
    0,
    0,
    0,
    0
  ]);

  const split = computePersistenceOracle({
    width: 5,
    height: 1,
    values: new Float32Array([2, NaN, -1, Infinity, 0]),
    filtration: 'superlevel',
    capacity: 1
  });
  expect(split.pairs).toEqual([
    {birthCell: 0, deathCell: MISSING_CELL, birthValue: 2, deathValue: -Infinity}
  ]);
  expect(split.labels).toEqual([0, MISSING_CELL, 2, MISSING_CELL, 4]);
  expect(split.status).toEqual({count: 1, requiredCount: 3, overflow: 1, complete: 0});
});

it('validates named inputs, limits and packed output views at construction', () => {
  const {props, graph} = createFixture();
  const {output} = props;
  const {pairs} = output;
  const wrongFormat = createTransientView(graph, 'wrong-format', 'uint32', 1);
  const shortView = createTransientView(graph, 'short-view', 'uint32', 2);
  const shortFloatView = createTransientView(graph, 'short-float-view', 'float32x2', 2);
  const longParameters = createTransientView(graph, 'long-parameters', 'float32', 2);
  const maximumCells = GPU_SCALAR_FIELD_PERSISTENCE_MAXIMUM_CELL_COUNT;
  const invalid: [Partial<GPUScalarFieldPersistenceProps>, string][] = [
    [{grid: {...props.grid, width: 0}}, 'grid.width must be an integer in'],
    [{grid: {...props.grid, height: 0}}, 'grid.height must be an integer in'],
    [
      {grid: {...props.grid, width: maximumCells}},
      'grid.width * grid.height must be an integer in'
    ],
    [{connectivity: 6 as 4}, 'connectivity must be 4 or 8'],
    [{filtration: 'level' as 'sublevel'}, 'filtration must be sublevel or superlevel'],
    [
      {scalarField: {...props.scalarField, offset: NaN}},
      'scalarField.offset must be a finite number'
    ],
    [
      {scalarField: {...props.scalarField, validity: shortView}},
      'validity must contain exactly one flag per pixel'
    ],
    [
      {parameters: wrongFormat as unknown as GraphDataView<'float32'>},
      'parameters must be packed, uint32-aligned float32'
    ],
    [{parameters: longParameters}, 'parameters must have 1 rows'],
    [{output: {...output, labels: shortView}}, 'output.labels must have 6 rows'],
    [
      {
        output: {
          ...output,
          pairs: {
            ...pairs,
            ids: wrongFormat,
            deathCells: shortView
          }
        }
      },
      'output.pairs.deathCells must have 1 rows'
    ],
    [
      {output: {...output, pairs: {...pairs, values: shortFloatView}}},
      'output.pairs.values must have 3 rows'
    ],
    [
      {output: {...output, pairs: {...pairs, status: {...pairs.status, overflow: shortView}}}},
      'output.pairs.status.overflow must contain one uint32 row'
    ],
    [
      {
        output: {
          ...output,
          pairs: {
            ...pairs,
            status: {...pairs.status, candidateOverflow: wrongFormat} as typeof pairs.status
          }
        }
      },
      'output.pairs.status.candidateOverflow is unsupported'
    ],
    [
      {
        output: {...output, pairs: {...pairs, status: {...pairs.status, requiredCount: undefined!}}}
      },
      'output.pairs.status.requiredCount must be one packed view'
    ],
    [
      {
        output: {
          ...output,
          pairs: {...pairs, status: {...pairs.status, complete: pairs.status.count}}
        }
      },
      'logical byte ranges must not overlap'
    ],
    [
      {output: {...output, labels: props.scalarField.validity}},
      'output.labels conflicts with scalarField.validity'
    ]
  ];
  for (const [overrides, message] of invalid) {
    expect(() => new GPUScalarFieldPersistence({...props, ...overrides}), message).toThrow(
      /^scalar-field-persistence /
    );
    expect(() => new GPUScalarFieldPersistence({...props, ...overrides})).toThrow(message);
  }
  expect(getGPUScalarFieldPersistenceParameterValues()).toEqual(new Float32Array([0]));
  expect(getGPUScalarFieldPersistenceParameterValues(0.25)).toEqual(new Float32Array([0.25]));
  for (const cutoff of [-1, Infinity, NaN, 1e40]) {
    expect(() => getGPUScalarFieldPersistenceParameterValues(cutoff)).toThrow(
      /^scalar-field-persistence persistenceThreshold must be a finite number/
    );
  }
});

it('refuses an unsampleable texture band at construction', () => {
  const {props, graph} = createFixture();
  const {width, height} = props.grid;
  const storageTexture = graph.createTransientTexture({
    id: 'storage-only',
    width,
    height,
    format: 'r32float',
    usage: Texture.STORAGE
  });
  expect(
    () =>
      new GPUScalarFieldPersistence({
        ...props,
        scalarField: {
          id: 'samples',
          format: 'float32',
          storage: {kind: 'texture', view: graph.createTextureView(storageTexture)}
        }
      })
  ).toThrow(
    /^scalar-field-persistence scalarField.storage.view.texture.usage must include Texture.SAMPLE/
  );
});

it('names the custom contributor and missing band storage at construction', () => {
  const {props} = createFixture();
  expect(
    () =>
      new GPUScalarFieldPersistence({
        ...props,
        id: 'missing-storage',
        scalarField: {...props.scalarField, storage: undefined!}
      })
  ).toThrow(/^missing-storage scalarField.storage must be a buffer or texture/);
});

it('accepts shared empty pair storage and still checks its graph ownership', () => {
  const {graph, props} = createFixture(3, 2, 0);
  const pairs = props.output.pairs;
  pairs.ids = graph.createDataView(pairs.values.buffer, {format: 'uint32', length: 0});
  props.output.pairs.deathCells = pairs.ids;
  const contributor = new GPUScalarFieldPersistence(props);
  expect(contributor.getCommandNodes(graph).some(node => node.id.endsWith('-publish-pairs'))).toBe(
    false
  );

  const otherGraph = new GPUCommandGraph(createNullWebGPUDevice());
  props.output.pairs.deathCells = createTransientView(otherGraph, 'foreign', 'uint32', 0);
  const foreign = new GPUScalarFieldPersistence(props);
  expect(() => foreign.getCommandNodes(graph)).toThrow(/views must belong to the target graph/);
});

it('accepts packed status words only when separate dispatches write them', () => {
  const {graph, props} = createFixture(1, 1, 1);
  const {status} = props.output.pairs;
  const separateComplete = status.complete;
  const packed = createTransientView(graph, 'packed-status', 'uint32', 2);
  status.count = graph.createDataView(packed.buffer, {format: 'uint32', length: 1});
  status.complete = graph.createDataView(packed.buffer, {
    format: 'uint32',
    length: 1,
    byteOffset: 4
  });
  const contributor = new GPUScalarFieldPersistence(props);
  // Validate graph scheduling and binding ranges without creating GPU pipelines.
  for (const node of contributor.getCommandNodes(graph)) {
    graph.add({...node, compile: () => ({encode() {}})});
  }
  graph.compile().destroy();

  status.requiredCount = status.complete;
  status.complete = separateComplete;
  expect(() => new GPUScalarFieldPersistence(props)).toThrow(/aligned binding/);
});

it('rejects different writable imports of the same physical buffer at construction', () => {
  const {graph, props} = createFixture(1, 1, 1);
  const {status} = props.output.pairs;
  const physical = createOutputBuffer(graph.device, 65);
  try {
    status.count = importGraphBuffer(graph, 'count-import', physical, 'uint32', 1);
    const completeImport = importGraphBuffer(graph, 'complete-import', physical, 'uint32', 1);
    status.complete = graph.createDataView(completeImport.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 256
    });
    expect(() => new GPUScalarFieldPersistence(props)).toThrow(/must use one imported handle/);
  } finally {
    physical.destroy();
  }
});

it('captures props and ports, and bounds the GPU-gated passes and storage bindings', () => {
  const {props, graph} = createFixture(513, 1);
  const contributor = new GPUScalarFieldPersistence({...props, connectivity: 8});
  props.grid.width = 1;
  props.output.pairs.status.count = props.output.pairs.status.complete;
  props.scalarField.storage.values = props.parameters;
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('scalar-field-persistence-tree-splice-round-0')).toContain(
    'atomicMin(&parents'
  );
  expect(sources.get('scalar-field-persistence-tree-elders-jump-0')).toContain('atomicMin(&elders');
  expect(sources.get('scalar-field-persistence-tree-record-deaths')).toContain(
    'deaths[deathsOffset + losingCell] = cells[cellsOffset + deathRank]'
  );
  const threshold = sources.get('scalar-field-persistence-tree-threshold')!;
  expect(threshold).toContain('if (smaller > bitcast<u32>(headroom)) { return false; }');
  expect(threshold.indexOf('return false;')).toBeLessThan(threshold.indexOf('abs(death - birth)'));
  for (const {source} of sources.configurations)
    expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
  for (const stage of [/splice-round-/, /elders-jump-/, /labels-forest-round-\d+-jump-/]) {
    const matching = nodes.filter(node => stage.test(node.id));
    expect(matching.length).toBeGreaterThan(1);
    for (const node of matching)
      expect(node.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
  }
});

it('checks device-specific storage limits and graph ownership before recording work', () => {
  const {props, graph} = createFixture(50, 2, 1);
  (graph.device.limits as {maxStorageBufferBindingSize: number}).maxStorageBufferBindingSize = 3999;
  const contributor = new GPUScalarFieldPersistence({...props, connectivity: 8});
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^scalar-field-persistence grid merge-tree scratch needs 4000 bytes in one binding \(limit 3999\)/
  );
  expect(() => contributor.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
    /^scalar-field-persistence views must belong to the target graph/
  );
});

it.each([
  ['sublevel', '0x7f800000u'],
  ['superlevel', '0xff800000u']
] as const)('uses declared edge sentinels and stores essential %s deaths as integer bits', (filtration, infinityBits) => {
  const {props, graph} = createFixture();
  const nodes = new GPUScalarFieldPersistence({...props, filtration}).getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  const edges = sources.get('scalar-field-persistence-edge-keys');
  const publish = sources.get('scalar-field-persistence-tree-publish-pairs');

  expect(edges).toContain('const SPILL_NONE: u32 = 0xffffffffu;');
  expect(edges).toContain('if (neighbor != SPILL_NONE)');
  expect(publish).toContain('var<storage, read_write> pairValues: array<u32>;');
  expect(publish).toContain(`var deathBits = ${infinityBits};`);
  expect(publish).toContain('pairValues[pairValuesOffset + 2u * row + 1u] = deathBits;');
});

function createOperationProps(): GPUScalarFieldPersistenceOperationProps {
  return {
    grid: makeGPURasterMetadata({width: 2, height: 1}),
    scalarField: {id: 'samples', format: 'float32', storage: {kind: 'buffer', values: 'field'}},
    parameters: 'settings',
    pairCapacity: 0,
    output: {
      labels: 'labels',
      pairs: {
        ids: 'birthCells',
        deathCells: 'deathCells',
        values: 'pairValues',
        status: {
          count: 'count',
          requiredCount: 'requiredCount',
          overflow: 'overflow',
          complete: 'complete'
        }
      }
    }
  };
}

it('gives every fixture birth a distinct color that survives cutoff changes', async () => {
  await import(
    '../../../../../website/src/gpu/runs/entries/raster-bands-indices/scalar-field-persistence'
  );
  const [run] = vi.mocked(defineOperationRun).mock.calls[0];
  const {columns, rows, samples} = run.createInputs({
    world: {width: 1, height: 1},
    seed: 0,
    random: () => 0,
    aspect: 1
  }) as {columns: number; rows: number; samples: Float32Array};
  for (const filtration of ['sublevel', 'superlevel'] as const) {
    const initialColors = new Map<number, number>();
    for (const threshold of [0, 0.14]) {
      const {pairs, labels} = computePersistenceOracle({
        width: columns,
        height: rows,
        values: samples,
        filtration,
        threshold,
        capacity: samples.length
      });
      const upload = vi.fn((_name: string, _format: string, colors: Uint32Array) => colors);
      await run.afterRun!({
        outputs: {
          labels: {buffer: {readAsync: async () => new Uint8Array(new Uint32Array(labels).buffer)}}
        },
        values: {filtration: Number(filtration === 'superlevel'), persistenceThreshold: threshold},
        upload
      } as unknown as RunAfterState<unknown, unknown>);
      const colors = upload.mock.calls[0][2];
      const birthColors = pairs.map(({birthCell}) => colors[birthCell]);
      expect(new Set(birthColors).size).toBe(pairs.length);
      for (const {birthCell} of pairs) {
        const color = colors[birthCell];
        expect(color).toBeGreaterThan(0);
        expect(color).toBeLessThanOrEqual(8);
        if (threshold === 0) initialColors.set(birthCell, color);
        else expect(color).toBe(initialColors.get(birthCell));
      }
    }
  }
});

it.each([
  ['scale must be a finite number', {scale: 1e40}, false],
  ['noDataValue must be an integer', {noDataValue: -1}, false],
  ['affine must be invertible', {}, true]
] as const)('validates fixed metadata in both constructors: %s', (message, metadata, zeroAffine) => {
  const {graph, props} = createFixture(1, 1, 1);
  if (zeroAffine) props.grid.affine = [0, 0, 0, 0, 0, 0];
  const operation = createOperationProps();
  expect(
    () =>
      new GPUScalarFieldPersistence({
        ...props,
        scalarField: {
          ...props.scalarField,
          ...metadata,
          format: 'uint32',
          storage: {
            kind: 'buffer',
            values: createTransientView(graph, 'uint-samples', 'uint32', 1)
          }
        }
      })
  ).toThrow(message);
  expect(
    () =>
      new GPUScalarFieldPersistenceOperation({
        ...operation,
        grid: props.grid,
        scalarField: {...operation.scalarField, ...metadata, format: 'uint32'}
      })
  ).toThrow(message);
});

it('names the custom operation and missing output pair map at construction', () => {
  const props = createOperationProps();
  expect(
    () =>
      new GPUScalarFieldPersistenceOperation({
        ...props,
        id: 'missing-pairs',
        output: {...props.output, pairs: undefined!}
      })
  ).toThrow(/^missing-pairs output.pairs must provide ids, deathCells, values and status/);
});

it('declares the buffer operation ports and refuses name or capacity conflicts', () => {
  const props = createOperationProps();
  const operation = new GPUScalarFieldPersistenceOperation(props);
  expect(operation.outputs['pairValues']).toEqual({
    value: 'pairValues',
    format: 'float32x2',
    length: 0
  });
  expect(operation.outputs['labels']?.length).toBe(2);
  expect(() => new GPUScalarFieldPersistenceOperation({...props, pairCapacity: -1})).toThrow(
    /^scalar-field-persistence pairCapacity must be an integer in/
  );
  expect(() => new GPUScalarFieldPersistenceOperation({...props, parameters: 'labels'})).toThrow(
    /^scalar-field-persistence outputs.labels must name a graph value/
  );
});
