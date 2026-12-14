// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {NullDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/api';
import {expect, test, vi} from 'vitest';
import type {MapFeature} from '../src/map/features';
import {compileAttributeQuery} from '../src/workspace/attributes';
import {executeTool} from '../src/workspace/processing/execution';
import changeOfSupport, {
  assembleChange,
  getChangeGrid
} from '../src/workspace/processing/gpu/change-of-support';
import dasymetricRedistribution, {
  assembleRedistribution
} from '../src/workspace/processing/gpu/dasymetric-redistribution';
import {provideSharedDevice} from '../src/workspace/processing/gpu/device';
import distributionByZone from '../src/workspace/processing/gpu/distribution-by-zone';
import {checkCapacity} from '../src/workspace/processing/gpu/gv-8-graph';
import {
  packDensity,
  packTransferPolygons,
  prepareTransfer
} from '../src/workspace/processing/gpu/gv-8-transfer';
import straightLineCatchments, {
  assembleCatchments,
  packCatchments
} from '../src/workspace/processing/gpu/straight-line-catchments';
import {getGrid} from '../src/workspace/processing/raster-grid';
import type {ProcessingTool, ToolRun} from '../src/workspace/processing/types';
import {transferTools} from '../src/workspace/processing/vector-transfer';
import {zoneTools} from '../src/workspace/processing/vector-zones';
import {
  emptyWorkflow,
  portableValues,
  runWorkflow
} from '../src/workspace/processing/workflow-model';
import {createLayer, type MapLayer} from '../src/workspace/session';

function point(longitude: number, latitude: number, reading: number | null = null): MapFeature {
  return {
    type: 'Feature',
    geometry: {type: 'Point', coordinates: [longitude, latitude]},
    properties: {reading}
  };
}

function rectangle(west: number, south: number, east: number, north: number): MapFeature {
  return {
    type: 'Feature',
    geometry: {
      type: 'Polygon',
      coordinates: [
        [
          [west, south],
          [east, south],
          [east, north],
          [west, north],
          [west, south]
        ]
      ]
    },
    properties: {reading: 50}
  };
}

const facilities = createLayer(
  {name: 'Facilities', features: [point(0, 0), point(2, 2)]},
  'facilities'
);
const demand = createLayer({name: 'Demand', features: [point(1, 1, 4), point(0.5, 1.5)]}, 'demand');
const input: ToolRun = {
  layer: facilities,
  rows: [1, 0],
  kind: 'point',
  layers: [facilities, demand],
  values: {target: demand.id, field: 'reading', resolution: 2},
  signal: new AbortController().signal
};

function makeTransferInput(source: MapLayer, target: MapLayer, density: MapLayer): ToolRun {
  return {
    layer: source,
    kind: source.kind,
    rows: source.features.map((_, row) => row),
    layers: [source, target, density],
    values: {
      field: 'reading',
      target: target.id,
      mode: 'total',
      density: 'reading',
      ancillary: density.id,
      ledger: false
    },
    signal: new AbortController().signal
  };
}

function makeDensity(
  west: number,
  south: number,
  east: number,
  north: number,
  width = 2,
  height = 2
) {
  const features = Array.from({length: width * height}, (_, index) =>
    point(
      west + (((index % width) + 0.5) * (east - west)) / width,
      north - ((Math.floor(index / width) + 0.5) * (north - south)) / height,
      1
    )
  );
  return createLayer({name: 'Density', features}, 'density');
}

function getTransferTool(id: string): ProcessingTool {
  const cpu = transferTools.find(tool => tool.id === id);
  if (!cpu) throw new Error('Unknown transfer tool ' + id);
  const gpu = id === 'change-of-support' ? changeOfSupport : dasymetricRedistribution;
  return {...cpu, engine: 'WebGPU', engines: {CPU: {run: cpu.run}, WebGPU: gpu}};
}

test('packs exact grid edges, keeps the selection order and leaves missing samples masked', () => {
  const packed = packCatchments(input);
  expect([...packed.seedIds]).toEqual([0, 1]);
  expect([...packed.seedPositions]).toEqual([
    Math.fround(1.5 * packed.metadata.affine[0]),
    0.5,
    Math.fround(0.5 * packed.metadata.affine[0]),
    1.5
  ]);
  expect([...packed.keys]).toEqual([3, 0]);
  expect([...packed.samples]).toEqual([4, NaN]);

  const summaries = assembleCatchments(input, packed, {
    allocated: Uint32Array.of(3, 1),
    occupied: Uint32Array.of(1, 0),
    means: Float32Array.of(4, NaN)
  });
  expect(summaries.features.map(feature => feature.properties)).toEqual([
    {reading: null, facilityNumber: 2, allocatedCells: 3, occupiedCells: 1, occupiedMean: 4},
    {reading: null, facilityNumber: 1, allocatedCells: 1, occupiedCells: 0, occupiedMean: null}
  ]);
  const surface = assembleCatchments({...input, values: {...input.values, surface: true}}, packed, {
    owners: Uint32Array.of(0, 0, 1, 0),
    counts: Uint32Array.of(0, 0, 0, 1),
    means: Float32Array.of(NaN, NaN, NaN, 4)
  });
  expect(surface.features[3].properties).toMatchObject({
    facilityNumber: 2,
    facility: facilities.labels[1],
    observationCount: 1,
    cellMean: 4
  });
});

function getThresholdRows(
  layer: Parameters<typeof compileAttributeQuery>[0],
  field: string,
  value: number
) {
  const matches = compileAttributeQuery(layer, {
    match: 'all',
    rules: [{field, operator: 'atLeast', value}]
  });
  return layer.features.map((_, row) => row).filter(matches);
}

test('catchment publishers retain facility precision and mark only their stored means', () => {
  const threshold = 0.7;
  const rounded = Math.fround(threshold);
  const savedFacilities = createLayer(
    {
      name: 'Saved facilities',
      features: [point(0, 0, rounded), point(2, 2, rounded)],
      summary: [{label: 'float32Fields', value: JSON.stringify(['reading'])}]
    },
    'saved-facilities'
  );
  const run = {...input, layer: savedFacilities, layers: [savedFacilities, demand]};
  const packed = packCatchments(run);
  const facilityResult = createLayer(
    assembleCatchments(run, packed, {
      allocated: Uint32Array.of(3, 1),
      occupied: Uint32Array.of(1, 0),
      means: Float32Array.of(threshold, NaN)
    }),
    'facility-result'
  );
  expect(facilityResult.summary).toContainEqual({
    label: 'float32Fields',
    value: JSON.stringify(['reading', 'occupiedMean'])
  });
  expect(getThresholdRows(facilityResult, 'occupiedMean', threshold)).toEqual([0]);
  expect(getThresholdRows(facilityResult, 'reading', threshold)).toEqual([0, 1]);

  const surface = createLayer(
    assembleCatchments(run, packed, {
      owners: Uint32Array.of(0, 0, 1, 0),
      counts: Uint32Array.of(0, 0, 0, 1),
      means: Float32Array.of(NaN, NaN, NaN, threshold)
    }),
    'service-grid'
  );
  expect(getThresholdRows(surface, 'cellMean', threshold)).toEqual([3]);
  const layout = getGrid({
    layer: surface,
    layers: [surface],
    kind: surface.kind,
    rows: [0, 1, 2, 3]
  });
  expect(layout.float32Bands).toEqual(['cellMean']);
});

test('transfer publishers carry the copied lattice and mark computed amounts and fractions by mode', () => {
  function markedLayer(id: string, width: number, inheritedField: string) {
    return createLayer(
      {
        name: id,
        features: Array.from({length: width}, (_, row) => ({
          ...rectangle(row, 0, row + 1, 1),
          properties: {
            reading: row === 0 ? Math.fround(0.7) : 0.7,
            [inheritedField]: Math.fround(0.7)
          }
        })),
        summary: [
          {
            label: 'grid',
            value: JSON.stringify({
              width,
              height: 1,
              firstCenter: [0.5, 0.5],
              spacing: [1, 1],
              float32Cells: {reading: [0]}
            })
          },
          {label: 'float32Fields', value: JSON.stringify([inheritedField])}
        ]
      },
      id
    );
  }
  const source = markedLayer('Source', 1, 'sourceValue');
  const target = markedLayer('Target', 2, 'targetValue');
  const transfer = makeTransferInput(source, target, makeDensity(0, 0, 2, 1));
  const resultValues = Float32Array.of(0.7, 0.7);
  const account = {allocated: resultValues, unallocated: resultValues, residual: 0};
  for (const ledger of [false, true]) {
    const run = {...transfer, values: {...transfer.values, ledger}};
    const change = createLayer(
      assembleChange(run, prepareTransfer(run, false), {
        ...account,
        amounts: resultValues,
        coverage: resultValues
      }),
      'change'
    );
    const dasymetric = createLayer(
      assembleRedistribution(run, prepareTransfer(run, true), 'Density', {
        ...account,
        amounts: resultValues,
        shares: resultValues
      }),
      'dasymetric'
    );
    for (const [output, computed] of [
      [change, ledger ? ['coverage', 'allocated', 'unallocated'] : ['transferred', 'coverage']],
      [dasymetric, ledger ? ['allocated', 'unallocated'] : ['transferred', 'sourceShares']]
    ] as const) {
      const kept = ledger ? source : target;
      expect(output.summary?.find(entry => entry.label === 'grid')).toEqual(kept.summary?.[0]);
      const expectedFields = [ledger ? 'sourceValue' : 'targetValue', ...computed];
      expect(output.summary).toContainEqual({
        label: 'float32Fields',
        value: JSON.stringify(expectedFields)
      });
      const rows = ledger ? [0] : [0, 1];
      for (const field of [...expectedFields, 'reading']) {
        expect(getThresholdRows(output, field, 0.7)).toEqual(rows);
      }
    }
  }
});

test('preflights row and partition-pair limits before reading geometry', () => {
  expect(() => packCatchments({...input, rows: Array(100_001).fill(0)})).toThrow(
    /100,000 facility rows/
  );
  const zones = createLayer({name: 'Zones', features: [rectangle(0, 0, 1, 1)]}, 'zones');
  const polygons = {...input, layer: zones, kind: zones.kind, rows: [0]};
  expect(() => packTransferPolygons({...polygons, rows: Array(501).fill(0)}, polygons)).toThrow(
    /250,000 partition candidate pairs/
  );
  expect(() =>
    checkCapacity('Density grid', 'cell–target candidate pairs', 1_000_001, 1_000_000)
  ).toThrow(/1,000,000 cell–target candidate pairs/);
});

test('catchment surface packing checks remaining workflow rows and all five output fields', () => {
  const surface = {...input, values: {...input.values, surface: true}};
  expect(() => packCatchments({...surface, outputLimits: {rows: 3}})).toThrow(
    /3-row output budget/
  );
  expect(() => packCatchments({...surface, outputLimits: {cells: 43}})).toThrow(
    /43-cell output budget/
  );
  expect(packCatchments({...surface, outputLimits: {rows: 4, cells: 44}}).grid.size).toBe(4);
});

test('builds a bounded regional raster and preserves original density cell coordinates', () => {
  expect(getChangeGrid([0, -1, 4, 1])).toMatchObject({
    width: 256,
    height: 128,
    affine: [1 / 64, 0, 0, 0, -1 / 64, 2]
  });
  expect(() => getChangeGrid([-170, 0, 170, 5])).toThrow(/180°/);
  const zones = createLayer({name: 'Zones', features: [rectangle(0, 0, 2, 2)]}, 'zones');
  const gridLayer = createLayer(
    {
      name: 'Density',
      features: [point(0.5, 1.5, 1), point(1.5, 1.5, 1), point(0.5, 0.5, 1), point(1.5, 0.5, 1)]
    },
    'density'
  );
  const densityInput: ToolRun = {
    ...input,
    layer: zones,
    kind: zones.kind,
    rows: [0],
    values: {density: 'reading'}
  };
  const grid = {
    origin: [0, 2] as [number, number],
    firstCenter: [0.5, 1.5] as [number, number],
    spacing: [1, 1] as [number, number],
    width: 2,
    height: 2,
    rows: Int32Array.of(0, 1, 2, 3),
    float32Bands: [],
    centers: new Map<number, [number, number]>([[0, [0.500001, 1.5]]])
  };
  const packed = packDensity(densityInput, grid, gridLayer);
  expect(packed.positions[0]).toBe(Math.fround(0.500001));
  expect(packed.positions[4]).toBe(0.5);
  expect(packed.density[0]).toBeLessThan(packed.density[2]);
  expect(() =>
    packDensity(densityInput, {...grid, rows: Int32Array.of(0, -1, 2, 3)}, gridLayer)
  ).toThrow(/finite, nonnegative density/);
  expect(() => packDensity(densityInput, {...grid, width: 1}, gridLayer)).toThrow(
    /Choose CPU for partial grid coverage/
  );
});

test('requires the caller to lend a WebGPU device to every engine', async () => {
  for (const engine of [
    distributionByZone,
    straightLineCatchments,
    changeOfSupport,
    dasymetricRedistribution
  ])
    await expect(Promise.resolve().then(() => engine.run(input))).rejects.toThrow(
      /requires a live WebGPU device/
    );
});

test('both transfer engines decline topology that the GPU validity contributor cannot certify', () => {
  const outer = rectangle(0, 0, 2, 2);
  const inner = rectangle(0.5, 0.5, 1.5, 1.5);
  if (outer.geometry.type !== 'Polygon' || inner.geometry.type !== 'Polygon')
    throw new Error('Expected polygon fixtures.');
  const source = createLayer(
    {
      name: 'Source',
      features: [
        {
          ...outer,
          geometry: {
            type: 'Polygon',
            coordinates: [...outer.geometry.coordinates, ...inner.geometry.coordinates]
          }
        }
      ]
    },
    'source'
  );
  const target = createLayer({name: 'Target', features: [outer]}, 'target');
  const transfer = makeTransferInput(source, target, makeDensity(0, 0, 2, 2));
  const explicit = {...transfer, engine: 'WebGPU'} as const;
  for (const engine of [changeOfSupport, dasymetricRedistribution]) {
    expect(engine.supports?.(transfer)).toBe(false);
    expect(() => engine.supports?.(explicit)).toThrow(/Choose CPU for holes or multipart areas/);
  }
  expect(() => packTransferPolygons(transfer, {...transfer, layer: target})).toThrow(/Choose CPU/);
});

function createGraphProbe() {
  const device = new NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.assign(device.limits, {
    maxStorageBuffersPerShaderStage: 8,
    maxStorageBufferBindingSize: 128 * 1024 ** 2,
    maxComputeWorkgroupsPerDimension: 65_535,
    maxComputeWorkgroupSizeX: 256,
    maxComputeWorkgroupSizeY: 256,
    maxComputeWorkgroupSizeZ: 64,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupStorageSize: 16_384
  });
  const beforeCompilation = new Error('Reached GPU compilation');
  const compile = vi
    .spyOn(GPUCommandGraph.prototype, 'compileAsync')
    .mockRejectedValue(beforeCompilation);
  return {
    device,
    compile,
    beforeCompilation,
    destroy() {
      compile.mockRestore();
      device.destroy();
    }
  };
}

test('catchment admission falls back before submission when the output grid exceeds device group capacity', async () => {
  const cpu = zoneTools.find(tool => tool.id === 'straight-line-catchments')!;
  const tool: ProcessingTool = {
    ...cpu,
    engine: 'WebGPU',
    engines: {CPU: cpu, WebGPU: straightLineCatchments}
  };
  const probe = createGraphProbe();
  Object.assign(probe.device.limits, {maxStorageBufferBindingSize: 48});
  const run = {...input, device: probe.device, values: {...input.values, surface: true}};
  try {
    const automatic = await executeTool(tool, run);
    expect(automatic.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    expect(automatic.features).toHaveLength(4);
    await expect(executeTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
      /3 demand groups limit/
    );
    expect(probe.compile).not.toHaveBeenCalled();
  } finally {
    probe.destroy();
  }
});

test('distribution admission checks the same polygon vertex budget as execution', () => {
  const zone = createLayer({name: 'Zone', features: [rectangle(0, 0, 2, 2)]}, 'zone');
  const largeZone: MapLayer = {
    ...zone,
    features: [
      {
        ...zone.features[0],
        geometry: {type: 'Polygon', coordinates: [Array(1_000_000).fill([0, 0])]}
      }
    ]
  };
  const run = {
    ...input,
    layer: largeZone,
    kind: largeZone.kind,
    rows: [0],
    layers: [largeZone, demand],
    values: {target: demand.id, field: 'reading', lower: 25, upper: 75}
  };
  expect(distributionByZone.supports?.(run)).toBe(false);
  const explicit = {...run, engine: 'WebGPU'} as const;
  expect(() => distributionByZone.supports?.(explicit)).toThrow(
    /one million vertices, rings and parts/
  );
});

test('the declared contributor graphs pass construction checks before GPU compilation', async () => {
  const probe = createGraphProbe();
  const {device, beforeCompilation} = probe;
  const source = createLayer({name: 'Source', features: [rectangle(0, 0, 2, 2)]}, 'source');
  const target = createLayer(
    {name: 'Target', features: [rectangle(0, 0, 1, 2), rectangle(1, 0, 2, 2)]},
    'target'
  );
  const density = createLayer(
    {
      name: 'Density',
      features: [point(0.5, 1.5, 1), point(1.5, 1.5, 2), point(0.5, 0.5, 1), point(1.5, 0.5, 2)]
    },
    'density'
  );
  const transfer = {
    ...input,
    device,
    layer: source,
    kind: source.kind,
    rows: [0],
    layers: [source, target, density],
    values: {field: 'reading', target: target.id, density: 'reading', ancillary: density.id}
  };
  try {
    await expect(straightLineCatchments.run({...input, device})).rejects.toThrow(
      beforeCompilation.message
    );
    await expect(changeOfSupport.run(transfer)).rejects.toThrow(beforeCompilation.message);
    await expect(dasymetricRedistribution.run(transfer)).rejects.toThrow(beforeCompilation.message);
    await expect(
      distributionByZone.run({
        ...transfer,
        values: {field: 'reading', target: density.id, lower: 25, upper: 75}
      })
    ).rejects.toThrow(beforeCompilation.message);
    expect(device.isLost).toBe(false);
  } finally {
    probe.destroy();
  }
});

test('the direct distribution engine protects its existing output fields', async () => {
  const zoning = createLayer(
    {
      name: 'Zones',
      features: [{...rectangle(0, 0, 2, 2), properties: {median: 123}}]
    },
    'zoning'
  );
  await expect(
    distributionByZone.run({
      ...input,
      layer: zoning,
      kind: zoning.kind,
      rows: [0],
      layers: [zoning, demand],
      values: {target: demand.id, field: 'reading', lower: 15, upper: 75}
    })
  ).rejects.toThrow(/already has a "median" field/);
});

test('zone output budgets account for inherited fields and target expansion before GPU work', async () => {
  const source = createLayer({name: 'Source', features: [rectangle(0, 0, 2, 2)]}, 'source');
  const target = createLayer(
    {name: 'Target', features: [rectangle(0, 0, 1, 2), rectangle(1, 0, 2, 2)]},
    'target'
  );
  const density = makeDensity(0, 0, 2, 2);
  const run = makeTransferInput(source, target, density);
  const probe = createGraphProbe();
  try {
    const transfer = {...run, device: probe.device, outputLimits: {rows: 1}};
    await expect(changeOfSupport.run(transfer)).rejects.toThrow(/1-row output budget/);
    await expect(dasymetricRedistribution.run(transfer)).rejects.toThrow(/1-row output budget/);
    const distribution = {
      ...run,
      device: probe.device,
      values: {field: 'reading', target: density.id, lower: 25, upper: 75},
      outputLimits: {cells: 12}
    };
    await expect(distributionByZone.run(distribution)).rejects.toThrow(/12-cell output budget/);

    const tool = getTransferTool('change-of-support');
    const workflow = emptyWorkflow();
    workflow.steps.push({
      id: 'step-1',
      source: 'active',
      toolId: tool.id,
      name: 'Transfer',
      keep: true,
      values: portableValues(tool, run.values, run.layers)
    });
    await expect(
      runWorkflow(
        workflow,
        run,
        {
          processingTools: [tool],
          runTool: (selected, invocation) =>
            executeTool(selected, {...invocation, device: probe.device})
        },
        {signal: run.signal, outputLimits: {rows: 1}}
      )
    ).rejects.toThrow(/1-row output budget/);
    expect(probe.compile).not.toHaveBeenCalled();
  } finally {
    probe.destroy();
  }
});

test('dispatcher falls back on partition capacity and regional extent while explicit WebGPU reports the limit', async () => {
  const features = Array.from({length: 501}, (_, row) => ({
    ...rectangle(row / 1000, 0, (row + 1) / 1000, 1),
    properties: {reading: 100}
  }));
  const source = createLayer({name: 'Source', features}, 'source');
  const target = createLayer({name: 'Target', features: [rectangle(0, 0, 0.501, 1)]}, 'target');
  const run = makeTransferInput(source, target, makeDensity(0, 0, 0.501, 1));
  for (const id of ['change-of-support', 'dasymetric-redistribution']) {
    const tool = getTransferTool(id);
    const automatic = await executeTool(tool, run);
    expect(automatic.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
    expect(automatic.features[0].properties['transferred']).toBeCloseTo(50_100);
    await expect(executeTool(tool, {...run, engine: 'WebGPU'})).rejects.toThrow(
      /250,000 partition candidate pairs/
    );
  }
  const regionalSource = createLayer(
    {
      name: 'Separate regions',
      features: [rectangle(-100, 0, -99, 1), rectangle(100, 0, 101, 1)]
    },
    'regions'
  );
  const regionalTarget = createLayer(
    {name: 'Regional target', features: [rectangle(-100, 0, -99, 1)]},
    'regional-target'
  );
  const regionalRun = makeTransferInput(
    regionalSource,
    regionalTarget,
    makeDensity(-100, 0, -99, 1)
  );
  const tool = getTransferTool('change-of-support');
  const regional = await executeTool(tool, regionalRun);
  expect(regional.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(regional.features[0].properties['transferred']).toBeCloseTo(50);
  await expect(executeTool(tool, {...regionalRun, engine: 'WebGPU'})).rejects.toThrow(
    /180° of longitude/
  );
});

test('dispatcher checks the actual density grid–target product before obtaining a device', async () => {
  const source = createLayer({name: 'Source', features: [rectangle(0, 0, 1, 1)]}, 'source');
  const target = createLayer(
    {
      name: 'Targets',
      features: Array.from({length: 245}, (_, row) => rectangle(row / 245, 0, (row + 1) / 245, 1))
    },
    'target'
  );
  const run = makeTransferInput(source, target, makeDensity(0, 0, 1, 1, 64, 64));
  const tool = getTransferTool('dasymetric-redistribution');
  const worker = vi.fn(async () => source);
  const automatic = await executeTool(tool, run, worker);
  expect(automatic.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  expect(worker.mock.calls).toHaveLength(1);
  await expect(executeTool(tool, {...run, engine: 'WebGPU'}, worker)).rejects.toThrow(
    /1,000,000 cell–target candidate pairs/
  );
});

test('overlapping transfer partitions that round to a touch are declined by both engines', async () => {
  const target = createLayer({name: 'Target', features: [rectangle(0, 0, 2, 1)]}, 'target');
  const density = makeDensity(0, 0, 2, 1);
  const genuine = createLayer(
    {name: 'Touching', features: [rectangle(0, 0, 1, 1), rectangle(1, 0.25, 2, 0.75)]},
    'genuine'
  );
  const overlap = createLayer(
    {name: 'Overlapping', features: [rectangle(0, 0, 1, 1), rectangle(0.99999999, 0.25, 2, 0.75)]},
    'overlap'
  );
  const touching = makeTransferInput(genuine, target, density);
  const overlapping = makeTransferInput(overlap, target, density);
  const probe = createGraphProbe();
  try {
    for (const id of ['change-of-support', 'dasymetric-redistribution']) {
      const tool = getTransferTool(id);
      await expect(executeTool(tool, {...touching, device: probe.device})).rejects.toThrow(
        probe.beforeCompilation.message
      );
      await expect(executeTool(tool, {...overlapping, device: probe.device})).rejects.toThrow(
        /Overlapping areas/
      );
      await expect(
        executeTool(tool, {...overlapping, engine: 'WebGPU', device: probe.device})
      ).rejects.toThrow(/boundary coordinates coincide.*Choose CPU/);
    }
    expect(probe.compile).toHaveBeenCalledTimes(2);
  } finally {
    probe.destroy();
  }
});

test('automatic decimal density execution reuses the eligibility grid and band', async () => {
  let geometryReads = 0;
  let densityReads = 0;
  const base = createLayer(
    {
      name: 'Density',
      features: [0.15, 0.05].flatMap(latitude =>
        [0.05, 0.15, 0.25].map(longitude => point(longitude, latitude, 1))
      )
    },
    'density'
  );
  const density = {
    ...base,
    features: base.features.map(
      feature =>
        new Proxy(feature, {
          get(target, property, receiver) {
            if (property === 'geometry') geometryReads++;
            return Reflect.get(target, property, receiver);
          }
        })
    ),
    columns: base.columns.map(column => ({
      ...column,
      values: new Proxy(column.values, {
        get(target, property, receiver) {
          if (typeof property === 'string' && /^\d+$/.test(property)) densityReads++;
          return Reflect.get(target, property, receiver);
        }
      })
    }))
  };
  const source = createLayer({name: 'Source', features: [rectangle(0, 0, 0.3, 0.2)]}, 'source');
  const target = createLayer({name: 'Target', features: [rectangle(0, 0, 0.3, 0.2)]}, 'target');
  const run = makeTransferInput(source, target, density);
  const probe = createGraphProbe();
  const withdraw = provideSharedDevice(probe.device);
  try {
    const tool = getTransferTool('dasymetric-redistribution');
    await expect(executeTool(tool, run)).rejects.toThrow(probe.beforeCompilation.message);
    expect(geometryReads).toBe(base.count * 2);
    expect(densityReads).toBe(base.count);
    expect(probe.compile).toHaveBeenCalledTimes(1);
  } finally {
    withdraw();
    probe.destroy();
  }
  const gridInput = {
    ...run,
    layer: base,
    kind: base.kind,
    rows: base.features.map((_, row) => row)
  };
  const grid = getGrid(gridInput);
  expect(grid.origin[0]).toBeGreaterThan(0);
  expect(grid.origin[1]).toBeLessThan(0.2);
  expect(() => packDensity(run, grid, base)).not.toThrow();
  const outside = createLayer(
    {name: 'Outside', features: [rectangle(-1e-10, 0, 0.3, 0.2)]},
    'outside'
  );
  const uncovered = makeTransferInput(outside, target, base);
  const tool = getTransferTool('dasymetric-redistribution');
  const automatic = await executeTool(tool, uncovered);
  expect(automatic.summary?.[0]).toEqual({label: 'Engine', value: 'CPU'});
  await expect(executeTool(tool, {...uncovered, engine: 'WebGPU'})).rejects.toThrow(
    /Choose CPU for partial grid coverage/
  );
});
