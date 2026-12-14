// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {getGPURasterEmbeddingHeadLayout} from '../../../src/raster-analysis/embedding-head/index';
import {
  GPURasterTrainingFold,
  GPURasterTrainingSamples,
  getGPURasterTrainingSamplesParameterValues,
  type GPURasterTrainingFoldProps,
  type GPURasterTrainingSamplesProps
} from '../../../src/raster-analysis/training-samples/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts,
  type KernelAuditContext
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  CLASS_COUNT,
  FOLD_COUNT,
  TRAINING_GRID,
  TRAINING_PARAMETERS,
  cell,
  enumerateTrainingSamples,
  makeTrainingRaster
} from './training-samples-reference';

const ID = 'sample-test';
const CELL_COUNT = TRAINING_GRID.width * TRAINING_GRID.height;
const CAPACITY = 11;

function makeProps(
  {view}: KernelAuditContext,
  {
    width = TRAINING_GRID.width,
    height = TRAINING_GRID.height,
    capacity = CAPACITY,
    patchRadius = 1,
    bandCount = 2,
    classCount = CLASS_COUNT,
    foldCount = FOLD_COUNT
  } = {}
): GPURasterTrainingSamplesProps {
  const cellCount = width * height;
  const wordRows = () => view('uint32', capacity);
  const scalar = () => view('uint32', 1);
  return {
    id: ID,
    grid: {...TRAINING_GRID, width, height, affine: [...TRAINING_GRID.affine]},
    labelBand: {
      id: 'classes',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', cellCount)},
      validity: view('uint32', cellCount)
    },
    featureBands: Array.from({length: bandCount}, (_, bandIndex) => ({
      id: `band-${bandIndex}`,
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', cellCount)},
      validity: view('uint32', cellCount)
    })),
    blockIds: view('uint32', cellCount),
    blockFolds: view('uint32', 3),
    classCount,
    foldCount,
    patchRadius,
    parameters: view('uint32', 3),
    output: {
      ids: wordRows(),
      labels: wordRows(),
      blockIds: wordRows(),
      foldIds: wordRows(),
      validity: wordRows(),
      features: view('float32', capacity * (2 * patchRadius + 1) ** 2 * bandCount),
      classCounts: view('uint32', foldCount * classCount),
      status: {count: scalar(), requiredCount: scalar(), overflow: scalar(), complete: scalar()}
    }
  };
}

it('enumerates exact footprint eligibility, independently of priority and of stratified-group tie rules', () => {
  const raster = makeTrainingRaster();
  const folds = Uint32Array.of(0, 1, 1);
  const complete = enumerateTrainingSamples(
    raster,
    folds,
    1,
    {...TRAINING_PARAMETERS, samplesPerClass: 10},
    20
  );
  expect(complete.eligible).toEqual([
    [cell(1, 1), cell(2, 1), cell(3, 1), cell(1, 4), cell(2, 4)],
    [cell(2, 2), cell(3, 2)],
    [],
    [cell(6, 1), cell(7, 1), cell(8, 1), cell(6, 4)],
    [cell(11, 1), cell(11, 4), cell(12, 4)],
    []
  ]);
  expect(complete.status).toEqual({count: 14, requiredCount: 14, overflow: 0, complete: 1});
  const firstCenter = complete.rows.find(row => row.source === cell(1, 1));
  expect(firstCenter?.features).toEqual([
    0.25, 1000, 1.25, 998, 2.25, 996, 14.25, 972, 15.25, 970, 16.25, 968, 28.25, 944, 29.25, 942,
    30.25, 940
  ]);

  const sampled = enumerateTrainingSamples(raster, folds, 1, TRAINING_PARAMETERS, 12);
  expect(sampled.classCounts).toEqual([5, 2, 0, 4, 3, 0]);
  // Independent BigInt Philox, seed 29, scenario 11, orders the first group 17, 57, 58, 16, 15.
  expect(sampled.rows.slice(0, 2).map(row => row.source)).toEqual([17, 57]);
  expect(sampled.rows.map(({fold, label}) => [fold, label])).toEqual([
    [0, 0],
    [0, 0],
    [0, 1],
    [0, 1],
    [1, 0],
    [1, 0],
    [1, 1],
    [1, 1]
  ]);
  expect(new Set(sampled.rows.map(row => row.source)).size).toBe(8);

  const truncated = enumerateTrainingSamples(raster, folds, 1, TRAINING_PARAMETERS, 5);
  expect(truncated.rows).toEqual(sampled.rows.slice(0, 5));
  expect(truncated.status).toEqual({count: 5, requiredCount: 8, overflow: 1, complete: 0});

  const cells = enumerateTrainingSamples(
    raster,
    folds,
    0,
    {...TRAINING_PARAMETERS, samplesPerClass: 20},
    30
  );
  expect(cells.eligible[2]).toEqual([cell(0, 0)]);
  expect(cells.eligible[4]).toContain(cell(9, 2));
  expect(cells.eligible[4]).toContain(cell(10, 2));
  expect(cells.eligible[4]).toContain(cell(12, 1));
  expect(complete.eligible[4]).not.toContain(cell(12, 1));
  expect(cells.eligible[4]).not.toContain(cell(13, 0));
  expect(cells.eligible[1]).not.toContain(cell(0, 6));
});

it('packs seed, stream scenario and class quota as exact unsigned words', () => {
  const values = getGPURasterTrainingSamplesParameterValues({
    seed: 0xffffffff,
    scenario: 0x80000000,
    samplesPerClass: 0
  });
  expect(values).toEqual(Uint32Array.of(0xffffffff, 0x80000000, 0));
  for (const [field, value, limit] of [
    ['seed', -1, 4294967295],
    ['scenario', 0x100000000, 4294967295],
    ['samplesPerClass', 1048577, 1048576]
  ] as const) {
    expect(() =>
      getGPURasterTrainingSamplesParameterValues({...TRAINING_PARAMETERS, [field]: value})
    ).toThrow(`raster-training-samples ${field} must be an integer in [0, ${limit}]`);
  }
});

it('refuses malformed input shapes, layouts and limits before declaring work', () => {
  const context = createKernelAuditContext('training-sample-input-validation');
  const {view} = context;
  try {
    const props = makeProps(context);
    const reject = (change: Partial<GPURasterTrainingSamplesProps>, message: string) => {
      const before = getAuditResourceCounts(context);
      expect(() => new GPURasterTrainingSamples({...props, ...change})).toThrow(`${ID} ${message}`);
      expect(getAuditResourceCounts(context)).toEqual(before);
    };
    reject({grid: undefined}, 'grid must supply dimensions and affine');
    reject({grid: {...props.grid, width: 0}}, 'grid dimensions must be positive integers');
    reject(
      {grid: {...props.grid, width: 1048577, height: 1}},
      'grid cell count must be at most 1048576'
    );
    reject(
      {grid: {...props.grid, affine: [1, 0, 0, 0, 1, NaN]}},
      'grid affine must be six finite values'
    );
    reject(
      {grid: {...props.grid, pixelInterpretation: 'bad' as 'area'}},
      'grid.pixelInterpretation must be area or point'
    );
    reject({patchRadius: 8}, 'patchRadius must be an integer in [0, 7]');
    reject({classCount: 0}, 'classCount must be an integer in [1, 256]');
    reject({foldCount: 65}, 'foldCount must be an integer in [2, 64]');
    reject({featureBands: undefined}, 'featureBands must be an array');
    reject({featureBands: []}, 'featureBands.length must be an integer in [1, 32]');
    reject(
      {featureBands: Array(33).fill(props.featureBands[0])},
      'featureBands.length must be an integer in [1, 32]'
    );
    reject({featureBands: Array(1)}, 'featureBands[0] must supply a prepared buffer band');
    reject({labelBand: undefined}, 'labelBand must supply a prepared buffer band');
    reject(
      {
        labelBand: {
          ...props.labelBand,
          storage: {kind: 'texture'} as unknown as typeof props.labelBand.storage
        }
      },
      'labelBand.storage.kind must be buffer'
    );
    reject(
      {labelBand: {...props.labelBand, format: 'sint32' as 'uint32'}},
      'labelBand.format must be uint32'
    );
    reject(
      {labelBand: {...props.labelBand, noDataValue: 10}},
      'labelBand must have identity scale/offset (1/0) and encode no-data in validity'
    );
    reject(
      {featureBands: [{...props.featureBands[0], scale: 2}]},
      'featureBands[0] must have identity scale/offset (1/0) and encode no-data in validity'
    );
    reject(
      {
        featureBands: [
          {...props.featureBands[0], storage: {kind: 'buffer', values: view('float32', 1)}}
        ]
      },
      `featureBands[0].storage.values must have ${CELL_COUNT} rows`
    );
    reject(
      {labelBand: {...props.labelBand, validity: view('uint32', 1)}},
      `labelBand.validity must have ${CELL_COUNT} rows`
    );
    reject(
      {blockIds: view('float32', CELL_COUNT) as unknown as GraphDataView<'uint32'>},
      'blockIds must be packed, uint32-aligned uint32 GPU data'
    );
    reject({blockIds: view('uint32', 1)}, `blockIds must have ${CELL_COUNT} rows`);
    reject({blockFolds: view('uint32', 0)}, 'blockFolds.length must be an integer in [1, 65536]');
    reject(
      {blockFolds: view('uint32', 65537)},
      'blockFolds.length must be an integer in [1, 65536]'
    );
    reject({parameters: view('uint32', 2)}, 'parameters must have 3 rows');

    const readOnlyHandle = context.graph.createTransientBuffer({
      id: 'no-storage',
      byteLength: CELL_COUNT * 4,
      usage: Buffer.COPY_DST
    });
    reject(
      {
        blockIds: context.graph.createDataView(readOnlyHandle, {
          format: 'uint32',
          length: CELL_COUNT
        })
      },
      'blockIds buffer usage must include Buffer.STORAGE'
    );
  } finally {
    context.device.destroy();
  }
});

it('refuses incorrect output columns, status fields, capacity and writable aliases', () => {
  const context = createKernelAuditContext('training-sample-output-validation');
  const {view} = context;
  try {
    const props = makeProps(context);
    const {output} = props;
    const reject = (change: Partial<GPURasterTrainingSamplesProps['output']>, message: string) =>
      expect(
        () => new GPURasterTrainingSamples({...props, output: {...output, ...change}})
      ).toThrow(`${ID} ${message}`);
    expect(() => new GPURasterTrainingSamples({...props, output: undefined!})).toThrow(
      `${ID} output must supply caller-owned table views and status`
    );
    reject({status: undefined}, 'output.status must supply four uint32 scalars');
    const unsupportedStatus = {...output.status, candidateOverflow: view('uint32', 1)};
    reject({status: unsupportedStatus}, 'output.status.candidateOverflow has no writer');
    reject({ids: view('uint32', 0)}, `output.ids.length must be an integer in [1, ${CELL_COUNT}]`);
    reject(
      {ids: view('uint32', CELL_COUNT + 1)},
      `output.ids.length must be an integer in [1, ${CELL_COUNT}]`
    );
    reject({features: view('float32', 12)}, 'output.features must have 198 rows');
    reject({classCounts: view('uint32', 2)}, 'output.classCounts must have 6 rows');
    for (const field of ['labels', 'blockIds', 'foldIds', 'validity'] as const) {
      reject({[field]: view('uint32', 1)}, `output.${field} must have ${CAPACITY} rows`);
    }
    for (const field of ['count', 'requiredCount', 'overflow', 'complete'] as const) {
      reject(
        {status: {...output.status, [field]: view('uint32', 2)}},
        `output.status.${field} must have 1 rows`
      );
    }
    reject(
      {
        ids: context.graph.createDataView(props.blockIds.buffer, {
          format: 'uint32',
          length: CAPACITY
        })
      },
      'outputs must not share buffers with inputs: output.ids conflicts with blockIds'
    );
    reject(
      {labels: output.ids},
      'output.ids chunk 0 and output.labels chunk 0 logical byte ranges must not overlap'
    );
    const coBound = context.buffer(2 * CAPACITY * 4);
    reject(
      {
        ids: context.graph.createDataView(coBound, {format: 'uint32', length: CAPACITY}),
        labels: context.graph.createDataView(coBound, {
          format: 'uint32',
          length: CAPACITY,
          byteOffset: CAPACITY * 4
        })
      },
      'output.ids chunk 0 and output.labels chunk 0 aligned binding byte ranges must not overlap'
    );
    const shared = context.buffer(512);
    reject(
      {
        ids: context.graph.createDataView(shared, {format: 'uint32', length: CAPACITY}),
        blockIds: context.graph.createDataView(shared, {
          format: 'uint32',
          length: CAPACITY,
          byteOffset: 256
        })
      },
      'output.blockIds must not share a buffer with read-only output.ids in one dispatch'
    );
    const oversized = makeProps(context, {
      width: 2400,
      height: 1,
      capacity: 2400,
      patchRadius: 7,
      bandCount: 32
    });
    expect(() => new GPURasterTrainingSamples(oversized)).toThrow(
      `${ID} output.features word count must be at most 16777216`
    );
  } finally {
    context.device.destroy();
  }
});

it('preflights the radix scratch and seven-binding gather before reserving resources', () => {
  const context = createKernelAuditContext('training-sample-device-limits');
  const {device, graph} = context;
  const originalLimits = {...device.limits};
  try {
    const props = makeProps(context, {
      width: 2,
      height: 1,
      capacity: 1,
      patchRadius: 0,
      bandCount: 1
    });
    const contributor = new GPURasterTrainingSamples(props);
    const oneRow = new GPURasterTrainingSamples(
      makeProps(context, {width: 1, height: 1, capacity: 1, patchRadius: 0, bandCount: 1})
    );
    const before = getAuditResourceCounts(context);
    Object.assign(device.limits, {maxStorageBufferBindingSize: 40});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${ID} training sample sort and group scratch needs 64 bytes in one binding (limit 40)`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    Object.assign(device.limits, originalLimits, {maxStorageBuffersPerShaderStage: 6});
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      `${ID} device.maxStorageBuffersPerShaderStage must be an integer in [7, 4294967295]`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    for (const limit of [
      'maxComputeWorkgroupSizeX',
      'maxComputeInvocationsPerWorkgroup'
    ] as const) {
      Object.assign(device.limits, originalLimits, {
        maxStorageBuffersPerShaderStage: 7,
        [limit]: 128
      });
      for (const sampler of [contributor, oneRow]) {
        expect(() => sampler.getCommandNodes(graph)).toThrow(
          `${ID} device.limits.${limit} must be at least 256`
        );
      }
      expect(getAuditResourceCounts(context)).toEqual(before);
    }
  } finally {
    Object.assign(device.limits, originalLimits);
    device.destroy();
  }
});

it('requires one writable import handle, and accepts disjoint ranges with separate dispatches', () => {
  const context = createKernelAuditContext('training-sample-import-aliases');
  const {device, graph} = context;
  const descriptor = {byteLength: 512, usage: Buffer.STORAGE};
  const physical = device.createBuffer(descriptor);
  try {
    const props = makeProps(context, {classCount: 1});
    const handle = graph.importBuffer({id: 'packed-sample-output', ...descriptor}, physical);
    const alias = graph.importBuffer({id: 'packed-sample-alias', ...descriptor}, physical);
    const count = graph.createDataView(handle, {format: 'uint32', length: 1, byteOffset: 8});
    const completeLayout = {format: 'uint32', length: 1, byteOffset: 256} as const;
    const classCounts = graph.createDataView(handle, {format: 'uint32', length: 2});
    const build = (complete: GraphDataView<'uint32'>) =>
      new GPURasterTrainingSamples({
        ...props,
        output: {...props.output, classCounts, status: {...props.output.status, count, complete}}
      });
    const rejected = graph.createDataView(alias, completeLayout);
    const before = getAuditResourceCounts(context);
    expect(() => build(rejected)).toThrow(
      `${ID} output.status.complete and output.classCounts must use one graph handle for the same writable physical buffer`
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    const accepted = graph.createDataView(handle, completeLayout);
    expect(() => graph.add(build(accepted))).not.toThrow();
  } finally {
    physical.destroy();
    device.destroy();
  }
});

it('retries sampler scratch while preserving caller buffers', () => {
  const context = createKernelAuditContext('training-sample-scratch-collision');
  const {device, graph} = context;
  try {
    const resourceId = 'sampler-internal-source-groups';
    const buffer = {byteLength: 4, usage: Buffer.STORAGE};
    const callerBuffer = graph.createTransientBuffer({id: resourceId, ...buffer});
    graph.createTransientBuffer({id: `${resourceId}-1`, ...buffer});
    const props = makeProps(context, {width: 65, height: 65, classCount: 129});
    const sampler = new GPURasterTrainingSamples({...props, id: 'sampler'});
    graph.add(sampler);
    expect(() => graph.createTransientBuffer({id: `${resourceId}-2`, ...buffer})).toThrow(
      'already in use'
    );
    expect(graph.createDataView(callerBuffer, {format: 'uint32', length: 1}).buffer).toBe(
      callerBuffer
    );
  } finally {
    device.destroy();
  }
});

it.each([
  'sort-priorities-radix-digit-0-scan-level-0-block-offsets',
  'scan-quotas-level-0-block-offsets'
])('propagates a resource collision from the published primitive: %s', suffix => {
  const context = createKernelAuditContext('training-sample-primitive-collision');
  const {device, graph} = context;
  try {
    const collisionId = `sampler-internal-${suffix}`;
    graph.createTransientBuffer({id: collisionId, byteLength: 4, usage: Buffer.STORAGE});
    const props = makeProps(context, {width: 65, height: 65, classCount: 129});
    const before = getAuditResourceCounts(context);
    expect(() => graph.add(new GPURasterTrainingSamples({...props, id: 'sampler'}))).toThrow(
      `GPUCommandGraph resource id "${collisionId}" is already in use`
    );
    expect(getAuditResourceCounts(context).nodes).toBe(before.nodes);
  } finally {
    device.destroy();
  }
});

it('snapshots port metadata and bounds the declared radix and gather passes', () => {
  const context = createKernelAuditContext('training-sample-declaration');
  const other = createKernelAuditContext('training-sample-foreign');
  try {
    recordWGSLKernelNodes(context.graph);
    const props = makeProps(context, {
      width: 1024,
      height: 1024,
      capacity: 1,
      patchRadius: 7,
      bandCount: 32,
      classCount: 256,
      foldCount: 64
    });
    const firstBand = props.featureBands[0].storage.values;
    const complete = props.output.status.complete;
    const contributor = new GPURasterTrainingSamples(props);
    const otherBefore = getAuditResourceCounts(other);
    expect(() => contributor.getCommandNodes(other.graph)).toThrow(
      `${ID} views must belong to the target graph`
    );
    expect(getAuditResourceCounts(other)).toEqual(otherBefore);

    props.grid.width = 1;
    props.classCount = 2;
    props.patchRadius = 0;
    props.featureBands[0].storage.values = context.view('float32', 1);
    props.featureBands = [];
    props.output.status.complete = context.view('uint32', 1);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(contributor.featureCount).toBe(7200);
    expect(nodes.length).toBeGreaterThan(64);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const record = (name: string) =>
      getWGSLKernelNodeRecord(context.graph, `${ID}-internal-${name}`);
    expect(record('feature-validity-0')?.bindings[0].view).toBe(firstBand);
    expect(record('eligible-groups')?.declarations).toContain('PATCH_RADIUS: u32 = 7u');
    expect(record('eligible-groups')?.declarations).toContain('GRID_WIDTH: u32 = 1024u');
    expect(record('counter-priorities')?.body).toContain('counterRandomUint32(CounterRandomKey');
    expect(record('gather-rows')?.bindings).toHaveLength(7);
    expect(record('publish-status')?.bindings.at(-1)?.view).toBe(complete);
  } finally {
    context.device.destroy();
    other.device.destroy();
  }
});

it('validates the fold mask and feature-major forest handoff at construction', () => {
  const context = createKernelAuditContext('training-fold-construction');
  const {view, graph} = context;
  try {
    recordWGSLKernelNodes(graph);
    const {output: samples} = makeProps(context, {patchRadius: 0});
    const output = {
      validity: view('uint32', CAPACITY),
      labels: view('uint32', CAPACITY),
      featureBins: view('uint32', 2 * CAPACITY)
    };
    const binning = {features: samples.features, boundaries: view('float32', 8), binCount: 5};
    const props: GPURasterTrainingFoldProps = {
      samples,
      blockTraining: view('uint32', 6),
      foldCount: 2,
      heldOutFold: view('uint32', 1),
      binning,
      output
    };
    const reject = (change: Partial<GPURasterTrainingFoldProps>, message: string) =>
      expect(() => new GPURasterTrainingFold({...props, ...change})).toThrow(
        `raster-training-fold ${message}`
      );
    reject(
      {blockTraining: view('uint32', 5)},
      'blockTraining.length / foldCount must be an integer'
    );
    reject({heldOutFold: view('uint32', 2)}, 'heldOutFold must have 1 rows');
    reject({binning: undefined}, 'output.featureBins and binning must be supplied together');
    reject({binning: {...binning, binCount: 33}}, 'binning.binCount must be an integer in [2, 32]');
    reject(
      {binning: {...binning, features: view('float32', CAPACITY + 1)}},
      'binning.features.length / sample rows must be an integer in [1, 32]'
    );
    reject(
      {binning: {...binning, boundaries: view('float32', 7)}},
      'binning.boundaries must have 8 rows'
    );
    reject(
      {output: {...output, featureBins: view('uint32', 21)}},
      'output.featureBins must have 22 rows'
    );
    reject(
      {output: {...output, labels: samples.labels}},
      'outputs must not share buffers with inputs: output.labels conflicts with samples.labels'
    );
    const widePatch = makeProps(context, {patchRadius: 7, bandCount: 5});
    const sampler = new GPURasterTrainingSamples(widePatch);
    expect(sampler.featureCount).toBe(1125);
    expect(() =>
      getGPURasterEmbeddingHeadLayout({
        kind: 'classification',
        dimensions: sampler.featureCount,
        classCount: CLASS_COUNT
      })
    ).toThrow('raster-embedding-head model.dimensions must be an integer in [1, 1024]');

    const contributor = new GPURasterTrainingFold(props);
    expect(contributor.getCommandNodes(graph)).toHaveLength(2);
    const gather = getWGSLKernelNodeRecord(graph, 'raster-training-fold-gather-training-mask');
    expect(gather?.body).toContain('fold * 3u + blockId');
    const bins = getWGSLKernelNodeRecord(graph, 'raster-training-fold-forest-feature-bins');
    expect(bins?.body).toContain('let featureIndex = index / 11u');
    expect(bins?.body).toContain('rowIndex * 2u + featureIndex');
    expect(bins?.bindings.at(-1)?.view).toBe(output.featureBins);
  } finally {
    context.device.destroy();
  }
});
