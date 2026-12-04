// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {Buffer} from '@luma.gl/core';
import type {GPURasterBufferBand} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {
  GPURasterExportTiles,
  type GPURasterExportTilesProps
} from '../../../src/raster-analysis/raster-export/index';
import {createRasterExportPreparationNode} from '../../../src/raster-analysis/raster-export/raster-export-kernels';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  RASTER_EXPORT_FIXTURE,
  RASTER_EXPORT_GRID,
  referenceCategoricalBase,
  referenceContinuousBase,
  referenceRasterPyramid,
  referenceTileAffine
} from './raster-export-oracle';
import {createRasterExportInput} from './raster-export-test-utils';

it('derives every odd-grid level from hand-checked means, modes, and selected centers', () => {
  const continuous = referenceRasterPyramid(
    RASTER_EXPORT_GRID,
    referenceContinuousBase(),
    'average',
    3
  );
  const modes = referenceRasterPyramid(RASTER_EXPORT_GRID, referenceCategoricalBase(), 'mode', 3);
  const nearest = referenceRasterPyramid(
    RASTER_EXPORT_GRID,
    referenceCategoricalBase(),
    'nearest',
    3
  );
  expect(continuous.map(level => [level.height, level.width])).toEqual(
    RASTER_EXPORT_FIXTURE.levelShapes
  );
  expect(continuous.map(level => level.values)).toEqual(RASTER_EXPORT_FIXTURE.continuous.expected);
  expect(modes.map(level => level.values)).toEqual(RASTER_EXPORT_FIXTURE.categorical.expected);
  expect(nearest.map(level => level.values)).toEqual(RASTER_EXPORT_FIXTURE.categorical.nearest);
  expect(referenceTileAffine(RASTER_EXPORT_GRID, 1, 2, 0)).toEqual([4, 1, 108, 0.5, -6, 201]);
  expect(
    referenceTileAffine({...RASTER_EXPORT_GRID, pixelInterpretation: 'point'}, 3, 0, 0)
  ).toEqual([16, 2, 107.75, 2, -12, 196.375]);
});

it('tests raw storage exponent bits before calibrating or passing a value to an overview', () => {
  const device = createNullWebGPUDevice();
  const fixture = createRasterExportInput(device, 'float32', new Float32Array(15));
  const {graph, props} = fixture;
  try {
    const values = graph.createDataView(props.input.storage.values.buffer, {
      format: 'uint32',
      length: 15,
      byteOffset: 4
    });
    const validityBuffer = graph.createTransientBuffer({
      id: 'validity',
      byteLength: 60,
      usage: Buffer.STORAGE
    });
    const statusBuffer = graph.createTransientBuffer({
      id: 'status',
      byteLength: 4,
      usage: Buffer.STORAGE
    });
    const validity = graph.createDataView(validityBuffer, {format: 'uint32', length: 15});
    const status = graph.createDataView(statusBuffer, {format: 'uint32', length: 1});
    const node = createRasterExportPreparationNode(
      graph,
      props.id,
      props.input,
      values,
      validity,
      status,
      4
    );
    const [kernel] = getGPUCommandNodeKernelSources([node]);
    expect(kernel.source).toContain('array<u32>');
    expect(kernel.source).toContain('(bits & 0x7f800000u) != 0x7f800000u');
    expect(kernel.source.indexOf('!isFiniteValueBits(rawWord)')).toBeGreaterThan(0);
    expect(kernel.source.indexOf('!isFiniteValueBits(rawWord)')).toBeLessThan(
      kernel.source.indexOf('bitcast<f32>(rawWord)')
    );
    expect(kernel.source).toContain('atomicOr(&statusWords[statusWordsOffset], 2u)');
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('plans all requested levels and snapshots options without allocating GPU staging', () => {
  const device = createNullWebGPUDevice();
  const fixture = createRasterExportInput(
    device,
    'float32',
    new Float32Array(15),
    Array(15).fill(1)
  );
  const allocations = vi.spyOn(device, 'createBuffer');
  try {
    const affine: [number, number, number, number, number, number] = [...fixture.props.grid.affine];
    const props = {...fixture.props, grid: {...fixture.props.grid, affine}, maximumLevels: 32};
    const exporter = new GPURasterExportTiles(props);
    props.maximumLevels = 0;
    affine[2] = 1000;
    expect(exporter.levels.map(level => [level.level, level.width, level.height])).toEqual([
      [0, 5, 3],
      [1, 3, 2],
      [2, 2, 1],
      [3, 1, 1]
    ]);
    expect(exporter.levels[3].affine).toEqual([16, 2, 100, 2, -12, 200]);
    expect(exporter.levels[3].coordinateReferenceSystem).toEqual({authority: 'EPSG:3857'});
    expect(exporter.estimatedCommandNodeCount).toBe(4);
    expect(exporter.reservedByteLength).toBe(396);
    expect(allocations).not.toHaveBeenCalled();
  } finally {
    allocations.mockRestore();
    fixture.destroy();
    device.destroy();
  }
});

it('refuses bad layouts, policies, and insufficient budgets before allocating staging', () => {
  const device = createNullWebGPUDevice();
  const continuous = createRasterExportInput(
    device,
    'float32',
    new Float32Array(15),
    Array(15).fill(1)
  );
  const categorical = createRasterExportInput(device, 'uint32', new Uint32Array(15));
  const shortBuffer = device.createBuffer({usage: Buffer.COPY_SRC, byteLength: 4});
  const wrongUsage = device.createBuffer({usage: Buffer.STORAGE, byteLength: 80});
  const otherDevice = createNullWebGPUDevice();
  const foreignBuffer = otherDevice.createBuffer({usage: Buffer.COPY_SRC, byteLength: 80});
  const {props} = continuous;
  const construct = (changes: Partial<GPURasterExportTilesProps>) => () =>
    new GPURasterExportTiles({...props, ...changes});
  const constructCategorical = (changes: Partial<GPURasterBufferBand<'uint32'>>) => () =>
    new GPURasterExportTiles({
      ...categorical.props,
      input: {...categorical.props.input, ...changes}
    });
  try {
    expect(construct({id: ''})).toThrow(/^raster-export-tiles id must be a nonempty string/);
    expect(construct({maximumByteLength: 0})).toThrow(
      /^tileoverview-test maximumByteLength must be an integer/
    );
    expect(construct({maximumByteLength: 291})).toThrow(
      /^tileoverview-test maximumByteLength must be at least 292 bytes/
    );
    expect(construct({maximumLevels: 33})).toThrow(
      /^tileoverview-test maximumLevels must be an integer in \[0, 32\]/
    );
    expect(construct({maximumCoreWidth: 0})).toThrow(
      /^tileoverview-test maximumCoreWidth must be an integer/
    );
    expect(construct({maximumCoreHeight: 0})).toThrow(
      /^tileoverview-test maximumCoreHeight must be an integer/
    );
    expect(construct({grid: {...props.grid, level: 2}})).toThrow(
      /^tileoverview-test grid.level must be zero or omitted/
    );
    for (const storage of [null, undefined]) {
      expect(
        construct({
          input: {...props.input, storage} as unknown as GPURasterBufferBand
        })
      ).toThrow(/^tileoverview-test input must be a packed buffer band$/);
    }
    expect(
      construct({
        input: {...props.input, storage: {kind: 'texture'}} as unknown as GPURasterBufferBand
      })
    ).toThrow(/^tileoverview-test input must be a packed buffer band/);
    expect(construct({input: {...props.input, id: ''}})).toThrow(
      /^tileoverview-test input.id must be a nonempty/
    );
    expect(
      construct({
        input: {...props.input, storage: {kind: 'buffer'}} as unknown as GPURasterBufferBand
      })
    ).toThrow(/^tileoverview-test input.storage.values must provide a packed scalar view/);
    expect(
      construct({
        input: {
          ...props.input,
          storage: categorical.props.input.storage
        } as unknown as GPURasterBufferBand
      })
    ).toThrow(
      /^tileoverview-test input result values must be packed, uint32-aligned float32 GPU data$/
    );
    expect(construct({policy: 'mode'})).toThrow(
      /^tileoverview-test policy must be omitted for float32/
    );
    expect(construct({input: {...props.input, scale: 1e40}})).toThrow(
      /^tileoverview-test input.scale must fit/
    );
    expect(construct({input: {...props.input, offset: 1e40}})).toThrow(
      /^tileoverview-test input.offset must fit/
    );
    expect(constructCategorical({scale: 2})).toThrow(
      /^tileoverview-test input.scale must be omitted or 1/
    );
    expect(constructCategorical({offset: 2})).toThrow(
      /^tileoverview-test input.offset must be omitted or 0/
    );
    expect(construct({valuesBuffer: wrongUsage})).toThrow(
      /^tileoverview-test valuesBuffer must be a live Buffer/
    );
    expect(construct({valuesBuffer: shortBuffer})).toThrow(
      /^tileoverview-test valuesBuffer required end byte offset/
    );
    expect(construct({validityBuffer: undefined})).toThrow(
      /^tileoverview-test validityBuffer must be supplied exactly/
    );
    expect(construct({validityBuffer: shortBuffer})).toThrow(
      /^tileoverview-test validityBuffer required end byte offset/
    );
    expect(construct({validityBuffer: wrongUsage})).toThrow(
      /^tileoverview-test validityBuffer must be a live Buffer/
    );
    expect(construct({validityBuffer: foreignBuffer})).toThrow(
      /^tileoverview-test validityBuffer must belong/
    );

    const shortView = continuous.graph.createDataView(props.input.storage.values.buffer, {
      format: 'float32',
      length: 14
    });
    expect(
      construct({input: {...props.input, storage: {kind: 'buffer', values: shortView}}})
    ).toThrow(/^tileoverview-test .*values must contain exactly one sample per pixel/);
  } finally {
    foreignBuffer.destroy();
    otherDevice.destroy();
    shortBuffer.destroy();
    wrongUsage.destroy();
    categorical.destroy();
    continuous.destroy();
    device.destroy();
  }
});

it('captures grid level, band storage, and its discriminator once', () => {
  const device = createNullWebGPUDevice();
  const fixture = createRasterExportInput(device, 'float32', new Float32Array(15));
  const {props} = fixture;
  let levelReads = 0;
  let storageReads = 0;
  let storageKindReads = 0;
  try {
    const storage: typeof props.input.storage = {
      values: props.input.storage.values,
      get kind(): 'buffer' {
        return (storageKindReads++ === 0 ? 'buffer' : 'texture') as 'buffer';
      }
    };
    const exporter = new GPURasterExportTiles({
      ...props,
      grid: {
        ...props.grid,
        get level() {
          return levelReads++ === 0 ? undefined : 1;
        }
      },
      input: {
        ...props.input,
        get storage() {
          if (storageReads++ !== 0) throw new Error('input storage read twice');
          return storage;
        }
      }
    });
    expect(levelReads).toBe(1);
    expect(storageReads).toBe(1);
    expect(storageKindReads).toBe(1);
    expect(exporter.levels.map(level => level.level)).toEqual([0, 1, 2, 3]);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('requires consistent concrete storage for values and validity on one graph handle', () => {
  const device = createNullWebGPUDevice();
  const fixture = createRasterExportInput(device, 'uint32', new Uint32Array(15));
  const usage = Buffer.STORAGE | Buffer.COPY_SRC;
  const sharedBuffer = device.createBuffer({byteLength: 128, usage});
  const unrelatedBuffer = device.createBuffer({byteLength: 128, usage});
  try {
    const handle = fixture.graph.importBuffer({id: 'shared', byteLength: 128, usage}, sharedBuffer);
    const props = {
      ...fixture.props,
      input: {
        ...fixture.props.input,
        storage: {
          kind: 'buffer' as const,
          values: fixture.graph.createDataView(handle, {
            format: 'uint32',
            length: 15,
            byteOffset: 4
          })
        },
        validity: fixture.graph.createDataView(handle, {
          format: 'uint32',
          length: 15,
          byteOffset: 64
        })
      },
      valuesBuffer: sharedBuffer,
      validityBuffer: sharedBuffer
    };
    expect(() => new GPURasterExportTiles(props)).not.toThrow();
    expect(() => new GPURasterExportTiles({...props, validityBuffer: unrelatedBuffer})).toThrow(
      /^tileoverview-test input.storage.values and input.validity on one graph buffer must use the same concrete buffer/
    );
  } finally {
    sharedBuffer.destroy();
    unrelatedBuffer.destroy();
    fixture.destroy();
    device.destroy();
  }
});

it('accepts a genuine foreign CommonJS buffer and still checks its lifetime', () => {
  const foreignCore: typeof import('@luma.gl/core/test-utils') = createRequire(import.meta.url)(
    '@luma.gl/core/test-utils'
  );
  const localDevice = createNullWebGPUDevice();
  const device = new foreignCore.NullDevice({});
  Object.defineProperty(device, 'type', {value: 'webgpu'});
  Object.defineProperty(device, 'limits', {value: localDevice.limits});
  const fixture = createRasterExportInput(device, 'uint32', new Uint32Array(15));
  try {
    expect(fixture.props.valuesBuffer).not.toBeInstanceOf(Buffer);
    expect(() => new GPURasterExportTiles(fixture.props)).not.toThrow();
    fixture.props.valuesBuffer.destroy();
    expect(() => new GPURasterExportTiles(fixture.props)).toThrow(
      /^tileoverview-test valuesBuffer must be a live Buffer with Buffer.COPY_SRC usage/
    );
  } finally {
    fixture.destroy();
    device.destroy();
    localDevice.destroy();
  }
});

it('preflights the largest source footprint and weighted-pass device limits', () => {
  const device = createNullWebGPUDevice();
  const fixture = createRasterExportInput(device, 'float32', new Float32Array(15));
  const limits = device.limits;
  try {
    Object.defineProperty(device, 'limits', {
      value: {...limits, maxStorageBuffersPerShaderStage: 7}
    });
    expect(() => new GPURasterExportTiles(fixture.props)).toThrow(
      /^tileoverview-test input and overview storage binding count must be at most 7/
    );
    Object.defineProperty(device, 'limits', {value: {...limits, maxStorageBufferBindingSize: 59}});
    expect(() => new GPURasterExportTiles(fixture.props)).toThrow(
      /^tileoverview-test planned source tile needs 60 bytes in one binding \(limit 59\)/
    );
    Object.defineProperty(device, 'limits', {value: {...limits, maxComputeWorkgroupSizeY: 7}});
    expect(() => new GPURasterExportTiles(fixture.props)).toThrow(
      /^tileoverview-test valuesBuffer.device must support 8 by 8 overview workgroups/
    );
  } finally {
    fixture.destroy();
    device.destroy();
  }
});
