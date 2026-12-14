// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Texture} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURepresentationErrorReport,
  type GPURepresentationErrorReportProps
} from '../../../src/raster-analysis/representation-error/gpu-representation-error-report';
import {
  GPURepresentationErrorReportOperation,
  type RepresentationErrorReportOperationProps
} from '../../../src/raster-analysis/representation-error/gpu-representation-error-report-operation';
import {REPRESENTATION_ERROR_EXACT_WGSL} from '../../../src/raster-analysis/representation-error/representation-error-exact-wgsl';
import {REPRESENTATION_ERROR_PARTIAL_WORD_COUNT} from '../../../src/raster-analysis/representation-error/representation-error-kernels';
import {getGPURepresentationErrorReportParameterValues} from '../../../src/raster-analysis/representation-error/representation-error-parameters';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount,
  getWorkgroupMemoryBytes
} from '../../utils/gpu-contributor-test-utils';
import {
  computeRepresentationErrorOracle,
  createMaskedErrorFixture
} from './representation-error-oracle';

function createProps(
  graph: GPUCommandGraph,
  width = 5,
  height = 3,
  tileSize = 2
): GPURepresentationErrorReportProps {
  const cellCount = width * height;
  const tileCount = Math.ceil(width / tileSize) * Math.ceil(height / tileSize);
  const table = (name: string, length: number) => ({
    metrics: createTransientView(graph, `${name}-metrics`, 'float32x4', length),
    counts: createTransientView(graph, `${name}-counts`, 'uint32x4', length),
    diagnostics: createTransientView(graph, `${name}-diagnostics`, 'uint32x4', length)
  });
  const band = (name: string) => ({
    id: name,
    format: 'float32' as const,
    storage: {
      kind: 'buffer' as const,
      values: createTransientView(graph, name, 'float32', cellCount)
    },
    validity: createTransientView(graph, `${name}-mask`, 'uint32', cellCount)
  });
  return {
    grid: makeGPURasterMetadata({width, height}),
    tileSize,
    reference: band('reference'),
    reconstructed: band('reconstructed'),
    parameters: createTransientView(graph, 'parameters', 'float32', 2),
    output: {
      tiles: table('tiles', tileCount),
      global: table('global', 1),
      status: {
        validity: createTransientView(graph, 'global-validity', 'uint32', 1),
        complete: createTransientView(graph, 'global-complete', 'uint32', 1),
        invalidCount: createTransientView(graph, 'global-invalid-count', 'uint32', 1)
      }
    }
  };
}

it('keeps the four nodata categories, strict threshold and cell-weighted bias/RMSE distinct', () => {
  const result = computeRepresentationErrorOracle(createMaskedErrorFixture());
  expect(result.tiles.map(tile => tile.counts)).toEqual([
    [3, 0, 0, 1],
    [2, 1, 1, 0],
    [0, 1, 1, 0],
    [2, 0, 0, 0],
    [2, 0, 0, 0],
    [1, 0, 0, 0]
  ]);
  expect(result.tiles[0].metrics).toEqual([
    2,
    Math.sqrt(4 / 3),
    20 * Math.log10(20 / Math.sqrt(4 / 3)),
    Math.fround(-2 / 3)
  ]);
  expect(result.tiles[0].diagnostics).toEqual([0, 0, 1, 0]);
  expect(result.tiles[1].diagnostics).toEqual([2, 0, 1, 0]);
  expect(result.tiles[2].metrics).toEqual([NaN, NaN, NaN, NaN]);
  expect(result.tiles[2].diagnostics).toEqual([0, 0, 0, 0]);
  expect(result.tiles[5].metrics).toEqual([0, 0, Infinity, 0]);
  expect(result.tiles[5].diagnostics).toEqual([0, 1, 1, 0]);
  expect(result.global.counts).toEqual([10, 2, 2, 1]);
  expect(result.global.metrics).toEqual([
    4,
    Math.sqrt(3.1),
    20 * Math.log10(20 / Math.sqrt(3.1)),
    Math.fround(0.1)
  ]);
  expect(result.global.diagnostics).toEqual([2, 0, 1, 0]);
  expect(result.status).toEqual({validity: 1, complete: 1, invalidCount: 5});
});

it('computes known constant signed offsets, exact agreement and all-nodata outcomes', () => {
  const reference = new Float32Array([-7, 2, 20]);
  const input = {
    width: 3,
    height: 1,
    tileSize: 2,
    tolerance: 4,
    dataRange: 40,
    reference,
    reconstructed: new Float32Array([-11, -2, 16])
  };
  const offset = computeRepresentationErrorOracle(input).global;
  expect(offset.metrics).toEqual([4, 4, 20, -4]);
  expect(offset.diagnostics).toEqual([0, 0, 1, 0]);
  const exact = computeRepresentationErrorOracle({...input, reconstructed: reference});
  expect(exact.global.metrics).toEqual([0, 0, Infinity, 0]);
  expect(exact.global.diagnostics).toEqual([0, 1, 1, 0]);
  const missing = computeRepresentationErrorOracle({
    ...input,
    referenceValidity: new Uint32Array(3),
    reconstructedValidity: new Uint32Array(3)
  });
  expect(missing.global.counts).toEqual([0, 3, 0, 0]);
  expect(missing.global.metrics).toEqual([NaN, NaN, NaN, NaN]);
  expect(missing.status).toEqual({validity: 0, complete: 1, invalidCount: 3});
});

it('classifies extreme paired errors without treating them as nodata or exact agreement', () => {
  const maximumFloat32 = Math.fround(3.4028234663852886e38);
  const result = computeRepresentationErrorOracle({
    width: 3,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: 10,
    reference: new Float32Array([-maximumFloat32, 2 ** -126, 0]),
    reconstructed: new Float32Array([maximumFloat32, 2 ** -126 + 2 ** -149, -0])
  });
  expect(result.global.counts).toEqual([3, 0, 0, 0]);
  expect(result.global.diagnostics).toEqual([2, 0, 0, 2]);
  expect(result.global.metrics).toEqual([NaN, NaN, NaN, NaN]);
  expect(result.tiles[2].metrics).toEqual([0, 0, Infinity, 0]);
  expect(result.status).toEqual({validity: 0, complete: 0, invalidCount: 2});
});

it('packs settings in float32 order and leaves unused target words alone', () => {
  const target = new Float32Array([5, 5, 5]);
  expect(
    getGPURepresentationErrorReportParameterValues({tolerance: 0.1, dataRange: 8}, target)
  ).toBe(target);
  expect(Array.from(target)).toEqual([Math.fround(0.1), 8, 5]);
  expect(Array.from(getGPURepresentationErrorReportParameterValues({dataRange: 12}))).toEqual([
    0, 12
  ]);
  expect(() =>
    getGPURepresentationErrorReportParameterValues({dataRange: 12}, new Float32Array(1))
  ).toThrow(/^representation-error-report target must hold at least 2 float32 words/);
  for (const tolerance of [-1, NaN, Infinity, 1e40]) {
    expect(() =>
      getGPURepresentationErrorReportParameterValues({tolerance, dataRange: 12})
    ).toThrow(/^representation-error-report tolerance must be a finite number in/);
  }
  expect(() =>
    getGPURepresentationErrorReportParameterValues({tolerance: 1e-40, dataRange: 12})
  ).toThrow(/^representation-error-report tolerance must encode as zero or a normal float32/);
  for (const dataRange of [0, 1e-40, -1, NaN, Infinity, 1e40]) {
    expect(() => getGPURepresentationErrorReportParameterValues({dataRange})).toThrow(
      /^representation-error-report dataRange must be a finite number in/
    );
  }
});

it('refuses unsupported tile sizes, grid shapes and named tile-count overflow', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  for (const tileSize of [0, 65, 1.5, Infinity]) {
    expect(() => new GPURepresentationErrorReport({...props, tileSize})).toThrow(
      /^representation-error-report tileSize must be an integer in \[1, 64\]/
    );
  }
  expect(
    () => new GPURepresentationErrorReport({...props, grid: {...props.grid, width: 0}})
  ).toThrow(/^representation-error-report grid dimensions must be positive integers/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        grid: {...props.grid, affine: [1, 0, 0, 0, NaN, 0]}
      })
  ).toThrow(/^representation-error-report grid affine must be six finite values/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        grid: {...props.grid, width: 67108864, height: 1},
        tileSize: 1
      })
  ).toThrow(/^representation-error-report tileCount must be at most 67108863/);
});

it('checks both packed sample and validity layouts and enforces caller-owned output formats', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const badValues = createTransientView(graph, 'wrong-sample-format', 'uint32', 15);
  const badLength = createTransientView(graph, 'wrong-sample-length', 'float32', 16);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        reference: {
          ...props.reference,
          format: 'float32',
          storage: {kind: 'buffer', values: badValues as unknown as GraphDataView<'float32'>}
        }
      })
  ).toThrow(
    /^representation-error-report reference.storage.values must be packed, uint32-aligned float32/
  );
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        reconstructed: {
          ...props.reconstructed,
          format: 'float32',
          storage: {kind: 'buffer', values: badLength}
        }
      })
  ).toThrow(/^representation-error-report reconstructed.storage.values must have 15 rows/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        reconstructed: {
          ...props.reconstructed,
          validity: badLength as unknown as GraphDataView<'uint32'>
        }
      })
  ).toThrow(
    /^representation-error-report reconstructed.validity must be packed, uint32-aligned uint32/
  );
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        reference: {...props.reference, scale: Infinity}
      })
  ).toThrow(/^representation-error-report reference.scale must be a finite number in/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        parameters: createTransientView(graph, 'short-parameters', 'float32', 1)
      })
  ).toThrow(/^representation-error-report parameters must have 2 rows/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {
          ...props.output,
          tiles: {...props.output.tiles, metrics: props.output.global.metrics}
        }
      })
  ).toThrow(/^representation-error-report output.tiles.metrics must have 6 rows/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {
          ...props.output,
          global: {
            ...props.output.global,
            metrics: props.output.global.counts as unknown as GraphDataView<'float32x4'>
          }
        }
      })
  ).toThrow(/^representation-error-report output.global.metrics must be packed/);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: badValues}}
      })
  ).toThrow(/^representation-error-report output.status.complete must have 1 rows/);
  const statusWithExtra = {...props.output.status, overflow: props.output.status.complete};
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {...props.output, status: statusWithExtra}
      })
  ).toThrow(/^representation-error-report output.status.overflow is unsupported/);
});

it('refuses aliases between outputs or between inputs and outputs and rejects foreign graphs', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, complete: props.output.status.validity}
        }
      })
  ).toThrow(
    /^representation-error-report .*output.status.*aligned binding byte ranges must not overlap/
  );
  const input = props.reference.validity!;
  const alias = graph.createDataView(input.buffer, {format: 'uint32', length: 1});
  expect(
    () =>
      new GPURepresentationErrorReport({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: alias}}
      })
  ).toThrow(
    /^representation-error-report outputs must not share buffers with inputs: output.status.complete conflicts with reference.validity/
  );
  expect(() =>
    new GPURepresentationErrorReport(props).getCommandNodes(new GPUCommandGraph(graph.device))
  ).toThrow(/^representation-error-report views must belong to the target graph/);
});

it('preflights dispatch and scratch before declaring the bounded, fixed-stride kernels', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const contributor = new GPURepresentationErrorReport(createProps(graph, 65, 3, 1));
  const dispatchLimit = device.limits.maxComputeWorkgroupsPerDimension;
  device.limits.maxComputeWorkgroupsPerDimension = 5;
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^representation-error-report requires 195 workgroups, exceeding the 3D dispatch limit \(maxComputeWorkgroupsPerDimension 5\)/
  );
  device.limits.maxComputeWorkgroupsPerDimension = dispatchLimit;
  const byteLimit = device.limits.maxStorageBufferBindingSize;
  device.limits.maxStorageBufferBindingSize = 5000;
  expect(() => contributor.getCommandNodes(graph)).toThrow(
    /^representation-error-report .*tile partials/
  );
  device.limits.maxStorageBufferBindingSize = byteLimit;
  const nodes = contributor.getCommandNodes(graph);
  const kernels = getGPUCommandNodeKernelSources(nodes);
  expect(nodes.map(node => node.id)).toEqual([
    'representation-error-report-tile-partials',
    'representation-error-report-publish-tiles',
    'representation-error-report-merge-0',
    'representation-error-report-merge-1',
    'representation-error-report-publish-global'
  ]);
  expect(nodes.length).toBe(contributor.estimatedCommandNodeCount);
  for (const kernel of kernels) {
    expect(new WgslReflect(kernel.source).entry.compute.map(entry => entry.name)).toEqual(['main']);
    expect(getStorageBindingCount(kernel.source)).toBeLessThanOrEqual(8);
    expect(getWorkgroupMemoryBytes(kernel)).toBeLessThanOrEqual(64 * 26 * 4);
    expect(kernel.source).not.toMatch(/\batomic\w*\b/);
  }
  expect(kernels[0].constants).toMatchObject({
    WIDTH: 65,
    HEIGHT: 3,
    TILE_SIZE: 1,
    INVOCATION_COUNT: 195 * 64
  });
  expect(kernels[0].source).toContain('workgroupPartials[lane + stride]');
  expect(kernels[2].constants).toMatchObject({INPUT_COUNT: 195, INVOCATION_COUNT: 4 * 64});
  expect(kernels[3].constants).toMatchObject({INPUT_COUNT: 4, INVOCATION_COUNT: 64});
  expect(kernels[4].source).toContain('0x7f800000u');
});

it('captures grid shape and nested band and output port identities', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const initialValidity = props.reference.validity;
  const initialMetrics = props.output.tiles.metrics;
  let reads = 0;
  Object.defineProperty(props.reference, 'validity', {
    get() {
      reads++;
      return reads === 1 ? initialValidity : undefined;
    }
  });
  const contributor = new GPURepresentationErrorReport(props);
  props.grid.width = 300;
  props.tileSize = 64;
  props.output.tiles.metrics = props.output.global.metrics;
  const nodes = contributor.getCommandNodes(graph);
  expect(reads).toBe(1);
  expect(contributor.tileCount).toBe(6);
  expect(getGPUCommandNodeKernelSources(nodes)[0].constants).toMatchObject({
    WIDTH: 5,
    TILE_SIZE: 2
  });
  expect(nodes[0].resources).toContainEqual({buffer: initialValidity, usage: 'storage-read'});
  expect(nodes[1].resources).toContainEqual({buffer: initialMetrics, usage: 'storage-read-write'});
});

it('calibrates native buffers in the paired kernel without adding conversion passes', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  const contributor = new GPURepresentationErrorReport({
    ...props,
    reference: {...props.reference, scale: 0.5, offset: -2}
  });
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes[0].id).toBe('representation-error-report-tile-partials');
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(getGPUCommandNodeKernelSources(nodes)[0].source).toContain(
    'calibrateExactSample(sample, 1056964608u, 3221225472u)'
  );
});

it.each([
  'reference',
  'reconstructed'
] as const)('rejects unsampleable %s before declaration and allows a same-graph retry', name => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const props = createProps(graph);
  function createTextureBand(id: string, usage: number) {
    const texture = graph.createTransientTexture({
      id,
      format: 'r32float',
      width: props.grid.width,
      height: props.grid.height,
      usage
    });
    return {
      id,
      format: 'float32' as const,
      storage: {
        kind: 'texture' as const,
        view: graph.createTextureView(texture, {mipLevelCount: 1})
      }
    };
  }
  const bad = createTextureBand('copy-only-texture', Texture.COPY_DST);
  expect(() => graph.add(new GPURepresentationErrorReport({...props, [name]: bad}))).toThrow(
    `representation-error-report ${name} input.storage.view.texture.usage must include Texture.SAMPLE`
  );
  const good = createTextureBand('sampleable-texture', Texture.SAMPLE);
  const contributor = new GPURepresentationErrorReport({...props, [name]: good});
  expect(contributor.estimatedCommandNodeCount).toBe(5);
  expect(() => graph.add(contributor)).not.toThrow();
});

function createOperationProps(): RepresentationErrorReportOperationProps {
  const band = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: id}
  });
  return {
    grid: makeGPURasterMetadata({width: 5, height: 3}),
    tileSize: 2,
    reference: band('reference'),
    reconstructed: band('reconstructed'),
    parameters: 'parameters',
    output: {
      tiles: {metrics: 'tile-metrics', counts: 'tile-counts', diagnostics: 'tile-diagnostics'},
      global: {
        metrics: 'global-metrics',
        counts: 'global-counts',
        diagnostics: 'global-diagnostics'
      },
      status: {
        validity: 'global-validity',
        complete: 'global-complete',
        invalidCount: 'global-invalid-count'
      }
    }
  };
}

it('declares packed operation rows and rejects duplicate or missing graph output names', () => {
  const props = createOperationProps();
  const operation = new GPURepresentationErrorReportOperation(props);
  expect(operation.outputs['tileMetrics']).toEqual({
    value: 'tile-metrics',
    format: 'float32x4',
    length: 6
  });
  expect(operation.outputs['globalCounts']).toEqual({
    value: 'global-counts',
    format: 'uint32x4',
    length: 1
  });
  expect(
    () =>
      new GPURepresentationErrorReportOperation({
        ...props,
        output: {
          ...props.output,
          global: {...props.output.global, metrics: props.output.tiles.metrics}
        }
      })
  ).toThrow(/^representation-error-report outputs.globalMetrics must name a graph value/);
  expect(
    () =>
      new GPURepresentationErrorReportOperation({
        ...props,
        output: {...props.output, status: {...props.output.status, complete: ''}}
      })
  ).toThrow(
    /^representation-error-report outputs.complete.value must be a non-empty graph value name/
  );
});

it('rejects invalid static metadata in either constructor before resolving operation views', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const report = createProps(graph);
  const operation = createOperationProps();
  const uintValues = createTransientView(graph, 'uint-reference', 'uint32', 15);
  const reference = {
    ...report.reference,
    format: 'uint32' as const,
    storage: {kind: 'buffer' as const, values: uintValues}
  };
  const operationReference = {...operation.reference, format: 'uint32' as const};
  const invalidMetadata = [
    [{format: 'uint16' as 'uint32'}, /reference\.format must be float32, uint32 or sint32/],
    [{noDataValue: -1}, /reference\.noDataValue must be an integer in \[0, 4294967295\]/],
    [{scale: Infinity}, /reference\.scale must be a finite number in/],
    [{offset: 2 ** 128}, /reference\.offset must be a finite number in/]
  ] as const;
  for (const [metadata, expected] of invalidMetadata) {
    expect(
      () => new GPURepresentationErrorReport({...report, reference: {...reference, ...metadata}})
    ).toThrow(expected);
    expect(
      () =>
        new GPURepresentationErrorReportOperation({
          ...operation,
          reference: {...operationReference, ...metadata}
        })
    ).toThrow(expected);
  }
  expect(
    () =>
      new GPURepresentationErrorReportOperation({
        ...operation,
        reconstructed: {...operation.reconstructed, scale: Infinity}
      })
  ).toThrow(/reconstructed\.scale must be a finite number in/);
});

function unsupportedStatusMaps<Status extends object>(status: Status, overflow: unknown): Status[] {
  function addUnsupportedGetter(target: object) {
    Object.defineProperty(target, 'overflow', {
      get() {
        throw new Error('unsupported getter was evaluated');
      }
    });
    return target;
  }
  return [
    {...status, overflow},
    Object.assign(addUnsupportedGetter({}), status) as Status,
    Object.assign(Object.create(addUnsupportedGetter({})), status) as Status
  ];
}

it('rejects plain, non-enumerable and inherited unsupported status fields in both constructors', () => {
  const props = createProps(new GPUCommandGraph(createNullWebGPUDevice()));
  const operation = createOperationProps();
  const expected = /^representation-error-report output.status.overflow is unsupported/;
  for (const status of unsupportedStatusMaps(props.output.status, props.output.status.complete)) {
    expect(
      () =>
        new GPURepresentationErrorReport({
          ...props,
          output: {...props.output, status}
        })
    ).toThrow(expected);
  }
  for (const status of unsupportedStatusMaps(operation.output.status, 'overflow')) {
    expect(
      () =>
        new GPURepresentationErrorReportOperation({
          ...operation,
          output: {...operation.output, status}
        })
    ).toThrow(expected);
  }
});

it('refuses malformed affine, overview level and overview origin in both constructors', () => {
  const props = createProps(new GPUCommandGraph(createNullWebGPUDevice()));
  const operation = createOperationProps();
  const invalidGrids = [
    [
      {affine: [0, 0, 0, 0, 0, 0] as const},
      /^representation-error-report grid.affine must be invertible/
    ],
    [{level: -1}, /^representation-error-report grid.level must be an integer in \[0,/],
    [
      {levelZeroOrigin: [2] as unknown as readonly [number, number]},
      /^representation-error-report grid.levelZeroOrigin must contain two finite coordinates/
    ]
  ] as const;
  for (const [grid, expected] of invalidGrids) {
    expect(
      () => new GPURepresentationErrorReport({...props, grid: {...props.grid, ...grid}})
    ).toThrow(expected);
    expect(
      () =>
        new GPURepresentationErrorReportOperation({
          ...operation,
          grid: {...operation.grid, ...grid}
        })
    ).toThrow(expected);
  }
});

it('gives the exact oracle independent native precision, threshold, and cancellation coverage', () => {
  const base = {width: 1, height: 1, tileSize: 1, tolerance: 0, dataRange: 1};
  const adjacent = computeRepresentationErrorOracle({
    ...base,
    reference: Uint32Array.of(16777216),
    reconstructed: Uint32Array.of(16777217)
  });
  expect(adjacent.global.metrics).toEqual([1, 1, 0, 1]);
  const threshold = computeRepresentationErrorOracle({
    ...base,
    width: 2,
    tolerance: 1,
    reference: Float32Array.of(-(2 ** -25), 0),
    reconstructed: Float32Array.of(1, 1)
  });
  expect(threshold.tiles.map(tile => tile.diagnostics[0])).toEqual([1, 0]);
  const cancelled = computeRepresentationErrorOracle({
    ...base,
    width: 2,
    height: 2,
    tileSize: 2,
    reference: new Float32Array(4),
    reconstructed: Float32Array.of(2 ** 80, 1, 0, -(2 ** 80))
  });
  expect(cancelled.tiles[0].metrics[3]).toBe(0.25);
  expect(cancelled.global.metrics[3]).toBe(0.25);
});

it('rounds exact mean bias at a float32 midpoint even when division leaves a remainder', () => {
  const input = {
    width: 3,
    height: 1,
    tileSize: 1,
    tolerance: 0,
    dataRange: 1,
    reference: Float32Array.of(-(2 ** -149), 0, 2 ** -149),
    referenceCalibration: {scale: 2 ** -149},
    reconstructed: Float32Array.of(1, 1, 1),
    reconstructedCalibration: {offset: 2 ** -24}
  };
  const balanced = computeRepresentationErrorOracle(input);
  expect(balanced.tiles.map(tile => tile.meanBiasWord)).toEqual([
    0x3f800001, 0x3f800000, 0x3f800000
  ]);
  expect(balanced.global.meanBiasWord).toBe(0x3f800000);
  const above = computeRepresentationErrorOracle({
    ...input,
    reference: Float32Array.of(-(2 ** -149), 0, 0)
  });
  expect(above.global.meanBiasWord).toBe(0x3f800001);
});

it('publishes signed PSNR on both sides of a large power of two', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const nodes = new GPURepresentationErrorReport(createProps(graph, 1, 1, 1)).getCommandNodes(
    graph
  );
  const [, publication] = getGPUCommandNodeKernelSources(nodes);
  const partial = new Uint32Array(REPRESENTATION_ERROR_PARTIAL_WORD_COUNT);
  const partialFloats = new Float32Array(partial.buffer);
  const error = 2 ** 100;
  partialFloats.set([error, 1]);
  partial[2] = 1; // One valid pair.
  const metrics = new Uint32Array(4);
  const metricValues = new Float32Array(metrics.buffer);
  // The interpreter does not support WGSL phony assignments.
  const shader = new WgslParser().parse(publication.source.replaceAll(/^ *\x5f = .*;$/gm, ''));
  for (const difference of [-(2 ** -19), 2 ** -19]) {
    const dataRange = error * (1 + difference);
    new WgslExec(shader).dispatchWorkgroups(
      'main',
      1,
      {
        0: {
          0: partial,
          1: Float32Array.of(0, dataRange),
          2: metrics,
          3: new Uint32Array(4),
          4: new Uint32Array(4)
        }
      },
      {constants: publication.constants}
    );
    expect(Math.sign(metricValues[2])).toBe(Math.sign(difference));
    expect(metricValues[2]).toBeCloseTo(20 * Math.log10(1 + difference), 9);
  }
});

it('interprets the exact WGSL word arithmetic for cancellation, division and subnormal output', () => {
  const shader = /* wgsl */ `
  ${REPRESENTATION_ERROR_EXACT_WGSL}
  @group(0) @binding(0) var<storage, read_write> results: array<u32>;

  @compute @workgroup_size(1)
  fn main() {
    let one = placeExactSample(decodeFloatSample(0x3f800000u));
    let large = placeExactSample(decodeFloatSample(0x67800000u));
    let cancelled = addExactWords(addExactWords(large, one), negateExactWords(large));
    results[0] = encodeExactMean(cancelled, 4u);
    results[1] = encodeExactMean(cancelled, 65536u);
    let minimumNormal = placeExactSample(decodeFloatSample(0x00800000u));
    let maximumSubnormal = placeExactSample(decodeFloatSample(0x007fffffu));
    let boundary = addExactWords(minimumNormal, negateExactWords(maximumSubnormal));
    results[2] = roundExactMagnitude(boundary, findHighestExactBit(boundary), false);
    results[3] = encodeExactMean(minimumNormal, 4u);
    results[4] = encodeScaledRootMeanSquare(bitcast<f32>(0x00800000u), 0.25);
    let reference = placeExactSample(decodeIntegerSample(16777216u, 0u));
    let reconstructed = placeExactSample(decodeIntegerSample(16777217u, 0u));
    let difference = addExactWords(reconstructed, negateExactWords(reference));
    results[5] = encodeExactMean(difference, 1u);

    let calibratedReference = calibrateExactSample(
      decodeIntegerSample(0xfeffffffu, 1u), 0x3f000000u, 0x67800000u
    );
    let calibratedReconstruction = calibrateExactSample(
      decodeIntegerSample(0xff000000u, 1u), 0x3f000000u, 0x67800000u
    );
    let calibratedDifference = addExactWords(
      calibratedReconstruction, negateExactWords(calibratedReference)
    );
    results[6] = encodeExactMean(calibratedDifference, 1u);

    let overOne = addExactWords(one, placeExactSample(decodeFloatSample(0x33000000u)));
    results[7] = roundExactMagnitude(overOne, findHighestExactBit(overOne), false);
    results[8] = u32(exactMagnitudeIsAbove(overOne, one));
    results[9] = u32(exactMagnitudeIsAbove(one, one));

    let maximum = decodeFloatSample(0x7f7fffffu);
    let aboveMaximum = calibrateExactSample(maximum, 0x3f800000u, 0x3f800000u);
    results[10] = u32(calibratedSampleFits(aboveMaximum));
    results[11] = encodeExactMean(
      addExactWords(placeExactSample(maximum), negateExactWords(aboveMaximum)), 1u
    );
  }
  `;
  const words = new Uint32Array(12);
  new WgslExec(new WgslParser().parse(shader)).dispatchWorkgroups('main', [1, 1, 1], {
    0: {0: words}
  });
  expect(Array.from(words)).toEqual([
    0x3e800000, 0x37800000, 1, 0x00200000, 0x00400000, 0x3f800000, 0x3f000000, 0x3f800000, 1, 0, 1,
    0xbf800000
  ]);
});
