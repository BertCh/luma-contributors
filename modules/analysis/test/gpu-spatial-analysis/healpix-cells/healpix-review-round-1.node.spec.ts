// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {WgslReflect} from 'wgsl_reflect';
import {expect, it} from 'vitest';
import {
  createHealpixDGGSJSON,
  createHealpixDGGSJSONFromReadback
} from '../../../src/gpu-spatial-analysis/index';
import {GPUHealpixPointToCellOperation} from '../../../src/gpu-spatial-analysis/healpix-cells/gpu-healpix-point-to-cell-operation';
import {
  CPUHealpixPointToCellOperation,
  computeHealpixPointToCellOnCPU
} from '../../../src/gpu-spatial-analysis/healpix-cells/cpu-healpix-point-to-cell-operation';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  GPUHealpixCellAggregation,
  type GPUHealpixCellAggregationProps
} from '../../../src/gpu-spatial-analysis/healpix-cells/gpu-healpix-cell-aggregation';
import {HEALPIX_INDEX_WGSL} from '../../../src/gpu-spatial-analysis/healpix-cells/healpix-index-wgsl';

it('B3 refuses ambiguous property byte reads while preserving sparse numeric bytes', () => {
  const values = new Uint8Array(Uint32Array.of(513, 257).buffer);
  const props = {
    order: 1,
    properties: {count: {values}},
    output: {cells: Uint32Array.of(1, 0, 2, 0), status: {count: 2, requiredCount: 2, overflow: 0}}
  };
  expect(() => createHealpixDGGSJSONFromReadback(props)).toThrow(
    /property count.*Uint8Array.*decoded/
  );
  expect(
    createHealpixDGGSJSONFromReadback({
      ...props,
      properties: {count: {values: Uint32Array.of(513, 257)}}
    }).values['count'][0].data
  ).toEqual([null, 513, 257, null]);
  // Explicit sparse values keep numeric array semantics: these are values 1 and 2, not uint32 bytes.
  expect(
    createHealpixDGGSJSON({order: 1, cells: [1n, 2n], properties: {count: {values}}}).values[
      'count'
    ][0].data
  ).toEqual([null, 1, 2, null]);
});

it('earlier fix: HEALPix named forms reject supplied empty mask and validity names', () => {
  const props = {
    order: 1,
    positions: 'positions',
    rowCount: 1,
    output: {cells: 'cells', validity: 'validity'}
  };
  for (const Operation of [GPUHealpixPointToCellOperation, CPUHealpixPointToCellOperation]) {
    expect(() => new Operation({...props, mask: ''})).toThrow(/mask.*non-empty/);
    expect(() => new Operation({...props, output: {cells: 'cells', validity: ''}})).toThrow(
      /validity.*non-empty/
    );
  }
});

it('earlier fix: HEALPix keeps the west side when reciprocal turn division rounds upward', () => {
  // Both angles are exactly 360*4 apart. At order 11: face 4, x=1023, y=1024,
  // interleaved path 2446677; 4*4^11 + path = 19223893.
  expect(
    computeHealpixPointToCellOnCPU(Float32Array.of(1799.9998779296875, 0, 359.9998779296875, 0), {
      order: 11
    }).cells
  ).toEqual(Uint32Array.of(19223893, 0, 19223893, 0));
  const wrapped = Math.fround(
    1799.9998779296875 -
      Math.fround(360 * Math.floor(Math.fround(1799.9998779296875 * Math.fround(1 / 360))))
  );
  expect(wrapped).toBe(-0.0001220703125);
  // Check the shader repairs a negative residual by its sign bits before turn division.
  const body = HEALPIX_INDEX_WGSL.slice(
    HEALPIX_INDEX_WGSL.indexOf('let reduced = cellIndexHealpixReduceDegrees')
  );
  expect(body.slice(0, body.indexOf('var tt'))).toMatch(/bitcast<u32>\(wrapped\)/);
  expect(() => new WgslReflect(HEALPIX_INDEX_WGSL)).not.toThrow();
});

it('validates writable HEALPix status keys and captures the accepted scalar once', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const count = createTransientView(graph, 'count', 'uint32', 1);
    const overflow = createTransientView(graph, 'overflow', 'uint32', 1);
    const complete = createTransientView(graph, 'complete', 'uint32', 1);
    const twoRows = createTransientView(graph, 'two-rows', 'uint32', 2);
    let reads = 0;
    const status = {
      count,
      label: 'trial',
      get overflow() {
        return ++reads === 1 ? overflow : twoRows;
      }
    };
    Object.defineProperty(status, 'complete', {value: complete, configurable: true});
    const props = {
      id: 'healpix-status',
      order: 1,
      cells: createTransientView(graph, 'cells', 'uint32x2', 2),
      cellCapacity: 1,
      output: {
        cells: createTransientView(graph, 'output-cells', 'uint32x2', 1),
        rowCount: createTransientView(graph, 'output-counts', 'uint32', 1),
        status
      }
    };
    expect(() => new GPUHealpixCellAggregation(props)).toThrow(
      /^healpix-status output.status.complete has no writer/
    );
    expect(reads).toBe(0);
    Reflect.deleteProperty(status, 'complete');
    let unsupportedReads = 0;
    Object.defineProperty(status, 'complete', {
      configurable: true,
      get() {
        unsupportedReads++;
        return undefined;
      }
    });
    // Lead rule of 2026-12-02 (round 5): an unsupported accessor is ignored without being read, as at
    // bed78b077 (roadmap row "Accessor-mutating callers").
    expect(() => new GPUHealpixCellAggregation(props)).not.toThrow();
    expect(unsupportedReads).toBe(0);
    // That accepted construction consumed the first `overflow` read; restart the getter sequence.
    reads = 0;
    Reflect.deleteProperty(status, 'complete');
    Object.defineProperty(Object.prototype, 'complete', {
      configurable: true,
      enumerable: true,
      writable: true,
      value: complete
    });
    let rejection: unknown;
    try {
      new GPUHealpixCellAggregation(props);
    } catch (error) {
      rejection = error;
    } finally {
      Reflect.deleteProperty(Object.prototype, 'complete');
    }
    expect(rejection).toMatchObject({
      message: expect.stringMatching(/^healpix-status output.status.complete has no writer/)
    });
    const aggregation = new GPUHealpixCellAggregation(props);
    expect(aggregation.props.output.status.overflow).toBe(overflow);
    expect(
      aggregation
        .getCommandNodes(graph)
        .some(node =>
          node.resources?.some(resource => 'buffer' in resource && resource.buffer === overflow)
        )
    ).toBe(true);
    expect(reads).toBe(1);
  } finally {
    device.destroy();
  }
});

it('rejects retired HEALPix columns by presence before reading output fields', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props = {
      id: 'healpix-columns',
      order: 1,
      cells: createTransientView(graph, 'input-cells', 'uint32x2', 1),
      cellCapacity: 1,
      output: {
        cells: createTransientView(graph, 'cells', 'uint32x2', 1),
        rowCount: createTransientView(graph, 'row-count', 'uint32', 1),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1)
        }
      }
    };
    for (const [legacy, current] of [
      ['counts', 'rowCount'],
      ['sums', 'sum'],
      ['minimums', 'minimum'],
      ['maximums', 'maximum']
    ]) {
      let reads = 0;
      const prototype = Object.defineProperty({}, legacy, {
        get() {
          reads++;
          return undefined;
        }
      });
      for (const output of [
        {...props.output, [legacy]: props.output.rowCount},
        {...props.output, [legacy]: undefined},
        Object.assign(Object.create(prototype), props.output)
      ]) {
        expect(() => new GPUHealpixCellAggregation({...props, output})).toThrow(
          `healpix-columns output.${legacy} was renamed to output.${current}`
        );
      }
      expect(reads).toBe(0);
    }
    expect(() => new GPUHealpixCellAggregation(props).getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('requires the HEALPix count and overflow and exactly one row per scalar', () => {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  try {
    const props: GPUHealpixCellAggregationProps = {
      id: 'healpix-scalars',
      order: 1,
      cells: createTransientView(graph, 'input-cells', 'uint32x2', 1),
      cellCapacity: 1,
      output: {
        cells: createTransientView(graph, 'cells', 'uint32x2', 1),
        rowCount: createTransientView(graph, 'row-count', 'uint32', 1),
        status: {
          count: createTransientView(graph, 'count', 'uint32', 1),
          overflow: createTransientView(graph, 'overflow', 'uint32', 1),
          requiredCount: createTransientView(graph, 'required-count', 'uint32', 1),
          invalidCount: createTransientView(graph, 'invalid-count', 'uint32', 1)
        }
      }
    };
    function construct(status: unknown) {
      return new GPUHealpixCellAggregation({
        ...props,
        output: {...props.output, status: status as typeof props.output.status}
      });
    }
    expect(() => construct(undefined)).toThrow('healpix-scalars output.status.count is required');
    for (const name of ['count', 'overflow'] as const) {
      const status = {...props.output.status};
      Reflect.deleteProperty(status, name);
      expect(() => construct(status)).toThrow(`healpix-scalars output.status.${name} is required`);
    }
    const oversized = createTransientView(graph, 'oversized', 'uint32', 2);
    for (const name of Object.keys(props.output.status)) {
      expect(() => construct({...props.output.status, [name]: oversized})).toThrow(
        `healpix-scalars output.status.${name} must hold exactly one row`
      );
    }
    expect(() => construct(props.output.status).getCommandNodes(graph)).not.toThrow();
  } finally {
    device.destroy();
  }
});
