// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {
  decodeRasterWindowFloatSum,
  decodeRasterWindowIntegerSum,
  GPURasterWindowReduction,
  RASTER_WINDOW_FLOAT_SUM_WORD_COUNT,
  type GPURasterWindowReductionProps
} from '../../../src/raster-analysis/windowed-execution/index';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {recordComputePipelines} from '../../utils/gpu-contributor-test-utils';

function makeFixture() {
  const context = createKernelAuditContext('window-reduction');
  const {view} = context;
  const props: GPURasterWindowReductionProps = {
    band: {
      id: 'input',
      format: 'uint32',
      storage: {kind: 'buffer', values: view('uint32', 12)},
      validity: view('uint32', 12)
    },
    availablePixelBounds: [-1, -2, 3, 1],
    corePixelBounds: [0, -1, 3, 1],
    histogramEdges: view('uint32', 3),
    inputComplete: view('uint32', 1),
    output: {
      sum: view('uint32', 4),
      extent: view('uint32', 2),
      histogram: view('uint32', 2),
      validCount: view('uint32', 1),
      status: {complete: view('uint32', 1)}
    }
  };
  return {context, props};
}

it('refuses malformed GPU bounds, band views and output ports before allocation', () => {
  const {context, props} = makeFixture();
  const {view, device} = context;
  try {
    const other = createKernelAuditContext('other');
    try {
      const cases: [Partial<GPURasterWindowReductionProps>, string][] = [
        [
          {availablePixelBounds: [] as never},
          'availablePixelBounds must contain four half-open edges'
        ],
        [
          {availablePixelBounds: [-1, -2, -1, 1]},
          'availablePixelBounds must be a nonempty half-open rectangle'
        ],
        [
          {corePixelBounds: [0, -1, 4, 1]},
          'corePixelBounds must be contained in availablePixelBounds'
        ],
        [
          {availablePixelBounds: [0, 0, 16_000_001, 1], corePixelBounds: [0, 0, 16_000_001, 1]},
          'corePixelBounds cell count must be an integer in [1, 16000000]'
        ],
        [
          {availablePixelBounds: [-1, -2, 2 ** 32, 1]},
          'availablePixelBounds cell count must be an integer in [1, 4294967295]'
        ],
        [{band: undefined}, 'band must supply buffer-backed raster data'],
        [
          {band: {...props.band, storage: {kind: 'texture'}} as never},
          'band must be a buffer-backed float32, sint32 or uint32 raster band'
        ],
        [{band: {...props.band, id: ''}}, 'band.id must be a nonempty string'],
        [
          {band: {...props.band, storage: {kind: 'buffer', values: view('float32', 12)}} as never},
          'band.storage.values must be packed, uint32-aligned uint32 GPU data'
        ],
        [{band: {...props.band, validity: view('uint32', 11)}}, 'band.validity must have 12 rows'],
        [
          {band: {...props.band, noDataValue: -1}},
          'band.noDataValue must be an integer in [0, 4294967295]'
        ],
        [
          {histogramEdges: view('sint32', 3)},
          'histogramEdges must be packed, uint32-aligned uint32 GPU data'
        ],
        [
          {histogramEdges: view('uint32', 258)},
          'histogramEdges length must be an integer in [2, 257]'
        ],
        [{inputComplete: view('uint32', 2)}, 'inputComplete must have 1 rows'],
        [{output: undefined}, 'output must supply caller-owned reduction views'],
        [
          {output: {...props.output, status: undefined as never}},
          'output.status must supply the complete view'
        ],
        [{output: {...props.output, sum: view('uint32', 1)}}, 'output.sum must have 4 rows'],
        [{output: {...props.output, extent: view('uint32', 1)}}, 'output.extent must have 2 rows'],
        [
          {output: {...props.output, histogram: view('uint32', 1)}},
          'output.histogram must have 2 rows'
        ],
        [
          {output: {...props.output, validCount: view('uint32', 2)}},
          'output.validCount must have 1 rows'
        ],
        [
          {output: {...props.output, status: {complete: other.view('uint32', 1)}}},
          'output.status.complete must belong to the same graph as band.storage.values'
        ],
        [
          {
            output: {
              ...props.output,
              histogram: props.output.extent as typeof props.output.histogram
            }
          },
          'output.extent chunk 0 and output.histogram chunk 0 logical byte ranges must not overlap'
        ],
        [
          {inputComplete: props.output.status.complete},
          'output.status.complete chunk 0 and inputComplete chunk 0 logical byte ranges must not overlap'
        ]
      ];
      const resourceCounts = getAuditResourceCounts(context);
      for (const [patch, message] of cases) {
        expect(
          () => new GPURasterWindowReduction({...props, ...patch} as GPURasterWindowReductionProps)
        ).toThrow(`raster-window-reduction ${message}`);
      }
      expect(getAuditResourceCounts(context)).toEqual(resourceCounts);
    } finally {
      other.device.destroy();
    }
  } finally {
    device.destroy();
  }
});

it('admits adjacent packed words through one writable handle and refuses duplicate imports', () => {
  const {context, props} = makeFixture();
  const {device, graph} = context;
  const descriptor = {byteLength: 8, usage: Buffer.STORAGE};
  const physical = device.createBuffer(descriptor);
  try {
    const first = graph.importBuffer({id: 'packed-result', ...descriptor}, physical);
    const second = graph.importBuffer({id: 'packed-result-alias', ...descriptor}, physical);
    const validCount = graph.createDataView(first, {format: 'uint32', length: 1});
    const completeLayout = {format: 'uint32', length: 1, byteOffset: 4} as const;
    const makeReduction = (handle: typeof first) =>
      new GPURasterWindowReduction({
        ...props,
        output: {
          ...props.output,
          validCount,
          status: {complete: graph.createDataView(handle, completeLayout)}
        }
      });
    const before = getAuditResourceCounts(context);
    expect(() => graph.add(makeReduction(second))).toThrow(
      'raster-window-reduction output.status.complete and output.validCount must use one graph handle for the same writable physical buffer'
    );
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(() => graph.add(makeReduction(first))).not.toThrow();
  } finally {
    physical.destroy();
    device.destroy();
  }
});

it('declares rebased extraction, all four byte planes and an upstream completion guard', () => {
  const {context, props} = makeFixture();
  try {
    const reducer = new GPURasterWindowReduction(props);
    // Replacing the caller's shape and edges cannot change the constructed contributor.
    props.corePixelBounds = [0, 0, 1, 1];
    props.histogramEdges = context.view('uint32', 2);
    const nodes = reducer.getCommandNodes(context.graph);
    const shader = recordComputePipelines(nodes);
    const extract = shader.find(entry => entry.id.endsWith('-extract-core'));
    const preparation = shader.find(entry => entry.id.endsWith('-prepare-core'));
    const edgeStage = shader.find(entry => entry.id.endsWith('-stage-edges'));
    const status = shader.find(entry => entry.id.endsWith('-publish-complete'));
    expect(extract?.source).toContain('const SOURCE_WIDTH: u32 = 4u');
    expect(extract?.source).toContain('const SOURCE_ORIGIN_X: u32 = 1u');
    expect(extract?.source).toContain('const SOURCE_ORIGIN_Y: u32 = 1u');
    expect(preparation?.source).toContain('coreValidity[coreValidityOffset + index] != 0u');
    expect(preparation?.source).toContain('(bits >> 24u) & 255u');
    expect(edgeStage?.source).toContain('upstream[upstreamOffset] == 1u');
    expect(status?.source).toContain('edgeComplete[edgeCompleteOffset]');
    expect(nodes.at(-1)?.dependsOn).toEqual(nodes.slice(0, -1).map(node => node.id));
    expect(
      nodes.filter(node => node.id.includes('sum-byte-') && node.id.endsWith('-finalize'))
    ).toHaveLength(4);
    expect(nodes.length).toBeLessThanOrEqual(reducer.estimatedCommandNodeCount);
  } finally {
    context.device.destroy();
  }
});

it('reconstructs exact signed float digit totals without rounding the window partial', () => {
  const pairs = new Int32Array(RASTER_WINDOW_FLOAT_SUM_WORD_COUNT);
  // In units of 2^-149, 1 contributes bit 149 and -2^-25 contributes bit 124.
  pairs[21] = 4;
  pairs[17] = -32;
  expect(decodeRasterWindowFloatSum(pairs)).toBe((1n << 149n) - (1n << 124n));
  pairs.fill(0);
  pairs[39] = 16; // The high digit holds bit 277 after adding two large terms.
  expect(decodeRasterWindowFloatSum(pairs)).toBe(1n << 277n);
});

it('reconstructs exact integer sums with carries and signed bias correction', () => {
  // The digit totals for 0xffffffff + 0x01010101 are [256, 256, 256, 256].
  expect(decodeRasterWindowIntegerSum(Uint32Array.of(256, 256, 256, 256), 2, 'uint32')).toBe(
    0x101010100n
  );
  // Biased encodings of -2^31 and 2^31-1 are 0 and 0xffffffff.
  expect(decodeRasterWindowIntegerSum(Uint32Array.of(255, 255, 255, 255), 2, 'sint32')).toBe(-1n);
});
