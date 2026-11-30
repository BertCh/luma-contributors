// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readFileSync} from 'node:fs';
import {
  GPUArcLayer,
  GPULineLayer,
  GPUScatterplotLayer
} from '../../../../examples/deck/kepler-compute/gpu-layers/index';
import {picking, type LayerContext, type PickingInfo} from '@deck.gl/core';
import type {Buffer} from '@luma.gl/core';
import {GPUData, GPUVector} from '@luma.gl/graph/gpu-data';
import type {GPUVectorModelBatch} from '@luma.gl/engine';
import {describe, expect, expectTypeOf, test, vi} from 'vitest';
import {Call, WgslExec, WgslParser} from 'wgsl_reflect';
import {
  GPU_HIGHLIGHT_RANGE_WGSL,
  GPU_VECTOR_HIGHLIGHT_PICKING_WGSL,
  gpuHighlightRange
} from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-highlight';
import {
  GPU_VECTOR_MAXIMUM_PICKABLE_ROWS,
  getGPUVectorLayerBatches,
  getGPUVectorPickingProvenance,
  validateGPUVectorPickingCapacity,
  type GPUVectorLayerBatch
} from '../../../../examples/deck/kepler-compute/gpu-layers/layers/gpu-vector-layer-utils';

function getLayerPickingCalls(layerName: string): string[] {
  const source = readFileSync(
    new URL(
      `../../../../examples/deck/kepler-compute/gpu-layers/layers/${layerName}.ts`,
      import.meta.url
    ),
    'utf8'
  );
  return Array.from(
    source.matchAll(/(?:let pickingColor|(?:output|geometry)\.pickingColor) = (\w+\([^;\n]+\));/g),
    ([, call]) => call
  );
}

function createPickingProbe(call: string, source: string): WgslExec {
  // The interpreter evaluates these divisions as floats even though both operands are u32.
  const pickingSource = picking
    .source!.replaceAll('encodedIndex / 256u', 'encodedIndex >> 8u')
    .replaceAll('encodedIndex / 65536u', 'encodedIndex >> 16u');
  const shader = `
${pickingSource}
${GPU_VECTOR_HIGHLIGHT_PICKING_WGSL}
struct ProbeRow { rowIndex: u32 };
struct ProbeBatch { rowIndexOffset: u32 };
fn getLayerPickingColor(rowIndex: u32) -> vec3<f32> {
  let instanceIndex = rowIndex;
  let rowIndices = rowIndex;
  let inputs = ProbeRow(rowIndex);
  let arcStyle = ProbeBatch(0u);
  let arrowStyle = ProbeBatch(0u);
  let lineStyle = ProbeBatch(0u);
  let scatterStyle = ProbeBatch(0u);
  return ${call};
}
${source}
`.replaceAll('@group(0) @binding(auto) var<uniform>', 'var<private>');
  const interpreter = new WgslExec(new WgslParser().parse(shader));
  interpreter.execute();
  interpreter.execStatement(new Call('probe', []), interpreter.context);
  return interpreter;
}

describe('resident GPU layer selection', () => {
  test('accepts aligned masks without consuming or destroying their buffers', () => {
    const positions = makeVector('float32x2', [2, 3]);
    const selectionMask = makeVector('uint32', [2, 3]);
    const batches = getGPUVectorLayerBatches(
      'selection',
      {positions, selectionMask},
      {positions: ['float32x2'], selectionMask: ['uint32']}
    );
    expect(batches.map(batch => [batch.rowIndexOffset, batch.rowCount])).toEqual([
      [0, 2],
      [2, 3]
    ]);
    expect(batches[1].data['selectionMask']).toBe(selectionMask.data[1]);
    for (const chunk of selectionMask.data) {
      expect(chunk.buffer.readAsync).not.toHaveBeenCalled();
      expect(chunk.buffer.destroy).not.toHaveBeenCalled();
    }
  });

  test.each([
    [[], []],
    [[0], [[0, 0, 0]]],
    [
      [0, 2, 0, 1],
      [
        [0, 0, 0],
        [1, 0, 2],
        [2, 2, 0],
        [3, 2, 1]
      ]
    ]
  ])('preserves physical batches and cumulative offsets for chunk lengths %j', (lengths, expected) => {
    const positions = makeVector('float32x2', lengths);
    const batches = getGPUVectorLayerBatches('selection', {positions}, {positions: ['float32x2']});
    expectTypeOf(batches).toEqualTypeOf<GPUVectorModelBatch<GPUData>[]>();
    expectTypeOf<GPUVectorLayerBatch>().toEqualTypeOf<GPUVectorModelBatch<GPUData>>();
    expect(
      batches.map(({batchIndex, rowIndexOffset, rowCount}) => [
        batchIndex,
        rowIndexOffset,
        rowCount
      ])
    ).toEqual(expected);
    for (const batch of batches)
      expect(batch.data['positions']).toBe(positions.data[batch.batchIndex]);
  });

  test('rejects masks whose chunks differ from the source features', () => {
    const positions = makeVector('float32x2', [2, 3]);
    const selectionMask = makeVector('uint32', [1, 4]);
    for (const layer of [
      new GPUScatterplotLayer({getPosition: positions, selectionMask}),
      new GPULineLayer({getSourcePosition: positions, getTargetPosition: positions, selectionMask}),
      new GPUArcLayer({getSourcePosition: positions, getTargetPosition: positions, selectionMask})
    ]) {
      expect(() => layer.initializeState({device: {type: 'webgpu'}} as LayerContext)).toThrow(
        'chunk 0 row counts must align'
      );
    }
  });

  test('preserves original row identity, including the second physical chunk', () => {
    const positions = makeVector('float32x2', [2, 3]);
    const selectionMask = makeVector('uint32', [2, 3]);
    for (const layer of [
      new GPUScatterplotLayer({getPosition: positions, selectionMask}),
      new GPULineLayer({getSourcePosition: positions, getTargetPosition: positions, selectionMask}),
      new GPUArcLayer({getSourcePosition: positions, getTargetPosition: positions, selectionMask})
    ]) {
      const info = layer.getPickingInfo({info: {index: 4} as PickingInfo} as never);
      expect(info.index).toBe(4);
      expect(info).toHaveProperty('gpuVector', {rowIndex: 4, batchIndex: 1, batchRowIndex: 2});
    }
    expect(getGPUVectorPickingProvenance(positions, -1)).toEqual({
      rowIndex: -1,
      batchIndex: -1,
      batchRowIndex: -1
    });
    expect(getGPUVectorPickingProvenance(positions, 5).batchIndex).toBe(-1);
  });

  test('rejects RGB24 picking overflow before allocating GPU resources', () => {
    expect(() =>
      validateGPUVectorPickingCapacity(GPU_VECTOR_MAXIMUM_PICKABLE_ROWS, true)
    ).not.toThrow();
    expect(() =>
      validateGPUVectorPickingCapacity(GPU_VECTOR_MAXIMUM_PICKABLE_ROWS + 1, true)
    ).toThrow();
    expect(() =>
      validateGPUVectorPickingCapacity(GPU_VECTOR_MAXIMUM_PICKABLE_ROWS + 1, false)
    ).not.toThrow();
    const positions = makeVector('float32x2', [GPU_VECTOR_MAXIMUM_PICKABLE_ROWS, 1]);
    for (const layer of [
      new GPUScatterplotLayer({getPosition: positions, pickable: true}),
      new GPULineLayer({
        getSourcePosition: positions,
        getTargetPosition: positions,
        pickable: true
      }),
      new GPUArcLayer({getSourcePosition: positions, getTargetPosition: positions, pickable: true})
    ]) {
      expect(() => layer.initializeState({device: {type: 'webgpu'}} as LayerContext)).toThrow();
    }
  });

  test.each([
    ['gpu-arc-layer', 1],
    ['gpu-arrow-head-layer', 1],
    ['gpu-flow-circles-layer', 1],
    ['gpu-flow-lines-layer', 3],
    ['gpu-line-layer', 1],
    ['gpu-path-layer', 1],
    ['gpu-scatterplot-layer', 1],
    ['gpu-solid-polygon-layer', 2]
  ] as const)('%s uses Deck picking in all shader variants', (layerName, variantCount) => {
    const calls = getLayerPickingCalls(layerName);
    expect(calls).toHaveLength(variantCount);
    const cases = [
      [0, [1, 0, 0]],
      [0xfffffe, [255, 255, 255]],
      [0xffffff, [0, 0, 0]],
      [0x1000000, [0, 0, 0]],
      [26, [0, 0, 0]],
      [27, [28, 0, 0]]
    ] as const;
    for (const call of calls) {
      const interpreter = createPickingProbe(
        call,
        `
${cases.map(([rowIndex]) => `var<private> result${rowIndex}: vec3<f32>;`).join('\n')}
fn probe() {
  picking.isActive = 1.0;
  picking.disabledPickingIndexCount = 10.0;
  picking.disabledPickingIndices0 = vec4<f32>(17.0, 18.0, 19.0, 20.0);
  picking.disabledPickingIndices1 = vec4<f32>(21.0, 22.0, 23.0, 24.0);
  picking.disabledPickingIndices2 = vec4<f32>(25.0, 26.0, 27.0, 28.0);
  ${cases.map(([rowIndex]) => `result${rowIndex} = getLayerPickingColor(${rowIndex}u);`).join('\n')}
}
`
      );
      for (const [rowIndex, expected] of cases) {
        const color = interpreter.getVariableValue(`result${rowIndex}`) as number[];
        expect(
          Array.from(color, value => Math.round(value * 255)),
          `row ${rowIndex}`
        ).toEqual(expected);
      }
    }
  });

  test('non-pickable scatterplots retain wrapped highlights in the color pass', () => {
    expect(() => validateGPUVectorPickingCapacity(0x1000001, false)).not.toThrow();
    const [call] = getLayerPickingCalls('gpu-scatterplot-layer');
    const interpreter = createPickingProbe(
      call,
      `
${gpuHighlightRange.source}
${GPU_HIGHLIGHT_RANGE_WGSL}
var<private> wrapped: vec4<f32>;
var<private> excluded: vec4<f32>;
var<private> reserved: vec4<f32>;
fn probe() {
  picking.isActive = 0.0;
  picking.disabledPickingIndexCount = 1.0;
  picking.disabledPickingIndices0 = vec4<f32>(0.0);
  picking.highlightColor = vec4<f32>(1.0, 0.0, 0.0, 1.0);
  highlightRange.enabled = 1.0;
  highlightRange.firstRow = 0.0;
  highlightRange.lastRow = 0.0;
  let blue = vec4<f32>(0.0, 0.0, 1.0, 1.0);
  wrapped = gpuHighlightRows(blue, getLayerPickingColor(0x1000000u));
  excluded = gpuHighlightRows(blue, getLayerPickingColor(0u));
  reserved = gpuHighlightRows(blue, getLayerPickingColor(0xffffffu));
}
`
    );
    expect(Array.from(interpreter.getVariableValue('wrapped') as number[])).toEqual([1, 0, 0, 1]);
    expect(Array.from(interpreter.getVariableValue('excluded') as number[])).toEqual([1, 0, 0, 1]);
    expect(Array.from(interpreter.getVariableValue('reserved') as number[])).toEqual([0, 0, 1, 1]);
  });
});

function makeVector<Format extends 'float32x2' | 'uint32'>(
  format: Format,
  lengths: number[]
): GPUVector<Format> {
  const byteStride = format === 'float32x2' ? 8 : 4;
  return new GPUVector({
    type: 'data',
    name: 'test-selection',
    format,
    data: lengths.map(
      length =>
        new GPUData({
          format,
          length,
          byteStride,
          buffer: {
            byteLength: length * byteStride,
            destroy: vi.fn(),
            readAsync: vi.fn()
          } as unknown as Buffer,
          ownsBuffer: false
        })
    ),
    ownsData: false
  });
}
