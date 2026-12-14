// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
// SPDX-FileCopyrightText: Copyright (c) 2026 Robert Christie and Rigi contributors

import type {Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  SKY_RASTER_WORKGROUP_SIZE,
  validateSkyScratch,
  type SkyRasterGrid
} from './sky-raster-validation';

const AREA_TILE_TAPS = 32;

export function resolveSkyResize(
  id: string,
  device: Device,
  name: string,
  channels: number,
  source: SkyRasterGrid,
  target: SkyRasterGrid
) {
  const dimensions = [
    {
      inputWidth: source.width,
      inputHeight: source.height,
      outputWidth: target.width,
      outputHeight: source.height,
      vertical: false
    },
    {
      inputWidth: target.width,
      inputHeight: source.height,
      outputWidth: target.width,
      outputHeight: target.height,
      vertical: true
    }
  ];
  const passes = dimensions.flatMap(
    ({inputWidth, inputHeight, outputWidth, outputHeight, vertical}) => {
      const sourceSize = vertical ? inputHeight : inputWidth;
      const targetSize = vertical ? outputHeight : outputWidth;
      if (sourceSize === targetSize) return [];
      const length = channels * outputWidth * outputHeight;
      validateSkyScratch(
        id,
        device,
        `${name} ${vertical ? 'vertical' : 'horizontal'} resize scratch`,
        length
      );
      // Fractional endpoints can touch one input cell more than ceil(sourceSize / targetSize).
      const maximumTaps = Math.min(sourceSize, Math.ceil(sourceSize / targetSize) + 1);
      const partialCounts: number[] = [];
      for (
        let count = Math.ceil(maximumTaps / AREA_TILE_TAPS);
        count > 1;
        count = Math.ceil(count / AREA_TILE_TAPS)
      ) {
        partialCounts.push(count);
      }
      if (partialCounts.length)
        validateSkyScratch(id, device, `${name} area resize partials`, length * partialCounts[0]);
      return [
        {inputWidth, inputHeight, outputWidth, outputHeight, vertical, length, partialCounts}
      ];
    }
  );
  return {
    passes,
    commandNodeCount: passes.reduce((count, pass) => count + 1 + pass.partialCounts.length, 0)
  };
}

export function resizeSkyPlanes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  name: string,
  plan: ReturnType<typeof resolveSkyResize>,
  image: GraphDataView<'float32'>,
  nodes: GPUCommandNode<Parameters>[]
) {
  let current = image;
  for (const pass of plan.passes) {
    const axis = `${id}-${name}-${pass.vertical ? 'rows' : 'columns'}`;
    const {length, partialCounts} = pass;
    const initialCount = partialCounts[0] ?? 1;
    const dimensions = {
      INPUT_WIDTH: pass.inputWidth,
      INPUT_HEIGHT: pass.inputHeight,
      OUTPUT_WIDTH: pass.outputWidth,
      OUTPUT_HEIGHT: pass.outputHeight,
      VERTICAL: Number(pass.vertical)
    };
    const anchors = partialCounts.length
      ? createTransientView(graph, `${axis}-anchors`, 'float32', length)
      : undefined;
    const first = createTransientView(graph, `${axis}-samples`, 'float32', length * initialCount);
    nodes.push(
      createWGSLKernelNode(graph, {
        id: axis,
        operation: id,
        invocationCount: first.length,
        workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
        declarations: RESIZE_AXIS_DECLARATIONS,
        constants: {
          ...dimensions,
          PARTIALS: initialCount,
          TILE_TAPS: AREA_TILE_TAPS
        },
        bindings: [
          getWGSLKernelBinding('source', current),
          ...(anchors ? [getWGSLKernelBinding('anchors', anchors, 'read_write')] : []),
          getWGSLKernelBinding('result', first, 'read_write')
        ],
        body: getResizeAxisBody(Boolean(anchors))
      })
    );
    current = first;
    for (const [level, inputCount] of partialCounts.entries()) {
      const outputCount = partialCounts[level + 1] ?? 1;
      const final = outputCount === 1;
      const next = createTransientView(
        graph,
        `${axis}-partials-${level}`,
        'float32',
        length * outputCount
      );
      nodes.push(
        createWGSLKernelNode(graph, {
          id: `${axis}-reduce-${level}`,
          operation: id,
          invocationCount: next.length,
          workgroupSize: SKY_RASTER_WORKGROUP_SIZE,
          declarations: AREA_REDUCTION_DECLARATIONS + (final ? 'override SOURCE_SIZE: u32;' : ''),
          constants: {
            ...(final ? {SOURCE_SIZE: pass.vertical ? pass.inputHeight : pass.inputWidth} : {}),
            INPUT_PARTIALS: inputCount,
            OUTPUT_PARTIALS: outputCount,
            TILE_TAPS: AREA_TILE_TAPS
          },
          bindings: [
            getWGSLKernelBinding('source', current),
            ...(final ? [getWGSLKernelBinding('anchors', anchors!)] : []),
            getWGSLKernelBinding('result', next, 'read_write')
          ],
          body:
            AREA_REDUCTION +
            (final
              ? 'result[resultOffset + index] = anchors[anchorsOffset + index] + difference / f32(SOURCE_SIZE);'
              : 'result[resultOffset + index] = difference;')
        })
      );
      current = next;
    }
  }
  return current;
}

const RESIZE_COORDINATES = /* wgsl */ `
override INPUT_WIDTH: u32;
override INPUT_HEIGHT: u32;
override OUTPUT_WIDTH: u32;
override OUTPUT_HEIGHT: u32;
override VERTICAL: bool;

fn resizeSourceSize() -> u32 { return select(INPUT_WIDTH, INPUT_HEIGHT, VERTICAL); }
fn resizeTargetSize() -> u32 { return select(OUTPUT_WIDTH, OUTPUT_HEIGHT, VERTICAL); }
fn resizeStride() -> u32 { return select(1u, INPUT_WIDTH, VERTICAL); }

fn resizeBase(sampleIndex: u32) -> u32 {
  let plane = sampleIndex / (OUTPUT_WIDTH * OUTPUT_HEIGHT);
  let column = sampleIndex % OUTPUT_WIDTH;
  let row = sampleIndex / OUTPUT_WIDTH % OUTPUT_HEIGHT;
  return plane * INPUT_WIDTH * INPUT_HEIGHT + select(row * INPUT_WIDTH, column, VERTICAL);
}

// Return the cell and remainder of coordinate * sourceSize / targetSize. Only the
// product with the fractional part can overflow. In the fallback, binary long
// division keeps each intermediate remainder below three times targetSize.
fn resizeStart(sampleIndex: u32) -> vec2u {
  let coordinate = select(sampleIndex % OUTPUT_WIDTH, sampleIndex / OUTPUT_WIDTH % OUTPUT_HEIGHT, VERTICAL);
  let targetSize = resizeTargetSize();
  let sourceSize = resizeSourceSize();
  let whole = coordinate * (sourceSize / targetSize);
  let fractional = sourceSize % targetSize;
  if (coordinate <= 0xffffffffu / max(fractional, 1u)) {
    let product = coordinate * fractional;
    return vec2u(whole + product / targetSize, product % targetSize);
  }
  var cell = 0u;
  var remainder = 0u;
  for (var bit = 1u << firstLeadingBit(coordinate); bit > 0u; bit >>= 1u) {
    let numerator = 2u * remainder + select(0u, fractional, (coordinate & bit) != 0u);
    cell = 2u * cell + numerator / targetSize;
    remainder = numerator % targetSize;
  }
  return vec2u(whole + cell, remainder);
}
`;

const RESIZE_AXIS_DECLARATIONS =
  RESIZE_COORDINATES +
  /* wgsl */ `
override PARTIALS: u32;
override TILE_TAPS: u32;
`;

/** Separable area reduction in bounded tiles and half-pixel bilinear enlargement. */
function getResizeAxisBody(keepAnchors: boolean) {
  return /* wgsl */ `
let sampleIndex = index / PARTIALS;
let sourceSize = resizeSourceSize();
let targetSize = resizeTargetSize();
let base = sourceOffset + resizeBase(sampleIndex);
let stride = resizeStride();
let start = resizeStart(sampleIndex);
var value = 0.0;
if (sourceSize > targetSize) {
  // Footprint endpoints are in units of 1 / targetSize input cells.
  let endNumerator = start.y + sourceSize;
  let endCell = start.x + endNumerator / targetSize;
  let endRemainder = endNumerator % targetSize;
  let tileStart = start.x + index % PARTIALS * TILE_TAPS;
  let tileEnd = min(tileStart + TILE_TAPS, endCell + u32(endRemainder != 0u));
  let anchor = source[base + start.x * stride];
  // Every tile uses the same anchor. A constant footprint contributes an exact
  // zero at every reduction level. Normalize and add the anchor only at the end.
  var difference = 0.0;
  for (var tap = tileStart; tap < tileEnd; tap++) {
    let left = select(0u, start.y, tap == start.x);
    let right = select(targetSize, endRemainder, tap == endCell);
    difference += (source[base + tap * stride] - anchor) * f32(right - left);
  }
  ${
    keepAnchors
      ? `if (index % PARTIALS == 0u) { anchors[anchorsOffset + sampleIndex] = anchor; }
  value = difference;`
      : 'value = anchor + difference / f32(sourceSize);'
  }
} else {
  let denominator = i32(2u * targetSize);
  var numerator = i32(2u * start.y + sourceSize) - i32(targetSize);
  var first = i32(start.x);
  if (numerator < 0) {
    first--;
    numerator += denominator;
  }
  value = source[base + u32(max(first, 0)) * stride];
  if (first >= 0 && u32(first + 1) < sourceSize && numerator > 0) {
    let second = source[base + u32(first + 1) * stride];
    value += (second - value) * (f32(numerator) / f32(denominator));
  }
}
result[resultOffset + index] = value;
`;
}

const AREA_REDUCTION_DECLARATIONS = /* wgsl */ `
override INPUT_PARTIALS: u32;
override OUTPUT_PARTIALS: u32;
override TILE_TAPS: u32;
`;

const AREA_REDUCTION = /* wgsl */ `
let sampleStart = index / OUTPUT_PARTIALS * INPUT_PARTIALS;
let first = index % OUTPUT_PARTIALS * TILE_TAPS;
let end = min(first + TILE_TAPS, INPUT_PARTIALS);
var difference = 0.0;
for (var tap = first; tap < end; tap++) {
  difference += source[sourceOffset + sampleStart + tap];
}
`;
