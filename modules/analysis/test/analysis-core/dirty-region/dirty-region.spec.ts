// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import type {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUCommandGraph,
  type CompiledGPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURasterGradientMagnitude,
  GPURasterNeighborhood,
  GPURasterThreshold,
  type GPURasterPixelBounds
} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GPUDirtyRegionInvalidation,
  getGPUDirtyRegionInvalidationParameterValues,
  type GPUDirtyRasterStage
} from '../../../src/analysis-core/dirty-region/index';
import {
  importGraphBuffer,
  readPackedBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  getWGSLKernelBinding
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {referenceDirtyRegion, referenceRasterChain} from './dirty-region-reference';

const CLAMPED_ADDRESS_WGSL = /* wgsl */ `
fn clampedAddress(column: i32, row: i32) -> u32 {
  return u32(clamp(row, 0, i32(RASTER_HEIGHT) - 1)) * RASTER_WIDTH +
    u32(clamp(column, 0, i32(RASTER_WIDTH) - 1));
}`;

// These cell kernels are test fixtures. Full GPU baseline operators below come from luma.gl.
const FOCAL_MEAN_WGSL = /* wgsl */ `${CLAMPED_ADDRESS_WGSL}
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  var sum = 0.0;
  for (var rowOffset = -1; rowOffset <= 1; rowOffset++) {
    for (var columnOffset = -1; columnOffset <= 1; columnOffset++) {
      let address = clampedAddress(i32(column) + columnOffset, i32(row) + rowOffset);
      sum += sourceValues[sourceValuesOffset + address];
    }
  }
  meanValues[meanValuesOffset + cellIndex] = sum / 9.0;
  visits[visitsOffset + cellIndex] = 1u;
}`;

const SLOPE_WGSL = /* wgsl */ `${CLAMPED_ADDRESS_WGSL}
fn meanAt(column: i32, row: i32) -> f32 {
  return meanValues[meanValuesOffset + clampedAddress(column, row)];
}

fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let centerColumn = i32(column);
  let centerRow = i32(row);
  let northwest = meanAt(centerColumn - 1, centerRow - 1);
  let northeast = meanAt(centerColumn + 1, centerRow - 1);
  let southwest = meanAt(centerColumn - 1, centerRow + 1);
  let southeast = meanAt(centerColumn + 1, centerRow + 1);
  let west = meanAt(centerColumn - 1, centerRow);
  let east = meanAt(centerColumn + 1, centerRow);
  let north = meanAt(centerColumn, centerRow - 1);
  let south = meanAt(centerColumn, centerRow + 1);
  let eastDifference = (northeast + 2.0 * east + southeast) - (northwest + 2.0 * west + southwest);
  let southDifference = (southwest + 2.0 * south + southeast) - (northwest + 2.0 * north + northeast);
  slopeValues[slopeValuesOffset + cellIndex] = length(vec2<f32>(eastDifference, southDifference)) / 8.0;
  visits[visitsOffset + cellIndex] = 1u;
}`;

// The fixture's raw Sobel norm can square two derivatives as large as 8 times the input bound.
// A bound of 1e17 keeps their combined squares below 1.3e36, inside the float32 range.
const MAXIMUM_DEMO_INPUT_MAGNITUDE = 1e17;
const LEADING_SENTINEL = 0x1234abcd;
const TRAILING_SENTINEL = 0x76543210;

const THRESHOLD_WGSL = /* wgsl */ `
fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  let slope = slopeValues[slopeValuesOffset + cellIndex];
  selection[selectionOffset + cellIndex] = select(0u, 1u, slope > threshold[thresholdOffset]);
  visits[visitsOffset + cellIndex] = 1u;
}`;

function comparisonTolerance(value: number): number {
  return 2e-5 + 2e-6 * Math.abs(value);
}

function expectFiniteMatch(actual: number[], expected: ArrayLike<number>) {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of actual.entries()) {
    expect(Number.isFinite(value)).toBe(true);
    expect(Math.abs(value - expected[index])).toBeLessThanOrEqual(
      comparisonTolerance(expected[index])
    );
  }
}

function addWithDispatchReadback(
  graph: GPUCommandGraph,
  contributor: GPUDirtyRegionInvalidation,
  destinations: readonly GraphDataView<'uint32'>[]
) {
  const conditions = contributor.getCommandNodes(graph).flatMap(node => {
    graph.add(node);
    return node.type === 'compute' && node.condition?.source === 'gpu' ? [node.condition] : [];
  });
  expect(conditions).toHaveLength(destinations.length);
  for (const [stageIndex, condition] of conditions.entries()) {
    const words = graph.createDataView(condition.buffer, {
      format: 'uint32',
      length: 3,
      byteOffset: condition.byteOffset
    });
    graph.add(
      createWGSLKernelNode(graph, {
        id: `capture-dispatch-${stageIndex}`,
        operation: 'DirtyRegionDispatchReadback',
        invocationCount: 3,
        bindings: [
          getWGSLKernelBinding('dispatchWords', words),
          getWGSLKernelBinding('capturedWords', destinations[stageIndex], 'read_write')
        ],
        body: 'capturedWords[capturedWordsOffset + index] = dispatchWords[dispatchWordsOffset + index];'
      })
    );
  }
}

function makeDemoStages(views: {
  input: GraphDataView<'float32'>;
  mean: GraphDataView<'float32'>;
  slope: GraphDataView<'float32'>;
  selection: GraphDataView<'uint32'>;
  threshold: GraphDataView<'float32'>;
  visits: readonly GraphDataView<'uint32'>[];
}): GPUDirtyRasterStage[] {
  return [
    {
      radius: 1,
      source: FOCAL_MEAN_WGSL,
      bindings: [
        {name: 'sourceValues', view: views.input, kind: 'raster', access: 'read'},
        {name: 'meanValues', view: views.mean, kind: 'raster', access: 'read_write'},
        {name: 'visits', view: views.visits[0], kind: 'raster', access: 'read_write'}
      ]
    },
    {
      radius: 1,
      source: SLOPE_WGSL,
      bindings: [
        {name: 'meanValues', view: views.mean, kind: 'raster', access: 'read'},
        {name: 'slopeValues', view: views.slope, kind: 'raster', access: 'read_write'},
        {name: 'visits', view: views.visits[1], kind: 'raster', access: 'read_write'}
      ]
    },
    {
      radius: 0,
      source: THRESHOLD_WGSL,
      bindings: [
        {name: 'slopeValues', view: views.slope, kind: 'raster', access: 'read'},
        {name: 'threshold', view: views.threshold, kind: 'auxiliary', access: 'read'},
        {name: 'selection', view: views.selection, kind: 'raster', access: 'read_write'},
        {name: 'visits', view: views.visits[2], kind: 'raster', access: 'read_write'}
      ]
    }
  ];
}

it('replays focal mean, unit-grid Sobel slope and threshold on just the affected tiles', async () => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const width = 19;
  const height = 17;
  const cellCount = width * height;
  const tileCount = 9;
  const radii = [1, 1, 0];
  const fullBounds = [0, 0, width, height] as const;
  const values = Float32Array.from({length: cellCount}, (_, cellIndex) => cellIndex % width);
  let cutoff = 1;
  const sourceBuffer = createOutputBuffer(device, cellCount + 2);
  const thresholdBuffer = createInputBuffer(device, new Float32Array([cutoff]));
  const parametersBuffer = createInputBuffer(device, new Uint32Array(5));
  const buffers: Buffer[] = [sourceBuffer, thresholdBuffer, parametersBuffer];
  const dirtyGraph = new GPUCommandGraph(device);
  const sameKernelGraph = new GPUCommandGraph(device);
  const fullGraph = new GPUCommandGraph(device);

  function setSentinels(buffer: Buffer) {
    buffer.write(new Uint32Array([LEADING_SENTINEL]));
    buffer.write(new Uint32Array([TRAILING_SENTINEL]), (cellCount + 1) * 4);
  }

  async function expectSentinels(buffer: Buffer) {
    expect(await readUint32(buffer, 1)).toEqual([LEADING_SENTINEL]);
    const trailing = await readPackedBuffer(buffer, (cellCount + 1) * 4, 'uint32', 1);
    expect(trailing[0]).toBe(TRAILING_SENTINEL);
  }

  function importSource(graph: GPUCommandGraph, name: string) {
    const backing = importGraphBuffer(graph, name, sourceBuffer, 'float32');
    return graph.createDataView(backing.buffer, {
      format: 'float32',
      length: cellCount,
      byteOffset: 4
    });
  }

  function allocate<Format extends 'float32' | 'uint32'>(
    graph: GPUCommandGraph,
    name: string,
    format: Format,
    length: number,
    padded = false
  ) {
    const buffer = createOutputBuffer(device, length + (padded ? 2 : 0));
    buffers.push(buffer);
    const backing = importGraphBuffer(graph, name, buffer, format);
    if (padded) setSentinels(buffer);
    return {
      buffer,
      view: padded ? graph.createDataView(backing.buffer, {format, length, byteOffset: 4}) : backing
    };
  }

  let dirtyCompiled: CompiledGPUCommandGraph | undefined;
  let sameKernelCompiled: CompiledGPUCommandGraph | undefined;
  let fullCompiled: CompiledGPUCommandGraph | undefined;
  try {
    setSentinels(sourceBuffer);
    sourceBuffer.write(values, 4);
    const mean = allocate(dirtyGraph, 'mean', 'float32', cellCount, true);
    const slope = allocate(dirtyGraph, 'slope', 'float32', cellCount, true);
    const selection = allocate(dirtyGraph, 'selection', 'uint32', cellCount, true);
    const visits = radii.map((_, stageIndex) =>
      allocate(dirtyGraph, `visits-${stageIndex}`, 'uint32', cellCount)
    );
    const complete = allocate(dirtyGraph, 'complete', 'uint32', 1);
    const invalidCount = allocate(dirtyGraph, 'invalid-count', 'uint32', 1);
    const planning = radii.map((_, stageIndex) => ({
      pixelBounds: allocate(dirtyGraph, `bounds-${stageIndex}`, 'uint32', 4),
      tileMask: allocate(dirtyGraph, `mask-${stageIndex}`, 'uint32', tileCount),
      count: allocate(dirtyGraph, `count-${stageIndex}`, 'uint32', 1),
      dispatch: allocate(dirtyGraph, `dispatch-readback-${stageIndex}`, 'uint32', 3)
    }));
    const stages = makeDemoStages({
      input: importSource(dirtyGraph, 'input'),
      mean: mean.view,
      slope: slope.view,
      selection: selection.view,
      threshold: importGraphBuffer(dirtyGraph, 'cutoff', thresholdBuffer, 'float32'),
      visits: visits.map(visit => visit.view)
    });
    const contributor = new GPUDirtyRegionInvalidation({
      width,
      height,
      parameters: importGraphBuffer(dirtyGraph, 'parameters', parametersBuffer, 'uint32'),
      stages,
      output: {
        stages: planning.map(stage => ({
          pixelBounds: stage.pixelBounds.view,
          tileMask: stage.tileMask.view,
          status: {count: stage.count.view}
        })),
        status: {complete: complete.view, invalidCount: invalidCount.view}
      }
    });
    addWithDispatchReadback(
      dirtyGraph,
      contributor,
      planning.map(stage => stage.dispatch.view)
    );
    dirtyCompiled = dirtyGraph.compile();

    const sameMean = allocate(sameKernelGraph, 'direct-mean', 'float32', cellCount, true);
    const sameSlope = allocate(sameKernelGraph, 'direct-slope', 'float32', cellCount, true);
    const sameSelection = allocate(sameKernelGraph, 'direct-selection', 'uint32', cellCount, true);
    const sameVisits = radii.map((_, stageIndex) =>
      allocate(sameKernelGraph, `direct-visits-${stageIndex}`, 'uint32', cellCount)
    );
    const sameStages = makeDemoStages({
      input: importSource(sameKernelGraph, 'direct-input'),
      mean: sameMean.view,
      slope: sameSlope.view,
      selection: sameSelection.view,
      threshold: importGraphBuffer(sameKernelGraph, 'direct-cutoff', thresholdBuffer, 'float32'),
      visits: sameVisits.map(visit => visit.view)
    });
    // Direct, dense dispatch uses the same per-cell functions and no invalidation plan or cache reuse.
    for (const [stageIndex, stage] of sameStages.entries()) {
      sameKernelGraph.add(
        createWGSLKernelNode(sameKernelGraph, {
          id: `full-grid-stage-${stageIndex}`,
          operation: 'DirtyRegionWholeGridReference',
          invocationCount: cellCount,
          workgroupSize: 64,
          bindings: stage.bindings.map(({name, view, access}) =>
            getWGSLKernelBinding(name, view, access)
          ),
          declarations: `override RASTER_WIDTH: u32;
override RASTER_HEIGHT: u32;
${stage.source}`,
          constants: {RASTER_WIDTH: width, RASTER_HEIGHT: height},
          body: `_ = RASTER_HEIGHT;
  recomputeDirtyCell(index % RASTER_WIDTH, index / RASTER_WIDTH, index);`
        })
      );
    }
    sameKernelCompiled = sameKernelGraph.compile();

    const fullMean = allocate(fullGraph, 'full-mean', 'float32', cellCount);
    const fullMeanValidity = allocate(fullGraph, 'full-mean-validity', 'uint32', cellCount);
    const fullSlope = allocate(fullGraph, 'full-slope', 'float32', cellCount);
    const fullSlopeValidity = allocate(fullGraph, 'full-slope-validity', 'uint32', cellCount);
    const fullSelection = allocate(fullGraph, 'full-selection', 'uint32', cellCount);
    new GPURasterNeighborhood({
      width,
      height,
      radius: 1,
      kernel: Array<number>(9).fill(1),
      normalize: true,
      borderMode: 'clamp',
      input: {
        id: 'elevation',
        format: 'float32',
        storage: {
          kind: 'buffer',
          values: importSource(fullGraph, 'full-input')
        }
      },
      output: fullMean.view,
      outputValidity: fullMeanValidity.view
    }).addToGraph(fullGraph);
    new GPURasterGradientMagnitude({
      width,
      height,
      operator: 'sobel',
      scale: 1 / 8,
      borderMode: 'clamp',
      input: {
        id: 'mean',
        format: 'float32',
        validity: fullMeanValidity.view,
        storage: {kind: 'buffer', values: fullMean.view}
      },
      output: fullSlope.view,
      outputValidity: fullSlopeValidity.view
    }).addToGraph(fullGraph);
    new GPURasterThreshold({
      width,
      height,
      inclusive: false,
      input: {
        id: 'slope',
        format: 'float32',
        validity: fullSlopeValidity.view,
        storage: {kind: 'buffer', values: fullSlope.view}
      },
      output: fullSelection.view,
      threshold: importGraphBuffer(fullGraph, 'full-cutoff', thresholdBuffer, 'float32')
    }).addToGraph(fullGraph);
    fullCompiled = fullGraph.compile();

    const dirtyExecution = dirtyCompiled;
    const sameKernelExecution = sameKernelCompiled;
    const fullExecution = fullCompiled;
    const emptyVisits = new Uint32Array(cellCount);
    const freshFloatValues = new Float32Array(cellCount).fill(NaN);
    const freshSelection = new Uint32Array(cellCount).fill(0xffffffff);
    async function replay(bounds: GPURasterPixelBounds, firstStage = 0, rawWords?: Uint32Array) {
      parametersBuffer.write(
        rawWords ?? getGPUDirtyRegionInvalidationParameterValues(bounds, firstStage)
      );
      for (const visit of visits) visit.buffer.write(emptyVisits);
      sameMean.buffer.write(freshFloatValues, sameMean.view.byteOffset);
      sameSlope.buffer.write(freshFloatValues, sameSlope.view.byteOffset);
      sameSelection.buffer.write(freshSelection, sameSelection.view.byteOffset);
      submitGraph(device, dirtyExecution);
      submitGraph(device, sameKernelExecution);
      submitGraph(device, fullExecution);

      const expected = referenceDirtyRegion(width, height, radii, bounds, firstStage);
      expect(await readUint32(complete.buffer)).toEqual([expected.complete]);
      expect(await readUint32(invalidCount.buffer)).toEqual([expected.invalidCount]);
      for (const [stageIndex, stage] of planning.entries()) {
        const expectedStage = expected.stages[stageIndex];
        expect(await readUint32(stage.pixelBounds.buffer)).toEqual(expectedStage.pixelBounds);
        expect(await readUint32(stage.tileMask.buffer)).toEqual(expectedStage.tileMask);
        expect(await readUint32(stage.count.buffer)).toEqual([expectedStage.count]);
        expect(await readUint32(stage.dispatch.buffer)).toEqual([expectedStage.count, 1, 1]);
        expect(await readUint32(visits[stageIndex].buffer)).toEqual(expectedStage.visited);
      }
      const expectedRaster = referenceRasterChain(width, height, values, cutoff);
      const actualMean = Array.from(
        await readPackedBuffer(mean.buffer, mean.view.byteOffset, 'float32', cellCount)
      );
      const actualSlope = Array.from(
        await readPackedBuffer(slope.buffer, slope.view.byteOffset, 'float32', cellCount)
      );
      const actualSelection = Array.from(
        await readPackedBuffer(selection.buffer, selection.view.byteOffset, 'uint32', cellCount)
      );
      // Compare the actual words to include signed zeros and to detect any retained sentinel.
      for (const [incremental, dense] of [
        [mean, sameMean],
        [slope, sameSlope],
        [selection, sameSelection]
      ]) {
        expect(
          await readPackedBuffer(
            incremental.buffer,
            incremental.view.byteOffset,
            'uint32',
            cellCount
          )
        ).toEqual(await readPackedBuffer(dense.buffer, dense.view.byteOffset, 'uint32', cellCount));
      }
      expectFiniteMatch(actualMean, expectedRaster.mean);
      expectFiniteMatch(actualSlope, expectedRaster.slope);
      expectFiniteMatch(await readFloat32(fullMean.buffer), actualMean);
      const publishedSlope = await readFloat32(fullSlope.buffer);
      expectFiniteMatch(publishedSlope, actualSlope);
      const publishedSelection = await readUint32(fullSelection.buffer);
      for (const [index, actual] of actualSlope.entries()) {
        expect(actualSelection[index]).toBe(Number(actual > cutoff));
        expect(publishedSelection[index]).toBe(Number(publishedSlope[index] > cutoff));
        // The independent implementations can land on either side inside their numerical tolerance.
        if (Math.abs(actual - cutoff) > comparisonTolerance(actual)) {
          expect(actualSelection[index]).toBe(publishedSelection[index]);
        }
        const expectedSlope = expectedRaster.slope[index];
        if (Math.abs(expectedSlope - cutoff) > comparisonTolerance(expectedSlope)) {
          expect(actualSelection[index]).toBe(expectedRaster.selection[index]);
        }
      }
      return {actualMean, actualSlope, actualSelection};
    }

    await replay(fullBounds);
    const editedCell = 7 * width + 6;
    const haloSlopeCell = 7 * width + 8;
    const cleanMeanCell = 7 * width + 9;
    values[editedCell] += 72;
    sourceBuffer.write(values, 4);
    const local = await replay([6, 7, 7, 8]);
    // All three east stencil taps have mean 9 in a clean focal tile. The three west taps have mean 15.
    expect(local.actualMean[cleanMeanCell]).toBeCloseTo(9, 5);
    expect(local.actualSlope[haloSlopeCell]).toBeCloseTo(3, 5);
    expect(local.actualSelection[haloSlopeCell]).toBe(1);

    values[editedCell] -= 72;
    sourceBuffer.write(values, 4);
    const undone = await replay([6, 7, 7, 8]);
    expect(undone.actualMean[cleanMeanCell]).toBeCloseTo(9, 5);
    expect(undone.actualSlope[haloSlopeCell]).toBeCloseTo(1, 5);
    expect(undone.actualSelection[haloSlopeCell]).toBe(0);

    values[16 * width + 18] += 72;
    sourceBuffer.write(values, 4);
    const clipped = await replay([18, 16, 0xffffffff, 0xffffffff]);
    expect(clipped.actualMean[16 * width + 18]).toBeCloseTo(149 / 3, 5);
    expect(clipped).toEqual(await replay(fullBounds));

    cutoff = 6.25;
    thresholdBuffer.write(new Float32Array([cutoff]));
    const laterStage = await replay(fullBounds, 2);
    expect(laterStage.actualSelection[7 * width + 8]).toBe(0);
    expect(laterStage).toEqual(await replay([8, 8, 8, 11]));
    expect(laterStage).toEqual(await replay([20, 17, 21, 18]));
    expect(laterStage).toEqual(await replay([8, 0, 7, 1], 0, new Uint32Array([8, 0, 7, 1, 0])));
    expect(laterStage).toEqual(await replay(fullBounds, 3));

    cutoff = 0;
    thresholdBuffer.write(new Float32Array([cutoff]));
    values.fill(1 + 2 ** -23);
    sourceBuffer.write(values, 4);
    const boundary = await replay(fullBounds);
    expect(boundary.actualSlope[haloSlopeCell]).toBe(0);
    expect(boundary.actualSelection[haloSlopeCell]).toBe(0);

    const centerColumn = (width - 1) / 2;
    const steepness = Math.fround(MAXIMUM_DEMO_INPUT_MAGNITUDE) / centerColumn;
    for (let index = 0; index < values.length; index++) {
      values[index] = ((index % width) - centerColumn) * steepness;
    }
    sourceBuffer.write(values, 4);
    const ramp = await replay(fullBounds);
    const centerSlope = ramp.actualSlope[8 * width + centerColumn];
    expect(Number.isFinite(centerSlope)).toBe(true);
    expect(centerSlope / steepness).toBeCloseTo(1, 5);

    for (const buffer of [sourceBuffer, mean.buffer, slope.buffer, selection.buffer]) {
      await expectSentinels(buffer);
    }
  } finally {
    fullCompiled?.destroy();
    sameKernelCompiled?.destroy();
    dirtyCompiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}, 30_000);

it('covers a folded indirect dispatch and leaves padded workgroups outside the selected tile row', async () => {
  const testDevice = await getWebGPUTestDevice('core');
  requireTestDevice(testDevice);
  const device = testDevice;
  expect(device.limits.maxComputeWorkgroupsPerDimension).toBe(65535);
  const width = 8 * 65536 + 3;
  const height = 9;
  const tileColumns = 65537;
  const graph = new GPUCommandGraph(device);
  const parameters = createInputBuffer(
    device,
    getGPUDirtyRegionInvalidationParameterValues([8, 0, width, 1])
  );
  const buffers = [parameters];
  function output(name: string, length: number) {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    return {buffer, view: importGraphBuffer(graph, name, buffer, 'uint32')};
  }

  let compiled: CompiledGPUCommandGraph | undefined;
  try {
    const cache = output('cache', width * height);
    const bounds = output('bounds', 4);
    const mask = output('mask', tileColumns * 2);
    const count = output('count', 1);
    const complete = output('complete', 1);
    const invalidCount = output('invalid-count', 1);
    const dispatch = output('dispatch-readback', 3);
    const contributor = new GPUDirtyRegionInvalidation({
      width,
      height,
      parameters: importGraphBuffer(graph, 'parameters', parameters, 'uint32'),
      stages: [
        {
          radius: 0,
          bindings: [{name: 'cacheValues', view: cache.view, kind: 'raster', access: 'read_write'}],
          source: `fn recomputeDirtyCell(column: u32, row: u32, cellIndex: u32) {
  cacheValues[cacheValuesOffset + cellIndex] = cellIndex + 1u;
}`
        }
      ],
      output: {
        stages: [{pixelBounds: bounds.view, tileMask: mask.view, status: {count: count.view}}],
        status: {complete: complete.view, invalidCount: invalidCount.view}
      }
    });
    addWithDispatchReadback(graph, contributor, [dispatch.view]);
    compiled = graph.compile();
    submitGraph(device, compiled);
    expect(await readUint32(dispatch.buffer)).toEqual([65535, 2, 1]);
    expect(await readUint32(count.buffer)).toEqual([65536]);
    expect(await readUint32(bounds.buffer)).toEqual([8, 0, width, 1]);
    expect(
      Array.from(await readPackedBuffer(mask.buffer, (tileColumns - 1) * 4, 'uint32', 2))
    ).toEqual([1, 0]);
    expect(Array.from(await readPackedBuffer(cache.buffer, 7 * 4, 'uint32', 2))).toEqual([0, 9]);
    expect(
      Array.from(await readPackedBuffer(cache.buffer, (8 * width - 1) * 4, 'uint32', 1))
    ).toEqual([8 * width]);
    expect(
      Array.from(await readPackedBuffer(cache.buffer, (8 * width + 8) * 4, 'uint32', 1))
    ).toEqual([0]);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
