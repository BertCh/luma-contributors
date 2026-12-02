// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPUCartogramQualityReport,
  getGPUCartogramQualityReportParameterValues,
  GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH
} from '../../../src/gpu-spatial-analysis/cartogram-quality';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  ADJACENT_CELL_CARTOGRAM,
  ANISOTROPIC_CARTOGRAM,
  BOTH_EDGES_SUBDIVIDED_CARTOGRAM,
  NORMAL_TINY_CARTOGRAM,
  OVERLAPPING_RING_CARTOGRAM,
  CYCLIC_CARTOGRAM,
  MIXED_CROSSING_CARTOGRAM,
  PAPER_MOVEMENT_CARTOGRAM,
  PAPER_TRANSLATION_CARTOGRAM,
  PAPER_UNPAIRED_CARTOGRAM,
  PARTIAL_CARTOGRAM,
  SMALL_TARGET_CARTOGRAM,
  SMALL_CARTOGRAM_SHEAR,
  SMALL_SHEAR_CARTOGRAM,
  SUBDIVIDED_FOLD_CARTOGRAM,
  SUBNORMAL_CARTOGRAM,
  UNEQUAL_FOLD_CARTOGRAM,
  UNRESOLVED_CROSSING_CARTOGRAM,
  computeCartogramQualityReference,
  FOLDED_CARTOGRAM,
  IDENTITY_CARTOGRAM,
  MULTIPOLYGON_CARTOGRAM,
  OVERLAPPING_CARTOGRAM,
  packCartogramGeometry,
  RADIAL_CARTOGRAM,
  SHARED_BORDER_CARTOGRAM,
  STRETCHED_CARTOGRAM,
  THIN_HOLE_CARTOGRAM,
  THIN_HOLE_RELATIVE_AREA_ERROR,
  type CartogramQualityFixture
} from './cartogram-quality-reference';
import {ELECTORAL_COLLEGE_CARTOGRAM} from './electoral-college-fixture';
import {createCartogramOutputViews} from './cartogram-quality-test-views';

type QualityResult = ReturnType<typeof computeCartogramQualityReference>;
type ReplayOffsetField = 'featureOffsets' | 'ringOffsets';

async function withGPUReport(
  device: Device,
  fixture: CartogramQualityFixture,
  test: (
    run: () => Promise<QualityResult>,
    replaceAfter: (after: CartogramQualityFixture['after']) => void,
    writeAfterOffsets: (field: ReplayOffsetField, offsets: Uint32Array) => void
  ) => Promise<void>
) {
  const graph = new GPUCommandGraph(device);
  const buffers: Buffer[] = [];
  const outputBuffers = new Map<string, Buffer>();
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameters: GPUParameterBuffer<'float32'> | undefined;

  const input = <Format extends 'float32' | 'float32x2' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    data: Float32Array | Uint32Array
  ) => {
    const buffer = device.createBuffer({data, usage: Buffer.STORAGE | Buffer.COPY_DST});
    buffers.push(buffer);
    const components = format === 'float32x2' ? 2 : format === 'float32x4' ? 4 : 1;
    return {buffer, view: importGraphBuffer(graph, name, buffer, format, data.length / components)};
  };
  const output = <Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    buffers.push(buffer);
    outputBuffers.set(name, buffer);
    return importGraphBuffer(graph, name, buffer, format, length);
  };
  const getBuffer = (name: string) => {
    const buffer = outputBuffers.get(name);
    if (!buffer) throw new Error(`Missing GPU test buffer ${name}`);
    return buffer;
  };
  const readFloat = (name: string, rows = 1) => readFloat32(getBuffer(name), rows);
  const readUint = (name: string, rows = 1) => readUint32(getBuffer(name), rows);
  const floatScalar = async (name: string) => (await readFloat(name))[0];
  const uintScalar = async (name: string) => (await readUint(name))[0];
  try {
    const {
      before,
      after,
      values,
      maximumCrossingPairs,
      shapeGridSize,
      maximumShapeShiftCells,
      gradients
    } = fixture;
    const makeGeometry = (name: string, data: CartogramQualityFixture['before']) => {
      const packed = packCartogramGeometry(data);
      const positions = input(`${name}-positions`, 'float32x2', packed.positions);
      const featureOffsets = input(`${name}-features`, 'uint32', packed.featureOffsets);
      const polygonOffsets = input(`${name}-polygons`, 'uint32', packed.polygonOffsets);
      const ringOffsets = input(`${name}-rings`, 'uint32', packed.ringOffsets);
      const replayOffsets = {featureOffsets, ringOffsets};
      return {
        views: {
          positions: positions.view,
          featureOffsets: featureOffsets.view,
          polygonOffsets: polygonOffsets.view,
          ringOffsets: ringOffsets.view
        },
        write: (replacement: ReturnType<typeof packCartogramGeometry>) => {
          positions.buffer.write(replacement.positions);
          featureOffsets.buffer.write(replacement.featureOffsets);
          polygonOffsets.buffer.write(replacement.polygonOffsets);
          ringOffsets.buffer.write(replacement.ringOffsets);
        },
        writeOffsets: (field: ReplayOffsetField, offsets: Uint32Array) =>
          replayOffsets[field].buffer.write(offsets)
      };
    };
    const afterGeometry = makeGeometry('after', after);
    parameters = new GPUParameterBuffer(device, {
      id: 'position-scale',
      format: 'float32',
      length: GPU_CARTOGRAM_QUALITY_PARAMETER_LENGTH,
      values: getGPUCartogramQualityReportParameterValues(fixture.positionScale)
    });
    graph.add(
      new GPUCartogramQualityReport({
        before: makeGeometry('before', before).views,
        after: afterGeometry.views,
        values: input('values', 'float32', Float32Array.from(values)).view,
        parameters: parameters.importToGraph(graph),
        shapeGridSize,
        maximumShapeShiftCells,
        topologyGridSize: 16,
        maximumCrossingPairs,
        deformationGradients: gradients
          ? input('gradients', 'float32x4', Float32Array.from(gradients.flat())).view
          : undefined,
        output: createCartogramOutputViews(
          output,
          values.length,
          maximumCrossingPairs,
          Boolean(gradients),
          maximumShapeShiftCells !== undefined
        )
      })
    );
    const compiledGraph = graph.compile();
    compiled = compiledGraph;
    const run = async (): Promise<QualityResult> => {
      submitGraph(device, compiledGraph, undefined);
      const count = await uintScalar('count');
      expect(count).toBeLessThanOrEqual(maximumCrossingPairs);
      return {
        relativeAreaError: await readFloat('relativeAreaError', values.length),
        shapeError: await readFloat('shapeError', values.length),
        positionError: await readFloat('positionError', values.length),
        validity: await readUint('validity', values.length),
        meanAreaError: await floatScalar('meanAreaError'),
        maximumAreaError: await floatScalar('maximumAreaError'),
        status: {
          invalidCount: await uintScalar('invalidCount'),
          approximation: await uintScalar('approximation')
        },
        crossings: {
          leftRows: count > 0 ? await readUint('leftRows', count) : [],
          rightRows: count > 0 ? await readUint('rightRows', count) : [],
          status: {
            count,
            requiredCount: await uintScalar('requiredCount'),
            overflow: await uintScalar('overflow'),
            complete: await uintScalar('complete'),
            unresolvedCount: await uintScalar('unresolvedCount')
          }
        },
        tissot: gradients
          ? {
              meanLogAxisRatio: await floatScalar('meanLogAxisRatio'),
              maximumLogAxisRatio: await floatScalar('maximumLogAxisRatio'),
              meanAngularDistortion: await floatScalar('meanAngularDistortion'),
              maximumAngularDistortion: await floatScalar('maximumAngularDistortion'),
              validCount: await uintScalar('validCount'),
              unresolvedCount: await uintScalar('tissotUnresolvedCount'),
              complete: await uintScalar('tissotComplete')
            }
          : undefined,
        paper:
          maximumShapeShiftCells === undefined
            ? undefined
            : {
                totalShapeError: await floatScalar('paperShapeError'),
                relativePositionError: await floatScalar('paperPositionError'),
                shapeValidCount: await uintScalar('paperShapeValidCount'),
                positionPairCount: await uintScalar('paperPositionPairCount')
              }
      };
    };
    await test(
      run,
      replacement => afterGeometry.write(packCartogramGeometry(replacement)),
      afterGeometry.writeOffsets
    );
  } finally {
    compiled?.destroy();
    parameters?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
}

function expectFloats(actual: number[], expected: number[], message: string) {
  expect(actual, message).toHaveLength(expected.length);
  for (const [row, value] of actual.entries()) {
    if (Number.isNaN(expected[row])) {
      expect(value, `${message} row ${row}`).toBeNaN();
    } else {
      expect(Number.isFinite(value), `${message} row ${row}`).toBe(true);
      expect(Math.abs(value - expected[row]), `${message} row ${row}`).toBeLessThanOrEqual(
        2e-5 * Math.max(1, Math.abs(expected[row]))
      );
    }
  }
}

function expectReference(actual: QualityResult, expected: QualityResult) {
  for (const name of ['relativeAreaError', 'shapeError', 'positionError'] as const) {
    expectFloats(actual[name], expected[name], name);
  }
  for (const name of ['meanAreaError', 'maximumAreaError'] as const) {
    expectFloats([actual[name]], [expected[name]], name);
  }
  expect(actual.status).toEqual(expected.status);
  expect(actual.validity).toEqual(expected.validity);
  expect(actual.crossings).toEqual(expected.crossings);
  if (!expected.paper) {
    expect(actual.paper).toBeUndefined();
  } else {
    const paper = actual.paper;
    if (!paper) throw new Error('Missing paper metric results');
    expectFloats(
      [paper.totalShapeError, paper.relativePositionError],
      [expected.paper.totalShapeError, expected.paper.relativePositionError],
      'paper metrics'
    );
    expect(paper.shapeValidCount).toBe(expected.paper.shapeValidCount);
    expect(paper.positionPairCount).toBe(expected.paper.positionPairCount);
  }
  if (!expected.tissot) {
    expect(actual.tissot).toBeUndefined();
    return;
  }
  expect(actual.tissot).toBeDefined();
  const tissot = actual.tissot;
  if (!tissot) throw new Error('Missing Tissot results');
  for (const name of [
    'meanLogAxisRatio',
    'maximumLogAxisRatio',
    'meanAngularDistortion',
    'maximumAngularDistortion'
  ] as const) {
    expectFloats([tissot[name]], [expected.tissot[name]], name);
  }
  expect(tissot.validCount).toBe(expected.tissot.validCount);
  expect(tissot.unresolvedCount).toBe(expected.tissot.unresolvedCount);
  expect(tissot.complete).toBe(expected.tissot.complete);
}

it.each([
  {name: 'identity', fixture: IDENTITY_CARTOGRAM},
  {
    name: 'published US state boundaries with an analytic quarter-turn',
    fixture: ELECTORAL_COLLEGE_CARTOGRAM
  },
  {
    name: 'Tissot determinant fallback on near-parallel columns',
    fixture: {...IDENTITY_CARTOGRAM, gradients: [[1, 1, 1, 1 + 2 ** -23]] as const}
  },
  {name: 'unequal folded lobes', fixture: UNEQUAL_FOLD_CARTOGRAM},
  {name: 'same ring traversed twice', fixture: OVERLAPPING_RING_CARTOGRAM},
  {name: 'subdivided fold', fixture: SUBDIVIDED_FOLD_CARTOGRAM},
  {name: 'fold subdivided on both strands', fixture: BOTH_EDGES_SUBDIVIDED_CARTOGRAM},
  {name: 'complete topology with areas below the metric floor', fixture: NORMAL_TINY_CARTOGRAM},
  {name: 'subnormal geometry rejected by raw bits', fixture: SUBNORMAL_CARTOGRAM},
  {name: 'subnormal target areas with finite errors', fixture: SMALL_TARGET_CARTOGRAM},
  {name: 'high anisotropy with a finite Tissot maximum', fixture: ANISOTROPIC_CARTOGRAM},
  {name: 'paper position under translation', fixture: PAPER_MOVEMENT_CARTOGRAM},
  {name: 'independently translated parts of a multipolygon', fixture: PAPER_TRANSLATION_CARTOGRAM},
  {
    name: 'unequal total polygon counts without correspondence',
    fixture: {...PAPER_TRANSLATION_CARTOGRAM, after: [[PAPER_TRANSLATION_CARTOGRAM.after[0][0]]]}
  },
  {name: 'crossings across adjacent topology cells', fixture: ADJACENT_CELL_CARTOGRAM},
  {name: 'uniform radial scale and Tissot', fixture: RADIAL_CARTOGRAM},
  {name: 'area-preserving stretch', fixture: STRETCHED_CARTOGRAM},
  {name: 'multipolygon with a hole and different vertex counts', fixture: MULTIPOLYGON_CARTOGRAM},
  {name: 'two folds and pair truncation', fixture: FOLDED_CARTOGRAM},
  {
    name: 'two folds with count-only output',
    fixture: {...FOLDED_CARTOGRAM, maximumCrossingPairs: 0}
  },
  {
    name: 'invalid weights and singular gradients',
    fixture: {
      ...IDENTITY_CARTOGRAM,
      values: [0, NaN],
      gradients: [[1, 0, 0, 0]] as const
    }
  }
])('matches every CPU reference output on $name', async ({fixture}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, fixture, async run => {
    expectReference(await run(), computeCartogramQualityReference(fixture));
  });
});

it('clears and restores paper metrics when feature offsets change polygon correspondence', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const unmatched = PAPER_UNPAIRED_CARTOGRAM;
  const paired = {...unmatched, after: unmatched.before};
  const pairedOffsets = packCartogramGeometry(paired.after).featureOffsets;
  const unmatchedOffsets = packCartogramGeometry(unmatched.after).featureOffsets;
  await withGPUReport(device, paired, async (run, _replaceAfter, writeAfterOffsets) => {
    const original = await run();
    expect(original.paper).toEqual({
      totalShapeError: 0,
      relativePositionError: 0,
      shapeValidCount: 3,
      positionPairCount: 3
    });
    writeAfterOffsets('featureOffsets', unmatchedOffsets);
    const regrouped = await run();
    expect(regrouped.paper).toEqual({
      totalShapeError: NaN,
      relativePositionError: NaN,
      shapeValidCount: 0,
      positionPairCount: 0
    });
    expect(regrouped.validity).toEqual([1, 1]);
    expect(regrouped.crossings.status.complete).toBe(1);
    writeAfterOffsets('featureOffsets', pairedOffsets);
    expect(await run()).toEqual(original);
  });
});

it('measures the area difference between almost filled holes with float32 coordinates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, THIN_HOLE_CARTOGRAM, async run => {
    const report = await run();
    for (const error of [
      report.relativeAreaError[0],
      report.meanAreaError,
      report.maximumAreaError
    ]) {
      expect(error).toBeCloseTo(THIN_HOLE_RELATIVE_AREA_ERROR, 6);
    }
  });
});

it('retains all four Tissot scores for a nearly conformal shear', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, SMALL_SHEAR_CARTOGRAM, async run => {
    const {tissot} = await run();
    expect(tissot?.validCount).toBe(1);
    expect(tissot?.unresolvedCount).toBe(0);
    expect(tissot?.complete).toBe(1);
    for (const score of [
      tissot?.meanLogAxisRatio,
      tissot?.maximumLogAxisRatio,
      tissot?.meanAngularDistortion,
      tissot?.maximumAngularDistortion
    ]) {
      expect(Math.abs(Number(score) / SMALL_CARTOGRAM_SHEAR - 1)).toBeLessThan(1e-5);
    }
  });
});

it('rebuilds crossing and validity status on replay with shared borders and malformed offsets', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(
    device,
    OVERLAPPING_CARTOGRAM,
    async (run, replaceAfter, writeAfterOffsets) => {
      expectReference(await run(), computeCartogramQualityReference(OVERLAPPING_CARTOGRAM));
      replaceAfter(SHARED_BORDER_CARTOGRAM.after);
      const sameBorder = {...OVERLAPPING_CARTOGRAM, after: SHARED_BORDER_CARTOGRAM.after};
      expectReference(await run(), computeCartogramQualityReference(sameBorder));

      writeAfterOffsets('ringOffsets', new Uint32Array([0, 9, 8]));
      const invalid = await run();
      expect(invalid.validity).toEqual([0, 0]);
      expect(invalid.status).toEqual({invalidCount: 2, approximation: 1});
      expect(invalid.crossings.status).toEqual({
        count: 0,
        requiredCount: 0,
        overflow: 0,
        complete: 0,
        unresolvedCount: 2
      });
      expect(invalid.relativeAreaError.every(Number.isNaN)).toBe(true);
      expect(invalid.shapeError.every(Number.isNaN)).toBe(true);
      expect(invalid.positionError.every(Number.isNaN)).toBe(true);
      expect(invalid.meanAreaError).toBeNaN();
      expect(invalid.maximumAreaError).toBeNaN();
    }
  );
});

it('keeps the hand-computed triangle area under a cyclic change of vertex order', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, CYCLIC_CARTOGRAM, async run => {
    const actual = await run();
    expect(actual.relativeAreaError).toEqual([0]);
    expect(actual.meanAreaError).toBe(0);
    expect(actual.maximumAreaError).toBe(0);
    expect(actual.positionError).toEqual([0]);
    expect(actual.crossings.status.requiredCount).toBe(0);
  });
});

it('preserves the valid region when a replay introduces a NaN in another region', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, IDENTITY_CARTOGRAM, async (run, replaceAfter) => {
    expectReference(await run(), computeCartogramQualityReference(IDENTITY_CARTOGRAM));
    replaceAfter(PARTIAL_CARTOGRAM.after);
    const actual = await run();
    expectReference(actual, computeCartogramQualityReference(PARTIAL_CARTOGRAM));
    expect(actual.validity).toEqual([1, 0]);
    expect(actual.meanAreaError).toBe(0);
    expect(actual.crossings.status.complete).toBe(0);
  });
});

it('retains an exact mixed-scale crossing in the second word and reports uncertified candidates', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGPUReport(device, MIXED_CROSSING_CARTOGRAM, async run => {
    const actual = await run();
    const expected = computeCartogramQualityReference(MIXED_CROSSING_CARTOGRAM);
    expect(actual.crossings).toEqual(expected.crossings);
    expect(actual.crossings.leftRows[0]).toBe(0);
    expect(actual.crossings.rightRows[0]).toBe(35);
  });
  await withGPUReport(device, UNRESOLVED_CROSSING_CARTOGRAM, async run => {
    const actual = await run();
    const expected = computeCartogramQualityReference(UNRESOLVED_CROSSING_CARTOGRAM);
    expect(expected.crossings.status.requiredCount).toBeGreaterThan(0);
    expect(actual.crossings.status.requiredCount).toBeLessThanOrEqual(
      expected.crossings.status.requiredCount
    );
    expect(actual.crossings.status.unresolvedCount).toBeGreaterThan(0);
    expect(actual.crossings.status.complete).toBe(0);
  });
});
