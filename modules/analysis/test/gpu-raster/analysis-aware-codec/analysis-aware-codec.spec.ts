// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createGPUCopyCommandNode} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {IS_FINITE_VALUE_WGSL} from '../../../src/analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUAnalysisAwareCodecParameterValues,
  GPUAnalysisAwareCodecSelection,
  type GPUAnalysisAwareCodecCandidate,
  type GPUAnalysisAwareCodecTask
} from '../../../src/raster-analysis/analysis-aware-codec/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {decodeBlockCodecOracle, encodeBlockCodecOracle} from '../block-codec/block-codec-oracle';
import {
  classifyTaskResult,
  evaluateCodecChoices,
  getMaximumTaskResult
} from './analysis-aware-codec-reference';

const VIEW_OFFSET = 16;
const CANARY = 77;
type Fixture = ReturnType<typeof makeSpatialFixture>;

function makeTask(
  fixture: Fixture,
  grid: GPURasterMetadata,
  kind: GPUAnalysisAwareCodecTask['kind'],
  threshold = 0,
  retainOnlyAbove = false
): GPUAnalysisAwareCodecTask {
  const cellCount = grid.width * grid.height;
  if (cellCount > 35) throw new Error('Fixture maximum task is limited to 35 cells');
  const thresholdView = fixture.view('float32', Float32Array.of(threshold), VIEW_OFFSET).view;
  const rowCount = kind === 'classification' ? cellCount : 1;
  return {
    kind,
    rowCount,
    estimatedCommandNodeCount: 1,
    inputs: {threshold: thresholdView},
    getCommandNodes(graph, {id, band, grid: invocationGrid, inputs, result}) {
      expect(invocationGrid).toMatchObject(grid);
      const mask = band.validity;
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'AnalysisAwareCodecFixtureTask',
          variant: kind,
          invocationCount: rowCount,
          bindings: [
            {name: 'sourceValues', view: band.storage.values, type: 'f32', access: 'read'},
            ...(mask
              ? [{name: 'sourceMask', view: mask, type: 'u32', access: 'read'} as const]
              : []),
            {name: 'threshold', view: inputs['threshold'], type: 'f32', access: 'read'},
            {
              name: 'values',
              view: result.values,
              type: kind === 'classification' ? 'u32' : 'f32',
              access: 'read_write'
            },
            {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
            {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `${IS_FINITE_VALUE_WGSL}
override CELL_LENGTH: u32;
fn isUsable(row: u32, value: f32) -> bool {
  return isFiniteValue(value)${mask ? ' && sourceMask[sourceMaskOffset + row] != 0u' : ''}
    ${retainOnlyAbove ? '&& value >= threshold[thresholdOffset]' : ''};
}`,
          constants: {CELL_LENGTH: cellCount},
          body:
            kind === 'classification'
              ? /* wgsl */ `
  let value = sourceValues[sourceValuesOffset + index];
  let keep = isUsable(index, value);
  values[valuesOffset + index] = select(0xffffffffu, u32(value >= threshold[thresholdOffset]), keep);
  validity[validityOffset + index] = u32(keep);
  if (index == 0u) { complete[completeOffset] = 1u; }`
              : /* wgsl */ `
  var present = false;
  var maximum = 0.0;
  for (var cell = 0u; cell < CELL_LENGTH; cell++) {
    let value = sourceValues[sourceValuesOffset + cell];
    if (isUsable(cell, value)) {
      maximum = select(value, max(maximum, value), present);
      present = true;
    }
  }
  values[valuesOffset] = maximum;
  validity[validityOffset] = u32(present);
  complete[completeOffset] = 1u;`
        })
      ];
    }
  };
}

function makeReport(fixture: Fixture, candidateCount: number) {
  const word = (length: number) =>
    fixture.view('uint32', new Uint32Array(length).fill(CANARY), VIEW_OFFSET);
  const wordTable = () => word(candidateCount + 1);
  const bytes = wordTable();
  const error = fixture.view(
    'float32',
    new Float32Array(candidateCount + 1).fill(CANARY),
    VIEW_OFFSET
  );
  const count = wordTable();
  const tableValidity = wordTable();
  const withinTolerance = wordTable();
  const selected = word(1);
  const complete = word(1);
  const validity = word(1);
  const approximation = word(1);
  return {
    output: {
      table: {
        encodedByteLength: bytes.view,
        error: error.view,
        count: count.view,
        validity: tableValidity.view,
        withinTolerance: withinTolerance.view
      },
      selectedCandidateIndex: selected.view,
      status: {complete: complete.view, validity: validity.view, approximation: approximation.view}
    },
    async expectReport(
      expected: ReturnType<typeof evaluateCodecChoices>,
      absoluteErrorTolerance = 0
    ) {
      for (const [field, port] of [
        ['encodedByteLength', bytes],
        ['count', count],
        ['validity', tableValidity],
        ['withinTolerance', withinTolerance]
      ] as const) {
        expect(await readIntegers(port.buffer, VIEW_OFFSET)).toEqual([
          ...expected.table.map(row => row[field]),
          CANARY
        ]);
      }
      const errors = await readFloats(error.buffer, VIEW_OFFSET);
      expect(errors).toHaveLength(candidateCount + 1);
      expect(errors[candidateCount]).toBe(CANARY);
      for (const [index, row] of expected.table.entries()) {
        if (!Number.isFinite(row.error) || absoluteErrorTolerance === 0)
          expect(errors[index]).toBe(row.error);
        else {
          expect(Number.isFinite(errors[index])).toBe(true);
          expect(Math.abs(errors[index] - row.error)).toBeLessThanOrEqual(absoluteErrorTolerance);
        }
      }
      for (const [field, port] of [
        ['selectedCandidateIndex', selected],
        ['complete', complete],
        ['validity', validity],
        ['approximation', approximation]
      ] as const) {
        expect(await readIntegers(port.buffer, VIEW_OFFSET)).toEqual([expected[field]]);
      }
    }
  };
}

it('uses downstream error, accepts a packed 1/9 tolerance that rounds up and rewrites reports on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 5,
      height: 3,
      affine: [2, 1, 10, 0, -3, 40],
      pixelInterpretation: 'area'
    };
    // The first block retains the 0..7 integer palette: either endpoint trim worsens 3.4 or 3.6.
    // The second, partial block has exact endpoints and one masked value that exceeds both.
    const source = Float32Array.of(0, 1, 2, 3, 20, 4, 5, 6, 7, 999, 3.4, 3.6, 0, 7, 22);
    const mask = new Uint32Array(source.length).fill(1);
    mask[9] = 0;
    const raster = fixture.view('float32', source, VIEW_OFFSET);
    const validity = fixture.view('uint32', mask, VIEW_OFFSET);
    const band = {
      id: 'raster',
      format: 'float32',
      storage: {kind: 'buffer', values: raster.view},
      validity: validity.view
    } as const;
    const candidates = [{kind: 'uncompressed'}, {kind: 'bc4'}, {kind: 'bc4'}] as const;
    const zeroTolerance = getGPUAnalysisAwareCodecParameterValues({tolerance: 0});
    const classParameters = fixture.view('float32', zeroTolerance, VIEW_OFFSET);
    const statisticParameters = fixture.view('float32', zeroTolerance, VIEW_OFFSET);
    const classReport = makeReport(fixture, candidates.length);
    const statisticReport = makeReport(fixture, candidates.length);
    const bc4OnlyReport = makeReport(fixture, 1);
    const threshold = Math.fround(3.2);
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        id: 'classes',
        grid,
        band,
        candidates,
        task: makeTask(fixture, grid, 'classification', threshold, true),
        parameters: classParameters.view,
        output: classReport.output
      })
    );
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        id: 'statistics',
        grid,
        band,
        candidates,
        task: makeTask(fixture, grid, 'statistic'),
        parameters: statisticParameters.view,
        output: statisticReport.output
      })
    );
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        id: 'bc4-only',
        grid,
        band,
        candidates: [{kind: 'bc4'}],
        task: makeTask(fixture, grid, 'classification', threshold),
        parameters: classParameters.view,
        output: bc4OnlyReport.output
      })
    );
    const oracle = encodeBlockCodecOracle({...grid, values: source, validity: mask});
    const decoded = decodeBlockCodecOracle(oracle.words, grid.width, grid.height);
    expect(decoded.values[10]).toBe(3);
    expect(Math.abs(source[10] - decoded.values[10])).toBeGreaterThan(0.39);
    const referenceClasses = classifyTaskResult(source, mask, threshold, true);
    const decodedClasses = classifyTaskResult(decoded.values, decoded.validity, threshold, true);
    const referenceStatistics = getMaximumTaskResult(source, mask);
    const decodedStatistics = getMaximumTaskResult(decoded.values, decoded.validity);
    const compare = (
      kind: GPUAnalysisAwareCodecTask['kind'],
      tolerance: number,
      reference: typeof referenceClasses,
      result: typeof decodedClasses
    ) =>
      evaluateCodecChoices(kind, tolerance, reference, [
        {result: reference, encodedByteLength: 120, approximate: false},
        {result, encodedByteLength: 32, approximate: true},
        {result, encodedByteLength: 32, approximate: true}
      ]);

    await fixture.run();
    const initialClasses = compare('classification', 0, referenceClasses, decodedClasses);
    expect(initialClasses.table[1]).toMatchObject({count: 9, error: Math.fround(1 / 9)});
    expect(initialClasses.selectedCandidateIndex).toBe(0);
    await classReport.expectReport(initialClasses);
    const noMatch = evaluateCodecChoices(
      'classification',
      0,
      classifyTaskResult(source, mask, threshold),
      [
        {
          result: classifyTaskResult(decoded.values, decoded.validity, threshold),
          encodedByteLength: 32,
          approximate: true
        }
      ]
    );
    expect(noMatch.table[0]).toMatchObject({count: 14, error: Math.fround(1 / 14)});
    expect(noMatch).toMatchObject({complete: 1, validity: 0, selectedCandidateIndex: 0xffffffff});
    await bc4OnlyReport.expectReport(noMatch);
    const statistics = compare('statistic', 0, referenceStatistics, decodedStatistics);
    expect(statistics.selectedCandidateIndex).toBe(1);
    await statisticReport.expectReport(statistics);

    const thresholdError = Math.fround(1 / 9);
    classParameters.buffer.write(Float32Array.of(thresholdError), VIEW_OFFSET);
    await fixture.run();
    const tied = compare('classification', thresholdError, referenceClasses, decodedClasses);
    expect(tied.selectedCandidateIndex).toBe(1);
    await classReport.expectReport(tied);

    classParameters.buffer.write(Float32Array.of(1.5), VIEW_OFFSET);
    await fixture.run();
    await classReport.expectReport(
      compare('classification', 1.5, referenceClasses, decodedClasses)
    );

    validity.buffer.write(new Uint32Array(mask.length), VIEW_OFFSET);
    classParameters.buffer.write(zeroTolerance, VIEW_OFFSET);
    await fixture.run();
    const emptyClasses = classifyTaskResult(source, new Uint32Array(mask.length), threshold, true);
    await classReport.expectReport(compare('classification', 0, emptyClasses, emptyClasses));
    const emptyStatistic = {rows: [undefined], complete: true};
    await statisticReport.expectReport(compare('statistic', 0, emptyStatistic, emptyStatistic));
  } finally {
    fixture.destroy();
  }
});

it('selects on the maximum of three statistics and accounts for each independent completeness flag', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 3,
      height: 1,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const source = Float32Array.of(4, 8, 11);
    const decoded = Float32Array.of(3, 5, 9);
    const sourceValues = fixture.view('float32', source, VIEW_OFFSET);
    const decodedValues = fixture.view('float32', decoded, VIEW_OFFSET);
    const band = {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: sourceValues.view}
    } as const;
    const decodedBand = {...band, storage: {...band.storage, values: decodedValues.view}};
    const certificate = () => fixture.view('uint32', Uint32Array.of(1), VIEW_OFFSET);
    const codecComplete = certificate();
    const referenceComplete = certificate();
    const decodedComplete = certificate();
    const parameters = fixture.view('float32', Float32Array.of(3), VIEW_OFFSET);
    const candidates = [
      {
        kind: 'decoded',
        band: decodedBand,
        encodedByteLength: 4,
        status: {complete: codecComplete.view}
      },
      {kind: 'uncompressed'},
      {kind: 'bc4'}
    ] as const satisfies readonly GPUAnalysisAwareCodecCandidate[];
    const report = makeReport(fixture, candidates.length);
    const task: GPUAnalysisAwareCodecTask = {
      kind: 'statistic',
      rowCount: 3,
      estimatedCommandNodeCount: 2,
      copyRaster: true,
      inputs: {referenceComplete: referenceComplete.view, decodedComplete: decodedComplete.view},
      getCommandNodes(graph, {id, band, inputs, result}) {
        const values = band.storage.values;
        const upstreamComplete = id.endsWith('-reference-adapter')
          ? inputs['referenceComplete']
          : id.endsWith('-candidate-0-task-adapter')
            ? inputs['decodedComplete']
            : undefined;
        return [
          createGPUCopyCommandNode({
            id: `${id}-copy`,
            resources: [
              {buffer: values, usage: 'copy-source'},
              {buffer: result.values, usage: 'copy-destination'}
            ],
            compile: () => ({
              encode: ({commandEncoder, getBuffer}) => {
                commandEncoder.copyBufferToBuffer({
                  sourceBuffer: getBuffer(values),
                  sourceOffset: values.byteOffset,
                  destinationBuffer: getBuffer(result.values),
                  destinationOffset: result.values.byteOffset,
                  size: values.length * values.rowByteLength
                });
              }
            })
          }),
          createWGSLKernelNode(graph, {
            id: `${id}-status`,
            operation: 'AnalysisAwareCodecFixtureTask',
            invocationCount: this.rowCount,
            bindings: [
              {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
              {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'},
              ...(upstreamComplete
                ? [
                    {
                      name: 'upstreamComplete',
                      view: upstreamComplete,
                      type: 'u32',
                      access: 'read'
                    } as const
                  ]
                : [])
            ],
            body: `validity[validityOffset + index] = 1u;
  if (index == 0u) { complete[completeOffset] = ${upstreamComplete ? 'upstreamComplete[upstreamCompleteOffset]' : '1u'}; }`
          })
        ];
      }
    };
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        grid,
        band,
        task,
        candidates,
        parameters: parameters.view,
        output: report.output
      })
    );

    const expectedReport = (
      tolerance: number,
      referenceIsComplete = true,
      decodedIsComplete = true,
      codecIsComplete = true
    ) => {
      const reference = {rows: Array.from(source), complete: referenceIsComplete};
      const encoded = encodeBlockCodecOracle({...grid, values: source});
      const blockRows = decodeBlockCodecOracle(encoded.words, grid.width, grid.height).values;
      return evaluateCodecChoices('statistic', tolerance, reference, [
        {
          result: {rows: Array.from(decoded), complete: decodedIsComplete},
          encodedByteLength: 4,
          approximate: true,
          complete: codecIsComplete
        },
        {result: reference, encodedByteLength: 12, approximate: false},
        {result: {rows: blockRows, complete: true}, encodedByteLength: 16, approximate: true}
      ]);
    };
    await fixture.run();
    const exact = expectedReport(3);
    expect(exact.table[0]).toMatchObject({count: 3, error: 3, withinTolerance: 1});
    expect(exact).toMatchObject({complete: 1, validity: 1, selectedCandidateIndex: 0});
    await report.expectReport(exact);

    referenceComplete.buffer.write(Uint32Array.of(0), VIEW_OFFSET);
    await fixture.run();
    const noReference = expectedReport(3, false);
    expect(noReference).toMatchObject({
      complete: 0,
      validity: 0,
      selectedCandidateIndex: 0xffffffff
    });
    expect(noReference.table.map(row => [row.count, row.error])).toEqual([
      [0, NaN],
      [0, NaN],
      [0, NaN]
    ]);
    await report.expectReport(noReference);

    referenceComplete.buffer.write(Uint32Array.of(1), VIEW_OFFSET);
    decodedComplete.buffer.write(Uint32Array.of(0), VIEW_OFFSET);
    await fixture.run();
    const noDecodedTask = expectedReport(3, true, false);
    expect(noDecodedTask).toMatchObject({complete: 0, validity: 1, selectedCandidateIndex: 1});
    expect(noDecodedTask.table.map(row => [row.count, row.error])).toEqual([
      [0, NaN],
      [3, 0],
      [3, 0]
    ]);
    await report.expectReport(noDecodedTask);

    decodedComplete.buffer.write(Uint32Array.of(1), VIEW_OFFSET);
    codecComplete.buffer.write(Uint32Array.of(0), VIEW_OFFSET);
    await fixture.run();
    await report.expectReport(expectedReport(3, true, true, false));

    codecComplete.buffer.write(Uint32Array.of(1), VIEW_OFFSET);
    source.set([1, 8, 11]);
    decoded.set([-(2 ** -25), 8, 11]);
    sourceValues.buffer.write(source, VIEW_OFFSET);
    decodedValues.buffer.write(decoded, VIEW_OFFSET);
    parameters.buffer.write(Float32Array.of(1), VIEW_OFFSET);
    await fixture.run();
    const roundedDown = expectedReport(1);
    expect(roundedDown.table[0]).toMatchObject({count: 3, error: 1, withinTolerance: 0});
    expect(roundedDown).toMatchObject({complete: 1, validity: 1, selectedCandidateIndex: 1});
    await report.expectReport(roundedDown);
  } finally {
    fixture.destroy();
  }
});

it('rejects 7/10 disagreements at the lower binary32 tolerance and accepts the next float', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 10,
      height: 1,
      affine: [1, 0, 0, 0, 1, 0],
      pixelInterpretation: 'area'
    };
    const source = new Float32Array(10);
    const decoded = new Float32Array(10).fill(1, 0, 7);
    const band = {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: fixture.view('float32', source).view}
    } as const;
    const decodedValues = fixture.view('float32', decoded);
    const complete = fixture.view('uint32', Uint32Array.of(1));
    const parameters = fixture.view(
      'float32',
      getGPUAnalysisAwareCodecParameterValues({tolerance: 0.7})
    );
    const report = makeReport(fixture, 2);
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        grid,
        band,
        task: makeTask(fixture, grid, 'classification', 0.5),
        parameters: parameters.view,
        output: report.output,
        candidates: [
          {
            kind: 'decoded',
            band: {...band, storage: {...band.storage, values: decodedValues.view}},
            encodedByteLength: 8,
            status: {complete: complete.view}
          },
          {kind: 'uncompressed'}
        ]
      })
    );
    const mask = new Uint32Array(10).fill(1);
    const reference = classifyTaskResult(source, mask, 0.5);
    const expectedReport = (tolerance: number) =>
      evaluateCodecChoices('classification', tolerance, reference, [
        {result: classifyTaskResult(decoded, mask, 0.5), encodedByteLength: 8, approximate: true},
        {result: reference, encodedByteLength: 40, approximate: false}
      ]);
    const lower = Math.fround(0.7);
    const upper = 0.7000000476837158;
    expect(lower).toBe(0.699999988079071);
    await fixture.run();
    const rejected = expectedReport(lower);
    expect(rejected.table[0]).toMatchObject({error: lower, count: 10, withinTolerance: 0});
    expect(rejected.selectedCandidateIndex).toBe(1);
    await report.expectReport(rejected);

    parameters.buffer.write(Float32Array.of(upper));
    await fixture.run();
    const accepted = expectedReport(upper);
    expect(accepted.selectedCandidateIndex).toBe(0);
    await report.expectReport(accepted);

    decoded.fill(0, 5);
    decodedValues.buffer.write(decoded);
    parameters.buffer.write(Float32Array.of(0.5));
    await fixture.run();
    const exact = expectedReport(0.5);
    expect(exact.table[0]).toMatchObject({error: 0.5, withinTolerance: 1});
    await report.expectReport(exact);
  } finally {
    fixture.destroy();
  }
});
