// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createGPUCopyCommandNode} from '@luma.gl/graph/gpu-core';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {expect, it} from 'vitest';
import {
  GET_ORDERED_KEY_WGSL,
  IS_FINITE_VALUE_WGSL
} from '../../../src/analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {
  getGPUAnalysisAwareCodecParameterValues,
  GPUAnalysisAwareCodecSelection,
  type GPUAnalysisAwareCodecCandidate,
  type GPUAnalysisAwareCodecTask
} from '../../../src/raster-analysis/analysis-aware-codec/index';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readIntegers} from '../../spatial-test-utils';
import {decodeBlockCodecOracle, encodeBlockCodecOracle} from '../block-codec/block-codec-oracle';
import {
  classifyTaskResult,
  evaluateCodecChoices,
  getMaximumTaskResult
} from './analysis-aware-codec-reference';
import {getFocalTaskResult, makeQuantizedFocalFixture} from './compressed-focal-reference';
import {getCoreFocalResults, makeCoreFocalFixture} from './core-window-reference';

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
    async expectReport(expected: ReturnType<typeof evaluateCodecChoices>) {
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
      const errorWords = expected.table.map(({error: value}) =>
        Number.isNaN(value) ? 0x7fc00000 : new Uint32Array(Float32Array.of(value).buffer)[0]
      );
      const canaryWord = new Uint32Array(Float32Array.of(CANARY).buffer)[0];
      expect(await readIntegers(error.buffer, VIEW_OFFSET)).toEqual([...errorWords, canaryWord]);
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

/** Decode-then-evaluate adapter for the dense reference route in the compressed focal test. */
function makeFocalTask(
  grid: GPURasterMetadata,
  {radius, statistic}: NonNullable<GPUAnalysisAwareCodecTask['compressedFocal']>,
  limitThrees: boolean
): GPUAnalysisAwareCodecTask {
  const rowCount = grid.width * grid.height;
  return {
    kind: 'statistic',
    rowCount,
    estimatedCommandNodeCount: 1,
    getCommandNodes(graph, {id, band, result}) {
      if (!band.validity) throw new Error('Focal test adapter requires the fixture mask');
      return [
        createWGSLKernelNode(graph, {
          id,
          operation: 'AnalysisAwareCodecFixtureTask',
          variant: 'dense-focal',
          invocationCount: rowCount,
          bindings: [
            {name: 'sourceValues', view: band.storage.values, type: 'u32', access: 'read'},
            {name: 'sourceMask', view: band.validity, type: 'u32', access: 'read'},
            {name: 'values', view: result.values, type: 'u32', access: 'read_write'},
            {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
            {name: 'complete', view: result.status.complete, type: 'u32', access: 'read_write'}
          ],
          declarations: /* wgsl */ `${GET_ORDERED_KEY_WGSL}
override WIDTH: u32;
override HEIGHT: u32;
override RADIUS: i32;`,
          constants: {WIDTH: grid.width, HEIGHT: grid.height, RADIUS: radius},
          body: /* wgsl */ `
  let centerRow = i32(index / WIDTH);
  let centerColumn = i32(index % WIDTH);
  var found = false;
  var extreme = 0u;
  var extremeKey = 0u;
  for (var deltaRow = -RADIUS; deltaRow <= RADIUS; deltaRow += 1i) {
    let row = centerRow + deltaRow;
    if (row < 0i || row >= i32(HEIGHT)) { continue; }
    for (var deltaColumn = -RADIUS; deltaColumn <= RADIUS; deltaColumn += 1i) {
      let column = centerColumn + deltaColumn;
      if (column < 0i || column >= i32(WIDTH)) { continue; }
      let cell = u32(row) * WIDTH + u32(column);
      let word = sourceValues[sourceValuesOffset + cell];
      if (sourceMask[sourceMaskOffset + cell] != 0u && (word & 0x7fffffffu) < 0x7f800000u) {
        let key = getOrderedKey(bitcast<f32>(word));
        if (!found || key ${statistic === 'minimum' ? '<' : '>'} extremeKey) {
          extreme = word;
          extremeKey = key;
        }
        found = true;
      }
    }
  }
  values[valuesOffset + index] = select(0x7fc00000u, extreme, found);
  validity[validityOffset + index] = u32(found);
  if (index == 0u) {
    ${
      limitThrees
        ? /* wgsl */ `
    // Model one scratch slot for the valid values equal to 3 in this fixed fixture.
    var matchingCount = 0u;
    for (var cell = 0u; cell < WIDTH * HEIGHT; cell += 1u) {
      if (sourceMask[sourceMaskOffset + cell] != 0u &&
          sourceValues[sourceValuesOffset + cell] == 0x40400000u) {
        matchingCount += 1u;
      }
    }
    complete[completeOffset] = u32(matchingCount <= 1u);`
        : 'complete[completeOffset] = 1u;'
    }
  }`
        })
      ];
    }
  };
}

function makeFocalComparison(
  fixture: Fixture,
  grid: GPURasterMetadata,
  source: Float32Array,
  mask: Uint32Array,
  options: NonNullable<GPUAnalysisAwareCodecTask['compressedFocal']>,
  tolerance: number,
  {
    certificate = 1,
    limitThrees = false,
    core
  }: {certificate?: 0 | 1; limitThrees?: boolean; core?: GPUAnalysisAwareCodecTask['core']} = {}
) {
  const sourceMask = fixture.view('uint32', mask, VIEW_OFFSET);
  const parameters = fixture.view('float32', Float32Array.of(tolerance), VIEW_OFFSET);
  const complete = fixture.view('uint32', Uint32Array.of(certificate), VIEW_OFFSET);
  const band = {
    id: 'source',
    format: 'float32',
    storage: {kind: 'buffer', values: fixture.view('float32', source, VIEW_OFFSET).view},
    validity: sourceMask.view
  } as const;
  const denseTask = {
    ...makeFocalTask(grid, options, limitThrees),
    ...(core === undefined ? {} : {core})
  };
  const denseReport = makeReport(fixture, 2);
  const compressedReport = makeReport(fixture, 2);
  fixture.graph.add(
    new GPUAnalysisAwareCodecSelection({
      id: 'dense-focal',
      grid,
      band,
      task: denseTask,
      candidates: [{kind: 'uncompressed'}, {kind: 'bc4'}],
      parameters: parameters.view,
      output: denseReport.output
    })
  );
  fixture.graph.add(
    new GPUAnalysisAwareCodecSelection({
      id: 'compressed-focal',
      grid,
      band,
      task: {...denseTask, compressedFocal: options},
      candidates: [{kind: 'uncompressed'}, {kind: 'bc4', status: {complete: complete.view}}],
      parameters: parameters.view,
      output: compressedReport.output
    })
  );
  return {
    sourceMask,
    parameters,
    async expectReports(expected: ReturnType<typeof evaluateCodecChoices>) {
      await denseReport.expectReport(expected);
      await compressedReport.expectReport(expected);
    }
  };
}

it.each([
  {radius: 0, statistic: 'maximum', sign: 1, expectedCount: 14},
  {radius: 1, statistic: 'minimum', sign: 1, expectedCount: 18},
  {radius: 1, statistic: 'maximum', sign: 1, expectedCount: 18},
  {radius: 1, statistic: 'maximum', sign: -1, expectedCount: 18}
] as const)('matches decode-then-evaluate for focal $statistic at radius $radius with sign $sign', async ({
  radius,
  statistic,
  sign,
  expectedCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, source: positiveSource, mask} = makeQuantizedFocalFixture();
    const source = Float32Array.from(positiveSource, value => sign * value);
    // The positive radius-one maxima hide quantization. Reversing the sign exposes it.
    const hidesQuantization = radius === 1 && statistic === 'maximum' && sign === 1;
    const expectedError = hidesQuantization ? 0 : positiveSource[14] - 3;
    const initialParameters = Float32Array.of(expectedError);
    const parameterWords = new Uint32Array(initialParameters.buffer);
    parameterWords[0] = Math.max(0, parameterWords[0] - 1);
    const initialTolerance = initialParameters[0];
    const {sourceMask, parameters, expectReports} = makeFocalComparison(
      fixture,
      grid,
      source,
      mask,
      {radius, statistic},
      initialTolerance
    );

    const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
    const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
    expect(decoded.values[14]).toBe(sign * 3);
    expect(decoded.values[15]).toBe(sign * 4);
    const reference = getFocalTaskResult(grid, source, mask, radius, statistic);
    const decodedTask = getFocalTaskResult(
      grid,
      decoded.values,
      decoded.validity,
      radius,
      statistic
    );
    if (radius === 1 && sign === 1) {
      // The masked center sees column 3 across a block boundary, while column 6 has no support.
      expect(reference.rows.slice(11, 14)).toEqual(
        statistic === 'minimum' ? [3, 20, undefined] : [22, 22, undefined]
      );
    }
    if (sign === -1) {
      expect(reference.rows[14]).toBe(source[14]);
      expect(decodedTask.rows[14]).toBe(-3);
    }
    const emptyTask = {rows: new Array<undefined>(source.length).fill(undefined), complete: true};
    const expected = (tolerance: number, empty = false) => {
      const baseline = empty ? emptyTask : reference;
      return evaluateCodecChoices('statistic', tolerance, baseline, [
        {result: baseline, encodedByteLength: source.length * 8, approximate: false},
        {result: empty ? emptyTask : decodedTask, encodedByteLength: 32, approximate: true}
      ]);
    };
    await fixture.run();
    const initial = expected(initialTolerance);
    const initialPass = Number(expectedError === 0);
    expect(initial.table[1]).toMatchObject({
      count: expectedCount,
      error: expectedError,
      withinTolerance: initialPass
    });
    expect(initial).toMatchObject({
      selectedCandidateIndex: initialPass,
      complete: 1,
      approximation: initialPass
    });
    await expectReports(initial);

    if (expectedError !== 0) {
      parameters.buffer.write(Float32Array.of(expectedError), VIEW_OFFSET);
      await fixture.run();
      const inclusive = expected(expectedError);
      expect(inclusive.table[1].withinTolerance).toBe(1);
      expect(inclusive).toMatchObject({selectedCandidateIndex: 1, complete: 1, approximation: 1});
      await expectReports(inclusive);
    }

    sourceMask.buffer.write(new Uint32Array(mask.length), VIEW_OFFSET);
    await fixture.run();
    const empty = expected(expectedError, true);
    expect(empty).toMatchObject({selectedCandidateIndex: 0xffffffff, complete: 0, validity: 0});
    await expectReports(empty);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {window: 'interior', statistic: 'minimum', sign: 1, count: 9, hasError: false},
  {window: 'interior', statistic: 'maximum', sign: -1, count: 9, hasError: false},
  {window: 'singleCenter', statistic: 'minimum', sign: 1, count: 1, hasError: true},
  {window: 'emptyWidth', statistic: 'minimum', sign: 1, count: 0, hasError: false},
  {window: 'emptyHeight', statistic: 'maximum', sign: -1, count: 0, hasError: false},
  {window: 'full', statistic: 'minimum', sign: 1, count: 17, hasError: true},
  {window: 'omitted', statistic: 'minimum', sign: 1, count: 17, hasError: true}
] as const)('matches dense focal $statistic and a CPU result crop for the $window window', async ({
  window,
  statistic,
  sign,
  count,
  hasError
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, source, mask, core: interior} = makeCoreFocalFixture(sign);
    const core = {
      interior,
      singleCenter: {column: 0, row: 2, width: 1, height: 1},
      emptyWidth: {...interior, column: grid.width, width: 0},
      emptyHeight: {...interior, row: grid.height, height: 0},
      full: {column: 0, row: 0, width: grid.width, height: grid.height},
      omitted: undefined
    }[window];
    const options = {radius: 1, statistic};
    const comparison = makeFocalComparison(fixture, grid, source, mask, options, 0, {core});
    const getExpected = (tolerance: number) => {
      const {reference, result, encodedByteLength} = getCoreFocalResults(
        grid,
        source,
        mask,
        options,
        core
      );
      return evaluateCodecChoices('statistic', tolerance, reference, [
        {result: reference, encodedByteLength: source.length * 8, approximate: false},
        {result, encodedByteLength, approximate: true}
      ]);
    };
    const expected = getExpected(0);
    const error = hasError ? source[14] - 3 : 0;
    expect(expected.table[1]).toMatchObject({
      count,
      error: count === 0 ? NaN : error,
      withinTolerance: Number(count > 0 && !hasError)
    });
    expect(expected).toMatchObject({
      selectedCandidateIndex: count === 0 ? 0xffffffff : Number(!hasError),
      complete: Number(count > 0),
      validity: Number(count > 0),
      approximation: Number(count > 0 && !hasError)
    });
    await fixture.run();
    await comparison.expectReports(expected);

    if (window === 'singleCenter') {
      const tolerance = Float32Array.of(error);
      const words = new Uint32Array(tolerance.buffer);
      words[0]--;
      comparison.parameters.buffer.write(tolerance, VIEW_OFFSET);
      await fixture.run();
      const below = getExpected(tolerance[0]);
      expect(below.selectedCandidateIndex).toBe(0);
      await comparison.expectReports(below);

      comparison.parameters.buffer.write(Float32Array.of(error), VIEW_OFFSET);
      await fixture.run();
      const inclusive = getExpected(error);
      expect(inclusive.selectedCandidateIndex).toBe(1);
      await comparison.expectReports(inclusive);
    }
  } finally {
    fixture.destroy();
  }
});

it('scores a core surrounded by halo using the compact core width and full-grid row stride', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 5,
      height: 4,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    // The 0..7 block's untrimmed palette has error 1/8 at cell 11. Either trimmed palette
    // moves an endpoint by 7/32. The other block is constant, including its halo centers.
    const source = Float32Array.of(
      0,
      1,
      2,
      3,
      20,
      4,
      5,
      6,
      7,
      20,
      3,
      3.125,
      0,
      7,
      20,
      4,
      5,
      6,
      7,
      20
    );
    const mask = new Uint32Array(source.length).fill(1);
    const core = {column: 1, row: 1, width: 2, height: 2};
    const options = {radius: 0, statistic: 'minimum'} as const;
    const comparison = makeFocalComparison(fixture, grid, source, mask, options, 0, {core});
    const whole = getCoreFocalResults(grid, source, mask, options);
    expect(
      whole.reference.rows.flatMap((value, cell) =>
        value === whole.result.rows[cell] ? [] : [cell]
      )
    ).toEqual([11]);
    const {reference, result, encodedByteLength} = getCoreFocalResults(
      grid,
      source,
      mask,
      options,
      core
    );
    expect(reference.rows).toEqual([5, 6, 3.125, 0]);
    expect(result.rows).toEqual([5, 6, 3, 0]);
    const expected = evaluateCodecChoices('statistic', 0, reference, [
      {result: reference, encodedByteLength: source.length * 8, approximate: false},
      {result, encodedByteLength, approximate: true}
    ]);
    expect(expected.table[1]).toMatchObject({count: 4, error: 0.125, withinTolerance: 0});
    expect(expected.selectedCandidateIndex).toBe(0);
    await fixture.run();
    await comparison.expectReports(expected);
  } finally {
    fixture.destroy();
  }
});

it('uses exact error and explicit task validity for a caller-decoded core center', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 3,
      height: 3,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const core = {column: 1, row: 1, width: 1, height: 1};
    const center = 4;
    const source = new Float32Array(9).fill(1);
    const sourceMask = new Uint32Array(source.length).fill(1);
    const decoded = source.slice();
    decoded[center] = -(2 ** -25);
    const decodedMask = fixture.view('uint32', sourceMask, VIEW_OFFSET);
    const decodedValues = fixture.view('float32', decoded, VIEW_OFFSET);
    const band = {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: fixture.view('float32', source, VIEW_OFFSET).view},
      validity: fixture.view('uint32', sourceMask, VIEW_OFFSET).view
    } as const;
    const complete = fixture.view('uint32', Uint32Array.of(1), VIEW_OFFSET).view;
    const parameters = fixture.view('float32', Float32Array.of(1), VIEW_OFFSET);
    const report = makeReport(fixture, 2);
    fixture.graph.add(
      new GPUAnalysisAwareCodecSelection({
        grid,
        band,
        task: {
          kind: 'statistic',
          rowCount: source.length,
          core,
          estimatedCommandNodeCount: 1,
          getCommandNodes(graph, {id, band, result}) {
            if (!band.validity) throw new Error('Core validity fixture requires an explicit mask');
            return [
              createWGSLKernelNode(graph, {
                id,
                operation: 'AnalysisAwareCodecFixtureTask',
                variant: 'copy-payload-and-validity',
                invocationCount: this.rowCount,
                bindings: [
                  {name: 'sourceValues', view: band.storage.values, type: 'u32', access: 'read'},
                  {name: 'sourceValidity', view: band.validity, type: 'u32', access: 'read'},
                  {name: 'values', view: result.values, type: 'u32', access: 'read_write'},
                  {name: 'validity', view: result.validity, type: 'u32', access: 'read_write'},
                  {
                    name: 'complete',
                    view: result.status.complete,
                    type: 'u32',
                    access: 'read_write'
                  }
                ],
                body: /* wgsl */ `
  values[valuesOffset + index] = sourceValues[sourceValuesOffset + index];
  validity[validityOffset + index] = sourceValidity[sourceValidityOffset + index];
  if (index == 0u) { complete[completeOffset] = 1u; }`
              })
            ];
          }
        },
        candidates: [
          {
            kind: 'decoded',
            band: {
              ...band,
              storage: {kind: 'buffer', values: decodedValues.view},
              validity: decodedMask.view
            },
            encodedByteLength: 8,
            status: {complete}
          },
          {kind: 'uncompressed'}
        ],
        parameters: parameters.view,
        output: report.output
      })
    );
    const reference = {rows: [source[center]], complete: true};
    const getExpected = (tolerance: number, candidateValue: number | undefined) =>
      evaluateCodecChoices('statistic', tolerance, reference, [
        {result: {rows: [candidateValue], complete: true}, encodedByteLength: 8, approximate: true},
        {result: reference, encodedByteLength: source.length * 8, approximate: false}
      ]);

    // The exact error is 1 + 2^-25. Its report word is 0x3f800000.
    const roundedDown = getExpected(1, decoded[center]);
    expect(roundedDown.table[0]).toMatchObject({count: 1, error: 1, withinTolerance: 0});
    expect(roundedDown.selectedCandidateIndex).toBe(1);
    await fixture.run();
    await report.expectReport(roundedDown);

    const nextTolerance = 1 + 2 ** -23;
    parameters.buffer.write(Float32Array.of(nextTolerance), VIEW_OFFSET);
    const accepted = getExpected(nextTolerance, decoded[center]);
    expect(accepted.selectedCandidateIndex).toBe(0);
    await fixture.run();
    await report.expectReport(accepted);

    // The payloads at the core center are now both 1, and only the source is valid.
    decodedValues.buffer.write(source, VIEW_OFFSET);
    decodedMask.buffer.write(
      Uint32Array.of(0),
      VIEW_OFFSET + center * Uint32Array.BYTES_PER_ELEMENT
    );
    const missing = getExpected(nextTolerance, undefined);
    expect(missing.table[0]).toMatchObject({count: 1, error: Infinity, withinTolerance: 0});
    expect(missing.selectedCandidateIndex).toBe(1);
    await fixture.run();
    await report.expectReport(missing);
  } finally {
    fixture.destroy();
  }
});

it('rejects an incomplete BC4 task even when the dense source task completed', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {grid, source, mask} = makeQuantizedFocalFixture();
    const tolerance = 0.5;
    const options = {radius: 0, statistic: 'maximum'} as const;
    const comparison = makeFocalComparison(fixture, grid, source, mask, options, tolerance, {
      certificate: 0,
      limitThrees: true
    });
    const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
    const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
    const reference = getFocalTaskResult(grid, source, mask, options.radius, options.statistic);
    const result = getFocalTaskResult(
      grid,
      decoded.values,
      decoded.validity,
      options.radius,
      options.statistic
    );
    expect(reference.rows.filter(value => value === 3)).toHaveLength(1);
    expect(result.rows.filter(value => value === 3)).toHaveLength(2);
    const fallback = {result: reference, encodedByteLength: source.length * 8, approximate: false};
    const blockCandidate = {result, encodedByteLength: 32, approximate: true};
    expect(
      evaluateCodecChoices('statistic', tolerance, reference, [fallback, blockCandidate])
    ).toMatchObject({selectedCandidateIndex: 1, complete: 1});
    const expected = evaluateCodecChoices('statistic', tolerance, reference, [
      fallback,
      {...blockCandidate, result: {...result, complete: false}}
    ]);
    expect(expected).toMatchObject({selectedCandidateIndex: 0, complete: 0, validity: 1});
    expect(expected.table[0]).toMatchObject({count: 14, error: 0, validity: 1, withinTolerance: 1});
    expect(expected.table[1]).toMatchObject({
      count: 0,
      error: NaN,
      validity: 0,
      withinTolerance: 0
    });
    await fixture.run();
    await comparison.expectReports(expected);
  } finally {
    fixture.destroy();
  }
});

it('uses radius two to reach the only valid cell across a compressed block row', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid: GPURasterMetadata = {
      width: 5,
      height: 5,
      affine: [1, 0, 0, 0, -1, 0],
      pixelInterpretation: 'area'
    };
    const source = new Float32Array(25).fill(NaN);
    const mask = new Uint32Array(25);
    source[24] = 17;
    mask[24] = 1;
    const options = {radius: 2, statistic: 'minimum'} as const;
    const comparison = makeFocalComparison(fixture, grid, source, mask, options, 0);
    const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
    const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
    const reference = getFocalTaskResult(grid, source, mask, options.radius, options.statistic);
    const result = getFocalTaskResult(
      grid,
      decoded.values,
      decoded.validity,
      options.radius,
      options.statistic
    );
    expect(reference.rows[14]).toBe(17);
    expect(getFocalTaskResult(grid, source, mask, 1, 'minimum').rows[14]).toBeUndefined();
    expect(result.rows).toEqual(reference.rows);
    const expected = evaluateCodecChoices('statistic', 0, reference, [
      {result: reference, encodedByteLength: 200, approximate: false},
      {result, encodedByteLength: 64, approximate: true}
    ]);
    expect(expected.table[1]).toMatchObject({count: 9, error: 0, withinTolerance: 1});
    expect(expected.selectedCandidateIndex).toBe(1);
    await fixture.run();
    await comparison.expectReports(expected);
  } finally {
    fixture.destroy();
  }
});

it('preserves the smaller subnormal endpoint in a positive-radius minimum at zero tolerance', async () => {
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
    const source = new Float32Array(Uint32Array.of(2, 1, 0x7fc00000).buffer);
    const mask = Uint32Array.of(1, 1, 0);
    const options = {radius: 1, statistic: 'minimum'} as const;
    const comparison = makeFocalComparison(fixture, grid, source, mask, options, 0);
    const encoded = encodeBlockCodecOracle({...grid, values: source, validity: mask});
    const decoded = decodeBlockCodecOracle(encoded.words, grid.width, grid.height);
    const reference = getFocalTaskResult(grid, source, mask, options.radius, options.statistic);
    const result = getFocalTaskResult(
      grid,
      decoded.values,
      decoded.validity,
      options.radius,
      options.statistic
    );
    expect(decoded.values.slice(0, 2)).toEqual([2 ** -148, 2 ** -149]);
    expect(reference.rows).toEqual([2 ** -149, 2 ** -149, 2 ** -149]);
    expect(result.rows).toEqual(reference.rows);
    const expected = evaluateCodecChoices('statistic', 0, reference, [
      {result: reference, encodedByteLength: 24, approximate: false},
      {result, encodedByteLength: 16, approximate: true}
    ]);
    expect(expected.table[1]).toMatchObject({count: 3, error: 0, withinTolerance: 1});
    expect(expected.selectedCandidateIndex).toBe(1);
    await fixture.run();
    await comparison.expectReports(expected);
  } finally {
    fixture.destroy();
  }
});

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
    const classCoreReport = makeReport(fixture, candidates.length);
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
        id: 'core-classes',
        grid,
        band,
        candidates,
        task: {
          ...makeTask(fixture, grid, 'classification', threshold, true),
          core: {column: 1, row: 0, width: 4, height: 3}
        },
        parameters: classParameters.view,
        output: classCoreReport.output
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
    const cropClasses = (task: typeof referenceClasses) => ({
      ...task,
      rows: task.rows.filter((_, index) => index % grid.width !== 0)
    });
    const coreClasses = compare(
      'classification',
      0,
      cropClasses(referenceClasses),
      cropClasses(decodedClasses)
    );
    expect(coreClasses.table[1]).toMatchObject({count: 7, error: 0, withinTolerance: 1});
    expect(coreClasses.selectedCandidateIndex).toBe(1);
    await classCoreReport.expectReport(coreClasses);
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
