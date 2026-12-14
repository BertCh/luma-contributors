// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {
  GPURasterBlockCodec,
  GPURasterNeuralTileCodec,
  GPURepresentationErrorReport,
  type GPURasterNeuralFieldModel,
  type GPURepresentationErrorReportTable
} from '@luma-contributors/analysis/raster-analysis';
import {requireTestDevice} from '@luma-contributors/analysis/testing';
import {expect, test} from 'vitest';
import {
  decodeBlockCodecOracle,
  encodeBlockCodecOracle
} from '../../../../analysis/test/gpu-raster/block-codec/block-codec-oracle';
import {
  decodeReferenceSlice,
  packReferenceModel,
  unpackReferenceModel
} from '../../../../analysis/test/gpu-raster/neural-tile-codec/neural-tile-codec-reference';
import {
  makeSpatialFixture,
  readFloats,
  readIntegers
} from '../../../../analysis/test/spatial-test-utils';
import {
  fromRecordedLensFile,
  getLensScenario,
  toRecordedLensFile
} from '../../../src/computation-lenses/registry-implementation';
import {
  getLensAdapterLabel,
  runLensScenario
} from '../../../src/computation-lenses/run-lens-scenario';
import {
  runRasterLens,
  type RasterLensSession
} from '../../../src/computation-lenses/scenarios/gpu-raster/raster-lens-harness';
import {createViewContext} from '../../../src/computation-views/registry/view-registry';
import {findViewNodes, getViewNodeText} from '../../../src/computation-views/view-node';
import {
  buildResultViewModel,
  renderResultView
} from '../../../src/computation-views/views/result-view';
import '../../../src/gpu-raster/computation-pack/reconstruction-error/reconstruction-error.lens';
import {getReconstructionErrorLensProps} from '../../../src/gpu-raster/computation-pack/reconstruction-error/reconstruction-error.run';
import {fitSingleFourierAdamStep, measureReconstructionError} from './reconstruction-error-oracle';

const GRID: GPURasterMetadata = {
  width: 7,
  height: 3,
  affine: [2, 0, 100, 0, -2, 200],
  pixelInterpretation: 'area'
};
const CELL_COUNT = 21;
const TILE_SIZE = 4;
const HALO_SIZE = 1;
const DATA_RANGE = 14;
const TOLERANCE = 0.5;
// prettier-ignore
const SOURCE = Float32Array.of(0, 99, 5, 0, 2, 14, 4, 5, 0, 5, 5, 6, 0, 9, 0, 5, 0, 5, 5, 11, 13);
const VALIDITY = new Uint32Array(CELL_COUNT).fill(1);
VALIDITY[1] = 0;

function expectNumbers(actual: ArrayLike<number>, expected: readonly number[], tolerance: number) {
  expect(actual.length).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isFinite(value)) {
      expect(Number.isFinite(actual[index]), `finite value at ${index}`).toBe(true);
      expect(Math.abs(actual[index] - value), `absolute error at ${index}`).toBeLessThanOrEqual(
        tolerance
      );
    } else {
      expect(actual[index], `nonfinite value at ${index}`).toBe(value);
    }
  }
}

test('archives both payloads and exact reconstruction words, and reports error on the shared footprint', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scenario = getLensScenario('gpu-raster.representation-error-report');
  if (!scenario) throw new Error('Reconstruction error scenario was not registered');
  const live = await runLensScenario(scenario, device);
  const encoded = toRecordedLensFile(live, {
    scenarioId: scenario.id,
    adapterLabel: getLensAdapterLabel(device),
    recordedAt: '2026-12-03T00:00:00.000Z',
    presentation: scenario.presentation
  });
  const {record, presentation} = fromRecordedLensFile(JSON.parse(JSON.stringify(encoded)));
  expect(record.captures?.runId).toBe(record.runId);
  const capture = (name: string) => {
    const original = live.captures?.snapshots.find(candidate => candidate.name === name);
    const archived = record.captures?.snapshots.find(candidate => candidate.name === name);
    if (!archived || !original) throw new Error(`Missing capture ${name}`);
    expect(archived.provenance).toBe('gpu-readback');
    expect(archived.values, name).toEqual(original.values);
    return archived;
  };
  const values = (name: string) => Array.from(capture(name).values);
  const words = (name: string) => {
    const archived = capture(name);
    expect(archived.elementType).toBe('u32');
    return Uint32Array.from(archived.values);
  };
  expect(capture('sourceValues').values).toEqual(SOURCE);
  expect(words('sourceValidity')).toEqual(VALIDITY);
  expect(values('errorParameters')).toEqual([TOLERANCE, DATA_RANGE]);
  expect(capture('neuralReconstruction').id).toBe(presentation?.primaryOutputCaptureId);
  for (const name of [
    'sourceValues',
    'sourceValidity',
    'blockReconstruction',
    'neuralReconstruction'
  ]) {
    expect(capture(name).geometry).toMatchObject({
      kind: 'raster',
      shape: [7, 3],
      affine: GRID.affine,
      rowDirection: 'south',
      pixelInterpretation: 'area',
      frameId: 'synthetic-rate-distortion-field',
      unit: 'm'
    });
  }
  const geometry = capture('sourceValues').geometry;
  if (geometry?.kind !== 'raster' || !geometry.affine || !geometry.pixelInterpretation)
    throw new Error('The archive must describe the decode footprint');
  const replayGrid: GPURasterMetadata = {
    width: geometry.shape[0],
    height: geometry.shape[1],
    affine: geometry.affine,
    pixelInterpretation: geometry.pixelInterpretation
  };
  expect(replayGrid).toEqual(GRID);
  const choice = (name: string) => record.choices.find(setting => setting.name === name)?.value;
  const numericChoice = (name: string) => {
    const value = choice(name);
    if (typeof value !== 'number') throw new Error(`Missing numeric archive setting ${name}`);
    return value;
  };
  const tileSize = numericChoice('tileSize');
  const haloSize = numericChoice('haloSize');
  const dataRange = numericChoice('dataRange');
  const tolerance = numericChoice('tolerance');
  expect([tileSize, haloSize, dataRange, tolerance]).toEqual([
    TILE_SIZE,
    HALO_SIZE,
    DATA_RANGE,
    TOLERANCE
  ]);
  expect(numericChoice('maximumIterations')).toBe(1);
  const encodedModel = choice('model');
  if (typeof encodedModel !== 'string') throw new Error('Missing neural model topology');
  const topology: unknown = JSON.parse(encodedModel);
  expect(topology).toEqual({
    bandCount: 1,
    hiddenWidths: [],
    encoding: {kind: 'fourier', frequencyCount: 1}
  });
  const model = topology as GPURasterNeuralFieldModel;
  expect(record.axes.keySpaces.find(space => space.id === 'tiles')).toMatchObject({
    shape: [2, 1],
    size: 2
  });
  expect(capture('representationBytes')).toMatchObject({
    keySpace: 'representations',
    components: 4,
    role: 'output'
  });
  // 21 samples and mask words, two 16-byte blocks, then two 8-byte models and one validity word.
  // The neural decoder additionally needs three float32 controls and two float32 basis words.
  expect(values('representationBytes')).toEqual([84, 84, 0, 168, 32, 0, 0, 32, 16, 4, 20, 40]);
  const primaryOutputCaptureId = presentation?.primaryOutputCaptureId;
  if (!primaryOutputCaptureId) throw new Error('Missing archived primary output');
  const context = createViewContext(record, {options: {primaryOutputCaptureId}});
  const result = renderResultView(buildResultViewModel(context), context);
  const findTable = (keySpace: string) =>
    findViewNodes(
      result,
      node => node.tag === 'table' && node.attributes['data-key-space'] === keySpace
    )[0];
  const totalsTable = findTable('field');
  expect(totalsTable).toBeDefined();
  const headers = findViewNodes(totalsTable, node => node.tag === 'th').map(getViewNodeText);
  const totals = findViewNodes(totalsTable, node => node.tag === 'td').map(getViewNodeText);
  expect(headers).toEqual(expect.arrayContaining(['Block codec bytes', 'Neural tile codec bytes']));
  expect(totals[headers.indexOf('Block codec bytes')]).toBe('32');
  expect(totals[headers.indexOf('Neural tile codec bytes')]).toBe('40');
  expect(getViewNodeText(findTable('representations'))).toContain('representationBytes');

  const blockPayload = words('blockCompressed');
  const neuralModels = words('neuralModels');
  const neuralPackedValidity = words('neuralPackedValidity');
  const denseControls = Float32Array.from(values('neuralDenseControls'));
  const frequencies = Float32Array.from(values('neuralFrequencies'));
  expect(blockPayload.byteLength).toBe(32);
  expect(neuralModels.byteLength + neuralPackedValidity.byteLength).toBe(20);
  expect(denseControls.byteLength + frequencies.byteLength).toBe(20);
  expect(frequencies).toEqual(Float32Array.of(0.5, 0));
  expect(neuralPackedValidity).toEqual(Uint32Array.of(0x1ffffd));

  const source = {values: SOURCE, validity: VALIDITY};
  const blockOracle = encodeBlockCodecOracle({...replayGrid, ...source});
  expect(Array.from(blockPayload)).toEqual(blockOracle.words);
  expect(values('blockCodecMaximumError')).toEqual(
    Array.from(new Float32Array(Uint32Array.from(blockOracle.maximumErrors).buffer))
  );
  const independentBlock = decodeBlockCodecOracle(
    blockOracle.words,
    replayGrid.width,
    replayGrid.height
  );
  expect(Array.from(words('blockReconstructionWords'))).toEqual(independentBlock.rasterBits);

  const basis: [number, number] = [frequencies[0], frequencies[1]];
  const fitted = fitSingleFourierAdamStep(replayGrid, tileSize, haloSize, source, basis);
  // Masked halos have (count, sum) = (14, 43) and (12, 74). The bias dominates both magnitudes.
  expectNumbers(
    fitted.map(weights => weights[2]),
    [0.86, 0.925],
    1e-12
  );
  const expectedNeuralModels = fitted.map((weights, tile) => {
    const expected = packReferenceModel(weights);
    const actual = neuralModels.subarray(2 * tile, 2 * tile + 2);
    expect(actual[1]).toBe(expected[1]);
    const unpacked = unpackReferenceModel(expected, 3);
    expectNumbers(unpackReferenceModel(actual, 3), unpacked, 0.00002);
    return [unpacked[0], unpacked[1], unpacked[2]] as const;
  });

  // The replay graph has only decoders. Every stored input comes from the serialized captures.
  const fixture = makeSpatialFixture(device);
  try {
    const cellCount = replayGrid.width * replayGrid.height;
    const createDecodeOutputs = () => ({
      values: fixture.view('float32', new Float32Array(cellCount)),
      validity: fixture.view('uint32', new Uint32Array(cellCount))
    });
    const block = createDecodeOutputs();
    const neural = createDecodeOutputs();
    const complete = fixture.view('uint32', Uint32Array.of(0));
    const approximation = fixture.view('uint32', Uint32Array.of(0));
    fixture.graph.add(
      new GPURasterBlockCodec({
        mode: 'decode',
        grid: replayGrid,
        compressed: fixture.view('uint32', blockPayload).view,
        output: {values: block.values.view, validity: block.validity.view}
      })
    );
    fixture.graph.add(
      new GPURasterNeuralTileCodec({
        mode: 'decode',
        grid: replayGrid,
        tileSize,
        haloSize,
        model,
        denseControls: fixture.view('float32', denseControls).view,
        frequencies: fixture.view('float32', frequencies).view,
        encoded: {
          models: fixture.view('uint32', neuralModels).view,
          validity: fixture.view('uint32', neuralPackedValidity).view
        },
        output: {
          values: neural.values.view,
          validity: neural.validity.view,
          status: {complete: complete.view, approximation: approximation.view}
        }
      })
    );
    const oneSidedCounts = addAsymmetricValidityReport(
      fixture,
      replayGrid,
      tileSize,
      {values: block.values.view, validity: block.validity.view},
      values('errorParameters')
    );
    await fixture.run();
    expect(await readIntegers(oneSidedCounts)).toEqual([11, 0, 1, 0, 8, 0, 0, 1]);
    expect(await readIntegers(complete.buffer)).toEqual([1]);
    expect(await readIntegers(approximation.buffer)).toEqual([1]);
    expect(values('blockCodecApproximation')).toEqual([1]);
    expect(values('neuralCodecComplete')).toEqual([1]);
    expect(values('neuralCodecApproximation')).toEqual([1]);
    expect(values('neuralCodecIterationCount')).toEqual([1]);
    expect(values('neuralCodecInvalidCount')).toEqual([0]);
    expect(values('neuralCodecConverged')).toEqual([0]);
    expect(values('neuralCodecIterationLimitReached')).toEqual([1]);
    const decoders = {block, neural};
    for (const [name, output] of Object.entries(decoders)) {
      const decodedValues = await readFloats(output.values.buffer);
      const decodedValidity = await readIntegers(output.validity.buffer);
      expect(await readIntegers(output.values.buffer)).toEqual(
        Array.from(words(`${name}ReconstructionWords`))
      );
      expect(decodedValues).toEqual(values(`${name}Reconstruction`));
      expect(decodedValidity).toEqual(Array.from(VALIDITY));
      expect(decodedValidity).toEqual(values(`${name}ReconstructionValidity`));
      expect(decodedValues[1]).toBeNaN();
      const expected = measureReconstructionError(
        replayGrid.width,
        replayGrid.height,
        tileSize,
        source,
        {values: decodedValues, validity: decodedValidity},
        dataRange,
        tolerance
      );
      for (const [scope, rows] of [
        ['Tile', expected.tiles],
        ['Global', [expected.global]]
      ] as const) {
        const metrics = capture(`${name}${scope}Metrics`);
        expect(metrics).toMatchObject({elementType: 'f32', components: 4});
        expectNumbers(
          metrics.values,
          rows.flatMap(row => row.metrics),
          0.0002
        );
        expect(values(`${name}${scope}Counts`)).toEqual(rows.flatMap(row => row.counts));
        expect(values(`${name}${scope}Diagnostics`)).toEqual(rows.flatMap(row => row.diagnostics));
      }
      expect(values(`${name}TileCounts`)).toEqual([11, 1, 0, 0, 9, 0, 0, 0]);
      expect(values(`${name}ReportComplete`)).toEqual([1]);
      expect(values(`${name}ReportValidity`)).toEqual([1]);
      expect(values(`${name}ReportInvalidCount`)).toEqual([1]);
    }

    const independentNeural = decodeReferenceSlice(
      replayGrid,
      replayGrid,
      tileSize,
      haloSize,
      {models: expectedNeuralModels, validity: VALIDITY},
      basis
    );
    const neuralValues = values('neuralReconstruction');
    expectNumbers(neuralValues, independentNeural, 0.00005);
    // Cells 0 and 2 lie outside the seam and have different phases in the fitted left model.
    expect(Math.abs(neuralValues[0] - neuralValues[2])).toBeGreaterThan(0.1);
    expect(values('blockTileMetrics').slice(0, 4)).toEqual([0, 0, Infinity, 0]);
    expect(values('blockTileMetrics')[4]).toBeGreaterThan(0);
    expect(Number.isFinite(values('neuralTileMetrics')[2])).toBe(true);
    expect(Number.isFinite(values('neuralTileMetrics')[6])).toBe(true);
  } finally {
    fixture.destroy();
  }
}, 120_000);

function addAsymmetricValidityReport(
  fixture: ReturnType<typeof makeSpatialFixture>,
  grid: GPURasterMetadata,
  tileSize: number,
  reconstruction: {values: GraphDataView<'float32'>; validity: GraphDataView<'uint32'>},
  parameters: number[]
) {
  // The block decode masks cell 1. Changing only reference validity produces opposite cases
  // in distinct tiles so a swap cannot hide behind the equal global totals.
  const referenceValidity = VALIDITY.slice();
  referenceValidity[1] = 1;
  referenceValidity[4] = 0;
  const tilesCount = fixture.view('uint32', new Uint32Array(8));
  const table = (
    length: number,
    counts = fixture.view('uint32', new Uint32Array(4 * length))
  ): GPURepresentationErrorReportTable => ({
    metrics: fixture.graph.createDataView(
      fixture.view('float32', new Float32Array(4 * length)).view.buffer,
      {format: 'float32x4', length}
    ),
    counts: fixture.graph.createDataView(counts.view.buffer, {format: 'uint32x4', length}),
    diagnostics: fixture.graph.createDataView(
      fixture.view('uint32', new Uint32Array(4 * length)).view.buffer,
      {format: 'uint32x4', length}
    )
  });
  const statusWord = () => fixture.view('uint32', Uint32Array.of(0)).view;
  fixture.graph.add(
    new GPURepresentationErrorReport({
      id: 'asymmetric-validity',
      grid,
      tileSize,
      parameters: fixture.view('float32', Float32Array.from(parameters)).view,
      reference: {
        id: 'asymmetric-source',
        format: 'float32',
        storage: {kind: 'buffer', values: fixture.view('float32', SOURCE).view},
        validity: fixture.view('uint32', referenceValidity).view
      },
      reconstructed: {
        id: 'block-decode',
        format: 'float32',
        storage: {kind: 'buffer', values: reconstruction.values},
        validity: reconstruction.validity
      },
      output: {
        tiles: table(2, tilesCount),
        global: table(1),
        status: {complete: statusWord(), validity: statusWord(), invalidCount: statusWord()}
      }
    })
  );
  return tilesCount.buffer;
}

test('captures and evaluates packed subviews without touching their aligned sentinel prefixes', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = getReconstructionErrorLensProps(device);
  const prefixBytes = 256;
  const prefixWords = prefixBytes / Uint32Array.BYTES_PER_ELEMENT;
  const sentinel = 0xa5a5a5a5;
  const paddedNames = ['block', 'neural'].flatMap(codec => [
    `${codec}Reconstruction`,
    ...['Tile', 'Global'].flatMap(scope =>
      ['Metrics', 'Counts', 'Diagnostics'].map(column => `${codec}${scope}${column}`)
    )
  ]);
  const record = await runRasterLens({
    ...props,
    build: session => {
      const output: RasterLensSession['output'] = (
        name,
        format,
        captureSpec,
        length = CELL_COUNT
      ) => {
        if (!paddedNames.includes(name)) return session.output(name, format, captureSpec, length);
        const storage = new Uint32Array(prefixWords + length);
        storage.fill(sentinel, 0, prefixWords);
        const backing = session.input(`${name}Storage`, 'uint32', storage, false);
        const view = session.graph.createDataView(backing.buffer, {
          format,
          length,
          byteOffset: prefixBytes
        });
        if (captureSpec !== false) session.capture(name, view, captureSpec);
        session.capture(
          `${name}Prefix`,
          session.graph.createDataView(backing.buffer, {
            format: 'uint32',
            length: prefixWords
          })
        );
        return view;
      };
      return props.build({...session, output});
    }
  });
  const captureValues = (name: string) => {
    const capture = record.captures?.snapshots.find(candidate => candidate.name === name);
    if (!capture) throw new Error(`Missing capture ${name}`);
    return capture.values;
  };
  const values = (name: string) => Array.from(captureValues(name));
  for (const name of paddedNames) {
    expect(values(`${name}Prefix`), name).toEqual(new Array(prefixWords).fill(sentinel));
  }
  for (const codec of ['block', 'neural']) {
    const reconstruction = captureValues(`${codec}Reconstruction`);
    if (!(reconstruction instanceof Float32Array)) throw new Error('Expected float32 capture');
    expect(values(`${codec}ReconstructionWords`)).toEqual(
      Array.from(
        new Uint32Array(reconstruction.buffer, reconstruction.byteOffset, reconstruction.length)
      )
    );
    const expected = measureReconstructionError(
      GRID.width,
      GRID.height,
      TILE_SIZE,
      {values: SOURCE, validity: VALIDITY},
      {values: reconstruction, validity: values(`${codec}ReconstructionValidity`)},
      DATA_RANGE,
      TOLERANCE
    );
    for (const [scope, rows] of [
      ['Tile', expected.tiles],
      ['Global', [expected.global]]
    ] as const) {
      expectNumbers(
        values(`${codec}${scope}Metrics`),
        rows.flatMap(row => row.metrics),
        0.0002
      );
      expect(values(`${codec}${scope}Counts`)).toEqual(rows.flatMap(row => row.counts));
      expect(values(`${codec}${scope}Diagnostics`)).toEqual(rows.flatMap(row => row.diagnostics));
    }
  }
}, 120_000);
