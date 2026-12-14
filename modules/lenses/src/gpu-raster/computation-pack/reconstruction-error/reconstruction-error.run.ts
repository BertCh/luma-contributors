// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {getGPUAdamStepParameterValues} from '@luma-contributors/analysis/analysis-core';
import {
  getGPURasterBlockCodecLayout,
  getGPURasterNeuralTileCodecLayout,
  getGPURepresentationErrorReportParameterValues,
  initializeGPURasterNeuralField,
  RASTER_BLOCK_CODEC_EDGE,
  type GPURasterNeuralFieldModel,
  type GPURepresentationErrorReportOutput,
  type GPURepresentationErrorReportTable
} from '@luma-contributors/analysis/raster-analysis';
import {
  runRasterLens,
  type RasterLensSession,
  type RunRasterLensProps
} from '../../../computation-lenses/scenarios/gpu-raster/raster-lens-harness';
import {RECONSTRUCTION_ERROR_FORMULA} from './operators';
import {runExample} from './reconstruction-error.example';
import {
  RASTER_RECONSTRUCTION_ERROR_DATASET,
  RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID,
  RASTER_RECONSTRUCTION_ERROR_TITLE
} from './reconstruction-error-metadata';

const GRID: GPURasterMetadata = {
  width: 7,
  height: 3,
  affine: [2, 0, 100, 0, -2, 200],
  pixelInterpretation: 'area'
};
// prettier-ignore
const SOURCE_VALUES = [0, 99, 5, 0, 2, 14, 4, 5, 0, 5, 5, 6, 0, 9, 0, 5, 0, 5, 5, 11, 13];
const SOURCE_VALIDITY = SOURCE_VALUES.map((_, cell) => Number(cell !== 1));
const TILE_SIZE = RASTER_BLOCK_CODEC_EDGE;
const HALO_SIZE = 1;
const MAXIMUM_ITERATIONS = 1;
const MODEL: GPURasterNeuralFieldModel = {
  bandCount: 1,
  hiddenWidths: [],
  encoding: {kind: 'fourier', frequencyCount: 1}
};
const ERROR_SETTINGS = {dataRange: 14, tolerance: 0.5};
const BLOCK_LAYOUT = getGPURasterBlockCodecLayout(GRID);
const NEURAL_LAYOUT = getGPURasterNeuralTileCodecLayout(GRID, MODEL, TILE_SIZE, HALO_SIZE);
const BYTES_PER_WORD = Uint32Array.BYTES_PER_ELEMENT;

/** Runs the fixed synthetic comparison and returns its recorded GPU captures. */
export async function run(device: Device) {
  return runRasterLens(getReconstructionErrorLensProps(device));
}

/** Describes the fixture and its graph build for the raster lens host. */
export function getReconstructionErrorLensProps(device: Device): RunRasterLensProps {
  return {
    device,
    scenarioId: RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID,
    domain: 'gpu-raster',
    label: RASTER_RECONSTRUCTION_ERROR_TITLE,
    grid: GRID,
    coordinateModel: 'projected',
    unit: 'm',
    frameId: RASTER_RECONSTRUCTION_ERROR_DATASET.id,
    dataset: {id: RASTER_RECONSTRUCTION_ERROR_DATASET.id, version: '1'},
    formulas: [RECONSTRUCTION_ERROR_FORMULA],
    keySpaces: [
      {
        id: 'tiles',
        label: 'error report tiles in raster order',
        size: BLOCK_LAYOUT.blockCount,
        indexSpace: '2d',
        shape: [BLOCK_LAYOUT.blockColumns, BLOCK_LAYOUT.blockRows]
      },
      {id: 'field', label: 'whole field', size: 1, indexSpace: '1d'},
      {
        id: 'representations',
        label: 'source, block codec, neural tile codec',
        size: 3,
        indexSpace: '1d'
      }
    ],
    choices: [
      {
        stage: 'representation',
        name: 'tileSize',
        value: TILE_SIZE,
        unit: 'cells',
        sweepable: false
      },
      {
        stage: 'representation',
        name: 'haloSize',
        value: HALO_SIZE,
        unit: 'cells',
        sweepable: false
      },
      {stage: 'representation', name: 'model', value: JSON.stringify(MODEL), sweepable: false},
      {stage: 'operator', name: 'maximumIterations', value: MAXIMUM_ITERATIONS, sweepable: false},
      {stage: 'operator', name: 'dataRange', value: ERROR_SETTINGS.dataRange, sweepable: false},
      {stage: 'operator', name: 'tolerance', value: ERROR_SETTINGS.tolerance, sweepable: false}
    ],
    build: buildReconstructionErrorScenario
  };
}

/** Declares the synthetic comparison and its observation views on a caller-owned session. */
export async function buildReconstructionErrorScenario(session: RasterLensSession): Promise<void> {
  const initialized = initializeGPURasterNeuralField(MODEL);
  const sourceValues = session.input('sourceValues', 'float32', SOURCE_VALUES, {
    role: 'input',
    geometry: 'raster',
    meaning: 'Raw source samples. Source validity masks the sample of 99.'
  });
  const sourceValidity = session.input('sourceValidity', 'uint32', SOURCE_VALIDITY, {
    role: 'context',
    geometry: 'raster',
    meaning: 'Zero masks the finite outlier in row 0, column 1.'
  });
  const denseControls = session.input('neuralDenseControls', 'float32', initialized.denseControls, {
    role: 'context',
    meaning: 'Shared dense controls needed to decode the neural payload.'
  });
  const frequencies = session.input('neuralFrequencies', 'float32', [0.5, 0], {
    role: 'context',
    meaning: 'One shared Fourier frequency in cycles per normalized tile coordinate.'
  });
  const blockPayloadBytes = BLOCK_LAYOUT.compressedWordCount * BYTES_PER_WORD;
  const sourceSampleBytes = sourceValues.length * BYTES_PER_WORD;
  const sourceValidityBytes = sourceValidity.length * BYTES_PER_WORD;
  const neuralModelBytes = NEURAL_LAYOUT.modelWordCount * BYTES_PER_WORD;
  const neuralValidityBytes = NEURAL_LAYOUT.validityWordCount * BYTES_PER_WORD;
  const sharedDecoderBytes = (denseControls.length + frequencies.length) * BYTES_PER_WORD;
  // prettier-ignore
  const representationBytes = [
    sourceSampleBytes,
    sourceValidityBytes,
    0,
    sourceSampleBytes + sourceValidityBytes,
    blockPayloadBytes,
    0,
    0,
    blockPayloadBytes,
    neuralModelBytes,
    neuralValidityBytes,
    sharedDecoderBytes,
    NEURAL_LAYOUT.encodedByteLength
  ];
  const byteColumns = 4;
  const bytes = session.input('representationBytes', 'uint32', representationBytes, {
    role: 'output',
    keySpace: 'representations',
    components: byteColumns,
    meaning:
      'Bytes for samples or codec words, separate validity, shared decoder data, and total. Block codec words include validity. Grid and container metadata are excluded.'
  });
  // Show the two rates alongside the global distortion columns using the stored row totals.
  const codecRows = [
    ['Block codec bytes', 1],
    ['Neural tile codec bytes', 2]
  ] as const;
  for (const [name, row] of codecRows) {
    const totalWord = (row + 1) * byteColumns - 1;
    session.capture(
      name,
      session.graph.createDataView(bytes.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: bytes.byteOffset + totalWord * bytes.byteStride
      }),
      {role: 'output', keySpace: 'field'}
    );
  }
  const errorParameters = session.input(
    'errorParameters',
    'float32',
    getGPURepresentationErrorReportParameterValues(ERROR_SETTINGS),
    {role: 'context', meaning: 'Common strict absolute-error tolerance and nominal data range.'}
  );
  const wordOutput = (name: string, meaning: string, length: number) =>
    session.output(name, 'uint32', {role: 'intermediate', meaning}, length);

  await runExample(session.graph, {
    grid: GRID,
    band: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: sourceValues},
      validity: sourceValidity
    },
    tileSize: TILE_SIZE,
    errorParameters,
    block: {
      encoded: {
        compressed: wordOutput(
          'blockCompressed',
          'Four raw words per BC4-style block.',
          BLOCK_LAYOUT.compressedWordCount
        ),
        maximumError: session.output(
          'blockCodecMaximumError',
          'float32',
          {
            role: 'intermediate',
            keySpace: 'tiles',
            meaning: 'Codec-reported upper-rounded maximum absolute error.'
          },
          BLOCK_LAYOUT.blockCount
        ),
        status: {
          approximation: createStatusWord(
            session,
            'blockCodecApproximation',
            'A lossy representation was used.'
          )
        }
      },
      reconstruction: createReconstruction(session, 'block'),
      error: createReport(session, 'block')
    },
    neural: {
      model: MODEL,
      haloSize: HALO_SIZE,
      maximumIterations: MAXIMUM_ITERATIONS,
      batchSize: BLOCK_LAYOUT.cellCount,
      denseControls,
      frequencies,
      initialWeights: session.input('neuralInitialWeights', 'float32', [0, 0, 0], false),
      minibatchParameters: session.input(
        'neuralMinibatchParameters',
        'uint32',
        initialized.minibatchParameters,
        false
      ),
      adamParameters: session.input(
        'neuralAdamParameters',
        'float32',
        getGPUAdamStepParameterValues({learningRate: 1, beta1: 0, beta2: 0, epsilon: 1}),
        false
      ),
      output: {
        encoded: {
          models: wordOutput(
            'neuralModels',
            'Per tile, one float32 magnitude word and packed signed int8 model coefficients.',
            NEURAL_LAYOUT.modelWordCount
          ),
          validity: wordOutput(
            'neuralPackedValidity',
            'Low-bit-first source validity, with zero padding.',
            NEURAL_LAYOUT.validityWordCount
          )
        },
        reconstruction: createReconstruction(session, 'neural'),
        error: createReport(session, 'neural'),
        status: {
          complete: createStatusWord(
            session,
            'neuralCodecComplete',
            'Valid fits, complete report and matching source validity.'
          ),
          approximation: createStatusWord(
            session,
            'neuralCodecApproximation',
            'A lossy representation was used.'
          ),
          iterationCount: createStatusWord(
            session,
            'neuralCodecIterationCount',
            'Maximum updates performed by a tile.'
          ),
          converged: createStatusWord(
            session,
            'neuralCodecConverged',
            'All nonempty fits converged.'
          ),
          iterationLimitReached: createStatusWord(
            session,
            'neuralCodecIterationLimitReached',
            'At least one usable tile exhausted its iteration budget.'
          ),
          invalidCount: createStatusWord(
            session,
            'neuralCodecInvalidCount',
            'Number of unusable nonempty tile fits.'
          )
        }
      }
    }
  });
}

type CodecName = 'block' | 'neural';

function createReconstruction(session: RasterLensSession, codec: CodecName) {
  const name = `${codec}Reconstruction`;
  const values = session.output(name, 'float32', {role: 'output', geometry: 'raster'});
  const validity = session.output(`${name}Validity`, 'uint32', {
    role: 'context',
    geometry: 'raster',
    meaning: 'One for a usable decoded cell.'
  });
  const words = session.graph.createDataView(values.buffer, {
    format: 'uint32',
    length: values.length,
    byteOffset: values.byteOffset
  });
  session.capture(`${name}Words`, words, {
    role: 'intermediate',
    keySpace: 'cells',
    meaning: 'Raw binary32 reconstruction words, including NoData.'
  });
  return {values, validity};
}

function createStatusWord(session: RasterLensSession, name: string, meaning: string) {
  return session.output(name, 'uint32', {role: 'intermediate', keySpace: 'field', meaning}, 1);
}

function createReport(
  session: RasterLensSession,
  codec: CodecName
): GPURepresentationErrorReportOutput {
  return {
    tiles: createReportTable(session, `${codec}Tile`, 'tiles', BLOCK_LAYOUT.blockCount),
    global: createReportTable(session, `${codec}Global`, 'field', 1),
    status: {
      validity: createStatusWord(
        session,
        `${codec}ReportValidity`,
        'Complete report with at least one usable pair.'
      ),
      complete: createStatusWord(
        session,
        `${codec}ReportComplete`,
        'Usable settings and no numeric failures.'
      ),
      invalidCount: createStatusWord(
        session,
        `${codec}ReportInvalidCount`,
        'Cells without a usable pair, including numeric failures.'
      )
    }
  };
}

function createReportTable(
  session: RasterLensSession,
  name: string,
  keySpace: 'tiles' | 'field',
  length: number
): GPURepresentationErrorReportTable {
  // The harness captures scalar views. Bind the same buffers as packed vec4 rows in the evaluator.
  const metrics = session.output(
    `${name}Metrics`,
    'float32',
    {
      role: 'output',
      keySpace,
      components: 4,
      meaning: 'Maximum absolute error, RMSE, PSNR (dB), and mean signed reconstruction bias.'
    },
    4 * length
  );
  const counts = session.output(
    `${name}Counts`,
    'uint32',
    {
      role: 'context',
      keySpace,
      components: 4,
      meaning: 'Both valid, both NoData, source valid only, and reconstruction valid only.'
    },
    4 * length
  );
  const diagnostics = session.output(
    `${name}Diagnostics`,
    'uint32',
    {
      role: 'context',
      keySpace,
      components: 4,
      meaning:
        'Above tolerance count, infinite PSNR flag, validity flag, and numeric failure count.'
    },
    4 * length
  );
  return {
    metrics: session.graph.createDataView(metrics.buffer, {
      format: 'float32x4',
      length,
      byteOffset: metrics.byteOffset
    }),
    counts: session.graph.createDataView(counts.buffer, {
      format: 'uint32x4',
      length,
      byteOffset: counts.byteOffset
    }),
    diagnostics: session.graph.createDataView(diagnostics.buffer, {
      format: 'uint32x4',
      length,
      byteOffset: diagnostics.byteOffset
    })
  };
}
