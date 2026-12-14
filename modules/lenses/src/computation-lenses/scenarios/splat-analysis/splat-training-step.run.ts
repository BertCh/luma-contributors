// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  getGPUAdamStepParameterValues,
  GPU_ADAM_STEP_PARAMETER_LENGTH
} from '@luma-contributors/analysis/analysis-core';
import {
  getGPUSplatTrainingStepWeightValues,
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  type GPUSplatTrainingStepProps
} from '@luma-contributors/analysis/splat-analysis';
import type {LensScenarioRunOptions} from '../../types';
import {
  SPLAT_TRAINING_DATASET,
  SPLAT_TRAINING_REFUSAL_SCENARIO_ID,
  SPLAT_TRAINING_STEP_SCENARIO_ID
} from './scenario-ids';
import {runSplatLens, type SplatLensSession} from './splat-lens-session';
import {runExample} from './splat-training-step.example';

const SPLAT_COUNT = 2;
const WEIGHT_COUNT = SPLAT_COUNT * GPU_SPLAT_TRAINING_WEIGHT_LENGTH;
const OPTIMIZER_SETTINGS = {learningRate: 1 / 16, beta1: 0.5, beta2: 0.75, epsilon: 1 / 8};
const PIXEL = {id: 'pixels', label: 'Supervised pixel', size: 1, indexSpace: '1d'} as const;
const GEOMETRY = {mean: [0.5, 0.5], covariance: [1, 0, 1], opacity: 0.5} as const;

export function createSplatTrainingFixture(
  columns: SplatLensSession,
  maximumTileSplats: 1 | 2
): GPUSplatTrainingStepProps {
  const pixel = {keySpace: PIXEL.id};
  const weights = {keySpace: 'weight-words'};
  const resumed = maximumTileSplats === 1;
  const maximumIterations = resumed ? 2 : 1;
  const initialCopies: {source: GraphDataView; destination: GraphDataView}[] = [];
  // Capture the immutable input to each copy. The optimizer receives exactly those words.
  function initializeState<Format extends 'float32' | 'uint32'>(
    name: string,
    format: Format,
    values: Float32Array | Uint32Array,
    keySpace: string,
    meaning: string
  ): GraphDataView<Format> {
    const source = columns.input(`${name}Before`, format, values, {
      keySpace,
      meaning: `Before submission. ${meaning}`
    });
    const destination = columns.output(name, format, values.length, {
      keySpace,
      meaning: `After submission. ${meaning}`
    });
    initialCopies.push({source, destination});
    return destination;
  }
  const status = (name: string, meaning: string) =>
    columns.output(name, 'uint32', 1, {keySpace: 'training-status', meaning});
  const optimizerStatus = (name: string, value: number, meaning: string) =>
    initializeState(name, 'uint32', Uint32Array.of(value), 'optimizer-status', meaning);
  const initialWeights = new Float32Array(WEIGHT_COUNT);
  // Source row 0 is blue and farther away, so it contributes after the red layer in row 1.
  initialWeights.set(getGPUSplatTrainingStepWeightValues({...GEOMETRY, color: [0, 0, 1]}));
  initialWeights.set(
    getGPUSplatTrainingStepWeightValues({...GEOMETRY, color: [1, 0, 0]}),
    GPU_SPLAT_TRAINING_WEIGHT_LENGTH
  );
  const initialFirstMoment = new Float32Array(WEIGHT_COUNT);
  const initialSecondMoment = new Float32Array(WEIGHT_COUNT);
  const initialHistory = new Float32Array(maximumIterations + 1).fill(NaN);
  if (resumed) {
    // One scored iterate and distinctive state, with another update still in budget.
    for (let word = 0; word < WEIGHT_COUNT; word++) {
      const sign = word % 2 === 0 ? 1 : -1;
      initialFirstMoment[word] = (sign * (word + 1)) / 64;
      initialSecondMoment[word] = (word + 1) / 128;
    }
    initialHistory[0] = 3 / 8;
  }
  const props: GPUSplatTrainingStepProps = {
    search: 'exhaustive',
    width: 1,
    height: 1,
    depths: columns.input('depths', 'float32', Float32Array.of(2, 1), {
      keySpace: 'splats',
      meaning: 'Unsorted depths, farther blue then nearer red'
    }),
    targetColors: columns.input('targetColors', 'float32x3', Float32Array.of(1, 0, 0), {
      ...pixel,
      meaning: 'Supervision pixel in linear RGB'
    }),
    maximumTileSplats,
    maximumIterations,
    optimizerParameters: columns.input(
      'optimizerParameters',
      'float32',
      getGPUAdamStepParameterValues(OPTIMIZER_SETTINGS),
      {keySpace: 'optimizer-settings'}
    ),
    output: {
      renderedColors: columns.output('renderedColors', 'float32x3', 1, {
        ...pixel,
        meaning: 'Pre-update RGB. A refused run can still publish a partial render'
      }),
      loss: columns.output('loss', 'float32', 1, {
        keySpace: 'training-status',
        meaning: 'Mean absolute RGB error at the pre-update weights. Missing on refusal'
      }),
      gradients: columns.output('gradients', 'float32', WEIGHT_COUNT, {
        ...weights,
        meaning: 'Per-splat derivatives in physical coordinates, in source row order'
      }),
      optimizerGradients: columns.output('optimizerGradients', 'float32', WEIGHT_COUNT, {
        ...weights,
        meaning: 'Per-splat derivatives in logit and Cholesky coordinates, in source row order'
      }),
      status: {
        complete: status('complete', 'Rendering and gradient evidence were complete'),
        invalidCount: status(
          'invalidCount',
          'Invalid input splats plus invalid supervision pixels'
        ),
        candidateOverflow: status('candidateOverflow', 'Tile candidate capacity was exceeded'),
        approximation: status('approximation', 'Four-sigma projected Gaussian support was used')
      },
      optimizer: {
        weights: initializeState(
          'weights',
          'float32',
          initialWeights,
          weights.keySpace,
          'Packed splat weights'
        ),
        firstMoment: initializeState(
          'firstMoment',
          'float32',
          initialFirstMoment,
          weights.keySpace,
          'Adam first moment'
        ),
        secondMoment: initializeState(
          'secondMoment',
          'float32',
          initialSecondMoment,
          weights.keySpace,
          'Adam second moment'
        ),
        lossHistory: initializeState(
          'lossHistory',
          'float32',
          initialHistory,
          'iterates',
          'Pre-update loss at scored iterates. Unscored slots are missing'
        ),
        status: {
          iterationCount: optimizerStatus(
            'iterationCount',
            resumed ? 1 : 0,
            'Adam updates performed'
          ),
          converged: optimizerStatus('converged', 0, 'Adam convergence criterion met'),
          iterationLimitReached: optimizerStatus(
            'iterationLimitReached',
            0,
            'Adam update budget reached'
          ),
          invalidCount: optimizerStatus(
            'optimizerInvalidCount',
            0,
            'Adam rejected its supplied loss or state'
          )
        }
      }
    }
  };
  columns.graph.addCopyPass({
    id: 'initialize-splat-training-state',
    resources: initialCopies.flatMap(({source, destination}) => [
      {buffer: source, usage: 'copy-source' as const},
      {buffer: destination, usage: 'copy-destination' as const}
    ]),
    compile: () => ({
      encode: ({commandEncoder, getBuffer}) => {
        for (const {source, destination} of initialCopies) {
          commandEncoder.copyBufferToBuffer({
            sourceBuffer: getBuffer(source),
            sourceOffset: source.byteOffset,
            destinationBuffer: getBuffer(destination),
            destinationOffset: destination.byteOffset,
            size: source.length * source.rowByteLength
          });
        }
      }
    })
  });
  return props;
}

function runTraining(
  device: Device,
  options: LensScenarioRunOptions | undefined,
  maximumTileSplats: 1 | 2
) {
  const scenarioId =
    maximumTileSplats === 2 ? SPLAT_TRAINING_STEP_SCENARIO_ID : SPLAT_TRAINING_REFUSAL_SCENARIO_ID;
  return runSplatLens(
    device,
    {
      id: scenarioId,
      operator: 'GPUSplatTrainingStep',
      datasetVersion: `${SPLAT_TRAINING_DATASET.id}:2`
    },
    async session => {
      const props = createSplatTrainingFixture(session, maximumTileSplats);
      const {maximumIterations} = props;
      await runExample(session.graph, props);
      return {
        keySpaces: [
          PIXEL,
          {
            id: 'splats',
            label: 'Projected splat in input order',
            size: SPLAT_COUNT,
            indexSpace: '1d'
          },
          {
            id: 'weight-words',
            label: 'Component within a source row, nine per splat',
            size: WEIGHT_COUNT,
            indexSpace: '1d'
          },
          {
            id: 'training-status',
            label: 'Training render and adjoint status',
            size: 1,
            indexSpace: '1d'
          },
          {id: 'optimizer-status', label: 'Optimizer status', size: 1, indexSpace: '1d'},
          {
            id: 'iterates',
            label: 'Initial and updated optimizer iterates',
            size: maximumIterations + 1,
            indexSpace: '1d'
          },
          {
            id: 'optimizer-settings',
            label: 'Packed Adam settings',
            size: GPU_ADAM_STEP_PARAMETER_LENGTH,
            indexSpace: '1d'
          }
        ],
        datum: PIXEL,
        choices: [
          {
            stage: 'operator',
            name: 'maximumTileSplats',
            value: maximumTileSplats,
            alternatives: [1, 2],
            sweepable: true
          },
          {
            stage: 'iteration',
            name: 'maximumIterations',
            value: maximumIterations,
            sweepable: true
          },
          {
            stage: 'iteration',
            name: 'learningRate',
            value: OPTIMIZER_SETTINGS.learningRate,
            sweepable: true
          }
        ]
      };
    },
    options
  );
}

export function run(device: Device, options?: LensScenarioRunOptions) {
  return runTraining(device, options, 2);
}

export function runRefusal(device: Device, options?: LensScenarioRunOptions) {
  return runTraining(device, options, 1);
}
