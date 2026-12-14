// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction, GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {GPUDenseNetwork} from '../../analysis-core/dense-network/index';
import {GPU_ADAM_STEP_PARAMETER_LENGTH} from '../../analysis-core/kernels/adam-step-parameters';
import {ADAM_MOMENT_RANGE_WGSL} from '../../analysis-core/kernels/adam-step-wgsl';
import {GPUAdamStep} from '../../analysis-core/kernels/gpu-adam-step';
import {GPU_FITTING_MAXIMUM_FOURIER_PHASE} from '../../analysis-core/kernels/gpu-fitting-coordinate-encoder';
import {GPUFittingMinibatchOrder} from '../../analysis-core/kernels/gpu-fitting-minibatch-order';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding,
  type WGSLKernelProps
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {getRasterBufferBandNodes} from '../raster-band-utils';
import type {
  GPURasterNeuralFieldDecodeProps,
  NeuralFieldFitSnapshot
} from './gpu-raster-neural-field';
import type {planRasterNeuralField} from './neural-field-parameters';
import {
  getNeuralFieldCoordinatesWGSL,
  getNeuralFieldFourierWGSL,
  getNeuralFieldNormalizeTimeWGSL,
  NEURAL_FIELD_ACCUMULATE_EXACT_LOSS_WGSL,
  NEURAL_FIELD_EXACT_LOSS_DIGITS,
  NEURAL_FIELD_MASKED_RESIDUAL_WGSL,
  NEURAL_FIELD_ROUND_EXACT_LOSS_WGSL,
  NEURAL_FIELD_SCALED_LOSS_TERMS_WGSL,
  NEURAL_FIELD_SPHERE_COORDINATE_DECLARATIONS,
  NEURAL_FIELD_SUBNORMAL_LOSS_RANGE_WGSL,
  NEURAL_FIELD_TIME_DECLARATIONS
} from './neural-field-wgsl';

type NeuralFieldPlan = ReturnType<typeof planRasterNeuralField>;
type FloatView = GraphDataView<'float32'>;
type WordView = GraphDataView<'uint32'>;
type TimeView = GraphDataView<'uint32x2'>;
type FieldInputs = Pick<NeuralFieldFitSnapshot, 'gridParameters' | 'denseControls' | 'frequencies'>;
const OPERATION = 'GPURasterNeuralField';
/** Each published GPUReduction level consumes 256 rows per workgroup. */
const REDUCTION_WORKGROUP_ROWS = 256;

function read(name: string, view: FloatView | WordView | TimeView): WGSLKernelBinding {
  return {name, view, type: view.format === 'float32' ? 'f32' : 'u32', access: 'read'};
}

function write(name: string, view: FloatView | WordView | TimeView): WGSLKernelBinding {
  return {name, view, type: view.format === 'float32' ? 'f32' : 'u32', access: 'read_write'};
}

function readCoordinateGrid(view: FloatView, sphere: boolean): WGSLKernelBinding {
  // Load the spherical inputs as integer storage words before checking their float encodings.
  return {name: 'grid', view, type: sphere ? 'u32' : 'f32', access: 'read'};
}

function writeInvalidCoordinate(view: WordView): WGSLKernelBinding {
  return {name: 'coordinateInvalid', view, type: 'atomic<u32>', access: 'read_write'};
}

function createFieldNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: Omit<WGSLKernelProps<Parameters>, 'operation'>
) {
  return createWGSLKernelNode(graph, {...props, operation: OPERATION});
}

function getNormalizeTimeNode<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  times: TimeView,
  normalization: TimeView,
  normalizedTimes: FloatView,
  coordinateInvalid: WordView,
  fit: boolean
) {
  return createFieldNode(graph, {
    id: `${id}-normalize-time`,
    variant: fit ? 'normalize-acquisition-axis' : 'normalize-query-time',
    invocationCount: times.length,
    bindings: [
      read('acquisitionTimes', times),
      fit ? write('normalization', normalization) : read('normalization', normalization),
      write('normalizedTimes', normalizedTimes),
      writeInvalidCoordinate(coordinateInvalid)
    ],
    declarations: NEURAL_FIELD_TIME_DECLARATIONS,
    body: getNeuralFieldNormalizeTimeWGSL(fit ? times.length : undefined)
  });
}

function getFeatureNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  rowCount: number,
  plan: NeuralFieldPlan,
  coordinates: FloatView,
  frequencies: FloatView | undefined,
  features: FloatView
): readonly GPUCommandNode<Parameters>[] {
  if (!frequencies) return [];
  return [
    createFieldNode(graph, {
      id: `${id}-fourier`,
      variant: 'reduce-fourier-phase-before-trigonometry',
      invocationCount: rowCount * plan.frequencyCount,
      bindings: [
        read('coordinates', coordinates),
        read('frequencies', frequencies),
        write('features', features)
      ],
      declarations: IS_FINITE_VALUE_WGSL + GET_NAN_WGSL,
      body: getNeuralFieldFourierWGSL(
        plan.frequencyCount,
        GPU_FITTING_MAXIMUM_FOURIER_PHASE,
        plan.temporal
      )
    })
  ];
}

function makeNetwork(
  id: string,
  plan: NeuralFieldPlan,
  props: FieldInputs,
  rowCount: number,
  features: FloatView,
  weights: FloatView,
  predictions: FloatView,
  complete: WordView,
  backward?: ConstructorParameters<typeof GPUDenseNetwork>[0]['backward']
): GPUDenseNetwork {
  return new GPUDenseNetwork({
    id,
    rowCount,
    inputWidth: plan.layout.featureCount,
    layers: plan.layers,
    inputs: features,
    parameters: weights,
    controls: props.denseControls,
    output: {predictions, status: {complete}},
    backward
  });
}

export function getRasterNeuralFieldDecodeNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<GPURasterNeuralFieldDecodeProps>,
  plan: NeuralFieldPlan,
  cellCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {grid, gridParameters, frequencies, output, weights, fitComplete} = props;
  const {coordinateFrame, coordinateWidth, temporal} = plan;
  const sphere = coordinateFrame === 'unit-sphere';
  const coordinates = createTransientView(
    graph,
    `${id}-coordinates`,
    'float32',
    coordinateWidth * cellCount
  );
  const features = frequencies
    ? createTransientView(graph, `${id}-features`, 'float32', plan.layout.featureCount * cellCount)
    : coordinates;
  const predictions = createTransientView(
    graph,
    `${id}-predictions`,
    'float32',
    output.values.length
  );
  const networkComplete = createTransientView(graph, `${id}-network-complete`, 'uint32', 1);
  const coordinateInvalid =
    sphere || temporal
      ? createTransientView(
          graph,
          `${id}-${sphere ? 'coordinate-invalid' : 'internal-time-invalid'}`,
          'uint32',
          1
        )
      : undefined;
  const normalizedTimes = temporal
    ? createTransientView(graph, `${id}-internal-normalized-times`, 'float32', 1)
    : undefined;
  const coordinateCertificate = coordinateInvalid
    ? '\n        && coordinateInvalid[coordinateInvalidOffset] == 0u'
    : '';
  return [
    ...(coordinateInvalid
      ? [
          createFieldNode(graph, {
            id: `${id}-reset-coordinate-invalid`,
            variant: 'reset-coordinate-certificate',
            invocationCount: 1,
            bindings: [write('coordinateInvalid', coordinateInvalid)],
            body: 'coordinateInvalid[coordinateInvalidOffset] = 0u;'
          })
        ]
      : []),
    ...(normalizedTimes && coordinateInvalid
      ? [
          getNormalizeTimeNode(
            graph,
            id,
            props.queryTime!,
            props.timeNormalization!,
            normalizedTimes,
            coordinateInvalid,
            false
          )
        ]
      : []),
    createFieldNode(graph, {
      id: `${id}-coordinates`,
      variant: 'grid-cell-centers',
      invocationCount: cellCount,
      bindings: [
        readCoordinateGrid(gridParameters, sphere),
        write('coordinates', coordinates),
        ...(sphere && coordinateInvalid ? [writeInvalidCoordinate(coordinateInvalid)] : []),
        ...(normalizedTimes ? [read('normalizedTimes', normalizedTimes)] : [])
      ],
      declarations: sphere ? NEURAL_FIELD_SPHERE_COORDINATE_DECLARATIONS : undefined,
      body: getNeuralFieldCoordinatesWGSL(
        grid.width,
        false,
        coordinateFrame,
        temporal ? {cellCount, coordinateWidth} : undefined
      )
    }),
    ...getFeatureNodes(graph, id, cellCount, plan, coordinates, frequencies, features),
    ...makeNetwork(
      id + '-network',
      plan,
      props,
      cellCount,
      features,
      weights,
      predictions,
      networkComplete
    ).getCommandNodes(graph),
    createFieldNode(graph, {
      id: `${id}-certificate`,
      variant: 'decode-certificate',
      invocationCount: 1,
      bindings: [
        read('networkComplete', networkComplete),
        ...(fitComplete ? [read('fitComplete', fitComplete)] : []),
        ...(coordinateInvalid ? [read('coordinateInvalid', coordinateInvalid)] : []),
        write('complete', output.status.complete),
        write('approximation', output.status.approximation)
      ],
      body: `complete[completeOffset] = u32(networkComplete[networkCompleteOffset] == 1u
        ${fitComplete ? '&& fitComplete[fitCompleteOffset] == 1u' : ''}${coordinateCertificate});
      approximation[approximationOffset] = 1u;`
    }),
    createFieldNode(graph, {
      id: `${id}-publish`,
      variant: 'publish-certified-predictions',
      invocationCount: predictions.length,
      bindings: [
        read('complete', output.status.complete),
        read('predictions', predictions),
        write('values', output.values)
      ],
      declarations: GET_NAN_WGSL,
      body: `values[valuesOffset + index] = select(getNaN(),
        predictions[predictionsOffset + index], complete[completeOffset] == 1u);`
    })
  ];
}

export function getRasterNeuralFieldFitNodes<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  props: Readonly<NeuralFieldFitSnapshot>,
  plan: NeuralFieldPlan,
  cellCount: number
): readonly GPUCommandNode<Parameters>[] {
  const {
    grid,
    gridParameters,
    initialWeights,
    frequencies,
    batchSize,
    maximumIterations,
    output,
    frames
  } = props;
  const {status, weights, lossHistory} = output;
  const {bandCount, coordinateFrame, coordinateWidth, layout} = plan;
  const nodes: GPUCommandNode<Parameters>[] = [];
  const floats = (name: string, count: number) =>
    createTransientView(graph, `${id}-${name}`, 'float32', count);
  const words = (name: string, count: number) =>
    createTransientView(graph, `${id}-${name}`, 'uint32', count);
  const fieldNode = (props: Omit<WGSLKernelProps<Parameters>, 'operation'>) =>
    createFieldNode(graph, props);
  const frameCount = frames?.observationTimes.length ?? 1;
  const observationCount = cellCount * frameCount;
  const order = words('order', observationCount);
  const selected = words('selected', observationCount);
  const eligible = words('eligible', observationCount);
  const eligibleCount = words('eligible-count', 1);
  const firstMoment = floats('first-moment', layout.parameterCount);
  const secondMoment = floats('second-moment', layout.parameterCount);
  const optimizerParameters = floats('optimizer-parameters', GPU_ADAM_STEP_PARAMETER_LENGTH);
  const loss = floats('loss', 1);
  const lossTotal = floats('loss-total', 1);
  const lossInvalid = words('loss-invalid', 1);
  const exactLoss = words('exact-loss', NEURAL_FIELD_EXACT_LOSS_DIGITS);
  const normalizedTimes = frames ? floats('internal-normalized-times', frameCount) : undefined;
  const timeInvalid = frames ? words('internal-time-invalid', 1) : undefined;
  if (frames && normalizedTimes && timeInvalid) {
    nodes.push(
      fieldNode({
        id: `${id}-reset-time-invalid`,
        variant: 'reset-time-certificate',
        invocationCount: 1,
        bindings: [write('timeInvalid', timeInvalid)],
        body: 'timeInvalid[timeInvalidOffset] = 0u;'
      }),
      getNormalizeTimeNode(
        graph,
        id,
        frames.observationTimes,
        output.timeNormalization!,
        normalizedTimes,
        timeInvalid,
        true
      )
    );
  }

  const bands = props.bands.map((input, bandIndex) => {
    const {band, nodes: bandNodes} = getRasterBufferBandNodes(
      graph,
      `${id}-band-${bandIndex}`,
      input,
      grid,
      'reuse-canonical'
    );
    return {values: band.storage.values as FloatView, validity: band.validity!, nodes: bandNodes};
  });
  nodes.push(
    ...bands.flatMap(band => band.nodes),
    ...new GPUFittingMinibatchOrder({
      id: `${id}-minibatch-order`,
      rowCount: observationCount,
      parameters: props.minibatchParameters,
      output: {order}
    }).getCommandNodes(graph)
  );
  if (frames) {
    const {values, mask} = frames;
    nodes.push(
      fieldNode({
        id: `${id}-select-observations`,
        variant: 'joint-frame-band-validity',
        invocationCount: observationCount,
        bindings: [
          read('order', order),
          read('frameValues', values),
          ...(mask ? [read('mask', mask)] : []),
          write('selected', selected)
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `let observationIndex = order[orderOffset + index];
      var eligibleObservation = ${mask ? 'mask[maskOffset + observationIndex] != 0u' : 'true'};
      let valueOffset = frameValuesOffset + observationIndex * ${bandCount}u;
      for (var bandIndex = 0u; bandIndex < ${bandCount}u; bandIndex++) {
        eligibleObservation = eligibleObservation && isFiniteValue(frameValues[valueOffset + bandIndex]);
      }
      selected[selectedOffset + index] = u32(eligibleObservation);`
      })
    );
  }
  for (const [bandIndex, band] of bands.entries()) {
    nodes.push(
      fieldNode({
        id: `${id}-select-${bandIndex}`,
        variant: 'joint-band-validity',
        invocationCount: cellCount,
        bindings: [
          read('order', order),
          read('bandValidity', band.validity),
          read('bandValues', band.values),
          write('selected', selected)
        ],
        declarations: IS_FINITE_VALUE_WGSL,
        body: `let cell = order[orderOffset + index];
      let valid = bandValidity[bandValidityOffset + cell] != 0u && isFiniteValue(bandValues[bandValuesOffset + cell]);
      selected[selectedOffset + index] = u32(valid${bandIndex ? ' && selected[selectedOffset + index] != 0u' : ''});`
      })
    );
  }
  nodes.push(
    ...new GPUCompaction({
      id: `${id}-compact`,
      input: order,
      flags: selected,
      output: eligible,
      count: eligibleCount
    }).getCommandNodes(graph),
    fieldNode({
      id: `${id}-reset-model`,
      variant: 'reset-weights-and-moments',
      invocationCount: layout.parameterCount,
      bindings: [
        read('initialWeights', initialWeights),
        write('weights', weights),
        write('firstMoment', firstMoment),
        write('secondMoment', secondMoment)
      ],
      body: `weights[weightsOffset + index] = initialWeights[initialWeightsOffset + index];
      firstMoment[firstMomentOffset + index] = 0.0;
      secondMoment[secondMomentOffset + index] = 0.0;`
    }),
    fieldNode({
      id: `${id}-reset-loss`,
      variant: 'reset-loss-and-history',
      invocationCount: lossHistory.length,
      bindings: [write('history', lossHistory), write('loss', loss)],
      declarations: GET_NAN_WGSL,
      body: `history[historyOffset + index] = getNaN();
      if (index == 0u) { loss[lossOffset] = getNaN(); }`
    }),
    fieldNode({
      id: `${id}-reset-status`,
      variant: 'reset-iteration-state',
      invocationCount: 1,
      bindings: [
        write('iterations', status.iterationCount),
        write('converged', status.converged),
        write('limited', status.iterationLimitReached),
        write('invalid', status.invalidCount)
      ],
      body: `iterations[iterationsOffset] = 0u;
      converged[convergedOffset] = 0u;
      limited[limitedOffset] = 0u;
      invalid[invalidOffset] = 0u;`
    }),
    fieldNode({
      id: `${id}-optimizer-parameters`,
      variant: 'plateau-only-on-full-batches',
      invocationCount: GPU_ADAM_STEP_PARAMETER_LENGTH,
      bindings: [
        read('eligibleCount', eligibleCount),
        {name: 'source', view: props.adamParameters, type: 'u32', access: 'read'},
        {name: 'optimizer', view: optimizerParameters, type: 'u32', access: 'read_write'}
      ],
      body: `let bits = source[sourceOffset + index];
      let magnitude = bits & 0x7fffffffu;
      let validTolerance = magnitude < 0x7f800000u && (bits == magnitude || magnitude == 0u);
      let disablePlateau = index == 4u && eligibleCount[eligibleCountOffset] > ${batchSize}u
        && validTolerance;
      optimizer[optimizerOffset + index] = select(bits, 0u, disablePlateau);`
    })
  );
  const coordinates = floats('coordinates', coordinateWidth * batchSize);
  const features = frequencies ? floats('features', layout.featureCount * batchSize) : coordinates;
  const batchCells = words('batch-cells', batchSize);
  const targets = floats('targets', batchSize * bandCount);
  const predictions = floats('predictions', targets.length);
  const backwardPredictions = floats('backward-predictions', targets.length);
  const forwardComplete = words('forward-complete', 1);
  const backwardComplete = words('backward-complete', 1);
  const adjoints = floats('adjoints', targets.length);
  const magnitudes = words('residual-magnitudes', targets.length);
  const maximum = words('maximum-residual', 1);
  const lossTerms = floats('loss-terms', targets.length);
  const parameterGradients = floats('parameter-gradients', layout.parameterCount);
  const inputGradients = floats('input-gradients', features.length);
  const adamOutput = {
    weights,
    firstMoment,
    secondMoment,
    lossHistory,
    status: {
      iterationCount: status.iterationCount,
      converged: status.converged,
      iterationLimitReached: status.iterationLimitReached,
      invalidCount: status.invalidCount
    }
  };

  function reduceLossInputs<Format extends 'float32' | 'uint32'>(
    reductionId: string,
    input: GraphDataView<Format>,
    output: GraphDataView<Format>,
    operation: 'max' | 'sum'
  ): readonly GPUCommandNode<Parameters>[] {
    let reductionRows = input.length;
    return new GPUReduction({id: reductionId, input, output, operation})
      .getCommandNodes(graph)
      .map(node => {
        // Packed reduction levels consume 256 rows per workgroup, then copy one scalar.
        reductionRows = Math.ceil(reductionRows / REDUCTION_WORKGROUP_ROWS);
        return {
          ...node,
          workload: {
            operation: 'GPUReduction',
            commandCount: 1,
            maximumWorkgroupCount: reductionRows
          }
        };
      });
  }

  function makeEvaluation(round: number): readonly GPUCommandNode<Parameters>[] {
    const prefix = `${id}-round-${round}`;
    const sphere = coordinateFrame === 'unit-sphere';
    const evaluate = [
      fieldNode({
        id: `${prefix}-coordinates`,
        variant: 'cyclic-valid-cell-minibatch',
        invocationCount: batchSize,
        bindings: [
          readCoordinateGrid(gridParameters, sphere),
          read('eligible', eligible),
          read('eligibleCount', eligibleCount),
          read('iterations', status.iterationCount),
          write('coordinates', coordinates),
          write('batchCells', batchCells),
          // Adam reads invalidCount before consuming the loss or updating weights.
          ...(sphere ? [writeInvalidCoordinate(status.invalidCount)] : []),
          ...(normalizedTimes ? [read('normalizedTimes', normalizedTimes)] : [])
        ],
        declarations:
          'override BATCH_SIZE: u32;' + (sphere ? NEURAL_FIELD_SPHERE_COORDINATE_DECLARATIONS : ''),
        constants: {BATCH_SIZE: batchSize},
        body: getNeuralFieldCoordinatesWGSL(
          grid.width,
          true,
          coordinateFrame,
          normalizedTimes ? {cellCount, coordinateWidth} : undefined
        )
      }),
      ...(frames
        ? [
            fieldNode({
              id: `${prefix}-gather-observations`,
              variant: 'gather-all-frame-bands',
              invocationCount: targets.length,
              bindings: [
                read('eligibleCount', eligibleCount),
                read('batchCells', batchCells),
                read('frameValues', frames.values),
                write('targets', targets)
              ],
              body: `let batchRow = index / ${bandCount}u;
        var value = 0.0;
        if (batchRow < min(${batchSize}u, eligibleCount[eligibleCountOffset])) {
          let observationIndex = batchCells[batchCellsOffset + batchRow];
          value = frameValues[frameValuesOffset + observationIndex * ${bandCount}u + index % ${bandCount}u];
        }
        targets[targetsOffset + index] = value;`
            })
          ]
        : []),
      ...bands.map((band, bandIndex) =>
        fieldNode({
          id: `${prefix}-gather-${bandIndex}`,
          variant: 'gather-calibrated-targets',
          invocationCount: batchSize,
          bindings: [
            read('eligibleCount', eligibleCount),
            read('batchCells', batchCells),
            read('bandValues', band.values),
            write('targets', targets)
          ],
          body: `var value = 0.0;
        if (index < min(${batchSize}u, eligibleCount[eligibleCountOffset])) {
          value = bandValues[bandValuesOffset + batchCells[batchCellsOffset + index]];
        }
        targets[targetsOffset + index * ${bandCount}u + ${bandIndex}u] = value;`
        })
      ),
      ...getFeatureNodes(graph, prefix, batchSize, plan, coordinates, frequencies, features),
      ...makeNetwork(
        `${prefix}-forward`,
        plan,
        props,
        batchSize,
        features,
        weights,
        predictions,
        forwardComplete
      ).getCommandNodes(graph),
      fieldNode({
        id: `${prefix}-reset-loss-invalid`,
        variant: 'reset-loss-certificate-and-exact-digits',
        invocationCount: exactLoss.length,
        bindings: [write('lossInvalid', lossInvalid), write('exactLoss', exactLoss)],
        body: `exactLoss[exactLossOffset + index] = 0u;
        if (index == 0u) { lossInvalid[lossInvalidOffset] = 0u; }`
      }),
      fieldNode({
        id: `${prefix}-masked-residual`,
        variant: 'residual-magnitudes-and-adjoints',
        invocationCount: targets.length,
        bindings: [
          read('eligibleCount', eligibleCount),
          read('predictions', predictions),
          read('targets', targets),
          write('adjoints', adjoints),
          write('magnitudes', magnitudes),
          {name: 'lossInvalid', view: lossInvalid, type: 'atomic<u32>', access: 'read_write'}
        ],
        constants: {BATCH_SIZE: batchSize, BAND_COUNT: bandCount},
        declarations: IS_FINITE_VALUE_WGSL + 'override BATCH_SIZE: u32; override BAND_COUNT: u32;',
        body: NEURAL_FIELD_MASKED_RESIDUAL_WGSL
      }),
      ...reduceLossInputs(`${prefix}-max-residual`, magnitudes, maximum, 'max'),
      fieldNode({
        id: `${prefix}-scaled-loss-terms`,
        variant: 'square-residuals-relative-to-largest-exponent',
        invocationCount: lossTerms.length,
        bindings: [
          read('magnitudes', magnitudes),
          read('maximum', maximum),
          write('lossTerms', lossTerms),
          {name: 'exactLoss', view: exactLoss, type: 'atomic<u32>', access: 'read_write'}
        ],
        declarations:
          ADAM_MOMENT_RANGE_WGSL +
          NEURAL_FIELD_SUBNORMAL_LOSS_RANGE_WGSL +
          NEURAL_FIELD_ACCUMULATE_EXACT_LOSS_WGSL,
        body: NEURAL_FIELD_SCALED_LOSS_TERMS_WGSL
      }),
      ...reduceLossInputs(`${prefix}-sum-loss`, lossTerms, lossTotal, 'sum')
    ];
    if (round < maximumIterations) {
      evaluate.push(
        ...makeNetwork(
          `${prefix}-backward`,
          plan,
          props,
          batchSize,
          features,
          weights,
          backwardPredictions,
          backwardComplete,
          {
            outputGradients: adjoints,
            parameterGradients,
            inputGradients
          }
        ).getCommandNodes(graph)
      );
    }
    evaluate.push(
      fieldNode({
        id: `${prefix}-publish-loss`,
        variant: 'certify-loss-and-derivatives',
        invocationCount: 1,
        bindings: [
          read('forwardComplete', forwardComplete),
          ...(round < maximumIterations ? [read('backwardComplete', backwardComplete)] : []),
          read('lossInvalid', lossInvalid),
          read('eligibleCount', eligibleCount),
          read('maximum', maximum),
          read('lossTotal', lossTotal),
          read('exactLoss', exactLoss),
          write('loss', loss)
        ],
        declarations:
          GET_NAN_WGSL +
          ADAM_MOMENT_RANGE_WGSL +
          NEURAL_FIELD_SUBNORMAL_LOSS_RANGE_WGSL +
          NEURAL_FIELD_ROUND_EXACT_LOSS_WGSL,
        body: `let valid = forwardComplete[forwardCompleteOffset] == 1u && lossInvalid[lossInvalidOffset] == 0u
        ${round < maximumIterations ? '&& backwardComplete[backwardCompleteOffset] == 1u' : ''};
      if (!valid) {
        loss[lossOffset] = getNaN();
        return;
      }
      let activeCount = min(eligibleCount[eligibleCountOffset], ${batchSize}u);
      let count = activeCount * ${bandCount}u;
      let largest = getAdamMagnitudeParts(bitcast<f32>(maximum[maximumOffset]));
      if (largest.exponent < -75) {
        loss[lossOffset] = 0.0;
        return;
      }
      let scaledMean = lossTotal[lossTotalOffset] / f32(count);
      var mean = getAdamScaledMagnitude(scaledMean, 2 * largest.exponent);
      // Include the lower half of the first normal binade so rounding at the normal boundary
      // also uses the exact sum. Throughout this interval, a bitcast counts subnormal ULPs.
      if (canHaveSubnormalLoss(largest.exponent) && bitcast<u32>(mean) < 0x00c00000u) {
        mean = roundExactLoss(count);
      }
      loss[lossOffset] = mean;`
      })
    );
    return evaluate;
  }

  function makeOptimizerCheck(round: number) {
    // The evaluation gate guards this finite-state check. One atomic flag catches optimizer
    // overflow without copying the weights or moments back to the CPU.
    return fieldNode({
      id: `${id}-round-${round}-check-optimizer`,
      variant: 'check-finite-optimizer-state',
      invocationCount: layout.parameterCount,
      bindings: [
        read('weights', weights),
        read('firstMoment', firstMoment),
        read('secondMoment', secondMoment),
        {name: 'invalid', view: status.invalidCount, type: 'atomic<u32>', access: 'read_write'}
      ],
      declarations: IS_FINITE_VALUE_WGSL,
      body: `if (!(isFiniteValue(weights[weightsOffset + index]) &&
          isFiniteValue(firstMoment[firstMomentOffset + index]) &&
          isFiniteValue(secondMoment[secondMomentOffset + index]))) {
          atomicStore(&invalid[invalidOffset], 1u);
        }`
    });
  }

  const firstEvaluation = makeEvaluation(0);
  const firstOptimizerCheck = makeOptimizerCheck(0);
  // All evaluation dispatches are one-dimensional within the fitting envelope. Reserve one
  // additional indirect command per round for the dispatch selected by GPUAdamStep.
  // A round reads its own bank and writes the other one to avoid binding the same buffer for
  // indirect use and storage writes. Each slot starts disabled on every replay so a skipped
  // advance or Adam control cannot leave behind a live dispatch from an earlier submission.
  const dispatchCounts = Array.from(
    new Set([
      1,
      ...[...firstEvaluation, firstOptimizerCheck].map(
        node => node.workload?.maximumWorkgroupCount ?? 0
      )
    ])
  );
  const slotCount = dispatchCounts.length + 1;
  const roundsPerBank = Math.ceil((maximumIterations + 1) / 2);
  const dispatchBanks = ['even', 'odd'].map(name =>
    createTransientView(
      graph,
      `${id}-${name}-round-dispatch`,
      'uint32',
      3 * slotCount * roundsPerBank,
      Buffer.STORAGE | Buffer.INDIRECT
    )
  );
  const roundGroups = `const ROUND_GROUPS = array<u32, ${slotCount}>(${[...dispatchCounts, 0].map(count => `${count}u`).join(', ')});`;
  nodes.push(
    fieldNode({
      id: `${id}-reset-dispatches`,
      variant: 'initialize-zero-dispatches-and-arm-first-round',
      invocationCount: slotCount * roundsPerBank,
      bindings: [
        read('eligibleCount', eligibleCount),
        ...(timeInvalid ? [read('timeInvalid', timeInvalid)] : []),
        write('evenDispatch', dispatchBanks[0]),
        write('oddDispatch', dispatchBanks[1]),
        write('invalid', status.invalidCount)
      ],
      declarations: roundGroups,
      body: `let nonempty = eligibleCount[eligibleCountOffset] != 0u${timeInvalid ? ' && timeInvalid[timeInvalidOffset] == 0u' : ''};
    var firstGroups = 0u;
    if (nonempty && index < ${slotCount}u) { firstGroups = ROUND_GROUPS[index]; }
    let commandWord = index * 3u;
    evenDispatch[evenDispatchOffset + commandWord] = firstGroups;
    oddDispatch[oddDispatchOffset + commandWord] = 0u;
    evenDispatch[evenDispatchOffset + commandWord + 1u] = 1u;
    oddDispatch[oddDispatchOffset + commandWord + 1u] = 1u;
    evenDispatch[evenDispatchOffset + commandWord + 2u] = 1u;
    oddDispatch[oddDispatchOffset + commandWord + 2u] = 1u;
    if (index == 0u) { invalid[invalidOffset] = u32(!nonempty); }`
    })
  );

  function gateRoundNode(
    node: GPUCommandNode<Parameters>,
    round: number,
    adamUpdate = false
  ): GPUCommandNode<Parameters> {
    const count = node.workload?.maximumWorkgroupCount ?? 0;
    const slot = adamUpdate ? dispatchCounts.length : dispatchCounts.indexOf(count);
    validateRequirement(
      id,
      node.type === 'compute' &&
        (adamUpdate || !node.condition) &&
        node.workload?.commandCount === 1 &&
        slot >= 0 &&
        count > 0 &&
        count <= graph.device.limits.maxComputeWorkgroupsPerDimension,
      `training pass ${node.id} must be a single 1-D dispatch with a declared workgroup count`
    );
    if (node.type !== 'compute') return node;
    const bank = dispatchBanks[(round + Number(adamUpdate)) % 2];
    const commandWord = 3 * (Math.floor(round / 2) * slotCount + slot);
    return {
      ...node,
      condition: {
        id: `${node.id}-round-dispatch`,
        source: 'gpu',
        mode: 'indirect',
        buffer: bank.buffer,
        byteOffset: bank.byteOffset + 4 * commandWord
      },
      resources: [
        ...(node.resources ?? []).filter(resource => resource.usage !== 'indirect'),
        {buffer: bank, usage: 'indirect'}
      ]
    };
  }

  for (let round = 0; round <= maximumIterations; round++) {
    const evaluation = round === 0 ? firstEvaluation : makeEvaluation(round);
    nodes.push(...evaluation.map(node => gateRoundNode(node, round)));
    const optimizer = new GPUAdamStep({
      id: `${id}-round-${round}-adam`,
      gradients: parameterGradients,
      loss,
      parameters: optimizerParameters,
      maximumIterations,
      output: adamOutput
    });
    const [control, update] = optimizer.getCommandNodes(graph);
    nodes.push(gateRoundNode(control, round));
    if (round === maximumIterations) continue;
    validateRequirement(
      id,
      update?.type === 'compute' && update.condition?.source === 'gpu',
      'GPUAdamStep update must supply its indirect dispatch'
    );
    // The bank already has Y and Z set to one. Adam only writes X when disarming.
    const adamDispatch = graph.createDataView(update.condition.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: update.condition.byteOffset
    });
    const nextBank = dispatchBanks[(round + 1) % 2];
    const adamCommandWord = 3 * (Math.floor(round / 2) * slotCount + dispatchCounts.length);
    const nextRoundWord = 3 * Math.floor((round + 1) / 2) * slotCount;
    nodes.push(
      gateRoundNode(
        fieldNode({
          id: `${id}-round-${round}-copy-adam-dispatch`,
          variant: 'forward-adam-dispatch-to-initialized-bank',
          invocationCount: 1,
          bindings: [read('adamDispatch', adamDispatch), write('nextDispatch', nextBank)],
          declarations: 'override ADAM_COMMAND_WORD: u32;',
          constants: {ADAM_COMMAND_WORD: adamCommandWord},
          body: `nextDispatch[nextDispatchOffset + ADAM_COMMAND_WORD] = adamDispatch[adamDispatchOffset];`
        }),
        round
      ),
      gateRoundNode(update, round, true),
      gateRoundNode(round === 0 ? firstOptimizerCheck : makeOptimizerCheck(round), round),
      gateRoundNode(
        fieldNode({
          id: `${id}-round-${round}-advance`,
          variant: 'arm-next-round-if-still-fitting',
          invocationCount: dispatchCounts.length,
          workgroupSize: 256,
          bindings: [
            read('converged', status.converged),
            read('invalid', status.invalidCount),
            write('nextDispatch', nextBank)
          ],
          declarations: roundGroups + 'override NEXT_ROUND_WORD: u32;',
          constants: {NEXT_ROUND_WORD: nextRoundWord},
          body: `if (converged[convergedOffset] == 0u && invalid[invalidOffset] == 0u) {
          nextDispatch[nextDispatchOffset + NEXT_ROUND_WORD + index * 3u] = ROUND_GROUPS[index];
        }`
        }),
        round
      )
    );
  }
  nodes.push(
    fieldNode({
      id: `${id}-certificate`,
      variant: 'fit-certificate',
      invocationCount: 1,
      bindings: [
        read('invalid', status.invalidCount),
        write('complete', status.complete),
        write('approximation', status.approximation),
        write('limited', status.iterationLimitReached)
      ],
      body: `let valid = invalid[invalidOffset] == 0u;
    complete[completeOffset] = u32(valid);
    approximation[approximationOffset] = 1u;
    if (!valid) { limited[limitedOffset] = 0u; }`
    })
  );
  return nodes;
}
