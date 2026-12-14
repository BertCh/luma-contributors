// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUTemporalContext} from '../../analysis-core/contracts/temporal-context';
import {addPreparedRecipe} from '../../analysis-core/graph-support/prepared-recipe';
import {
  RecipeBuilder,
  type GPURecipeResult
} from '../../analysis-core/graph-support/recipe-builder';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateMaximumCount,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  validateWritableBuffersDisjointFromReadOnly
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createFillNode, createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import {
  GPURasterRollingMean,
  GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH,
  MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT,
  MAXIMUM_ROLLING_WINDOW_LENGTH
} from '../raster-time-series/index';
import {
  GPUPeriodIndex,
  GPU_PERIOD_INDEX_MAXIMUM_COUNT,
  type GPUPeriodIndexFixedPeriods
} from '../../dataframe-analysis/period-index/index';
import {
  getGPUTemporalReductionWordParameterValues,
  GPUTemporalReduction
} from '../../dataframe-analysis/temporal-reduction/index';
import {
  getGPUValueCubeMaximumBinCount,
  GPUValueCube
} from '../../dataframe-analysis/value-cube/index';
import {
  GPUStationStackToRows,
  type GPUStationStackToRowsOutput
} from '../../dataframe-analysis/station-stack/gpu-station-stack-to-rows';
import {createStationStackMapNode} from './station-stack-kernels';

const CONTRIBUTOR = 'GPUStationStack';
/** Valid slot indices must stay below the uint32 missing key. */
const MAXIMUM_SLOT_COUNT = 0xfffffffe;
/** One uint32 per row plus exact uint32 bin counts and invalidCount. */
const MAXIMUM_ROW_COUNT = 0xffffffff;

/** Caller-owned dense and original-row destinations of {@link addStationStackRecipe}. */
export type GPUStationStackOutput = {
  /** Dense values at stationId * periodAxis.count + period, NaN for unobserved bins. */
  values: GraphDataView<'float32'>;
  /** One 0/1 flag per dense bin, based on whether it has any accepted observations. */
  validity: GraphDataView<'uint32'>;
  /** Number of unmasked finite observations assigned to each dense bin. */
  validCount: GraphDataView<'uint32'>;
  /** One dense slot per original row. Excluded rows get 0xffffffff. */
  rowSlots: GraphDataView<'uint32'>;
  status: {
    /** Number of unmasked rows rejected for station, period or nonfinite value, once per row. */
    invalidCount: GraphDataView<'uint32'>;
  };
};

/** Optional trailing full-window mean and its projection back onto the source table. */
export type GPUStationStackRollingMean = {
  /** Number of consecutive periods, including the current period. */
  windowLength: number;
  /** Dense rolling mean in the same layout as output.values. */
  values: GraphDataView<'float32'>;
  /** Rolling means written in the original input row order. */
  rows: GPUStationStackToRowsOutput;
};

/** Properties of {@link addStationStackRecipe}. All views are single packed views. */
export type GPUStationStackProps = {
  id?: string;
  /** One dense zero-based station ordinal per row, in the caller's declared station order. */
  stationIds: GraphDataView<'uint32'>;
  stationCount: number;
  /** Signed Int64 timestamps in (low, high) uint32 words. */
  timestamps: GraphDataView<'uint32x2'>;
  temporalContext: GPUTemporalContext;
  /** Fixed half-open periods of width ticks, starting at the signed Int64 origin. */
  periodAxis: GPUPeriodIndexFixedPeriods;
  values: GraphDataView<'float32'>;
  /** Nonzero selects the row. A masked row has no row slot, and does not increment invalidCount. */
  mask?: GraphDataView<'uint32'>;
  /**
   * Mean of accepted observations by default. 'first' and 'last' select by exact time within
   * the period; timestamp ties select the lowest original row in either mode.
   */
  duplicateObservations?: 'mean' | 'first' | 'last';
  output: GPUStationStackOutput;
  rollingMean?: GPUStationStackRollingMean;
};

export type GPUStationStackResult = GPURecipeResult<
  GPUStationStackOutput & {
    rollingMean?: Pick<GPUStationStackRollingMean, 'values' | 'rows'>;
  },
  {periods: GraphDataView<'uint32'>}
>;

/**
 * Pivots an unordered long station table onto a declared fixed period axis. Station order is
 * the numeric ordinal order, including stations with no observations. Empty periods have
 * count and validity zero. Each accepted duplicate maps to the same slot.
 *
 * With rollingMean, an empty period or warmup makes an entire trailing window missing. The
 * rolling history resets every submission. The recipe selects the raster rolling mean's
 * fixed-point mode. Only accepted original rows receive usable values
 * from the dense result. Use GPUStationStackToRows with rowSlots for other dense consumers.
 *
 * Per-frame: contents of the input views. Graph-time: all shapes, period axis, temporal
 * context, duplicate policy and optional rolling branch including its window length.
 */
export function addStationStackRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUStationStackProps
): GPUStationStackResult {
  return addPreparedRecipe(graph, props, declareStationStackRecipe, 'declared');
}

function declareStationStackRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  input: GPUStationStackProps
): GPUStationStackResult {
  const props = captureConstructionFields(input, [
    'id',
    'stationIds',
    'stationCount',
    'timestamps',
    'temporalContext',
    'periodAxis',
    'values',
    'mask',
    'duplicateObservations',
    'output',
    'rollingMean'
  ]);
  const id = props.id ?? 'station-stack';
  const identity = {id, contributor: CONTRIBUTOR};
  validateRequirement(
    id,
    typeof props.output === 'object' && props.output !== null,
    'output must be an object'
  );
  validateRequirement(
    id,
    typeof props.periodAxis === 'object' && props.periodAxis !== null,
    'periodAxis must be a fixed period descriptor'
  );
  validateRequirement(
    id,
    typeof props.temporalContext === 'object' && props.temporalContext !== null,
    'temporalContext must be a time context descriptor'
  );
  const declaredOutput = captureConstructionFields(props.output, [
    'values',
    'validity',
    'validCount',
    'rowSlots',
    'status'
  ]);
  validateRequirement(
    id,
    typeof declaredOutput.status === 'object' && declaredOutput.status !== null,
    'output.status must be an object containing invalidCount'
  );
  const output = Object.freeze({
    ...declaredOutput,
    status: captureWritableStatusFields(id, declaredOutput.status, ['invalidCount'])
  });
  let rolling: Readonly<GPUStationStackRollingMean> | undefined;
  if (props.rollingMean !== undefined) {
    validateRequirement(
      id,
      typeof props.rollingMean === 'object' && props.rollingMean !== null,
      'rollingMean must be an object when supplied'
    );
    const declaredRolling = captureConstructionFields(props.rollingMean, [
      'windowLength',
      'values',
      'rows'
    ]);
    validateRequirement(
      id,
      typeof declaredRolling.rows === 'object' && declaredRolling.rows !== null,
      'rollingMean.rows must be an object with values and validity destinations'
    );
    rolling = Object.freeze({
      ...declaredRolling,
      rows: captureConstructionFields(declaredRolling.rows, ['values', 'validity'])
    });
  }
  const periodAxis = captureConstructionFields(props.periodAxis, [
    'kind',
    'count',
    'origin',
    'width'
  ]);
  const {stationCount, stationIds, timestamps, temporalContext, values, mask} = props;
  const duplicates = props.duplicateObservations ?? 'mean';
  validateRequirement(id, periodAxis.kind === 'fixed', "periodAxis.kind must be 'fixed'");
  validateCapacity(id, 'stationCount', stationCount, 1, MAXIMUM_SLOT_COUNT);
  validateCapacity(id, 'periodAxis.count', periodAxis.count, 1, GPU_PERIOD_INDEX_MAXIMUM_COUNT);
  const slotCount = stationCount * periodAxis.count;
  validateMaximumCount(id, 'stationCount * periodAxis.count', slotCount, MAXIMUM_SLOT_COUNT);
  validateRequirement(
    id,
    duplicates === 'mean' || duplicates === 'first' || duplicates === 'last',
    "duplicateObservations must be 'mean', 'first' or 'last'"
  );
  validateSinglePackedView(stationIds, ['uint32'], identity, 'stationIds');
  const rowCount = stationIds.length;
  validateCapacity(id, 'stationIds length', rowCount, 1, MAXIMUM_ROW_COUNT);
  const inputs = {stationIds, timestamps, values, mask};
  for (const [name, view, format] of [
    ['timestamps', timestamps, 'uint32x2'],
    ['values', values, 'float32'],
    ...(mask ? [['mask', mask, 'uint32'] as const] : [])
  ] as const) {
    validateSinglePackedView(view, [format], identity, name);
    validateViewLength(id, name, view, rowCount);
  }
  if (rolling) {
    validateCapacity(
      id,
      'rollingMean.windowLength',
      rolling.windowLength,
      1,
      MAXIMUM_ROLLING_WINDOW_LENGTH
    );
    validateMaximumCount(
      id,
      'periodAxis.count with rollingMean',
      periodAxis.count,
      MAXIMUM_RASTER_STREAM_CHUNK_SLICE_COUNT
    );
    const ringLength = stationCount * rolling.windowLength;
    validateMaximumCount(id, 'rollingMean ring length', ringLength, MAXIMUM_SLOT_COUNT);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'rollingMean ring',
      ringLength * 4,
      'reduce stationCount or rollingMean.windowLength'
    );
  }
  const outputPorts = [
    ['output.values', output.values, 'float32', slotCount],
    ['output.validity', output.validity, 'uint32', slotCount],
    ['output.validCount', output.validCount, 'uint32', slotCount],
    ['output.rowSlots', output.rowSlots, 'uint32', rowCount],
    ['output.status.invalidCount', output.status.invalidCount, 'uint32', 1],
    ...(rolling
      ? [
          ['rollingMean.values', rolling.values, 'float32', slotCount] as const,
          ['rollingMean.rows.values', rolling.rows.values, 'float32', rowCount] as const,
          ['rollingMean.rows.validity', rolling.rows.validity, 'uint32', rowCount] as const
        ]
      : [])
  ] as const;
  for (const [name, view, format, length] of outputPorts) {
    validateSinglePackedView(view, [format], identity, name);
    validateViewLength(id, name, view, length);
  }
  const destinations = Object.fromEntries(outputPorts.map(([name, view]) => [name, view]));
  validateGraphOutputsDisjointFromInputs(id, destinations, inputs);
  validateDisjointWritableViews(id, destinations, {separateDispatches: true});
  // The mapper co-binds these writable destinations. The prepared child contributors validate
  // their own co-bound ranges and access modes.
  validateDisjointWritableViews(id, {
    'output.rowSlots': output.rowSlots,
    'output.status.invalidCount': output.status.invalidCount
  });
  validateWritableBuffersDisjointFromReadOnly(
    id,
    {'output.validity': output.validity},
    {'output.validCount': output.validCount}
  );
  validateGraphChunkBindingRanges(graph, id, {...inputs, ...destinations});
  if (duplicates === 'mean') {
    validateMaximumCount(
      id,
      'stationCount * periodAxis.count',
      slotCount,
      getGPUValueCubeMaximumBinCount(graph.device)
    );
  } else {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'temporal endpoint scratch',
      Math.max(slotCount, rowCount) * 8,
      'reduce stationCount, periodAxis.count or row count'
    );
  }
  const builder = new RecipeBuilder(graph);
  const periods = createTransientView(graph, `${id}-internal-periods`, 'uint32', rowCount);
  builder.add(
    new GPUPeriodIndex({
      id: `${id}-period-index`,
      temporalContext,
      periods: periodAxis,
      timestamps,
      mask,
      output: {periods}
    })
  );
  const acceptedRows =
    duplicates === 'mean'
      ? undefined
      : createTransientView(graph, `${id}-internal-accepted-rows`, 'uint32', rowCount);
  builder.addGlue(
    'clear-invalid-count',
    createFillNode(graph, {
      id: `${id}-clear-invalid-count`,
      operation: CONTRIBUTOR,
      view: output.status.invalidCount,
      type: 'u32',
      value: '0u'
    })
  );
  builder.addGlue(
    'row-slots',
    createStationStackMapNode(graph, id, {...props, periodAxis, output}, periods, acceptedRows)
  );

  if (duplicates === 'mean') {
    builder.add(
      new GPUValueCube({
        id: `${id}-mean`,
        scaleMode: 'per-bin',
        cellCount: stationCount,
        periodCount: periodAxis.count,
        cells: stationIds,
        periods,
        values,
        mask,
        output: {mean: output.values, validCount: output.validCount}
      })
    );
  } else {
    addTemporalEndpoints(
      builder,
      id,
      {
        stationIds,
        timestamps,
        values,
        periodAxis,
        stationCount,
        output
      },
      duplicates,
      acceptedRows!,
      slotCount
    );
  }

  builder.addGlue(
    'dense-validity',
    createWGSLKernelNode(graph, {
      id: `${id}-dense-validity`,
      operation: CONTRIBUTOR,
      invocationCount: slotCount,
      bindings: [
        {name: 'validCount', view: output.validCount, type: 'u32', access: 'read'},
        {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
      ],
      body: 'validity[validityOffset + index] = u32(validCount[validCountOffset + index] != 0u);'
    })
  );
  if (rolling) {
    addRollingMean(builder, id, output, rolling, stationCount, periodAxis.count);
  }
  return {
    contributors: builder.contributors,
    outputs: {
      ...output,
      ...(rolling && {rollingMean: {values: rolling.values, rows: rolling.rows}})
    },
    intermediates: {periods},
    status: {stages: [{stage: 'row-slots', status: output.status}]}
  };
}

function addTemporalEndpoints<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  props: Pick<
    GPUStationStackProps,
    'stationIds' | 'timestamps' | 'values' | 'periodAxis' | 'stationCount' | 'output'
  >,
  duplicates: 'first' | 'last',
  acceptedRows: GraphDataView<'uint32'>,
  slotCount: number
): void {
  const {graph} = builder;
  const {stationIds, timestamps, values, periodAxis, stationCount, output} = props;
  const words = getGPUTemporalReductionWordParameterValues(periodAxis.origin, periodAxis.width);
  const parameters = createTransientView(
    graph,
    `${id}-internal-temporal-parameters`,
    'uint32',
    words.length
  );
  builder.addGlue(
    'temporal-parameters',
    createWGSLKernelNode(graph, {
      id: `${id}-temporal-parameters`,
      operation: CONTRIBUTOR,
      invocationCount: 1,
      bindings: [{name: 'parameters', view: parameters, type: 'u32', access: 'read_write'}],
      body: Array.from(
        words,
        (word, index) => `parameters[parametersOffset + ${index}u] = ${word}u;`
      ).join('\n')
    })
  );
  const otherEndpoint = createTransientView(
    graph,
    `${id}-internal-other-endpoint`,
    'float32',
    slotCount
  );
  builder.add(
    new GPUTemporalReduction({
      id: `${id}-endpoint`,
      cellIds: stationIds,
      timestamps,
      values,
      mask: acceptedRows,
      cellCount: stationCount,
      bucketCount: periodAxis.count,
      parameters,
      output: {
        validCount: output.validCount,
        first: duplicates === 'first' ? output.values : otherEndpoint,
        last: duplicates === 'last' ? output.values : otherEndpoint,
        minimum: createTransientView(graph, `${id}-internal-minimum`, 'float32', slotCount),
        maximum: createTransientView(graph, `${id}-internal-maximum`, 'float32', slotCount),
        occupiedSlots: {
          // One ID per possible slot is sufficient for all submissions.
          ids: createTransientView(graph, `${id}-internal-occupied-slots`, 'uint32', slotCount),
          status: {
            count: createTransientView(graph, `${id}-internal-occupied-count`, 'uint32', 1),
            overflow: createTransientView(graph, `${id}-internal-occupied-overflow`, 'uint32', 1)
          }
        }
      }
    })
  );
}

function addRollingMean<Parameters>(
  builder: RecipeBuilder<Parameters>,
  id: string,
  stack: GPUStationStackOutput,
  rolling: GPUStationStackRollingMean,
  stationCount: number,
  periodCount: number
): void {
  const {graph} = builder;
  const parameters = createTransientView(
    graph,
    `${id}-internal-rolling-parameters`,
    'float32',
    GPU_RASTER_STREAMING_ACCUMULATOR_PARAMETER_LENGTH
  );
  builder.addGlue(
    'rolling-parameters',
    createWGSLKernelNode(graph, {
      id: `${id}-rolling-parameters`,
      operation: CONTRIBUTOR,
      invocationCount: parameters.length,
      bindings: [{name: 'parameters', view: parameters, type: 'f32', access: 'read_write'}],
      // GPURasterRollingMean reads reset and activeSliceCount from the shared streaming layout.
      body: `parameters[parametersOffset + index] = select(0.0, 1.0, index == 0u);
  if (index == 1u) { parameters[parametersOffset + index] = ${periodCount}.0; }`
    })
  );
  const ring = createTransientView(
    graph,
    `${id}-internal-rolling-ring`,
    'float32',
    stationCount * rolling.windowLength
  );
  const seenCount = createTransientView(
    graph,
    `${id}-internal-rolling-seen`,
    'uint32',
    stationCount
  );
  builder.add(
    new GPURasterRollingMean({
      id: `${id}-rolling-mean`,
      cellCount: stationCount,
      chunkSliceCount: periodCount,
      windowLength: rolling.windowLength,
      regularAccumulation: 'fixed-point',
      values: stack.values,
      mask: stack.validity,
      parameters,
      output: rolling.values,
      ring,
      seenCount
    })
  );
  builder.add(
    new GPUStationStackToRows({
      id: `${id}-rolling-to-rows`,
      values: rolling.values,
      rowSlots: stack.rowSlots,
      output: rolling.rows
    })
  );
}
