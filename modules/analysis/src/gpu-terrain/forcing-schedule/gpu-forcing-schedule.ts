// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  GPURaster,
  type GPURasterBufferBand,
  type GPURasterMetadata
} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUInvalidStatusPort
} from '../../analysis-core/contracts/status';
import {
  resolveGPUTemporalContext,
  type GPUTemporalContext
} from '../../analysis-core/contracts/temporal-context';
import {
  snapshotRasterGrid,
  validateRasterGrid
} from '../../analysis-core/graph-support/raster-grid-metadata';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateStatusFields,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {validateDisjointWritableViews} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  getForcingScheduleCommandNodes,
  getForcingScheduleNodeCount
} from './forcing-schedule-nodes';
import {
  FORCING_SCHEDULE_ID,
  GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT,
  GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT,
  GPU_FORCING_SCHEDULE_PARAMETER_LENGTH
} from './forcing-schedule-parameters';

export type GPUForcingScheduleStatus = Required<GPUCompletenessStatusPort & GPUInvalidStatusPort>;

export type GPUForcingScheduleOutput = {
  /** One value per cell in affine raster order, in the declared unit. Invalid cells write NaN. */
  values: GraphDataView<'float32'>;
  /** One where the cell has all required finite, valid forcing values, zero elsewhere. */
  validity: GraphDataView<'uint32'>;
  /** Requested elapsed seconds, even outside knot coverage. An invalid time encoding writes NaN. */
  elapsedTime: GraphDataView<'float32'>;
  /** complete certifies all cells. invalidCount is the number of invalid output cells. */
  status: GPUForcingScheduleStatus;
};

export type GPUForcingScheduleProps = {
  id?: string;
  /** Output grid and common grid for every gridded knot. No spatial resampling is performed. */
  grid: GPURasterMetadata;
  /** Irregular float32-relative times in seconds with a bigint simulation origin. */
  temporalContext: GPUTemporalContext;
  /** Unit of values, such as 'm/s' for rainfall. Preserved by the sampler with no conversion. */
  unit: string;
  /** A scalar knot broadcasts to the grid. A gridded knot contains one value per cell. */
  layout: 'scalar' | 'gridded';
  /** Left hold or linear interpolation between knots. Both include exact knots and endpoints. */
  interpolation: 'hold' | 'linear';
  /** Strictly increasing, nonnegative elapsed seconds. One packed float32 row per knot. */
  timestamps: GraphDataView<'float32'>;
  /** Knot-major packed float32 values. Gridded values within each knot follow the grid affine. */
  values: GraphDataView<'float32'>;
  /** Optional packed uint32 flags matching values. Nonzero marks a usable finite value. */
  validity?: GraphDataView<'uint32'>;
  /** One packed float32 elapsed-time value, from a GPU producer or the host parameter packer. */
  parameters: GraphDataView<'float32'>;
  output: GPUForcingScheduleOutput;
};

const STATUS_FIELDS = ['complete', 'invalidCount'] as const;

/**
 * Samples an explicit simulation time and refreshes a borrowed raster band. The sampled rate
 * can be held over a solver step. The caller advances the elapsed time only after acceptance.
 * A retry starting at the same elapsed time observes the same forcing, regardless of duration.
 *
 * Compile-time: ID, grid, temporal context, unit, layout, interpolation and view bindings.
 * Per-frame: the contents of the timestamp, value, validity, parameter and output views.
 * Times are finite nonnegative float32 seconds, zero or normal. Linear intervals must have a
 * normal float32 width. Linear interior queries also require normal float32 distances from
 * both knots and normal normalized weights. Outside knot coverage, with a malformed axis, or
 * outside the supported interior range, every cell is invalid. Hold and exact queries require
 * just the selected knot. Linear interior queries require both.
 */
export class GPUForcingSchedule implements GPUCommandNodeProducer {
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  readonly temporalContext: Readonly<GPUTemporalContext>;
  readonly unit: string;
  /** The sampled values and validity can be passed directly to a raster stage on the same graph. */
  readonly band: GPURasterBufferBand<'float32'>;
  readonly raster: GPURaster;
  private readonly props: GPUForcingScheduleProps;
  private readonly cellCount: number;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUForcingScheduleProps) {
    const captured = captureConstructionFields(props, [
      'id',
      'grid',
      'temporalContext',
      'unit',
      'layout',
      'interpolation',
      'timestamps',
      'values',
      'validity',
      'parameters',
      'output'
    ]);
    const id = captured.id ?? FORCING_SCHEDULE_ID;
    validateRequirement(id, captured.grid != null, 'grid must supply raster metadata');
    const gridFields = captureConstructionFields(captured.grid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    validateRequirement(
      id,
      Array.isArray(gridFields.affine) && gridFields.affine.length === 6,
      'grid.affine must contain six finite values'
    );
    const grid = snapshotRasterGrid(gridFields);
    const cellCount = validateRasterGrid(id, grid);
    validateCapacity(id, 'grid cell count', cellCount, 1, GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT);
    validateRequirement(
      id,
      captured.temporalContext != null,
      'temporalContext must supply a time axis'
    );
    const temporalFields = captureConstructionFields(captured.temporalContext, [
      'encoding',
      'unit',
      'epoch',
      'axis',
      'timeZone'
    ]);
    validateRequirement(
      id,
      temporalFields.axis?.kind === 'irregular',
      'temporalContext.axis must be irregular'
    );
    const temporalContext = Object.freeze(
      resolveGPUTemporalContext(
        `${id} temporalContext`,
        {...temporalFields, axis: Object.freeze({kind: 'irregular'})},
        {encodings: ['float32-relative'], units: ['second'], axisKinds: ['irregular']}
      )
    );
    validateRequirement(
      id,
      typeof captured.unit === 'string' && captured.unit.trim().length > 0,
      'unit must be a non-empty string'
    );
    validateRequirement(
      id,
      captured.layout === 'scalar' || captured.layout === 'gridded',
      'layout must be scalar or gridded'
    );
    validateRequirement(
      id,
      captured.interpolation === 'hold' || captured.interpolation === 'linear',
      'interpolation must be hold or linear'
    );
    validateSinglePackedView(captured.timestamps, ['float32'], `${id} timestamps`, id);
    const knotCount = captured.timestamps.length;
    validateCapacity(id, 'timestamps rows', knotCount, 1, GPU_FORCING_SCHEDULE_MAXIMUM_KNOT_COUNT);
    const valueCount = knotCount * (captured.layout === 'scalar' ? 1 : cellCount);
    validateCapacity(id, 'values rows', valueCount, 1, GPU_FORCING_SCHEDULE_MAXIMUM_VALUE_COUNT);

    validateRequirement(id, captured.output != null, 'output must supply caller-owned views');
    const outputFields = captureConstructionFields(captured.output, [
      'values',
      'validity',
      'elapsedTime',
      'status'
    ]);
    validateRequirement(
      id,
      outputFields.status != null,
      'output.status must supply complete and invalidCount'
    );
    validateStatusFields(
      id,
      outputFields.status,
      STATUS_FIELDS,
      key => `output.status.${String(key)} is unsupported; expected complete and invalidCount`
    );
    const status = captureConstructionFields(outputFields.status, STATUS_FIELDS);
    const output = {...outputFields, status};
    const inputs = {
      timestamps: captured.timestamps,
      values: captured.values,
      validity: captured.validity,
      parameters: captured.parameters
    };
    const outputs = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.elapsedTime': output.elapsedTime,
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    };
    for (const [name, view, format, length] of [
      ['values', inputs.values, 'float32', valueCount],
      ...(inputs.validity === undefined
        ? []
        : [['validity', inputs.validity, 'uint32', valueCount] as const]),
      ['parameters', inputs.parameters, 'float32', GPU_FORCING_SCHEDULE_PARAMETER_LENGTH],
      ['output.values', output.values, 'float32', cellCount],
      ['output.validity', output.validity, 'uint32', cellCount],
      ['output.elapsedTime', output.elapsedTime, 'float32', 1],
      ['output.status.complete', status.complete, 'uint32', 1],
      ['output.status.invalidCount', status.invalidCount, 'uint32', 1]
    ] as const) {
      validateSinglePackedView(view, [format], `${id} ${name}`, id);
      validateViewLength(id, name, view, length);
    }
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateDisjointWritableViews(id, {
      'output.values': output.values,
      'output.validity': output.validity
    });
    validateDisjointWritableViews(id, {
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount
    });
    this.estimatedCommandNodeCount = getForcingScheduleNodeCount(knotCount, cellCount);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);

    this.id = id;
    this.temporalContext = temporalContext;
    this.unit = captured.unit;
    this.props = {...captured, grid, temporalContext, output};
    this.cellCount = cellCount;
    this.views = {...inputs, ...outputs};
    this.band = Object.freeze({
      id: 'forcing',
      format: 'float32' as const,
      storage: Object.freeze({kind: 'buffer' as const, values: output.values}),
      validity: output.validity
    });
    this.raster = new GPURaster({id, metadata: grid, bands: [this.band]});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    validateGraphViewsBelongToGraph(this.id, graph, Object.values(this.views));
    return getForcingScheduleCommandNodes(graph, this.id, this.props, this.cellCount, this.views);
  }
}
