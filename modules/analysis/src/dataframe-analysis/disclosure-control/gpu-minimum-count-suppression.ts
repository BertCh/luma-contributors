// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  CompiledGPUCommandGraph,
  GPUCommandGraph,
  GPUCommandGraphEncodeOptions,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateGPUStorageBindingByteLength,
  validateMaximumCount,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUParameterBuffer
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  createGPUComputationRecord,
  getGPUComputationAdapter,
  type CreateGPUComputationRecordProps
} from '../../computation-record/create-computation-record';
import type {GPUComputationRecord} from '../../computation-record/computation-record-types';
import {describeGPUCommandGraph} from '../../computation-record/describe-command-graph';
import {getMinimumCountSuppressionNodes} from './minimum-count-suppression-kernels';
import {
  getGPUMinimumCountSuppressionParameters,
  MINIMUM_COUNT_SUPPRESSION_ID,
  MINIMUM_COUNT_SUPPRESSION_OPERATION
} from './minimum-count-suppression-parameters';

const VALUE_FORMATS = ['float32', 'uint32', 'uint32x2'] as const;
export type GPUMinimumCountSuppressionValueFormat = (typeof VALUE_FORMATS)[number];

/** Optional count and loss evidence borrowed from the source aggregate. */
export type GPUMinimumCountSuppressionSourceStatus = {
  /** Number of live group rows in a compact aggregate. Omitted means all rows are live. */
  count?: GraphDataView<'uint32'>;
  /** An optional completeness certificate; exactly 1 is required when supplied. */
  complete?: GraphDataView<'uint32'>;
  /** Final output capacity loss. See `sourceOverflowPolicy` for exact retained rows. */
  overflow?: GraphDataView<'uint32'>;
  /** Candidate, pair-table and arithmetic loss always withhold the live result. */
  candidateOverflow?: GraphDataView<'uint32'>;
  pairOverflow?: GraphDataView<'uint32'>;
  sumOverflow?: GraphDataView<'uint32'>;
};

export type GPUMinimumCountSuppressionOutput<
  Format extends GPUMinimumCountSuppressionValueFormat = GPUMinimumCountSuppressionValueFormat
> = {
  /** One row per group. Published rows copy the input value; all other rows are zero-filled. */
  values: GraphDataView<Format>;
  /** One uint32 per group: 1 precisely when the value is published, including a true zero. */
  validity: GraphDataView<'uint32'>;
  /** One uint32 per group. Codes are absent (0), invalid (1), suppressed (2), published (3). */
  rowStatus: GraphDataView<'uint32'>;
  status: {
    /** One uint32: 1 when evaluation completed for the whole, untruncated source table. */
    complete: GraphDataView<'uint32'>;
    /** One uint32: number of unmasked contribution rows with invalid group rows or person IDs. */
    invalidCount: GraphDataView<'uint32'>;
    /** Optional uint32: 1 when the source reported final output capacity loss. */
    overflow?: GraphDataView<'uint32'>;
  };
};

export type GPUMinimumCountSuppressionProps<
  Format extends GPUMinimumCountSuppressionValueFormat = GPUMinimumCountSuppressionValueFormat
> = {
  id?: string;
  /** Aggregate column aligned to the groups to publish, including any compact tail. */
  values: GraphDataView<Format>;
  /** Per contribution, the zero-based row of its group in `values`. */
  groupRows: GraphDataView<'uint32'>;
  /** Per contribution, a stable person key. `0xffffffff` is a missing key. */
  personIds: GraphDataView<'uint32'>;
  /** Per contribution, nonzero includes the row. Match the aggregate's eligibility rule. */
  mask?: GraphDataView<'uint32'>;
  /** Per group, zero marks an invalid source value independently of its numeric encoding. */
  aggregateValidity?: GraphDataView<'uint32'>;
  /** Per group, zero means geometry is absent. For non-geometric tables omit this view. */
  geometryMask?: GraphDataView<'uint32'>;
  sourceStatus?: GPUMinimumCountSuppressionSourceStatus;
  /**
   * Defaults to 'withhold'. 'retain-exact-rows' permits final capacity truncation only for a
   * source that guarantees exact retained values, such as flow top-K without pair-table loss.
   * Requires count, overflow and pairOverflow or candidateOverflow. Mask contributions to
   * omitted groups. The whole-table complete word remains zero on truncation.
   */
  sourceOverflowPolicy?: 'withhold' | 'retain-exact-rows';
  /** One uint32 word from `getGPUMinimumCountSuppressionParameters`. */
  parameters: GraphDataView<'uint32'>;
  output: GPUMinimumCountSuppressionOutput<Format>;
};

const SOURCE_FIELDS = [
  'count',
  'complete',
  'overflow',
  'candidateOverflow',
  'pairOverflow',
  'sumOverflow'
] as const;
const STATUS_FIELDS = ['complete', 'invalidCount', 'overflow'] as const;

// Bound each packed sort column to 64 MiB and two-word value columns to 128 MiB.
const MAXIMUM_ROW_COUNT = 2 ** 24;
// A 32-bit radix sort applies eight digits, each with histogram, hierarchical scan and scatter.
// At this row cap the largest digit histogram is 2^20 words, giving three scan levels.
const SORT_COMMAND_NODE_ALLOWANCE = 8 * (2 + 5);

/**
 * Publish a group value only when it has at least the requested number of distinct contributing
 * people. Sort contributions by person then stably by group and count the starts of equal-pair
 * runs. Counts are private scratch. The caller supplies the group mapping, person identity and
 * eligibility matching the value being released.
 *
 * Compile-time: formats, view shapes, and optional port presence. Per-frame: all view contents,
 * including the threshold. No coordinate system is required.
 *
 * Outside the live prefix or geometry mask, the row is absent. Among present rows, incomplete
 * source evidence that affects retained values, a zero threshold or any malformed included
 * contribution withholds every row as invalid. Per-value mask and nonfinite float checks
 * invalidate individual rows. Other rows below the threshold are suppressed; equality passes.
 * Complete status certifies evaluation for the whole source table, including deliberate
 * suppression and per-value invalidity. Person keys, input mapping and eligibility come from the
 * caller.
 */
export class GPUMinimumCountSuppression<
  Format extends GPUMinimumCountSuppressionValueFormat = GPUMinimumCountSuppressionValueFormat
> implements GPUCommandNodeProducer
{
  readonly id: string;
  /** Upper bound including the nodes of both published sort primitives. */
  readonly estimatedCommandNodeCount: number;
  private readonly props: Readonly<GPUMinimumCountSuppressionProps<Format>>;
  private readonly views: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(props: GPUMinimumCountSuppressionProps<Format>) {
    const fields = captureConstructionFields(props, [
      'id',
      'values',
      'groupRows',
      'personIds',
      'mask',
      'aggregateValidity',
      'geometryMask',
      'sourceStatus',
      'sourceOverflowPolicy',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? MINIMUM_COUNT_SUPPRESSION_ID;
    const identity = {id, contributor: MINIMUM_COUNT_SUPPRESSION_OPERATION};
    validateRequirement(
      id,
      fields.output !== null && typeof fields.output === 'object',
      'output must supply caller-owned views'
    );
    const output = captureConstructionFields(fields.output, [
      'values',
      'validity',
      'rowStatus',
      'status'
    ]);
    validateRequirement(
      id,
      output.status !== null && typeof output.status === 'object',
      'output.status must supply complete and invalidCount'
    );
    const status = captureWritableStatusFields(id, output.status, STATUS_FIELDS);
    if (fields.sourceStatus !== undefined) {
      validateRequirement(
        id,
        fields.sourceStatus !== null && typeof fields.sourceStatus === 'object',
        'sourceStatus must be a map of uint32 views'
      );
    }
    const sourceStatus =
      fields.sourceStatus && captureConstructionFields(fields.sourceStatus, SOURCE_FIELDS);
    const sourceOverflowPolicy =
      fields.sourceOverflowPolicy === undefined ? 'withhold' : fields.sourceOverflowPolicy;
    validateOption(id, 'sourceOverflowPolicy', sourceOverflowPolicy, [
      'withhold',
      'retain-exact-rows'
    ]);
    if (sourceOverflowPolicy === 'retain-exact-rows') {
      validateRequirement(
        id,
        Boolean(
          sourceStatus?.count &&
            sourceStatus.overflow &&
            (sourceStatus.pairOverflow || sourceStatus.candidateOverflow)
        ),
        'sourceOverflowPolicy retain-exact-rows requires sourceStatus.count, overflow and pairOverflow or candidateOverflow'
      );
    }
    const snapshot = Object.freeze({
      ...fields,
      sourceStatus,
      sourceOverflowPolicy,
      output: Object.freeze({...output, status})
    });
    this.id = id;
    this.props = snapshot;

    validateSinglePackedView(fields.values, VALUE_FORMATS, identity, 'values');
    validateSinglePackedView(fields.groupRows, ['uint32'], identity, 'groupRows');
    const groupCount = fields.values.length;
    const rowCount = fields.groupRows.length;
    validateCapacity(id, 'values length', groupCount, 0, MAXIMUM_ROW_COUNT);
    validateCapacity(id, 'groupRows length', rowCount, 0, MAXIMUM_ROW_COUNT);
    const validateWords = (path: string, view: GraphDataView<'uint32'>, length: number) => {
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(id, path, view, length);
    };
    validateWords('personIds', fields.personIds, rowCount);
    validateWords('parameters', fields.parameters, 1);
    if (fields.mask !== undefined) validateWords('mask', fields.mask, rowCount);
    if (fields.aggregateValidity !== undefined) {
      validateWords('aggregateValidity', fields.aggregateValidity, groupCount);
    }
    if (fields.geometryMask !== undefined) {
      validateWords('geometryMask', fields.geometryMask, groupCount);
    }
    for (const field of SOURCE_FIELDS) {
      const view = sourceStatus?.[field];
      if (view !== undefined) validateWords(`sourceStatus.${field}`, view, 1);
    }

    validateSinglePackedView(output.values, [fields.values.format], identity, 'output.values');
    validateViewLength(id, 'output.values', output.values, groupCount);
    validateWords('output.validity', output.validity, groupCount);
    validateWords('output.rowStatus', output.rowStatus, groupCount);
    validateWords('output.status.complete', status.complete, 1);
    validateWords('output.status.invalidCount', status.invalidCount, 1);
    if (status.overflow !== undefined) {
      validateWords('output.status.overflow', status.overflow, 1);
    }

    const inputs = {
      values: fields.values,
      groupRows: fields.groupRows,
      personIds: fields.personIds,
      mask: fields.mask,
      aggregateValidity: fields.aggregateValidity,
      geometryMask: fields.geometryMask,
      parameters: fields.parameters,
      ...Object.fromEntries(
        SOURCE_FIELDS.map(field => [`sourceStatus.${field}`, sourceStatus?.[field]] as const)
      )
    };
    const valueOutputs = {
      'output.values': output.values,
      'output.validity': output.validity,
      'output.rowStatus': output.rowStatus
    };
    const statusOutputs = {
      'output.status.complete': status.complete,
      'output.status.invalidCount': status.invalidCount,
      'output.status.overflow': status.overflow
    };
    const outputs = {...valueOutputs, ...statusOutputs};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    if (groupCount > 0) validateDisjointWritableViews(id, valueOutputs);
    validateDisjointWritableViews(id, statusOutputs);
    this.views = {...inputs, ...outputs};

    this.estimatedCommandNodeCount =
      2 +
      (groupCount > 0 ? 2 : 0) +
      (rowCount > 0 ? 1 : 0) +
      (groupCount > 0 && rowCount > 0 ? 2 * SORT_COMMAND_NODE_ALLOWANCE + 1 : 0);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
  }

  /**
   * Prepares a host function that submits the compiled graph and returns its computation record.
   * Import a dedicated uint32 GPUParameterBuffer at offset zero when building this contributor.
   * The host writes the same threshold it records, after encoding and immediately before submit.
   */
  createRecordedSubmission<Parameters>(
    compiled: CompiledGPUCommandGraph<Parameters>,
    parameterBuffer: GPUParameterBuffer<'uint32'>
  ) {
    const {id, props} = this;
    const {buffer, byteOffset} = props.parameters;
    const device = compiled.device;
    validateRequirement(
      id,
      byteOffset === 0 && buffer.defaultBuffer === parameterBuffer.buffer,
      'parameterBuffer must be the imported uint32 parameters buffer at byte offset zero'
    );
    const initialize = compiled.preflight.nodes.find(
      node => node.id === `${id}-internal-initialize`
    );
    const binding = initialize?.resources?.[0];
    const parameterIsWritten = compiled.preflight.nodes.some(node =>
      node.resources?.some(
        resource =>
          resource.kind === 'buffer' &&
          resource.id === buffer.id &&
          (resource.usage === 'storage-write' ||
            resource.usage === 'storage-read-write' ||
            resource.usage === 'copy-destination')
      )
    );
    validateRequirement(
      id,
      compiled.id === buffer.graph.id &&
        initialize?.operation === MINIMUM_COUNT_SUPPRESSION_OPERATION &&
        binding?.id === buffer.id &&
        binding.byteOffset === 0 &&
        binding.format === 'uint32' &&
        binding.length === 1 &&
        binding.usage === 'storage-read' &&
        !parameterIsWritten,
      "compiled graph must read this contributor's parameterBuffer without writing it"
    );
    const compiledOverflowPolicy = initialize?.variant;
    const expectedOverflowPolicy = props.sourceOverflowPolicy ?? 'withhold';
    validateRequirement(
      id,
      compiledOverflowPolicy === expectedOverflowPolicy,
      `compiled graph sourceOverflowPolicy must be '${expectedOverflowPolicy}', received ${String(compiledOverflowPolicy)}`
    );
    const adapter = getGPUComputationAdapter(device);
    const description = describeGPUCommandGraph(compiled, {domain: 'dataframe-analysis'});
    return ({
      minimumPersonCount,
      encodeOptions,
      record
    }: {
      minimumPersonCount: number;
      encodeOptions: GPUCommandGraphEncodeOptions<Parameters>;
      record: Omit<CreateGPUComputationRecordProps, 'adapter' | 'graphs' | 'runId'>;
    }): GPUComputationRecord => {
      const settings = getGPUMinimumCountSuppressionParameters(minimumPersonCount, id);
      const computationRecord = createGPUComputationRecord({
        ...record,
        runId: undefined,
        adapter,
        graphs: [description],
        parameters: {
          ...record.parameters,
          ...settings.computationParameters,
          [`${id}.sourceOverflowPolicy`]: compiledOverflowPolicy
        }
      });
      const encoder = device.createCommandEncoder({id: `${id}-publication-encoder`});
      try {
        compiled.encode(encoder, {
          ...encodeOptions,
          buffers: {...encodeOptions.buffers, [buffer.id]: parameterBuffer.buffer}
        });
        const commands = encoder.finish();
        try {
          parameterBuffer.write(settings.values);
        } catch (error) {
          commands.destroy();
          throw error;
        }
        device.submit(commands);
        return computationRecord;
      } finally {
        encoder.destroy();
      }
    };
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    validateGraphViewsBelongToGraph(id, graph, Object.values(this.views));
    validateGraphChunkBindingRanges(
      graph,
      id,
      Object.fromEntries(Object.entries(this.views).filter(([, view]) => view && view.length > 0))
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'groupRows and personIds sort columns',
      props.groupRows.length * Uint32Array.BYTES_PER_ELEMENT,
      'reduce contribution row count'
    );
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'per-group person count scratch',
      props.values.length * Uint32Array.BYTES_PER_ELEMENT,
      'reduce group count'
    );
    const nodes = getMinimumCountSuppressionNodes(graph, id, props);
    validateMaximumCount(id, 'command node count', nodes.length, this.estimatedCommandNodeCount);
    return nodes;
  }
}
