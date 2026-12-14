// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) Robert Christie
// SPDX-FileCopyrightText: Copyright (c) Rigi contributors

import {Buffer} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUCompaction} from '@luma.gl/graph/gpu-primitives';
import type {GPUCompletenessStatusPort, GPUUncertaintyStatusPort} from '../contracts/status';
import {resolveGPUSpatialContext, type GPUSpatialContext} from '../contracts/spatial-context';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import type {GPUCompactOutput, GPUStatusScalar} from '../kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  createPublishNode,
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../kernels/wgsl-kernel-nodes';
import {CERTIFIED_DECISION_WGSL} from './certified-decision-kernels';
import {
  CERTIFIED_DECISION_ID,
  CERTIFIED_DECISION_WORD_COUNT,
  getCertifiedDecisionRowCount,
  MAXIMUM_CERTIFIED_DECISION_ROW_COUNT,
  type GPUCertifiedDecisionKind
} from './certified-decision-parameters';

const OPERATION = 'GPUCertifiedDecision';
const STATUS_FIELDS = ['unresolvedCount', 'complete'] as const;
const COMPACT_STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
// A packed scan at the row cap has at most three levels and two offset passes at 256
// rows per block. Compaction adds normalization and scatter, with one spare node.
const PACKED_COMPACTION_COMMAND_NODE_ALLOWANCE = 8;

export type GPUCertifiedDecisionOutput = {
  /** One sign (-1 or +1) or uncertain code (2) per input row. Extra rows are untouched. */
  decisions: GraphDataView<'sint32'>;
  /** Stable prefix of uncertain source rows, in ascending order. */
  uncertain: {
    ids: GPUCompactOutput['ids'];
    status: Required<Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'>>;
  };
  /** Counts all rows needing fallback, including omitted IDs. Complete is 1 when that count is zero. */
  status: Required<
    Pick<GPUUncertaintyStatusPort & GPUCompletenessStatusPort, 'unresolvedCount' | 'complete'>
  >;
};

export type GPUCertifiedDecisionProps = {
  id?: string;
  kind: GPUCertifiedDecisionKind;
  /** Planar coordinates for orientation and incircle. Defaults to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /**
   * Packed raw binary32 words. Orientation uses (first.xy, second.xy, third.xy), incircle
   * appends query.xy. Use the parameter packer on original geometry coordinates. When preparing
   * raw words directly, mark any inexact coordinate conversion with a NaN word.
   * Threshold uses (estimate, threshold, estimate error, threshold error). Threshold errors
   * are nonnegative upper bounds relative to the encoded centers.
   */
  parameters: GraphDataView<'uint32'>;
  /** Caller-owned, packed destinations disjoint from the input and one another. */
  output: GPUCertifiedDecisionOutput;
};

function getWritableViews(output: GPUCertifiedDecisionOutput) {
  return {
    'output.decisions': output.decisions,
    'output.uncertain.ids': output.uncertain.ids,
    'output.uncertain.status.count': output.uncertain.status.count,
    'output.uncertain.status.requiredCount': output.uncertain.status.requiredCount,
    'output.uncertain.status.overflow': output.uncertain.status.overflow,
    'output.status.unresolvedCount': output.status.unresolvedCount,
    'output.status.complete': output.status.complete
  };
}

function getWritableDispatches(
  output: GPUCertifiedDecisionOutput,
  rowCount: number
): Readonly<Record<string, GraphDataView>>[] {
  const compactStatus = {
    'output.uncertain.status.count': output.uncertain.status.count,
    'output.uncertain.status.requiredCount': output.uncertain.status.requiredCount,
    'output.uncertain.status.overflow': output.uncertain.status.overflow
  };
  const decisionStatus = {
    'output.status.unresolvedCount': output.status.unresolvedCount,
    'output.status.complete': output.status.complete
  };
  if (rowCount === 0) return [{...compactStatus, ...decisionStatus}];
  return [
    {'output.decisions': output.decisions},
    {
      ...compactStatus,
      ...(output.uncertain.ids.length > 0 ? {'output.uncertain.ids': output.uncertain.ids} : {})
    },
    decisionStatus
  ];
}

/**
 * Filters a packed batch for CPU rechecking. Orientation and incircle certify the sign of the
 * source planar coordinates when their encoding is exact. Threshold certifies the ordering of
 * operands enclosed by the supplied absolute error bounds. Each predicate uses one invocation
 * per row.
 *
 * Compile-time: id, kind, spatialContext and all view layouts. Per-frame: parameter view contents.
 * Readback and fallback belong to the caller. GPU status describes the signs before fallback.
 */
export class GPUCertifiedDecision implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props;
  readonly rowCount: number;
  /** Upper bound including the published packed compaction's scan and scatter. */
  readonly estimatedCommandNodeCount: number;
  private readonly boundViews: Readonly<Record<string, GraphDataView>>;

  constructor(inputProps: GPUCertifiedDecisionProps) {
    const fields = captureConstructionFields(inputProps, [
      'id',
      'kind',
      'spatialContext',
      'parameters',
      'output'
    ]);
    const id = fields.id ?? CERTIFIED_DECISION_ID;
    const identity = {id, contributor: OPERATION};
    const spatialContext = resolveGPUSpatialContext(id, fields.spatialContext);
    validateSinglePackedView(fields.parameters, ['uint32'], identity, 'parameters');
    const rowCount = getCertifiedDecisionRowCount(
      id,
      fields.kind,
      fields.parameters.length,
      'parameters'
    );
    const estimatedCommandNodeCount =
      rowCount === 0 ? 1 : 3 + PACKED_COMPACTION_COMMAND_NODE_ALLOWANCE;
    validateCommandNodeBudget(id, estimatedCommandNodeCount);

    validateRequirement(
      identity,
      typeof fields.output === 'object' && fields.output !== null,
      'output must provide decisions, uncertain and status'
    );
    const outputFields = captureConstructionFields(fields.output, [
      'decisions',
      'uncertain',
      'status'
    ]);
    validateRequirement(
      identity,
      typeof outputFields.uncertain === 'object' && outputFields.uncertain !== null,
      'output.uncertain must provide ids and status'
    );
    const compactFields = captureConstructionFields(outputFields.uncertain, ['ids', 'status']);
    validateRequirement(
      identity,
      typeof compactFields.status === 'object' && compactFields.status !== null,
      'output.uncertain.status must provide count, requiredCount and overflow'
    );
    validateRequirement(
      identity,
      typeof outputFields.status === 'object' && outputFields.status !== null,
      'output.status must provide unresolvedCount and complete'
    );
    const output = Object.freeze({
      decisions: outputFields.decisions,
      uncertain: Object.freeze({
        ids: compactFields.ids,
        status: captureWritableStatusFields(
          identity,
          compactFields.status,
          COMPACT_STATUS_FIELDS,
          'output.uncertain.status'
        )
      }),
      status: captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS)
    });
    validateSinglePackedView(output.decisions, ['sint32'], identity, 'output.decisions');
    validateCapacity(
      identity,
      'output.decisions.length',
      output.decisions.length,
      rowCount,
      MAXIMUM_CERTIFIED_DECISION_ROW_COUNT
    );
    validateSinglePackedView(output.uncertain.ids, ['uint32'], identity, 'output.uncertain.ids');
    validateCapacity(
      identity,
      'output.uncertain.ids.length',
      output.uncertain.ids.length,
      0,
      MAXIMUM_CERTIFIED_DECISION_ROW_COUNT
    );
    for (const [path, view] of [
      ['output.uncertain.status.count', output.uncertain.status.count],
      ['output.uncertain.status.requiredCount', output.uncertain.status.requiredCount],
      ['output.uncertain.status.overflow', output.uncertain.status.overflow],
      ['output.status.unresolvedCount', output.status.unresolvedCount],
      ['output.status.complete', output.status.complete]
    ] satisfies [string, GPUStatusScalar][]) {
      validateSinglePackedView(view, ['uint32'], identity, path);
      validateViewLength(identity, path, view, 1);
    }
    const outputs = getWritableViews(output);
    const inputs = {parameters: fields.parameters};
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateDisjointWritableViews(id, outputs, {separateDispatches: true});
    validateWritableImportHandles(id, outputs, inputs);
    const boundViews: Record<string, GraphDataView> = rowCount > 0 ? {...inputs} : {};
    for (const dispatch of getWritableDispatches(output, rowCount)) {
      validateDisjointWritableViews(id, dispatch, {strictAlignedBindings: true});
      Object.assign(boundViews, dispatch);
    }
    for (const [path, view] of Object.entries(boundViews)) {
      validateRequirement(
        identity,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${path} buffer usage must include Buffer.STORAGE`
      );
    }
    this.id = id;
    this.props = Object.freeze({...fields, spatialContext, output});
    this.rowCount = rowCount;
    this.estimatedCommandNodeCount = estimatedCommandNodeCount;
    this.boundViews = Object.freeze(boundViews);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, rowCount} = this;
    const {kind, output, parameters} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      parameters,
      ...Object.values(getWritableViews(output))
    ]);
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    const statusBindings: WGSLKernelBinding[] = [
      {
        name: 'unresolvedCount',
        view: output.status.unresolvedCount,
        type: 'u32',
        access: 'read_write'
      },
      {name: 'complete', view: output.status.complete, type: 'u32', access: 'read_write'}
    ];
    if (rowCount === 0) {
      return [
        createWGSLKernelNode(graph, {
          id: `${id}-empty`,
          operation: OPERATION,
          variant: 'empty',
          invocationCount: 1,
          bindings: [
            {name: 'count', view: output.uncertain.status.count, type: 'u32', access: 'read_write'},
            {
              name: 'requiredCount',
              view: output.uncertain.status.requiredCount,
              type: 'u32',
              access: 'read_write'
            },
            {
              name: 'overflow',
              view: output.uncertain.status.overflow,
              type: 'u32',
              access: 'read_write'
            },
            ...statusBindings
          ],
          body: `count[countOffset] = 0u;
  requiredCount[requiredCountOffset] = 0u;
  overflow[overflowOffset] = 0u;
  unresolvedCount[unresolvedCountOffset] = 0u;
  complete[completeOffset] = 1u;`
        })
      ];
    }
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'uncertain compaction scratch',
      rowCount * Uint32Array.BYTES_PER_ELEMENT,
      'reduce parameters.length'
    );
    const sourceRows = createTransientView(graph, `${id}-source-rows`, 'uint32', rowCount);
    const uncertainFlags = createTransientView(graph, `${id}-uncertain-flags`, 'uint32', rowCount);
    const compactRows = createTransientView(graph, `${id}-compact-rows`, 'uint32', rowCount);
    const selectedCount = createTransientView(graph, `${id}-selected-count`, 'uint32', 1);
    const firstPoint = 'vec2u(parameters[base], parameters[base + 1u])';
    const secondPoint = 'vec2u(parameters[base + 2u], parameters[base + 3u])';
    const thirdPoint = 'vec2u(parameters[base + 4u], parameters[base + 5u])';
    const decisionExpressions: Record<GPUCertifiedDecisionKind, string> = {
      threshold: `certifiedThresholdDecision(vec4u(${firstPoint}, ${secondPoint}))`,
      orientation: `certifiedOrientationDecision(${firstPoint}, ${secondPoint}, ${thirdPoint})`,
      incircle: `certifiedIncircleDecision(${firstPoint}, ${secondPoint}, ${thirdPoint},
    vec2u(parameters[base + 6u], parameters[base + 7u]))`
    };
    return [
      createWGSLKernelNode(graph, {
        id: `${id}-classify`,
        operation: OPERATION,
        variant: kind,
        invocationCount: rowCount,
        bindings: [
          {name: 'parameters', view: parameters, type: 'u32', access: 'read'},
          {name: 'decisions', view: output.decisions, type: 'i32', access: 'read_write'},
          {name: 'sourceRows', view: sourceRows, type: 'u32', access: 'read_write'},
          {name: 'uncertainFlags', view: uncertainFlags, type: 'u32', access: 'read_write'}
        ],
        declarations: CERTIFIED_DECISION_WGSL,
        body: `let base = parametersOffset + ${CERTIFIED_DECISION_WORD_COUNT[kind]}u * index;
  let decision = ${decisionExpressions[kind]};
  decisions[decisionsOffset + index] = decision;
  sourceRows[sourceRowsOffset + index] = index;
  uncertainFlags[uncertainFlagsOffset + index] = select(0u, 1u, decision == CERTIFIED_DECISION_UNCERTAIN);`
      }),
      ...new GPUCompaction({
        id: `${id}-compaction`,
        input: sourceRows,
        flags: uncertainFlags,
        output: compactRows,
        count: selectedCount
      }).getCommandNodes(graph),
      createPublishNode(graph, {
        id: `${id}-publish-uncertain`,
        operation: OPERATION,
        requiredCount: selectedCount,
        compactIds: compactRows,
        output: output.uncertain
      }),
      createWGSLKernelNode(graph, {
        id: `${id}-publish-status`,
        operation: OPERATION,
        variant: 'status',
        invocationCount: 1,
        bindings: [
          {name: 'selectedCount', view: selectedCount, type: 'u32', access: 'read'},
          ...statusBindings
        ],
        body: `let total = selectedCount[selectedCountOffset];
  unresolvedCount[unresolvedCountOffset] = total;
  complete[completeOffset] = select(0u, 1u, total == 0u);`
      })
    ];
  }
}
