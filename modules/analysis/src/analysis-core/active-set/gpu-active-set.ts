// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core/api';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphGPUIndirectCondition,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUVisibilityWorkflow} from '@luma.gl/graph/gpu-scene';
import {validateWritableImportHandles} from '../counter-random-stream/validate-writable-import-handles';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../kernels/construction-snapshot';
import type {GPUCompactOutput} from '../kernels/gpu-contributor-types';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateCompactOutput,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validatePowerOfTwo,
  validateRequirement,
  validateSinglePackedView
} from '../kernels/gpu-contributor-utils';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../kernels/graph-chunk-dispatch';
import {
  createFillNode,
  createPublishNode,
  createWGSLActiveCountDispatch
} from '../kernels/wgsl-kernel-nodes';
import {
  ACTIVE_SET_COMPACTION_NODE_ALLOWANCE,
  ACTIVE_SET_WORKGROUP_SIZE,
  MAXIMUM_ACTIVE_SET_ROW_COUNT
} from './active-set-parameters';

const OPERATION = 'active-set';
const STATUS_FIELDS = ['count', 'requiredCount', 'overflow'] as const;
// The bounded dispatcher requires a power of two above one; 256 fits WebGPU core limits.
const MINIMUM_WORKGROUP_SIZE = 2;
const MAXIMUM_WORKGROUP_SIZE = 256;

/** A bounded, ascending list of zero-based rows in the source mask. */
export type GPUActiveSetOutput = Omit<GPUCompactOutput, 'status'> & {
  status: Pick<GPUCompactOutput['status'], 'count' | 'requiredCount' | 'overflow'>;
};

export type GPUActiveSetProps = {
  id?: string;
  /** One packed uint32 per source item. Any nonzero word selects that item. */
  mask: GraphDataView<'uint32'>;
  output: GPUActiveSetOutput;
  /** Workgroup size of an optional indirect consumer. Power of two in [2, 256], defaults to 64. */
  workgroupSize?: number;
};

/** Graph-owned indirect record and the updater that writes it from the published count. */
export type GPUActiveSetDispatch<Parameters> = {
  updateNode: GPUCommandNode<Parameters>;
  condition: GPUCommandGraphGPUIndirectCondition;
};

/**
 * Compacts a cell or particle mask with published GPUVisibilityWorkflow, which uses GPUCompaction.
 * Only `output.ids[0..count)` is defined. Add the contributor to a graph, then optionally add its
 * dispatch updater and consumer.
 * Compile-time: id, view shapes and bindings, and workgroupSize. Per-frame: mask contents.
 */
export class GPUActiveSet implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUActiveSetProps>;
  readonly workgroupSize: number;
  readonly estimatedCommandNodeCount: number;
  private readonly boundViews: Readonly<Record<string, GraphDataView | undefined>>;

  constructor(inputProps: GPUActiveSetProps) {
    const fields = captureConstructionFields(inputProps, ['id', 'mask', 'output', 'workgroupSize']);
    const id = fields.id ?? OPERATION;
    const identity = {id, contributor: OPERATION};
    const {mask, workgroupSize = ACTIVE_SET_WORKGROUP_SIZE} = fields;
    validateSinglePackedView(mask, ['uint32'], identity, 'mask');
    validateCapacity(id, 'mask.length', mask.length, 0, MAXIMUM_ACTIVE_SET_ROW_COUNT);
    validatePowerOfTwo(
      id,
      'workgroupSize',
      workgroupSize,
      MINIMUM_WORKGROUP_SIZE,
      MAXIMUM_WORKGROUP_SIZE
    );
    validateRequirement(
      id,
      fields.output && typeof fields.output === 'object',
      'output must provide ids and status'
    );
    const outputFields = captureConstructionFields(fields.output, ['ids', 'status']);
    validateRequirement(
      id,
      outputFields.status && typeof outputFields.status === 'object',
      'output.status must provide count and overflow'
    );
    const output = Object.freeze({
      ids: outputFields.ids,
      status: captureWritableStatusFields(identity, outputFields.status, STATUS_FIELDS)
    });
    validateCompactOutput(identity, output);
    validateCapacity(id, 'output.ids.length', output.ids.length, 0, MAXIMUM_ACTIVE_SET_ROW_COUNT);
    const outputViews = {
      'output.ids': output.ids,
      'output.status.count': output.status.count,
      'output.status.requiredCount': output.status.requiredCount,
      'output.status.overflow': output.status.overflow
    };
    const inputs = {mask};
    validateGraphOutputsDisjointFromInputs(id, outputViews, inputs);
    validateWritableImportHandles(id, outputViews, inputs);
    const boundOutputs = {
      ...outputViews,
      'output.ids': mask.length > 0 && output.ids.length > 0 ? output.ids : undefined
    };
    const publishViews = {
      ...boundOutputs,
      'output.ids': output.ids.length < mask.length ? boundOutputs['output.ids'] : undefined
    };
    validateDisjointWritableViews(id, publishViews, {strictAlignedBindings: true});
    validateDisjointWritableViews(id, boundOutputs, {separateDispatches: true});
    const boundViews = {...boundOutputs, mask: mask.length > 0 ? mask : undefined};
    for (const [path, view] of Object.entries(boundViews)) {
      if (!view) continue;
      validateRequirement(
        id,
        (view.buffer.usage & Buffer.STORAGE) !== 0,
        `${path} buffer usage must include Buffer.STORAGE`
      );
    }
    this.id = id;
    this.props = Object.freeze({...fields, output});
    this.workgroupSize = workgroupSize;
    this.estimatedCommandNodeCount = ACTIVE_SET_COMPACTION_NODE_ALLOWANCE + 2;
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.boundViews = Object.freeze(boundViews);
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {mask, output} = props;
    validateGraphViewsBelongToGraph(id, graph, [mask, output.ids]);
    validateGraphChunkBindingRanges(graph, id, this.boundViews);
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      'compaction scratch',
      4 * mask.length,
      'reduce mask.length'
    );
    const requiredCount = createTransientView(graph, `${id}-total`, 'uint32', 1);
    const nodes: GPUCommandNode<Parameters>[] = [];
    let compactIds: GraphDataView<'uint32'> | undefined;
    if (mask.length === 0) {
      nodes.push(
        createFillNode(graph, {
          id: `${id}-zero-total`,
          operation: OPERATION,
          view: requiredCount,
          type: 'u32',
          value: '0u'
        })
      );
    } else {
      const direct = output.ids.length >= mask.length;
      const destination = direct
        ? output.ids
        : createTransientView(graph, `${id}-compact-rows`, 'uint32', mask.length);
      nodes.push(
        ...new GPUVisibilityWorkflow({
          id: `${id}-visibility`,
          predicates: [{kind: 'selection', mask}],
          // Reuse the sole predicate as-is. GPUCompaction accepts any nonzero uint32 flag.
          outputMask: mask,
          output: destination,
          count: requiredCount
        }).getCommandNodes(graph)
      );
      compactIds = direct ? undefined : destination;
    }
    nodes.push(
      createPublishNode(graph, {
        id: `${id}-publish`,
        operation: OPERATION,
        requiredCount,
        compactIds,
        output
      })
    );
    return nodes;
  }

  /**
   * Declare a dispatch updater after this producer. Add its updateNode, then use its condition
   * and declare an indirect resource use of condition.buffer on a consumer. Build the consumer
   * for `output.ids.length` invocations with this workgroupSize and guard reads by status.count.
   * The count is clamped before dispatch, and zero count produces zero workgroups. The maximum
   * possible dispatch must fit the device's X dimension, so every record issues exactly
   * `ceil(status.count / workgroupSize)` workgroups.
   */
  getDispatch<Parameters>(graph: GPUCommandGraph<Parameters>): GPUActiveSetDispatch<Parameters> {
    const {id, props, workgroupSize} = this;
    const {output} = props;
    validateGraphChunkBindingRanges(graph, id, {'output.status.count': output.status.count});
    validateActiveSetDispatchCapacity(
      graph.device,
      id,
      'output.ids.length',
      output.ids.length,
      workgroupSize
    );
    return createWGSLActiveCountDispatch(graph, {
      id: `${id}-dispatch`,
      operation: OPERATION,
      count: output.status.count,
      maximumItemCount: output.ids.length,
      workgroupSize
    });
  }
}

/** Enforces an exact, single-dimensional indirect record without a padded trailing row. @internal */
export function validateActiveSetDispatchCapacity(
  device: Device,
  id: string,
  path: string,
  capacity: number,
  workgroupSize: number
): void {
  const limits = device.limits;
  validateMaximumCount(
    id,
    'workgroupSize',
    workgroupSize,
    limits.maxComputeWorkgroupSizeX,
    'maxComputeWorkgroupSizeX'
  );
  validateMaximumCount(
    id,
    'workgroupSize',
    workgroupSize,
    limits.maxComputeInvocationsPerWorkgroup,
    'maxComputeInvocationsPerWorkgroup'
  );
  validateMaximumCount(
    id,
    path,
    capacity,
    workgroupSize * limits.maxComputeWorkgroupsPerDimension,
    'workgroupSize * maxComputeWorkgroupsPerDimension for one exact indirect dispatch'
  );
}
