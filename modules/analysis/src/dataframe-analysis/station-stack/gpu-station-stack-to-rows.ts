// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGather} from '@luma.gl/graph/gpu-primitives';
import {
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateDisjointWritableViews,
  validateGraphChunkBindingRanges
} from '../../analysis-core/kernels/graph-chunk-dispatch';
import {
  validateCapacity,
  validateGraphOutputsDisjointFromInputs,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GET_NAN_WGSL, IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {createWGSLKernelNode} from '../../analysis-core/kernels/wgsl-kernel-nodes';

/** The aligned, caller-owned result columns in original table order. */
export type GPUStationStackToRowsOutput = {
  /** One value per original row. Invalid rows are NaN. */
  values: GraphDataView<'float32'>;
  /** One 0/1 flag per original row. */
  validity: GraphDataView<'uint32'>;
};

/** Packed ports of {@link GPUStationStackToRows}. */
export type GPUStationStackToRowsProps = {
  id?: string;
  /** Dense station-major result column from a stack consumer. */
  values: GraphDataView<'float32'>;
  /** Optional dense result mask, aligned with values. Zero excludes the slot. */
  mask?: GraphDataView<'uint32'>;
  /** One slot per table row, as published by addStationStackRecipe. */
  rowSlots: GraphDataView<'uint32'>;
  output: GPUStationStackToRowsOutput;
};

/**
 * Gathers a dense result back onto its source table. Duplicate observations that share a slot
 * receive the same result. Out-of-range slots, a zero mask and nonfinite values yield NaN and
 * validity 0. Per-frame props are view contents. View sizes and the presence of mask are static.
 */
export class GPUStationStackToRows implements GPUCommandNodeProducer {
  readonly id: string;
  private readonly props: Readonly<GPUStationStackToRowsProps>;
  private readonly gatherValues: GPUGather<'float32'>;
  private readonly gatherMask?: GPUGather<'uint32'>;

  constructor(input: GPUStationStackToRowsProps) {
    const props = captureConstructionFields(input, ['id', 'values', 'mask', 'rowSlots', 'output']);
    const id = props.id ?? 'station-stack-to-rows';
    this.id = id;
    const identity = {id, contributor: 'GPUStationStackToRows'};
    const {values, mask, rowSlots} = props;
    validateRequirement(
      id,
      typeof props.output === 'object' && props.output !== null,
      'output must be an object'
    );
    const output = captureConstructionFields(props.output, ['values', 'validity']);
    this.props = Object.freeze({...props, output});
    validateSinglePackedView(values, ['float32'], identity, 'values');
    validateSinglePackedView(rowSlots, ['uint32'], identity, 'rowSlots');
    validateCapacity(id, 'values length', values.length, 1, 0xffffffff);
    validateCapacity(id, 'rowSlots length', rowSlots.length, 1, 0xffffffff);
    if (mask) {
      validateSinglePackedView(mask, ['uint32'], identity, 'mask');
      validateViewLength(id, 'mask', mask, values.length);
    }
    validateSinglePackedView(output.values, ['float32'], identity, 'output.values');
    validateSinglePackedView(output.validity, ['uint32'], identity, 'output.validity');
    validateViewLength(id, 'output.values', output.values, rowSlots.length);
    validateViewLength(id, 'output.validity', output.validity, rowSlots.length);
    const destinations = {'output.values': output.values, 'output.validity': output.validity};
    validateGraphOutputsDisjointFromInputs(id, destinations, {values, mask, rowSlots});
    validateDisjointWritableViews(id, destinations);
    this.gatherValues = new GPUGather({
      id: `${id}-gather-values`,
      source: values,
      indices: rowSlots,
      output: output.values
    });
    if (mask) {
      this.gatherMask = new GPUGather({
        id: `${id}-gather-mask`,
        source: mask,
        indices: rowSlots,
        output: output.validity
      });
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props} = this;
    const {values, mask, rowSlots, output} = props;
    validateGraphChunkBindingRanges(graph, id, {
      values,
      mask,
      rowSlots,
      'output.values': output.values,
      'output.validity': output.validity
    });
    return [
      ...this.gatherValues.getCommandNodes(graph),
      ...(this.gatherMask?.getCommandNodes(graph) ?? []),
      createWGSLKernelNode(graph, {
        id: `${id}-publish`,
        operation: 'GPUStationStackToRows',
        invocationCount: rowSlots.length,
        declarations: `${GET_NAN_WGSL}\n${IS_FINITE_VALUE_WGSL}`,
        bindings: [
          {name: 'rowSlots', view: rowSlots, type: 'u32', access: 'read'},
          {name: 'rowValues', view: output.values, type: 'f32', access: 'read_write'},
          {name: 'validity', view: output.validity, type: 'u32', access: 'read_write'}
        ],
        body: `let rowValue = rowValues[rowValuesOffset + index];
  let valid = rowSlots[rowSlotsOffset + index] < ${values.length}u && isFiniteValue(rowValue)
    ${mask ? '&& validity[validityOffset + index] != 0u' : ''};
  rowValues[rowValuesOffset + index] = select(getNaN(), rowValue, valid);
  validity[validityOffset + index] = u32(valid);`
      })
    ];
  }
}
