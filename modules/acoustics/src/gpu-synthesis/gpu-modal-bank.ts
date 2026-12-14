// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateSinglePackedView,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUSynthesisBank} from './gpu-synthesis-types';
import type {ModalBankLayout} from './modal-bank-parameters';
import {getModalBankWGSL, getModalContactWorkgroupBytes} from './modal-bank-wgsl';

/** Construction layout and caller-owned storage for a single-dispatch modal bank. */
export type GPUModalBankProps = {
  /** Unique prefix for graph command nodes. */
  id?: string;
  /** Layout returned by the modal bank packer for the uploaded element models. */
  layout: ModalBankLayout;
  /** Packed propagators, mallet properties and radiation coefficients returned by the packer. */
  parameters: GraphDataView<'float32'>;
  /** Packed vertex-major mode shapes in each model's normalization, returned by the packer. */
  shapes: GraphDataView<'float32'>;
  /**
   * Initialize to zero for rest. Each element's stateOffset points to interleaved (q, q̇) pairs
   * in model order and normalization, with velocity per second. Its contactOffset points to the
   * persisted mallet slots. The layout also includes the silence-check phase and any tube history.
   * For deformation, multiply each q by the matching vertex shape.
   */
  state: GraphDataView<'float32'>;
  /**
   * Packed strike/hammer records. A position of -1 selects the element's fallback vertex.
   * Use negative element indices in unused records.
   */
  excitations: GraphDataView<'float32'>;
  /** Element-major pressure in Pa at 1 m, or model-relative pressure for relative weights. */
  output: GraphDataView<'float32'>;
  /** Element-major held point force in N at each element's configured drive vertex. */
  drivingForces?: GraphDataView<'float32'>;
};

/**
 * Renders a block in one dispatch with one workgroup per element and no global reduction scratch.
 * Each output sample k reads the direct radiation state after integrating interval [k, k+1),
 * as in the offline dynamic voice. The default is modal velocity. Acceleration radiation uses
 * the force held over the last substep and normalizes by the undamped angular frequency.
 * An optional reciprocal tube advances jointly with the fundamental on its lane. In both
 * tube models the acceleration convention radiates a volume-flow derivative.
 * A strike or drive starting at k can change sample k.
 * Prescribed pulses continuing into a new block need a record with a negative start offset.
 * The external force port is one-way. Body displacement and velocity do not load the source.
 */
export class GPUModalBank implements GPUSynthesisBank {
  /** Prefix for the modal compute node. */
  readonly id: string;
  /** Number of independently radiating bodies. */
  readonly elementCount: number;
  /** Frames advanced per dispatch. */
  readonly blockFrames: number;
  /** Maximum number of packed excitation records per block. */
  readonly excitationCapacity: number;
  /** Number of compute commands per block. */
  readonly estimatedCommandNodeCount = 1;
  /** Element-major pressure in Pa at 1 m or in the model's relative units. */
  readonly output: GraphDataView<'float32'>;
  /** Modal motion and contact slots, updated in place and available to visualization. */
  readonly state: GraphDataView<'float32'>;
  private readonly layout: ModalBankLayout;
  private readonly bindings: readonly WGSLKernelBinding[];
  private readonly hasDrive: boolean;

  /** Captures the bank's buffer views and validates their packed lengths and separation. */
  constructor(props: GPUModalBankProps) {
    const {
      id = 'gpu-modal-bank',
      layout,
      parameters,
      shapes,
      excitations,
      output,
      state,
      drivingForces
    } = props;
    this.id = id;
    this.layout = layout;
    this.elementCount = layout.elementCount;
    this.blockFrames = layout.blockFrames;
    this.excitationCapacity = layout.excitationCapacity;
    this.output = output;
    this.state = state;
    this.hasDrive = drivingForces !== undefined;
    const inputs = {parameters, shapes, excitations, drivingForces};
    const outputs = {state, output};
    const validate = (name: string, view: GraphDataView<'float32'>, length: number) => {
      validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
      validateCapacity(id, `${name}.length`, view.length, length);
    };
    validate('parameters', parameters, layout.parameterLength);
    validate('shapes', shapes, layout.shapeLength);
    validate('excitations', excitations, layout.excitationLength);
    validate('state', state, layout.stateLength);
    validate('output', output, layout.outputLength);
    if (drivingForces) validate('drivingForces', drivingForces, layout.drivingForceLength);
    validateGraphOutputsDisjointFromInputs(id, outputs, inputs);
    validateGraphOutputsDisjointFromInputs(id, {state}, {output});
    this.bindings = [
      {name: 'parameters', view: parameters, type: 'f32', access: 'read'},
      {name: 'shapes', view: shapes, type: 'f32', access: 'read'},
      {name: 'excitations', view: excitations, type: 'f32', access: 'read'},
      {name: 'state', view: state, type: 'f32', access: 'read_write'},
      {name: 'output', view: output, type: 'f32', access: 'read_write'},
      ...(drivingForces
        ? [{name: 'drivingForces', view: drivingForces, type: 'f32', access: 'read'} as const]
        : [])
    ];
  }

  /** Declares the modal update and pressure reduction on the graph owning the bound views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {layout, id, bindings} = this;
    const {workgroupSize} = layout;
    validateGraphViewsBelongToGraph(
      id,
      graph,
      bindings.map(binding => binding.view)
    );
    for (const {name, view} of bindings) {
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        name,
        (view.length + getViewElementOffset(view)) * Float32Array.BYTES_PER_ELEMENT,
        'use a smaller modal bank or a device with a larger storage binding limit'
      );
    }
    const deviceBytes = graph.device.limits.maxComputeWorkgroupStorageSize;
    const reserveBytes = getModalContactWorkgroupBytes(workgroupSize);
    const bytesPerFrame =
      Float32Array.BYTES_PER_ELEMENT * (workgroupSize + (layout.hasTube ? 2 : 0));
    validateCapacity(
      id,
      'maxComputeWorkgroupStorageSize',
      deviceBytes,
      reserveBytes + bytesPerFrame
    );
    const tileFrames = Math.min(
      this.blockFrames,
      Math.floor((deviceBytes - reserveBytes) / bytesPerFrame)
    );
    return [
      createWGSLKernelNode(graph, {
        operation: 'GPUModalBank',
        id: `${id}-advance`,
        invocationCount: this.elementCount * workgroupSize,
        workgroupSize,
        guardIndex: false,
        bindings,
        ...getModalBankWGSL(layout, tileFrames, this.hasDrive)
      })
    ];
  }
}
