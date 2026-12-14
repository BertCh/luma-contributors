// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  validateCapacity,
  validateGPUStorageBindingByteLength,
  validateGraphOutputsDisjointFromInputs,
  validateGraphViewsBelongToGraph,
  validateMaximumCount,
  validateSinglePackedView,
  validateViewLength,
  type WGSLKernelBinding
} from '@luma-contributors/analysis/analysis-core';
import {
  createTransientView,
  getViewElementOffset,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {EXCITATION_RECORD_FLOATS, type GPUSynthesisBank} from './gpu-synthesis-types';
import {
  getStiffStringDisplacementLength,
  STRING_PARAMETER_FLOATS,
  type StiffStringBankLayout,
  validatePositiveFloat
} from './string-bank-parameters';
import {getStiffStringBankWGSL, STRING_WORKGROUP_SIZE} from './string-bank-wgsl';

/** Caller-owned graph storage and per-block excitation capacity used by the two FD banks. */
export interface FiniteDifferenceBankViews {
  /** Command and scratch prefix. */
  id?: string;
  /** Number of packed records read per block. Use negative element indices for unused records. */
  excitationCapacity: number;
  /** Uploaded Float32 parameter values from the corresponding bank parameter packer. */
  parameters: GraphDataView<'float32'>;
  /** Caller-updated packed events for the upcoming block. */
  excitations: GraphDataView<'float32'>;
  /** In-place displacement state in metres. Initialize to zero for rest. */
  displacement: GraphDataView<'float32'>;
  /** Element-major output, in the bank's documented physical unit. */
  output: GraphDataView<'float32'>;
}

/** Graph views and layout for the stiff-string bank. */
export interface GPUStiffStringBankProps extends FiniteDifferenceBankViews {
  /** Geometry and block layout returned by createStiffStringBankParameters. */
  layout: StiffStringBankLayout;
  /**
   * Optional static release shapes in metres. String record i reads its nodal shape at
   * i × layout.stateStride and adds it to both time levels on the record's frame.
   */
  releasedPluckShapes?: GraphDataView<'float32'>;
}

/**
 * One workgroup per pinned stiff string. The three workgroup-local time levels advance all
 * frames in one dispatch. Each string's caller-owned state contains current and previous
 * displacement followed by contact slots. Both displacement planes are padded to stateStride.
 * The valid points include the two fixed ends. See STRING_HAMMER_STATE_FLOATS for contact layout.
 *
 * The output is force (N) exerted by the string on the x = 0 bridge, positive in the transverse
 * displacement direction. With zero support displacement and zero support Laplacian, take
 * the first differences of displacement and curvature at the boundary. This gives
 * F = T u[1]/h − EI (u[2] − 2u[1])/h³, the reaction of the centered interior operator sampled
 * after each step. The bending stencil and bridge curvature are evaluated as differences of
 * neighboring slopes. The update integrates the small displacement increment before adding it
 * to the current level. Bind output as the modal body's element-major drivingForces view to radiate
 * sound. This one-way coupling leaves the string pinned as the body moves.
 *
 * Strike and positive-duration hammer events use half-sine pulses. Pluck events can ramp
 * linearly to release or add static displacement to both time levels before a free step.
 * The raised-cosine profile distributes the prescribed resultant in N
 * over the interior nodes, with a default half-width of two grid intervals. A zero-duration
 * hammer starts at the current string position with the supplied impact velocity in m/s.
 * One lane per contact advances the unilateral power-law force and symplectic Euler hammer
 * motion at the sample rate. Linear interpolation and its transpose sample displacement
 * and distribute equal and opposite contact forces at positions clamped to live nodes.
 * Hammer stiffness, mass and velocity must resolve the contact at this time step.
 * Starts beyond the configured slots are dropped.
 */
export class GPUStiffStringBank implements GPUSynthesisBank {
  /** Command and scratch prefix. */
  readonly id: string;
  /** Number of strings. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Maximum packed records read per block. */
  readonly excitationCapacity: number;
  /** Element-major bridge force in newtons. */
  readonly output: GraphDataView<'float32'>;
  /** The caller-owned visual displacement and contact state, advanced in place. */
  readonly displacement: GraphDataView<'float32'>;
  /** One compute node per block. */
  readonly estimatedCommandNodeCount = 1;
  private readonly layout: StiffStringBankLayout;
  private readonly views: Omit<GPUStiffStringBankProps, 'id' | 'layout'>;

  /** Validates and captures packed views and the string state layout. */
  constructor(props: GPUStiffStringBankProps) {
    const {id = 'gpu-stiff-string-bank', layout, ...views} = props;
    validateCapacity(id, 'layout.stateStride', layout.stateStride, 5);
    validateCapacity(
      id,
      'layout.hammerCapacityPerString',
      layout.hammerCapacityPerString,
      0,
      STRING_WORKGROUP_SIZE
    );
    validateFiniteDifferenceBankViews(
      id,
      layout,
      views,
      STRING_PARAMETER_FLOATS,
      getStiffStringDisplacementLength(layout)
    );
    const {releasedPluckShapes, excitationCapacity, displacement, output} = views;
    if (releasedPluckShapes) {
      validateSinglePackedView(releasedPluckShapes, ['float32'], `${id} releasedPluckShapes`, id);
      validateViewLength(
        id,
        'releasedPluckShapes',
        releasedPluckShapes,
        excitationCapacity * layout.stateStride
      );
      validateGraphOutputsDisjointFromInputs(id, {displacement, output}, {releasedPluckShapes});
    }
    this.id = id;
    this.layout = {...layout};
    this.views = views;
    this.elementCount = layout.elementCount;
    this.blockFrames = layout.blockFrames;
    this.excitationCapacity = views.excitationCapacity;
    this.output = views.output;
    this.displacement = views.displacement;
  }

  /** Declares one cooperative dispatch on the graph owning the supplied views. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, layout, views, elementCount, excitationCapacity} = this;
    const {releasedPluckShapes} = views;
    const workgroupBytes =
      (3 * layout.stateStride +
        4 * layout.hammerCapacityPerString +
        Number(Boolean(releasedPluckShapes))) *
      4;
    validateMaximumCount(
      id,
      'layout workgroup storage bytes',
      workgroupBytes,
      graph.device.limits.maxComputeWorkgroupStorageSize
    );
    const bindings = createFiniteDifferenceBankBindings(
      graph,
      id,
      views,
      elementCount,
      excitationCapacity
    );
    if (releasedPluckShapes) {
      validateGraphViewsBelongToGraph(id, graph, [releasedPluckShapes]);
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'releasedPluckShapes',
        (releasedPluckShapes.length + getViewElementOffset(releasedPluckShapes)) * 4,
        'reduce the excitation capacity or string grid size'
      );
      bindings.push({
        name: 'releasedPluckShapes',
        type: 'f32',
        view: releasedPluckShapes,
        access: 'read'
      });
    }
    return [
      createWGSLKernelNode(graph, {
        id,
        operation: 'GPUStiffStringBank',
        invocationCount: elementCount * STRING_WORKGROUP_SIZE,
        workgroupSize: STRING_WORKGROUP_SIZE,
        guardIndex: false,
        bindings,
        ...getStiffStringBankWGSL(layout, excitationCapacity, Boolean(releasedPluckShapes))
      })
    ];
  }
}

/** Checks packed views and layout dimensions for both finite-difference banks. @internal */
export function validateFiniteDifferenceBankViews(
  id: string,
  layout: {elementCount: number; blockFrames: number; sampleRate: number},
  views: FiniteDifferenceBankViews,
  parameterStride: number,
  stateLength: number
): void {
  const {elementCount, blockFrames, sampleRate} = layout;
  const {parameters, excitations, excitationCapacity, displacement, output} = views;
  validateCapacity(id, 'layout.elementCount', elementCount, 1, 0xffffff);
  validateCapacity(id, 'layout.blockFrames', blockFrames, 1, 0x7fffffff);
  validatePositiveFloat(id, 'layout.sampleRate', sampleRate);
  validatePositiveFloat(id, 'layout.timeStep', 1 / sampleRate);
  validateCapacity(id, 'excitationCapacity', excitationCapacity, 1, 0xffffff);
  for (const [name, view, length] of [
    ['parameters', parameters, elementCount * parameterStride],
    ['excitations', excitations, excitationCapacity * EXCITATION_RECORD_FLOATS],
    ['displacement', displacement, stateLength],
    ['output', output, elementCount * blockFrames]
  ] as const) {
    validateSinglePackedView(view, ['float32'], `${id} ${name}`, id);
    validateViewLength(id, name, view, length);
  }
  validateGraphOutputsDisjointFromInputs(id, {displacement, output}, {parameters, excitations});
  validateGraphOutputsDisjointFromInputs(id, {output}, {displacement});
}

/** Declares packed bindings and linked-event scratch for both finite-difference banks. @internal */
export function createFiniteDifferenceBankBindings<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  id: string,
  {parameters, excitations, displacement, output}: FiniteDifferenceBankViews,
  elementCount: number,
  excitationCapacity: number
): WGSLKernelBinding[] {
  const views = {settings: parameters, excitations, displacement, output};
  validateGraphViewsBelongToGraph(id, graph, Object.values(views));
  const hint = 'reduce the bank size or use a device with a larger storage binding limit';
  for (const [name, view] of Object.entries(views)) {
    validateGPUStorageBindingByteLength(
      graph.device,
      id,
      name,
      (view.length + getViewElementOffset(view)) * 4,
      hint
    );
  }
  const scratchLength = elementCount + 2 * excitationCapacity;
  validateGPUStorageBindingByteLength(graph.device, id, 'event scratch', scratchLength * 4, hint);
  const eventScratch = createTransientView(graph, `${id}-event-scratch`, 'float32', scratchLength);
  return [
    {name: 'settings', type: 'f32', view: parameters, access: 'read'},
    {name: 'excitations', type: 'f32', view: excitations, access: 'read'},
    {name: 'displacement', type: 'f32', view: displacement, access: 'read_write'},
    {name: 'output', type: 'f32', view: output, access: 'read_write'},
    {name: 'eventScratch', type: 'f32', view: eventScratch, access: 'read_write'}
  ];
}
