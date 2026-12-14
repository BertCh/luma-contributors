// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createWGSLKernelNode,
  validateCapacity,
  validateGPUStorageBindingByteLength
} from '@luma-contributors/analysis/analysis-core';
import {
  createTransientView,
  type GPUCommandGraph,
  type GPUCommandGraphNode as GPUCommandNode,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createFiniteDifferenceBankBindings,
  type FiniteDifferenceBankViews,
  validateFiniteDifferenceBankViews
} from './gpu-stiff-string-bank';
import type {GPUSynthesisBank} from './gpu-synthesis-types';
import {
  getMembraneDisplacementLength,
  getMembranePressureLaneCount,
  MEMBRANE_PARAMETER_FLOATS,
  MEMBRANE_PRESSURE_GROUPS,
  type MembraneBankLayout
} from './membrane-bank-parameters';
import {getMembraneBankWGSL} from './membrane-bank-wgsl';

/** Graph views and layout for the fixed-edge membrane bank. */
export interface GPUMembraneBankProps extends FiniteDifferenceBankViews {
  /** Geometry and block layout returned by createMembraneBankParameters. */
  layout: MembraneBankLayout;
}

/**
 * One workgroup per membrane advances all block samples in one dispatch. Each element's
 * visual state is two row-major displacement planes in metres, current then previous.
 * Smaller grids use workgroup memory when all levels fit.
 * From 64² the stencil uses storage and widens the workgroup as far as device limits allow.
 * Two levels suffice for frequency-independent loss, while a previous-level Laplacian
 * needs a third. A circular mask fixes the exterior nodes, leaving a staircase at the rim.
 *
 * A strike applies a half-sine load in N with a normalized radial raised-cosine profile.
 * Zero width defaults to two grid intervals. The fixed square edges sit one cell beyond the
 * N × N stored interior. Circular-mask points outside the live head receive no force.
 *
 * Output is signed pressure (Pa) at 1 m on axis in the baffled compact-source Rayleigh
 * approximation, p = ρ₀/(2πr) dU/dt with U = h² Σ u_t. Positive acceleration into the
 * radiating half-space produces positive pressure. The reduction sums the discrete
 * acceleration equation. Interior stencil fluxes cancel in pairs, so only fixed faces
 * contribute to the summed Laplacians. This avoids subtracting nearly equal volume velocities
 * or summing opposing interior fluxes in float32.
 * Lane partials are reduced after the stencil has advanced the block. Oversized scratch
 * layouts stage a portion of the block at a time within the same dispatch.
 * This approximation assumes ka ≪ 1 (acoustic wavenumber times head radius) and an
 * observation distance large relative to the radius. Samples use source time. Air loading
 * and the kettle are omitted. The separate createTimpaniModel
 * models air loading in its modal frequencies.
 */
export class GPUMembraneBank implements GPUSynthesisBank {
  /** Command and scratch prefix. */
  readonly id: string;
  /** Number of membranes. */
  readonly elementCount: number;
  /** Frames per block. */
  readonly blockFrames: number;
  /** Maximum packed records read per block. */
  readonly excitationCapacity: number;
  /** Element-major pressure in Pa at 1 m. */
  readonly output: GraphDataView<'float32'>;
  /** The caller-owned visual displacement in metres, advanced in place. */
  readonly displacement: GraphDataView<'float32'>;
  /** One compute node per block. */
  readonly estimatedCommandNodeCount = 1;
  private readonly layout: MembraneBankLayout;
  private readonly views: FiniteDifferenceBankViews;

  /** Validates and captures packed views and the membrane state layout. */
  constructor(props: GPUMembraneBankProps) {
    const {id = 'gpu-membrane-bank', layout, ...views} = props;
    validateCapacity(id, 'layout.gridSize', layout.gridSize, 2, 32767);
    validateFiniteDifferenceBankViews(
      id,
      layout,
      views,
      MEMBRANE_PARAMETER_FLOATS,
      getMembraneDisplacementLength(layout)
    );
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
    const {gridSize, hasFrequencyDependentLoss, blockFrames} = layout;
    const {
      maxBufferSize,
      maxStorageBufferBindingSize,
      maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX,
      maxComputeWorkgroupStorageSize
    } = graph.device.limits;
    const pointCount = gridSize ** 2;
    const pressureLanes = getMembranePressureLaneCount(gridSize);
    const preferredSize =
      2 ** Math.ceil(Math.log2(Math.max(pressureLanes, MEMBRANE_PRESSURE_GROUPS)));
    const laneLimit = Math.min(
      preferredSize,
      maxComputeInvocationsPerWorkgroup,
      maxComputeWorkgroupSizeX,
      0xffffffff / elementCount
    );
    const workgroupSize = 2 ** Math.floor(Math.log2(laneLimit));
    const planeCount = hasFrequencyDependentLoss ? 3 : 2;
    const local = gridSize < 64 && planeCount * pointCount * 4 <= maxComputeWorkgroupStorageSize;
    const bindings = createFiniteDifferenceBankBindings(
      graph,
      id,
      views,
      elementCount,
      excitationCapacity
    );
    // Scratch is [element][stage frame][logical lane]. A single pressure frame fits
    // whenever the displacement fits, because the grid has at least one point per lane.
    const scratchFrameLength = elementCount * pressureLanes;
    const scratchBytes = Math.min(maxBufferSize, maxStorageBufferBindingSize, 4 * 0xffffffff);
    const scratchFrames = Math.min(
      blockFrames,
      Math.floor(scratchBytes / (4 * scratchFrameLength))
    );
    validateCapacity(id, 'pressure scratch frame capacity', scratchFrames);
    bindings.push({
      name: 'pressureScratch',
      type: 'f32',
      access: 'read_write',
      view: createTransientView(
        graph,
        `${id}-pressure-scratch`,
        'float32',
        scratchFrames * scratchFrameLength
      )
    });
    if (!local && hasFrequencyDependentLoss) {
      const length = elementCount * pointCount;
      validateGPUStorageBindingByteLength(
        graph.device,
        id,
        'velocity-loss scratch',
        length * 4,
        'reduce gridSize or use a device with a larger storage binding limit'
      );
      bindings.push({
        name: 'lossScratch',
        type: 'f32',
        access: 'read_write',
        view: createTransientView(graph, `${id}-loss-scratch`, 'float32', length)
      });
    }
    return [
      createWGSLKernelNode(graph, {
        id,
        operation: 'GPUMembraneBank',
        invocationCount: elementCount * workgroupSize,
        workgroupSize,
        guardIndex: false,
        bindings,
        ...getMembraneBankWGSL(layout, excitationCapacity, local, workgroupSize, scratchFrames)
      })
    ];
  }
}
