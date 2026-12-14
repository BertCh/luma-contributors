// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPURasterHaloStage} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createRadarBackscatterNode} from './radar-backscatter-nodes';
import {
  LEE_SPECKLE_FILTER_ID,
  MAXIMUM_LEE_RADIUS,
  resolveRadarBandPlan,
  validateRadarView,
  type LeeSpeckleBorderMode,
  type RadarBandPlan,
  type RadarBandProps
} from './radar-backscatter-parameters';

export type GPURasterLeeSpeckleFilterOutput = RadarBandProps['output'];

export type GPURasterLeeSpeckleFilterProps = RadarBandProps & {
  /** Square window radius in source pixels, integer in [0, 8]. */
  radius: number;
  /** Defaults to nodata (clip). Clamp repeats edge pixels, including corners. */
  borderMode?: LeeSpeckleBorderMode;
  /** One float32 relative noise variance (1/ENL for fixed looks). */
  parameters: GraphDataView<'float32'>;
};

/**
 * Plain multiplicative Lee filter on pre-calibrated linear power. The variance across participating
 * neighbors divides by n - 1. Invalid neighbors are skipped. A missing center stays missing.
 * With at most one valid neighbor including the center, radius zero, or noise variance zero,
 * the valid center passes through. A constant window is unchanged.
 *
 * Use requiredHalo pixels around interior tile edges and retain only the processed core. The
 * border rule applies at the edge of the supplied grid. No resampling or world-space math occurs.
 *
 * Compile-time: grid, radius, border mode, band metadata and view topology.
 * Per-frame: input values and validity, noise variance and optional completeness certificate.
 */
export class GPURasterLeeSpeckleFilter implements GPUCommandNodeProducer, GPURasterHaloStage {
  readonly id: string;
  readonly grid: RadarBandPlan['grid'];
  readonly band: RadarBandPlan['band'];
  readonly requiredHalo: number;
  private readonly plan: RadarBandPlan;
  private readonly borderMode: LeeSpeckleBorderMode;
  private readonly parameters: GraphDataView<'float32'>;

  constructor(props: GPURasterLeeSpeckleFilterProps) {
    validateRequirement(
      LEE_SPECKLE_FILTER_ID,
      props && typeof props === 'object',
      'props must supply grid, input, radius, parameters and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'inputComplete',
      'output',
      'radius',
      'borderMode',
      'parameters'
    ]);
    this.id = fields.id ?? LEE_SPECKLE_FILTER_ID;
    const borderMode = fields.borderMode === undefined ? 'nodata' : fields.borderMode;
    validateCapacity(this.id, 'radius', fields.radius, 0, MAXIMUM_LEE_RADIUS);
    validateRequirement(
      this.id,
      borderMode === 'nodata' || borderMode === 'clamp',
      "borderMode must be 'nodata' or 'clamp'"
    );
    validateRadarView(this.id, 'parameters', fields.parameters, 'float32', 1);
    this.plan = resolveRadarBandPlan(this.id, fields, fields.parameters);
    this.grid = this.plan.grid;
    this.band = this.plan.band;
    this.requiredHalo = fields.radius;
    this.borderMode = borderMode;
    this.parameters = fields.parameters;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return [
      createRadarBackscatterNode(graph, this.plan, {
        radius: this.requiredHalo,
        borderMode: this.borderMode,
        parameters: this.parameters
      })
    ];
  }
}
