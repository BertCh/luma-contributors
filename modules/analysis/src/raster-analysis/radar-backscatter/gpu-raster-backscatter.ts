// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {createRadarBackscatterNode} from './radar-backscatter-nodes';
import {
  RASTER_BACKSCATTER_ID,
  resolveRadarBandPlan,
  type RadarBackscatterEncoding,
  type RadarBandPlan,
  type RadarBandProps
} from './radar-backscatter-parameters';

export type GPURasterBackscatterProps = RadarBandProps & {
  /** Intensity is already power. Decibels encode 10 log10(power). */
  encoding: RadarBackscatterEncoding;
};

/**
 * Converts one declared backscatter band to linear power in the same pixel order and grid.
 * Supply a packed, pre-calibrated float32 band. A mask or no-data marker, a nonfinite input,
 * negative intensity or an input above 385.318359375 dB produces NaN and zero validity for
 * that cell. The dB ceiling leaves room for float32 exponent rounding. Zero intensity is valid.
 * Very low powers may underflow to zero on the GPU.
 *
 * Compile-time: grid, encoding, band metadata and view topology.
 * Per-frame: input values and validity, optional completeness certificate and output contents.
 */
export class GPURasterBackscatter implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: RadarBandPlan['grid'];
  readonly band: RadarBandPlan['band'];
  private readonly plan: RadarBandPlan;
  private readonly encoding: RadarBackscatterEncoding;

  constructor(props: GPURasterBackscatterProps) {
    validateRequirement(
      RASTER_BACKSCATTER_ID,
      props && typeof props === 'object',
      'props must supply grid, input, encoding and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'inputComplete',
      'output',
      'encoding'
    ]);
    this.id = fields.id ?? RASTER_BACKSCATTER_ID;
    validateRequirement(
      this.id,
      fields.encoding === 'intensity' || fields.encoding === 'decibels',
      "encoding must be 'intensity' or 'decibels'"
    );
    this.plan = resolveRadarBandPlan(this.id, fields);
    this.encoding = fields.encoding;
    this.grid = this.plan.grid;
    this.band = this.plan.band;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return [createRadarBackscatterNode(graph, this.plan, {encoding: this.encoding})];
  }
}
