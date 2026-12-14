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
  resolveRadarBandPlan,
  type RadarBandPlan,
  type RadarBandProps
} from './radar-backscatter-parameters';

const GALILEO_RADAR_NORMALIZE_ID = 'galileo-radar-normalize';
// NASA Harvest Galileo pretraining statistics for VV and VH in the 13-channel group.
// https://github.com/nasaharvest/galileo/blob/main/config/normalization.json
const GALILEO_RADAR_STATISTICS = {
  VV: {mean: -11.728724389184965, fourDeviations: 4 * 4.887145774840316},
  VH: {mean: -18.85558188024017, fourDeviations: 4 * 5.730270320384293}
};

export type GPUGalileoRadarNormalizeProps = RadarBandProps & {
  /** Sentinel-1 band used to select the published Galileo pretraining statistics. */
  polarization: 'VV' | 'VH';
};

/**
 * Converts one acquisition of calibrated positive linear power into Galileo's normalized S1
 * input. The transform uses power dB and the published mean ± two deviations without clamping.
 * Zero, negative, nonfinite or masked input yields NaN with validity zero. Supply the radiometric
 * reference used to prepare the chosen Galileo input. The band can feed S1 directly for one
 * acquisition. For prepared bands, pass those bands to Galileo directly.
 *
 * Compile-time: grid, polarization, band metadata and view topology.
 * Per-frame: input values and validity and the optional completeness certificate.
 */
export class GPUGalileoRadarNormalize implements GPUCommandNodeProducer {
  readonly id: string;
  readonly grid: RadarBandPlan['grid'];
  readonly band: RadarBandPlan['band'];
  private readonly plan: RadarBandPlan;
  private readonly polarization: GPUGalileoRadarNormalizeProps['polarization'];

  constructor(props: GPUGalileoRadarNormalizeProps) {
    validateRequirement(
      GALILEO_RADAR_NORMALIZE_ID,
      props && typeof props === 'object',
      'props must supply grid, input, polarization and output'
    );
    const fields = captureConstructionFields(props, [
      'id',
      'grid',
      'input',
      'inputComplete',
      'output',
      'polarization'
    ]);
    this.id = fields.id ?? GALILEO_RADAR_NORMALIZE_ID;
    validateRequirement(
      this.id,
      fields.polarization === 'VV' || fields.polarization === 'VH',
      "polarization must be 'VV' or 'VH'"
    );
    this.polarization = fields.polarization;
    this.plan = resolveRadarBandPlan(this.id, fields);
    this.grid = this.plan.grid;
    this.band = this.plan.band;
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return [
      createRadarBackscatterNode(graph, this.plan, {
        galileo: GALILEO_RADAR_STATISTICS[this.polarization]
      })
    ];
  }
}
