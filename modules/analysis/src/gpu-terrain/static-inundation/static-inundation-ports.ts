// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {
  GPUCompletenessStatusPort,
  GPUIterationStatusPort
} from '../../analysis-core/contracts/status';
import type {GPUTerrainHeightAboveDrainageProps} from '../hydrology/gpu-terrain-height-above-drainage';

/** All four status words are one-row uint32 views. */
export type GPUTerrainStaticInundationStatus = Required<
  GPUIterationStatusPort & GPUCompletenessStatusPort
>;

export type GPUTerrainStaticInundationOutput = {
  /** 1 for known wet cells, 0 otherwise. Consult validity before treating a zero as dry. */
  wetExtent: GraphDataView<'uint32'>;
  /** Positive wet depth in calibrated elevation units, 0 for known dry, NaN for invalid. */
  depth: GraphDataView<'float32'>;
  /** 1 where wet/dry and depth are both known, 0 for missing, unresolved or overflowing depth. */
  validity: GraphDataView<'uint32'>;
  /** Iteration describes component labeling or HAND tracing. Complete certifies the final screen. */
  status: GPUTerrainStaticInundationStatus;
};

type StaticInundationCommonProps = {
  id?: string;
  /** Authoritative grid. Results retain its row order and affine. */
  grid: GPURasterMetadata;
  /**
   * DEM in the calibrated vertical units of stage. Native integer nodata is checked before
   * rebasing. Observed integer samples outside ±2^24 of the calibration origin are invalid and
   * clear completeness. Float32 inputs use the native nodata, validity and calibration metadata.
   */
  elevation: GPURasterBand;
  /** Single float32 from getGPUTerrainStaticInundationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Nonzero cells are excluded. In connected-stage mode they also block lateral paths. */
  barrierMask?: GraphDataView<'uint32'>;
  /** Distinct packed destinations, disjoint from every input buffer. */
  output: GPUTerrainStaticInundationOutput;
};

/** Absolute stage applied to below-stage components containing at least one eligible source. */
type GPUTerrainConnectedStageProps = {
  mode: 'connected-stage';
  /** Nonzero cells are sources only where the DEM is observed, unblocked and below stage. */
  sourceMask: GraphDataView<'uint32'>;
  /** Four neighbors by default. Eight admits diagonal contact, including across blocked corners. */
  connectivity?: 4 | 8;
  /** Labeler budget in [1, 64]. Defaults to ceil(log2(grid cell count)) + 2. */
  maximumIterations?: number;
};

/** Relative stage applied to the first downstream drainage using supplied D8 or fractional routing. */
type GPUTerrainHANDStageProps = {mode: 'hand'} & Pick<
  GPUTerrainHeightAboveDrainageProps,
  'flowDirections' | 'flowFractions' | 'directionEncoding' | 'streams' | 'maximumIterations'
>;

export type GPUTerrainStaticInundationProps = StaticInundationCommonProps &
  (GPUTerrainConnectedStageProps | GPUTerrainHANDStageProps);
