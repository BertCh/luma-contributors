// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {captureConstructionFields} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGraph} from '../raster-kernel-utils';
import {getRasterSpectralNMFNodes} from './spectral-nmf-kernels';
import {
  captureSpectralFitStatus,
  type GPURasterSpectralFitStatus,
  validateSpectralViews
} from './spectral-unmixing-parameters';

/** Reference-tier caps for the fixed-order cell and band sums in each factor update. */
export const MAXIMUM_SPECTRAL_NMF_CELL_COUNT = 128;
export const MAXIMUM_SPECTRAL_NMF_BAND_COUNT = 32;
export const MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT = 8;
/** Two command nodes per alternating multiplicative sweep. */
export const MAXIMUM_SPECTRAL_NMF_ITERATIONS = 128;

export type GPURasterSpectralNMFOutput = {
  /** Pixel-major nonnegative coefficients. Excluded rows are NaN. */
  abundances: GraphDataView<'float32'>;
  /** Endmember-major learned factors in the input spectral units. */
  endmembers: GraphDataView<'float32'>;
  /** One float32 scalar, the squared Frobenius residual on the included input rows. */
  residual: GraphDataView<'float32'>;
  /** One uint32 row per pixel. Excluded rows and globally failed fits write zero. */
  validity: GraphDataView<'uint32'>;
  status: GPURasterSpectralFitStatus;
};

export type GPURasterSpectralNMFProps = {
  id?: string;
  cellCount: number;
  bandCount: number;
  endmemberCount: number;
  /** Pixel-major float32 spectra. Cells with any negative or nonfinite band are excluded. */
  values: GraphDataView<'float32'>;
  /** An optional zero excludes its entire pixel, rather than imputing one band. */
  mask?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'uint32'>;
  maximumIterations?: number;
  output: GPURasterSpectralNMFOutput;
};

/** Reference tier. Euclidean Lee–Seung multiplicative NMF for a small raster tile.
 * Compile-time: counts, maximumIterations (default 64), optional mask, and view shapes.
 * Per-frame: all view contents, including seed and tolerance. Abundances update from the
 * old basis; the basis updates from the new abundances. Requires at least endmemberCount
 * usable rows. The stop test compares successive normalized squared residuals relative to
 * input energy. A zero budget publishes the seeded start, and a valid limit exit retains its
 * factors. Scale and order are not identified; factors are nonnegative without sum-to-one.
 * Factors and the squared residual must be finite in original float32 units at initialization
 * and after each sweep. In particular, an overflowing seed residual prevents fitting even
 * when a later solution would have a representable residual.
 */
export class GPURasterSpectralNMF implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPURasterSpectralNMFProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPURasterSpectralNMFProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'cellCount',
      'bandCount',
      'endmemberCount',
      'values',
      'mask',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    this.id = snapshot.id ?? 'raster-spectral-nmf';
    validateRequirement(
      this.id,
      snapshot.output !== null && typeof snapshot.output === 'object',
      'output must contain abundances, endmembers, residual, validity and status views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'abundances',
      'endmembers',
      'residual',
      'validity',
      'status'
    ]);
    const status = captureSpectralFitStatus(this.id, output.status);
    this.props = Object.freeze({...snapshot, output: Object.freeze({...output, status})});
    this.maximumIterations = snapshot.maximumIterations ?? 64;
    this.estimatedCommandNodeCount = 2 * this.maximumIterations + 3;
    const {id} = this;
    const {cellCount, bandCount, endmemberCount} = snapshot;
    validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_SPECTRAL_NMF_CELL_COUNT);
    validateCapacity(id, 'bandCount', bandCount, 1, MAXIMUM_SPECTRAL_NMF_BAND_COUNT);
    validateCapacity(id, 'endmemberCount', endmemberCount, 1, MAXIMUM_SPECTRAL_NMF_ENDMEMBER_COUNT);
    validateRequirement(
      id,
      endmemberCount <= cellCount,
      'endmemberCount must be at most cellCount'
    );
    validateRequirement(
      id,
      endmemberCount <= bandCount,
      'endmemberCount must be at most bandCount'
    );
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_SPECTRAL_NMF_ITERATIONS
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateSpectralViews(
      id,
      this.props,
      [
        ['output.abundances', output.abundances, 'float32', cellCount * endmemberCount],
        ['output.endmembers', output.endmembers, 'float32', bandCount * endmemberCount],
        ['output.residual', output.residual, 'float32', 1, true],
        ['output.validity', output.validity, 'uint32', cellCount]
      ],
      [
        {
          inputs: [],
          outputs: [output.abundances, output.endmembers, output.residual, output.validity]
        },
        {inputs: [], outputs: Object.values(status)}
      ],
      [],
      status
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations} = this;
    const {status, ...output} = props.output;
    validateRasterGraph(
      id,
      graph,
      [props.values, props.parameters, ...(props.mask ? [props.mask] : [])],
      [...Object.values(output), ...Object.values(status)]
    );
    return getRasterSpectralNMFNodes(graph, id, props, maximumIterations);
  }
}
