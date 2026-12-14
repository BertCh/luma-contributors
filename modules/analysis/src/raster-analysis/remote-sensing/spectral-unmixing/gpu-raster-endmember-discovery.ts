// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUGraphDataView as GraphDataView,
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import type {GPUApproximationStatusPort} from '../../../analysis-core/contracts/status';
import {
  captureConstructionFields,
  captureWritableStatusFields
} from '../../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateCommandNodeBudget,
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGraph} from '../raster-kernel-utils';
import {getRasterEndmemberDiscoveryNodes} from './spectral-discovery-kernels';
import {
  type GPURasterSpectralFitStatus,
  SPECTRAL_FIT_STATUS_FIELDS,
  validateSpectralViews
} from './spectral-unmixing-parameters';

/** Each reference-tier swap tests all usable cells and all incumbent vertices in one invocation. */
export const MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT = 128;
/** Gram construction scales with band count and the square of the simplex dimension. */
export const MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT = 32;
export const MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT = 4;
/** Each bounded swap round emits a search and a gate-update command. */
export const MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS = 32;

export type GPURasterEndmemberDiscoveryStatus = GPURasterSpectralFitStatus &
  Required<GPUApproximationStatusPort>;

export type GPURasterEndmemberDiscoveryOutput = {
  /** Endmember-major signatures, directly consumable by the supplied-endmember solvers. */
  endmembers: GraphDataView<'float32'>;
  /** One original pixel row per signature. Invalid fits write 0xffffffff. */
  sourceCellRows: GraphDataView<'uint32'>;
  /** One uint32 scalar. Zero means no usable simplex; signatures are then NaN. */
  validity: GraphDataView<'uint32'>;
  /** A usable simplex always sets approximation because the search is local. */
  status: GPURasterEndmemberDiscoveryStatus;
};

export type GPURasterEndmemberDiscoveryProps = {
  id?: string;
  cellCount: number;
  bandCount: number;
  endmemberCount: number;
  /** Pixel-major spectra, including finite signed values. */
  values: GraphDataView<'float32'>;
  /** An optional zero excludes its entire pixel, rather than imputing one band. */
  mask?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'uint32'>;
  maximumIterations?: number;
  output: GPURasterEndmemberDiscoveryOutput;
};

/** Reference tier. Bounded full-band N-FINDR simplex search for small representative tiles.
 * Compile-time: counts, maximumIterations (default 16), optional mask, and view shapes.
 * Per-frame: all view contents, including the seed and relative squared-volume tolerance.
 * A seeded anchor and greedy simplex growth initialize the fit. Each iteration attempts the
 * single best vertex substitution. Convergence means no substitution exceeds the relative
 * improvement threshold; it is a local criterion. Zero budget publishes the initial simplex.
 * A simplex is screened from other vertices if its first Gram factorization fails. Edge
 * products are normalized by the largest absolute usable spectral value. Even a constant
 * band can make an edge component smaller than 2^-63 in normalized units, where its square
 * can flush to zero and cause a geometrically nondegenerate tile to return zero validity.
 */
export class GPURasterEndmemberDiscovery implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPURasterEndmemberDiscoveryProps>;
  readonly maximumIterations: number;
  readonly estimatedCommandNodeCount: number;

  constructor(props: GPURasterEndmemberDiscoveryProps) {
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
    this.id = snapshot.id ?? 'raster-endmember-discovery';
    validateRequirement(
      this.id,
      snapshot.output !== null && typeof snapshot.output === 'object',
      'output must contain endmembers, sourceCellRows, validity and status views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'endmembers',
      'sourceCellRows',
      'validity',
      'status'
    ]);
    validateRequirement(
      this.id,
      output.status !== null && typeof output.status === 'object',
      'output.status must contain five uint32 scalar views'
    );
    const status = captureWritableStatusFields(this.id, output.status, [
      ...SPECTRAL_FIT_STATUS_FIELDS,
      'approximation'
    ]);
    this.props = Object.freeze({...snapshot, output: Object.freeze({...output, status})});
    this.maximumIterations = snapshot.maximumIterations ?? 16;
    this.estimatedCommandNodeCount = 2 * this.maximumIterations + 3;
    const {id} = this;
    const {cellCount, bandCount, endmemberCount} = snapshot;
    validateCapacity(id, 'cellCount', cellCount, 2, MAXIMUM_SPECTRAL_DISCOVERY_CELL_COUNT);
    validateCapacity(id, 'bandCount', bandCount, 1, MAXIMUM_SPECTRAL_DISCOVERY_BAND_COUNT);
    validateCapacity(
      id,
      'endmemberCount',
      endmemberCount,
      2,
      MAXIMUM_SPECTRAL_DISCOVERY_ENDMEMBER_COUNT
    );
    validateRequirement(
      id,
      endmemberCount <= cellCount,
      'endmemberCount must be at most cellCount'
    );
    validateRequirement(
      id,
      endmemberCount <= bandCount + 1,
      'endmemberCount must be at most bandCount + 1'
    );
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_SPECTRAL_DISCOVERY_ITERATIONS
    );
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    validateSpectralViews(
      id,
      this.props,
      [
        ['output.endmembers', output.endmembers, 'float32', bandCount * endmemberCount],
        ['output.sourceCellRows', output.sourceCellRows, 'uint32', endmemberCount],
        ['output.validity', output.validity, 'uint32', 1, true],
        ['output.status.approximation', status.approximation, 'uint32', 1, true]
      ],
      [
        {
          inputs: [snapshot.values],
          outputs: [output.endmembers, output.sourceCellRows, output.validity]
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
    return getRasterEndmemberDiscoveryNodes(graph, id, props, maximumIterations);
  }
}
