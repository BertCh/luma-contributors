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
  validateRequirement
} from '../../../analysis-core/kernels/gpu-contributor-utils';
import {validateRasterGraph} from '../raster-kernel-utils';
import {getRasterSpectralISRANodes} from './spectral-isra-kernels';
import {validateSpectralViews} from './spectral-unmixing-parameters';

/** Cap the per-pixel iteration loop; each pass works on a small dense normal matrix. */
export const MAXIMUM_SPECTRAL_ISRA_ITERATIONS = 512;
const MAXIMUM_BAND_COUNT = 256; // One thread retains the active-band mask.
const MAXIMUM_ENDMEMBER_COUNT = 8; // The normal matrix scales with its square.
const MAXIMUM_STATUS_CELL_COUNT = 0x3fffffff; // Four uint32 words indexed per cell.

export type GPURasterSpectralISRAOutput = {
  abundances: GraphDataView<'float32'>;
  /** Sum of squared reconstruction errors over the active bands of each cell. */
  residual: GraphDataView<'float32'>;
  validity: GraphDataView<'uint32'>;
  iterationCount: GraphDataView<'uint32'>;
  converged: GraphDataView<'uint32'>;
  iterationLimitReached: GraphDataView<'uint32'>;
};

export type GPURasterSpectralISRAProps = {
  id?: string;
  cellCount: number;
  bandCount: number;
  endmemberCount: number;
  /** Pixel-major float32 spectra. */
  values: GraphDataView<'float32'>;
  /** Endmember-major float32 signatures. */
  endmembers: GraphDataView<'float32'>;
  /** Optional uint32 mask with one entry per pixel-band observation. */
  mask?: GraphDataView<'uint32'>;
  parameters: GraphDataView<'uint32'>;
  maximumIterations?: number;
  output: GPURasterSpectralISRAOutput;
};

/** Fixed-endmember ISRA nonnegative least squares, one independent solve per raster cell.
 * Compile-time: counts, maximumIterations (default 128), optional mask and view shapes.
 * Per-frame: all view contents. Masked and nonfinite bands are omitted; negative values in a
 * remaining band invalidate the cell. At least endmemberCount usable bands and a nonzero design
 * are required. Rank-deficient designs can produce nonunique fits. Failed cells publish NaNs.
 * Starts at one in normalized units for each supported coefficient (zero for a dark pixel).
 * Stopping uses a relative projected-gradient mapping. An exhausted budget retains the current
 * fit, including the initialization when maximumIterations is zero. Flags are per cell.
 * A nonzero normalized residual component below 2^-63 invalidates the fit because its square
 * can flush to zero in float32 before conversion back to spectral units.
 */
export class GPURasterSpectralISRA implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPURasterSpectralISRAProps>;
  readonly maximumIterations: number;

  constructor(props: GPURasterSpectralISRAProps) {
    const snapshot = captureConstructionFields(props, [
      'id',
      'cellCount',
      'bandCount',
      'endmemberCount',
      'values',
      'endmembers',
      'mask',
      'parameters',
      'maximumIterations',
      'output'
    ]);
    this.id = snapshot.id ?? 'raster-spectral-isra';
    validateRequirement(
      this.id,
      snapshot.output !== null && typeof snapshot.output === 'object',
      'output must contain the six caller-owned result views'
    );
    const output = captureConstructionFields(snapshot.output, [
      'abundances',
      'residual',
      'validity',
      'iterationCount',
      'converged',
      'iterationLimitReached'
    ]);
    this.props = Object.freeze({...snapshot, output});
    this.maximumIterations = snapshot.maximumIterations ?? 128;
    const {id} = this;
    const {cellCount, bandCount, endmemberCount} = snapshot;
    validateCapacity(id, 'cellCount', cellCount, 1, MAXIMUM_STATUS_CELL_COUNT);
    validateCapacity(id, 'bandCount', bandCount, 1, MAXIMUM_BAND_COUNT);
    validateCapacity(id, 'endmemberCount', endmemberCount, 1, MAXIMUM_ENDMEMBER_COUNT);
    validateRequirement(
      id,
      bandCount >= endmemberCount,
      'bandCount must be at least endmemberCount'
    );
    validateCapacity(id, 'cellCount times bandCount', cellCount * bandCount);
    validateCapacity(
      id,
      'maximumIterations',
      this.maximumIterations,
      0,
      MAXIMUM_SPECTRAL_ISRA_ITERATIONS
    );
    validateSpectralViews(
      id,
      this.props,
      [
        ['output.abundances', output.abundances, 'float32', cellCount * endmemberCount],
        ['output.residual', output.residual, 'float32', cellCount],
        ['output.validity', output.validity, 'uint32', cellCount],
        ['output.iterationCount', output.iterationCount, 'uint32', cellCount],
        ['output.converged', output.converged, 'uint32', cellCount],
        ['output.iterationLimitReached', output.iterationLimitReached, 'uint32', cellCount]
      ],
      [
        {
          inputs: [
            snapshot.values,
            snapshot.endmembers,
            snapshot.parameters,
            ...(snapshot.mask ? [snapshot.mask] : [])
          ],
          outputs: [output.abundances, output.residual]
        },
        {
          inputs: [],
          outputs: [
            output.validity,
            output.iterationCount,
            output.converged,
            output.iterationLimitReached
          ]
        }
      ],
      [['endmembers', snapshot.endmembers, 'float32', endmemberCount * bandCount]]
    );
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {id, props, maximumIterations} = this;
    validateRasterGraph(
      id,
      graph,
      [props.values, props.endmembers, props.parameters, ...(props.mask ? [props.mask] : [])],
      Object.values(props.output)
    );
    return getRasterSpectralISRANodes(graph, id, props, maximumIterations);
  }
}
