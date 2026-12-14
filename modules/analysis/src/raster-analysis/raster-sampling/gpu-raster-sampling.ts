// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureContributorProps} from '../../analysis-core/kernels/construction-snapshot';
import {snapshotRasterGrid} from '../raster-band-utils';
import {validateRasterStorageBindings} from '../raster-grid/raster-storage-preflight';
import {validateRasterWritableBuffers} from '../raster-algebra/raster-algebra-utils';
import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  createWGSLKernelNode,
  type WGSLKernelBinding
} from '../../analysis-core/kernels/wgsl-kernel-nodes';
import type {GPUCommandGraphNodeProducer as GPUCommandNodeProducer} from '@luma.gl/graph/api';
import {
  validateGraphViewsBelongToGraph,
  validateGraphOutputsDisjointFromInputs,
  getGraphOutputViews as getRasterPreflightOutputViews
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureRasterAlgebraInput,
  getRasterAlgebraInputNodes,
  getRasterAlgebraInputViews,
  isRasterAlgebraBand,
  validateRasterAlgebraInput,
  validateRasterAlgebraInputBindings
} from '../raster-algebra/raster-algebra-input';
import type {GPURasterBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {GPU_RASTER_SAMPLING_PARAMETER_LENGTH} from './raster-sampling-parameters';
import {
  getRasterSamplingWGSL,
  getNamedRasterSamplingInputViews,
  validateRasterDescription,
  validateRasterSamplingView
} from './raster-sampling-utils';

const OPERATION = 'GPURasterSampling';

/** Caller-owned outputs of {@link GPURasterSampling}. */
export type GPURasterSamplingOutput = {
  /** Sampled value per point; NaN outside the extent, for nodata results and for inactive rows. */
  values: GraphDataView<'float32'>;
  /** Optional `1` where the sampled value is not NaN, otherwise `0`. */
  validity?: GraphDataView<'uint32'>;
};

/**
 * Properties for {@link GPURasterSampling}.
 *
 * Per-frame (no recompile): raster, position and `pointCount` contents and `parameters` (extent,
 * method, nodata policy). Topology: `grid` size, `noDataValue`, which optional views exist.
 */
export type GPURasterSamplingProps = {
  /** Prefix for generated node IDs. Defaults to `'raster-sampling'`. */
  id?: string;
  /** Raster grid: its width and height size the kernels; its extent places the samples. */
  grid: GPURasterMetadata;
  /**
   * Published band or legacy row-major float values (at least `width * height` rows). A
   * non-finite cell (NaN or an infinity) is nodata.
   */
  values: GraphDataView<'float32'> | GPURasterBand;
  /** Optional finite sentinel for legacy values; bands use their own validity, sentinel and calibration. */
  noDataValue?: number;
  /** Optional input row filter over the raster: nonzero keeps the cell, zero marks no-data. */
  mask?: GraphDataView<'uint32'>;
  /** Packed points in extent units, relative to the parameters' `localOrigin`. */
  positions: GraphDataView<'float32x2'>;
  /** Optional one-row active point count, clamped to `positions.length`. */
  pointCount?: GraphDataView<'uint32'>;
  /** Per-frame float32 view written with `getGPURasterSamplingParameterValues`. */
  parameters: GraphDataView<'float32'>;
  /** Caller-owned outputs with at least `positions.length` rows. */
  output: GPURasterSamplingOutput;
};

/**
 * Samples a float32 raster at points ("extract raster values to points").
 *
 * The pixel coordinate is `u = (x - minX) * (1 / cellWidth) - 0.5`, so integer `u` is a cell centre.
 * Points outside the closed extent rectangle (or with NaN coordinates) give NaN. Inside it, indices
 * beyond the outermost cell centres clamp to the edge cell.
 *
 * - `nearest`: the cell containing the point (`floor((x - minX) / cellWidth)`, clamped, so the
 *   `maxX`/`maxY` edge belongs to the last cell). A nodata cell gives NaN under both policies.
 * - `bilinear`: the four surrounding cell centres.
 * - `bicubic`: Catmull-Rom (a = -0.5) over the 4x4 support with clamped indices.
 *
 * A neighbour participates only when both of its axis weights are nonzero, so a point exactly on a
 * cell centre returns that cell whatever its neighbours hold. Under `'propagate'` any participating
 * nodata cell gives NaN. Under `'renormalize'` bilinear weights over valid neighbours are divided
 * by their sum (NaN when none is valid). Bicubic with nodata in its participating support falls
 * back to the bilinear rule of the same policy.
 *
 * Rows at or beyond the active `pointCount` are written NaN and 0.
 *
 * Precision: nearest is exact. Bilinear and bicubic evaluate in f32; GPUs may contract multiply-
 * adds into FMA, so results agree with an f32 CPU oracle to a few ULP, and exactly when the
 * arithmetic is exact (dyadic coordinates). Query positions are compared with the extent in
 * float32 relative to the packer's `localOrigin`. Absolute positions (the default origin `[0, 0]`)
 * are quantized to the float32 ulp, 0.5 m at a UTM northing of 4.6e6 m (2 m at 2e7 m in
 * EPSG:3857); set `localOrigin` to the raster or tile corner and upload points relative to it to
 * keep about `1.2e-7` of their distance from it.
 */
export class GPURasterSampling implements GPUCommandNodeProducer {
  /** Prefix for every node ID. */
  readonly id: string;
  /** Validated properties. */
  readonly props: GPURasterSamplingProps;

  constructor(inputProps: GPURasterSamplingProps) {
    const {id, props} = captureContributorProps(inputProps, 'raster-sampling', {
      grid: snapshotRasterGrid,
      values: captureRasterAlgebraInput,
      noDataValue: true,
      mask: true,
      positions: true,
      pointCount: true,
      parameters: true,
      output: {values: true, validity: true}
    });
    this.id = id;
    this.props = props;
    const {output} = props;
    const pixelCount = validateRasterDescription(id, props.grid, props.noDataValue);
    validateRasterAlgebraInput(id, 'values', props.values, props.grid, pixelCount);
    if (props.mask) {
      validateRasterSamplingView(id, 'mask', props.mask, 'uint32', pixelCount);
    }
    validateRasterSamplingView(id, 'positions', props.positions, 'float32x2', 0);
    if (props.pointCount) {
      validateRasterSamplingView(id, 'pointCount', props.pointCount, 'uint32', 1);
    }
    validateRasterSamplingView(
      id,
      'parameters',
      props.parameters,
      'float32',
      GPU_RASTER_SAMPLING_PARAMETER_LENGTH
    );
    if (!output?.values) {
      throw new Error(`${id} needs output.values`);
    }
    const capacity = props.positions.length;
    validateRasterSamplingView(id, 'output.values', output.values, 'float32', capacity);
    if (output.validity) {
      validateRasterSamplingView(id, 'output.validity', output.validity, 'uint32', capacity);
    }
    validateRasterWritableBuffers(id, {
      'output.values': output.values,
      'output.validity': output.validity
    });
    validateGraphOutputsDisjointFromInputs(
      id,
      {
        'output.values': output.values,
        'output.validity': output.validity
      },
      {
        ...getNamedRasterSamplingInputViews(props.values),
        mask: props.mask,
        positions: props.positions,
        pointCount: props.pointCount,
        parameters: props.parameters
      }
    );
  }

  /** Returns one per-point kernel. */
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const storageProps = this.props;
    validateRasterAlgebraInputBindings(graph, this.id, [storageProps.values], storageProps.grid);
    validateRasterStorageBindings(graph, this.id, [
      storageProps.mask,
      storageProps.positions,
      storageProps.pointCount,
      storageProps.parameters,
      ...getRasterPreflightOutputViews(storageProps.output)
    ]);

    const {id, props} = this;
    const {output} = props;
    validateGraphViewsBelongToGraph(id, graph, [
      ...getRasterAlgebraInputViews(props.values),
      props.mask,
      props.positions,
      props.pointCount,
      props.parameters,
      output.values,
      output.validity
    ]);
    const source = getRasterAlgebraInputNodes(graph, `${id}-source`, props.values, props.grid);
    const bindings: WGSLKernelBinding[] = [
      {name: 'raster', view: source.values, type: 'f32', access: 'read'}
    ];
    if (props.mask) {
      bindings.push({name: 'validity', view: props.mask, type: 'u32', access: 'read'});
    }
    bindings.push({name: 'positions', view: props.positions, type: 'f32', access: 'read'});
    if (props.pointCount) {
      bindings.push({name: 'pointCount', view: props.pointCount, type: 'u32', access: 'read'});
    }
    bindings.push(
      {name: 'params', view: props.parameters, type: 'f32', access: 'read'},
      {name: 'valuesOut', view: output.values, type: 'f32', access: 'read_write'}
    );
    if (output.validity) {
      bindings.push({
        name: 'validityOut',
        view: output.validity,
        type: 'u32',
        access: 'read_write'
      });
    }
    return [
      ...source.nodes,
      createWGSLKernelNode<Parameters>(graph, {
        id: `${id}-sample`,
        operation: OPERATION,
        variant: 'sample',
        bindings,
        invocationCount: props.positions.length,
        declarations: `${getRasterSamplingWGSL({
          width: props.grid.width,
          height: props.grid.height,
          noDataValue: isRasterAlgebraBand(props.values) ? undefined : props.noDataValue,
          hasValidity: Boolean(props.mask)
        })}
const POINT_CAPACITY: u32 = ${props.positions.length}u;`,
        body: `let activeCount = ${props.pointCount ? 'min(pointCount[pointCountOffset], POINT_CAPACITY)' : 'POINT_CAPACITY'};
  var result = getNaN();
  if (index < activeCount) {
    result = sampleRaster(
      positions[positionsOffset + 2u * index],
      positions[positionsOffset + 2u * index + 1u]
    );
  }
  valuesOut[valuesOutOffset + index] = result;
  ${output.validity ? 'validityOut[validityOutOffset + index] = select(1u, 0u, isNaNValue(result));' : ''}`
      })
    ];
  }
}
