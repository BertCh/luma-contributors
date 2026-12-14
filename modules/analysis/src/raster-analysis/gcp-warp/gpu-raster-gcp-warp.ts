// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer
} from '@luma.gl/graph/api';
import {GPURaster, type GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {AnalysisValidationError} from '../../analysis-core/kernels/analysis-validation-error';
import {snapshotRasterGrid, validateParameterTarget} from '../raster-band-utils';
import {
  getGPURasterReprojectionParameterValues,
  GPU_RASTER_REPROJECTION_PARAMETER_LENGTH,
  GPURasterReprojection,
  type GPURasterReprojectionOutput,
  type GPURasterReprojectionProps
} from '../gpu-raster-reprojection';
import {
  fitRasterGroundControlPoints,
  RASTER_GCP_WARP_ID,
  type RasterGCPWarpFit,
  type RasterGroundControlPoint
} from './gcp-warp-parameters';

/** Number of float32 words in a caller-owned GCP warp parameter view. */
export const GPU_RASTER_GCP_WARP_PARAMETER_LENGTH = GPU_RASTER_REPROJECTION_PARAMETER_LENGTH;
/** Reprojection converts destination indices to float32 before subtracting the anchor. */
const MAXIMUM_DESTINATION_AXIS_LENGTH = 2 ** 24 + 1;

/** Caller-owned destination values, validity and optional native nearest-neighbour labels. */
export type GPURasterGCPWarpOutput = GPURasterReprojectionOutput;

export type GPURasterGCPWarpProps = Pick<
  GPURasterReprojectionProps,
  'id' | 'destinationGrid' | 'input' | 'method' | 'noDataPolicy' | 'parameters'
> & {
  /** Source dimensions and pixel convention. The control points determine its affine. */
  sourceGrid: Pick<GPURasterMetadata, 'width' | 'height' | 'pixelInterpretation'>;
  /** At least three controls. Ground coordinates are already in the destination grid's CRS. */
  controlPoints: readonly RasterGroundControlPoint[];
  output: GPURasterGCPWarpOutput;
};

function snapshotDestinationAffine(
  id: string,
  affine: GPURasterMetadata['affine']
): GPURasterMetadata['affine'] {
  const snapshot =
    Array.isArray(affine) && affine.length === 6
      ? ([affine[0], affine[1], affine[2], affine[3], affine[4], affine[5]] as const)
      : undefined;
  validateRequirement(
    id,
    snapshot !== undefined && snapshot.every(Number.isFinite),
    'destinationGrid.affine must contain six finite coefficients'
  );
  return Object.freeze(snapshot);
}

/**
 * Fits a first-order image-to-ground transform and samples one source band on a caller-supplied
 * destination grid. The grid's inverse sampling transform, nodata and filters are those of
 * {@link GPURasterReprojection}. The caller supplies the complete interpolation support.
 *
 * Compile-time: control points, grids' dimensions, CRS and pixel conventions, sampling options,
 * and bound views. Per-frame: input band and validity contents and, with a caller-owned
 * `parameters` view, the destination affine packed by `getParameterValues`.
 * The host reports fit residuals at construction and throws on rank failure before graph work.
 * Per-cell validity is published on every GPU submission; invalid values are NaN.
 * Call destroy after the compiled graph to release the sampler's affine parameters.
 */
export class GPURasterGCPWarp implements GPUCommandNodeProducer {
  readonly id: string;
  readonly fit: RasterGCPWarpFit;
  private readonly samplerId: string;
  private readonly sampler: GPURasterReprojection;

  constructor(inputProps: GPURasterGCPWarpProps) {
    const props = captureConstructionFields(inputProps, [
      'id',
      'sourceGrid',
      'destinationGrid',
      'controlPoints',
      'input',
      'method',
      'noDataPolicy',
      'parameters',
      'output'
    ]);
    this.id = props.id ?? RASTER_GCP_WARP_ID;
    this.samplerId = `${this.id}-internal-reprojection`;
    const sourceGrid = captureConstructionFields(props.sourceGrid, [
      'width',
      'height',
      'pixelInterpretation'
    ]);
    const destinationFields = captureConstructionFields(props.destinationGrid, [
      'width',
      'height',
      'affine',
      'pixelInterpretation',
      'coordinateReferenceSystem',
      'level',
      'levelZeroOrigin'
    ]);
    const destinationGrid = snapshotRasterGrid({
      ...destinationFields,
      affine: snapshotDestinationAffine(this.id, destinationFields.affine)
    });
    validateCapacity(
      this.id,
      'destinationGrid.width',
      destinationGrid.width,
      1,
      MAXIMUM_DESTINATION_AXIS_LENGTH
    );
    validateCapacity(
      this.id,
      'destinationGrid.height',
      destinationGrid.height,
      1,
      MAXIMUM_DESTINATION_AXIS_LENGTH
    );
    this.fit = fitRasterGroundControlPoints(props.controlPoints, this.id);
    this.sampler = this.withSamplerDiagnostics(
      () =>
        new GPURasterReprojection({
          id: this.samplerId,
          sourceGrid: {
            ...sourceGrid,
            affine: this.fit.affine,
            coordinateReferenceSystem: destinationGrid.coordinateReferenceSystem
          },
          destinationGrid,
          input: props.input,
          method: props.method,
          noDataPolicy: props.noDataPolicy,
          parameters: props.parameters,
          output: props.output
        })
    );
    this.packDestinationGrid(destinationGrid);

    const {input, output, sourceGrid: fittedGrid} = this.sampler.props;
    if (input.storage.kind === 'buffer' && !output.labels) {
      // Reprojection validates texture and integer-label bands during construction. The
      // continuous buffer route normally checks source length when it creates its copy node.
      new GPURaster({id: `${this.id} input`, metadata: fittedGrid, bands: [input]});
      if (input.scale !== undefined) validateFiniteNumber(this.id, 'input.scale', input.scale);
      if (input.offset !== undefined) validateFiniteNumber(this.id, 'input.offset', input.offset);
    }
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    return this.withSamplerDiagnostics(() => this.sampler.getCommandNodes(graph));
  }

  /**
   * Packs the destination affine for this warp's caller-owned `parameters` view. Dimensions,
   * CRS and pixel interpretation come from construction. Upload the result before each
   * submission that changes the affine, including the initial submission with that view.
   */
  getParameterValues(
    destinationAffine: GPURasterMetadata['affine'] = this.sampler.props.destinationGrid.affine,
    values?: Float32Array
  ): Float32Array {
    if (values) validateParameterTarget(this.id, values, GPU_RASTER_GCP_WARP_PARAMETER_LENGTH);
    const candidate = this.packDestinationGrid({
      ...this.sampler.props.destinationGrid,
      affine: snapshotDestinationAffine(this.id, destinationAffine)
    });
    if (!values) return candidate;
    values.set(candidate);
    return values;
  }

  destroy(): void {
    this.sampler.destroy();
  }

  private packDestinationGrid(destinationGrid: GPURasterMetadata): Float32Array {
    const candidate = this.withSamplerDiagnostics(() =>
      getGPURasterReprojectionParameterValues({
        sourceGrid: this.sampler.props.sourceGrid,
        destinationGrid
      })
    );
    // The same-CRS packer stores its composed linear transform in the first four words.
    const [columnToColumn, rowToColumn, columnToRow, rowToRow] = candidate;
    validateRequirement(
      this.id,
      columnToColumn * rowToRow - rowToColumn * columnToRow !== 0,
      'destinationGrid.affine composed with the fitted source inverse must be invertible in float32'
    );
    return candidate;
  }

  private withSamplerDiagnostics<Result>(action: () => Result): Result {
    try {
      return action();
    } catch (error) {
      if (error instanceof AnalysisValidationError) {
        const message = error.message.slice(error.id.length + 1);
        throw new AnalysisValidationError(this.id, message, error);
      }
      if (error instanceof Error) {
        const samplerPrefix = `${this.samplerId} `;
        const message = error.message.startsWith(samplerPrefix)
          ? error.message.slice(samplerPrefix.length)
          : error.message;
        throw new Error(`${this.id} ${message}`, {cause: error});
      }
      throw error;
    }
  }
}
