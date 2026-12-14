// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  captureSplatSHStatus,
  createSplatSHBatchNodes,
  getSplatSHCommandNodeCount,
  validateSplatSHInputs,
  validateSplatSHOutput
} from './splat-sh-batch';
import {createSplatViewColorNode} from './splat-view-color-kernels';
import {GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH, type GPUSplatSHDegree} from './splat-sh-parameters';

const IDENTIFIER = 'gpu-splat-view-color';

/** Caller-owned, row-aligned colour result. Every row and the scalar are rewritten on replay. */
export type GPUSplatViewColorOutput = {
  /** RGB in the coefficients' training color space with alpha 1. Masked or invalid rows receive [NaN, NaN, NaN, 0]. */
  colors: GraphDataView<'float32x4'>;
  /** One for usable colours; zero for masked or invalid rows. */
  validity: GraphDataView<'uint32'>;
  /** Counts unmasked rows that could not be evaluated. */
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
};

/** Construction ports of {@link GPUSplatViewColor}. */
export type GPUSplatViewColorProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  /** Gaussian centres, packed XYZ in the same local Cartesian frame as the camera. */
  positions: GraphDataView<'float32x3'>;
  /** Highest stored degree. Each Gaussian has exactly (degree + 1)^2 consecutive triplets. */
  degree: GPUSplatSHDegree;
  /** Packed RGB triplets, including raw DC, ordered by increasing degree and order. */
  coefficients: GraphDataView<'float32x3'>;
  /** Optional Gaussian row mask. Nonzero keeps the row. Use a scene-eligibility mask for transform handoffs. */
  mask?: GraphDataView<'uint32'>;
  /** A float32 block filled by getGPUSplatViewColorParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Local Cartesian context, defaulting to native planar coordinates. */
  spatialContext?: GPUSpatialContext;
  /** Destinations on separate buffers, all disjoint from the inputs. */
  output: GPUSplatViewColorOutput;
};

/**
 * Evaluates the real 3DGS spherical-harmonic basis with the Condon–Shortley phase, in the
 * normalized camera-to-centre direction for each Gaussian. Adds 0.5 and clamps RGB below at zero.
 * RGB remains in the coefficients' training color space, including values above one. When the
 * encoding is known, decode RGB before compositing in linear light. For sRGB, decode each channel
 * with the inverse sRGB transfer function. Output alpha is independent of Gaussian opacity.
 *
 * Per-frame: contents of positions, coefficients, mask and parameters (camera position).
 * Compile-time: id, degree, spatialContext, view identities and shapes.
 *
 * Nonfinite centres, camera positions or coefficients invalidate unmasked rows, as does
 * a positive RGB result above the finite float32 range. Coincident camera and centre invalidate
 * directional bands (degree > 0). Degree zero uses the DC term. Displacement is scaled per
 * axis before subtraction. Use a local origin to preserve differences when encoding positions.
 *
 * For a GPUSplatTransform handoff, use the GPUSplatSelection eligibility mask on coefficient
 * rotation, then use the rotation result's validity as this contributor's mask. Geometry
 * rejected by the transform retains its source coordinates.
 * The packed coefficient column is limited to 128 MiB and all aligned views must fit the device.
 */
export class GPUSplatViewColor implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSplatViewColorProps>;
  readonly estimatedCommandNodeCount: number;
  private readonly rowCount: number;
  private readonly coefficientCount: number;

  constructor(props: GPUSplatViewColorProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'positions',
      'degree',
      'coefficients',
      'mask',
      'parameters',
      'spatialContext',
      'output'
    ]);
    this.id = fields.id ?? IDENTIFIER;
    const id = this.id;
    const {rowCount, coefficientCount} = validateSplatSHInputs(
      id,
      fields,
      GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH
    );
    validateSinglePackedView(fields.positions, ['float32x3'], `${id} positions`, id);
    validateViewLength(id, 'positions', fields.positions, rowCount);
    const spatialContext = resolveGPUSpatialContext(id, fields.spatialContext, {
      coordinateSpaces: ['planar'],
      metrics: ['native']
    });

    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, ['colors', 'validity', 'status']);
    const status = captureSplatSHStatus(id, output.status);
    const result = Object.freeze({...output, status});
    validateSinglePackedView(output.colors, ['float32x4'], `${id} output.colors`, id);
    validateViewLength(id, 'output.colors', output.colors, rowCount);
    validateSplatSHOutput(
      id,
      rowCount,
      result,
      {'output.colors': output.colors},
      {
        positions: fields.positions,
        coefficients: fields.coefficients,
        parameters: fields.parameters,
        mask: fields.mask
      }
    );

    this.rowCount = rowCount;
    this.coefficientCount = coefficientCount;
    this.estimatedCommandNodeCount = getSplatSHCommandNodeCount(rowCount, 1);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({...fields, spatialContext, output: result});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {degree, positions, coefficients, parameters, mask, output} = this.props;
    const operation = 'GPUSplatViewColor';
    return createSplatSHBatchNodes(
      graph,
      this.id,
      operation,
      this.rowCount,
      output.status.invalidCount,
      {
        positions,
        coefficients,
        parameters,
        mask,
        'output.colors': output.colors,
        'output.validity': output.validity
      },
      invalidRows => [
        createSplatViewColorNode(graph, {
          id: `${this.id}-evaluate`,
          operation,
          degree,
          rowCount: this.rowCount,
          coefficientCount: this.coefficientCount,
          positions,
          coefficients,
          parameters,
          mask,
          output,
          invalidRows
        })
      ]
    );
  }
}
