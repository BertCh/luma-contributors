// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import type {GPUInvalidStatusPort} from '../../analysis-core/contracts/status';
import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {
  validateCommandNodeBudget,
  validateGPUStorageBindingByteLength,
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
import {
  createSplatSHRotationNodes,
  SPLAT_SH_ROTATION_MATRIX_LENGTHS
} from './splat-sh-rotation-kernels';
import {GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH, type GPUSplatSHDegree} from './splat-sh-parameters';

const IDENTIFIER = 'gpu-splat-sh-rotation';

/** Caller-owned, row-aligned SH rotation result. Rewritten in full on every submission. */
export type GPUSplatSHRotationOutput = {
  /** Rotated RGB coefficients in the input layout. Masked or invalid rows receive NaNs. */
  coefficients: GraphDataView<'float32x3'>;
  /** One for usable coefficient rows; zero for masked or invalid rows. */
  validity: GraphDataView<'uint32'>;
  /** Counts unmasked rows with invalid input, invalid rotation or an out-of-range result. */
  status: Required<Pick<GPUInvalidStatusPort, 'invalidCount'>>;
};

/** Construction ports of {@link GPUSplatSHRotation}. */
export type GPUSplatSHRotationProps = {
  /** Graph node and scratch resource ID prefix. */
  id?: string;
  /** Highest stored degree. Each Gaussian has exactly (degree + 1)^2 consecutive triplets. */
  degree: GPUSplatSHDegree;
  /** Packed RGB triplets, including raw DC, ordered by increasing degree and order. */
  coefficients: GraphDataView<'float32x3'>;
  /** Optional Gaussian row mask. Nonzero keeps the row. Use a scene-eligibility mask for transform handoffs. */
  mask?: GraphDataView<'uint32'>;
  /** A float32 block filled by getGPUSplatSHRotationParameterValues. */
  parameters: GraphDataView<'float32'>;
  /** Destinations on separate buffers, all disjoint from inputs. */
  output: GPUSplatSHRotationOutput;
};

/**
 * Applies an active, right-handed 3×3 rotation R independently to each real 3DGS SH band,
 * so the rotated coefficients evaluated at R·direction reproduce the original radiance.
 * The constant band passes through, degree one is a signed permutation of R, and degrees
 * two and three use orthogonal projection with fixed sphere quadrature. Projection builds
 * the small band matrices once per submission; one invocation per Gaussian applies them.
 *
 * Per-frame: contents of coefficients, mask and parameters (rotation matrix).
 * Compile-time: id, degree, view identities and shapes. The matrix is column-major and must
 * be finite, with column dot products within 1e-5 of the identity and determinant within
 * 1e-5 of +1. Accepted columns are orthonormalized into a right-handed frame before
 * rotation. A failed matrix invalidates every unmasked row, including degree zero.
 * A rotated coefficient outside finite float32 range invalidates the whole row.
 * The packed coefficient column is limited to 128 MiB and all aligned views must fit the device.
 */
export class GPUSplatSHRotation implements GPUCommandNodeProducer {
  readonly id: string;
  readonly props: Readonly<GPUSplatSHRotationProps>;
  readonly estimatedCommandNodeCount: number;
  private readonly rowCount: number;
  private readonly coefficientCount: number;

  constructor(props: GPUSplatSHRotationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'degree',
      'coefficients',
      'mask',
      'parameters',
      'output'
    ]);
    this.id = fields.id ?? IDENTIFIER;
    const id = this.id;
    const {rowCount, coefficientCount} = validateSplatSHInputs(
      id,
      fields,
      GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH
    );

    validateRequirement(id, fields.output != null, 'output must be given');
    const output = captureConstructionFields(fields.output, ['coefficients', 'validity', 'status']);
    const status = captureSplatSHStatus(id, output.status);
    const result = Object.freeze({...output, status});
    validateSinglePackedView(output.coefficients, ['float32x3'], `${id} output.coefficients`, id);
    validateViewLength(id, 'output.coefficients', output.coefficients, fields.coefficients.length);
    validateSplatSHOutput(
      id,
      rowCount,
      result,
      {'output.coefficients': output.coefficients},
      {
        coefficients: fields.coefficients,
        parameters: fields.parameters,
        mask: fields.mask
      }
    );

    this.rowCount = rowCount;
    this.coefficientCount = coefficientCount;
    this.estimatedCommandNodeCount = getSplatSHCommandNodeCount(rowCount, 2);
    validateCommandNodeBudget(id, this.estimatedCommandNodeCount);
    this.props = Object.freeze({...fields, output: result});
  }

  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    const {degree, coefficients, parameters, mask, output} = this.props;
    const operation = 'GPUSplatSHRotation';
    const matrixLength = SPLAT_SH_ROTATION_MATRIX_LENGTHS[degree];
    if (this.rowCount > 0) {
      validateGPUStorageBindingByteLength(
        graph.device,
        this.id,
        'band matrices',
        matrixLength * 4,
        'reduce degree'
      );
    }
    return createSplatSHBatchNodes(
      graph,
      this.id,
      operation,
      this.rowCount,
      output.status.invalidCount,
      {
        coefficients,
        parameters,
        mask,
        'output.coefficients': output.coefficients,
        'output.validity': output.validity
      },
      invalidRows =>
        createSplatSHRotationNodes(graph, {
          id: this.id,
          operation,
          degree,
          coefficientCount: this.coefficientCount,
          rowCount: this.rowCount,
          coefficients,
          parameters,
          mask,
          output,
          invalidRows
        })
    );
  }
}
