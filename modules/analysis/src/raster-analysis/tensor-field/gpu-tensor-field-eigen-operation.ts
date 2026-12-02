// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import {validateRequirement} from '../../analysis-core/kernels/gpu-contributor-utils';
import {GPUContributorOperation} from '../../analysis-core/operations/gpu-contributor-operation';
import {GPUTensorFieldEigen} from './gpu-tensor-field-eigen';
import {
  GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS,
  TENSOR_FIELD_EIGEN_ID,
  validateTensorFieldEigenShape
} from './tensor-field-eigen-parameters';

/** Graph value names for the packed-tensor route. */
export type GPUTensorFieldEigenOperationProps = {
  id?: string;
  dimension: 2 | 3;
  tensorCount: number;
  /** Local Jacobi sweep budget, 0–10, default 10. */
  maximumIterations?: number;
  /** Packed upper triangle in the same covariance order as GPUTensorFieldEigen. */
  tensors: string;
  parameters: string;
  mask?: string;
  output: {
    eigenvalues: string;
    eigenvectors: string;
    axes: string;
    anisotropy: string;
    superquadric: string;
    validity: string;
  };
};

/** Decomposes packed tensors as a published GPUGraph operation. */
export class GPUTensorFieldEigenOperation extends GPUContributorOperation {
  constructor(props: GPUTensorFieldEigenOperationProps) {
    const fields = captureConstructionFields(props, [
      'id',
      'dimension',
      'tensorCount',
      'maximumIterations',
      'tensors',
      'parameters',
      'mask',
      'output'
    ]);
    const id = fields.id ?? TENSOR_FIELD_EIGEN_ID;
    const {dimension, tensorCount} = fields;
    const maximumIterations = fields.maximumIterations ?? GPU_TENSOR_FIELD_EIGEN_MAXIMUM_SWEEPS;
    validateTensorFieldEigenShape(id, dimension, tensorCount, maximumIterations);
    validateRequirement(id, fields.output != null, 'output must name the six result values');
    const output = captureConstructionFields(fields.output, [
      'eigenvalues',
      'eigenvectors',
      'axes',
      'anisotropy',
      'superquadric',
      'validity'
    ]);
    super({
      id,
      inputs: {
        tensors: fields.tensors,
        parameters: fields.parameters,
        ...(fields.mask === undefined ? {} : {mask: fields.mask})
      },
      outputs: {
        eigenvalues: {
          value: output.eigenvalues,
          format: 'float32',
          length: tensorCount * dimension
        },
        eigenvectors: {
          value: output.eigenvectors,
          format: 'float32',
          length: tensorCount * dimension ** 2
        },
        axes: {value: output.axes, format: 'float32', length: tensorCount * dimension},
        anisotropy: {value: output.anisotropy, format: 'float32x4', length: tensorCount},
        superquadric: {value: output.superquadric, format: 'float32x4', length: tensorCount},
        validity: {value: output.validity, format: 'uint32', length: tensorCount}
      },
      emptyOutputPorts: [
        'eigenvalues',
        'eigenvectors',
        'axes',
        'anisotropy',
        'superquadric',
        'validity'
      ],
      createContributor: getView =>
        new GPUTensorFieldEigen({
          id,
          dimension,
          tensorCount,
          maximumIterations,
          tensors: getView('tensors', 'float32'),
          parameters: getView('parameters', 'float32'),
          mask: fields.mask === undefined ? undefined : getView('mask', 'uint32'),
          output: {
            eigenvalues: getView<'float32'>('eigenvalues'),
            eigenvectors: getView<'float32'>('eigenvectors'),
            axes: getView<'float32'>('axes'),
            anisotropy: getView<'float32x4'>('anisotropy'),
            superquadric: getView<'float32x4'>('superquadric'),
            validity: getView<'uint32'>('validity')
          }
        })
    });
  }
}
