// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {validateRequirement} from '../kernels/gpu-contributor-utils';
import {
  validateGPURepresentationDescriptor,
  type GPURepresentationDescriptor,
  type GPURepresentationFrame
} from './representation-descriptor';

/** Borrows caller-owned representation views for a consumer with a declared coordinate frame. */
export class GPURepresentationHandoff<Views extends Readonly<Record<string, GraphDataView>>> {
  /** The validated field map. Individual views retain their identity. */
  readonly views: Readonly<Views>;

  constructor(
    id: string,
    descriptor: GPURepresentationDescriptor,
    views: Views,
    expectedFrame: GPURepresentationFrame,
    scope: 'all' | 'horizontal' = 'all'
  ) {
    validateRequirement(id, views != null, 'views must be a field map');
    validateRequirement(
      id,
      expectedFrame != null,
      'expectedFrame must be given for a framed handoff'
    );
    const captured = Object.freeze({...views});
    validateGPURepresentationDescriptor(id, descriptor, captured, expectedFrame, scope);
    validateRequirement(
      id,
      Object.keys(captured).every(field => Object.hasOwn(descriptor.fields, field)),
      'views must bind only fields declared in descriptor.fields'
    );
    this.views = captured;
  }
}
