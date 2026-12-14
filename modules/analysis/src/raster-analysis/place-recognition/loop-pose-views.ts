// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  resolveGPUSpatialContext,
  type GPUSpatialContext
} from '../../analysis-core/contracts/spatial-context';
import {createGPUSpatialFrameFromCRS} from '../../analysis-core/contracts/spatial-frame-crs';
import {
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

export function validateLoopPoseView<
  Format extends 'float32' | 'float32x2' | 'float32x3' | 'uint32' | 'uint32x2'
>(
  id: string,
  name: string,
  view: GraphDataView<Format>,
  format: Format,
  length: number
): GraphDataView<Format> {
  validateSinglePackedView(view, [format], `${id} ${name}`, id);
  validateViewLength(id, name, view, length);
  return view;
}

export function resolveLoopPoseSpatialContext(
  id: string,
  spatialContext: GPUSpatialContext | undefined
): GPUSpatialContext {
  const context = resolveGPUSpatialContext(`${id} spatialContext`, spatialContext, {
    coordinateSpaces: ['planar'],
    metrics: ['native'],
    units: ['native', 'meters']
  });
  const frame = context.frame;
  const registryUnit = frame?.crs ? createGPUSpatialFrameFromCRS(frame.crs.trim()).unit : undefined;
  validateRequirement(
    id,
    [frame?.unit, registryUnit].every(
      unit =>
        unit?.degreesPerUnit === undefined &&
        (unit?.metersPerUnit === undefined || unit.metersPerUnit === 1)
    ),
    'spatialContext.frame.unit must use a linear metre scale'
  );
  return context;
}
