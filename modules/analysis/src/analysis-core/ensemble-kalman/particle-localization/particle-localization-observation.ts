// luma.gl contributors
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPURasterBufferBand, GPURasterMetadata} from '@luma.gl/graph/gpu-raster';
import type {AnalysisValidationIdentity} from '../../kernels/analysis-validation-error';
import {captureConstructionFields} from '../../kernels/construction-snapshot';
import {
  validateCapacity,
  validateFiniteNumber,
  validateOption,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength
} from '../../kernels/gpu-contributor-utils';
import {
  MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT,
  MAXIMUM_PARTICLE_LOCALIZATION_LENGTH
} from './particle-localization-parameters';

export type GPUParticleFilterLocalizationObservation =
  | {
      kind: 'occupancy';
      /** World affine in the same planar frame as the poses. */
      grid: GPURasterMetadata;
      /** Raw occupancy probabilities. The observed pose is assumed to be in free space. */
      band: GPURasterBufferBand<'float32'>;
    }
  | {
      kind: 'range';
      /** [landmarkX, landmarkY, observed range, standard deviation], in the same native units. */
      values: GraphDataView<'float32x4'>;
    };

/** @internal Snapshot only the shape and bindings consumed by the observation kernels. */
export type ParticleLocalizationObservation =
  | Readonly<{
      kind: 'occupancy';
      width: number;
      height: number;
      values: GraphDataView<'float32'>;
      validity?: GraphDataView<'uint32'>;
      hasFiniteNoData: boolean;
      affineParameters: Float32Array;
    }>
  | Readonly<{kind: 'range'; values: GraphDataView<'float32x4'>}>;

/** @internal Validate and capture the observation before any graph declarations. */
export function captureParticleLocalizationObservation(
  identity: Exclude<AnalysisValidationIdentity, string>,
  observation: GPUParticleFilterLocalizationObservation
): ParticleLocalizationObservation {
  validateRequirement(
    identity,
    observation !== null && typeof observation === 'object',
    'observation must provide an occupancy band and grid or one range row'
  );
  const kind = observation.kind;
  validateOption(identity, 'observation.kind', kind, ['occupancy', 'range']);
  if (kind === 'range') {
    const {values} = captureConstructionFields(observation, ['values']);
    validateSinglePackedView(values, ['float32x4'], identity, 'observation.values');
    validateViewLength(identity, 'observation.values', values, 1);
    return Object.freeze({kind, values});
  }

  const {grid, band} = captureConstructionFields(observation, ['grid', 'band']);
  validateRequirement(
    identity,
    grid !== null && typeof grid === 'object',
    'observation.grid must provide width, height, affine and pixelInterpretation'
  );
  const {width, height, affine, pixelInterpretation} = captureConstructionFields(grid, [
    'width',
    'height',
    'affine',
    'pixelInterpretation'
  ]);
  const cellLimit = MAXIMUM_PARTICLE_LOCALIZATION_GRID_CELL_COUNT;
  validateCapacity(identity, 'observation.grid.width', width, 1, cellLimit);
  validateCapacity(identity, 'observation.grid.height', height, 1, cellLimit);
  validateCapacity(identity, 'observation.grid.width * height', width * height, 1, cellLimit);
  validateOption(identity, 'observation.grid.pixelInterpretation', pixelInterpretation, [
    'area',
    'point'
  ]);
  validateRequirement(
    identity,
    Array.isArray(affine) && affine.length === 6,
    'observation.grid.affine must have six finite coefficients'
  );
  const coefficients = [...affine];
  validateRequirement(
    identity,
    coefficients.every(Number.isFinite),
    'observation.grid.affine must have six finite coefficients'
  );
  const [columnX, rowX, originX, columnY, rowY, originY] = coefficients;
  const determinant = columnX * rowY - rowX * columnY;
  const inverse = [rowY, -rowX, -columnY, columnX].map(value => Math.fround(value / determinant));
  const [inverseColumnX, inverseColumnY, inverseRowX, inverseRowY] = inverse;
  const packedDeterminant = inverseColumnX * inverseRowY - inverseColumnY * inverseRowX;
  const lengthLimit = MAXIMUM_PARTICLE_LOCALIZATION_LENGTH;
  validateRequirement(
    identity,
    inverse.every(value => Number.isFinite(value) && Math.abs(value) <= lengthLimit) &&
      packedDeterminant !== 0 &&
      Math.sign(packedDeterminant) === Math.sign(determinant),
    `observation.grid.affine must have a nonsingular float32 inverse with axes within ±${lengthLimit}`
  );
  validateFiniteNumber(
    identity,
    'observation.grid.affine originX',
    originX,
    -lengthLimit,
    lengthLimit
  );
  validateFiniteNumber(
    identity,
    'observation.grid.affine originY',
    originY,
    -lengthLimit,
    lengthLimit
  );

  validateRequirement(
    identity,
    band !== null && typeof band === 'object',
    'observation.band must provide a packed float32 occupancy band'
  );
  const {format, storage, validity, scale, offset, noDataValue} = captureConstructionFields(band, [
    'format',
    'storage',
    'validity',
    'scale',
    'offset',
    'noDataValue'
  ]);
  validateRequirement(identity, format === 'float32', 'observation.band.format must be float32');
  validateRequirement(
    identity,
    storage?.kind === 'buffer',
    'observation.band.storage must be buffer'
  );
  const {values} = captureConstructionFields(storage, ['values']);
  validateRequirement(
    identity,
    scale === undefined || scale === 1,
    'observation.band.scale must be omitted or 1 for raw occupancy probabilities'
  );
  validateRequirement(
    identity,
    offset === undefined || offset === 0,
    'observation.band.offset must be omitted or 0 for raw occupancy probabilities'
  );
  const hasFiniteNoData = noDataValue !== undefined && !Number.isNaN(noDataValue);
  if (hasFiniteNoData) validateFiniteNumber(identity, 'observation.band.noDataValue', noDataValue);
  validateSinglePackedView(values, ['float32'], identity, 'observation.band.storage.values');
  validateViewLength(identity, 'observation.band.storage.values', values, width * height);
  if (validity !== undefined) {
    validateSinglePackedView(validity, ['uint32'], identity, 'observation.band.validity');
    validateViewLength(identity, 'observation.band.validity', validity, width * height);
  }
  const originHighX = Math.fround(originX);
  const originHighY = Math.fround(originY);
  return Object.freeze({
    kind,
    width,
    height,
    values,
    validity,
    hasFiniteNoData,
    affineParameters: Float32Array.of(
      ...inverse,
      originHighX,
      originHighY,
      originX - originHighX,
      originY - originHighY,
      pixelInterpretation === 'point' ? 0.5 : 0,
      hasFiniteNoData ? noDataValue : 0
    )
  });
}
