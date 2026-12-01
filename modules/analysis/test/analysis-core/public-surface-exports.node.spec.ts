// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, expectTypeOf, it} from 'vitest';
import type {
  CPUMaximumInscribedCircleOperation,
  CPUMaximumInscribedCircleOperationProps,
  getGPUOrdinaryLeastSquaresModelResult,
  getGPUSpatialErrorGMModelResult,
  getGPUSpatialTwoStageLeastSquaresModelResult,
  GPUOrdinaryLeastSquaresReadbackInput,
  GPUSpatialErrorGMReadbackInput,
  GPUSpatialTwoStageLeastSquaresReadbackInput
} from '@luma-contributors/analysis/gpu-spatial-analysis';
import * as splat from '@luma-contributors/analysis/splat-analysis';
import type {
  GPUSplatCamera,
  GPUSplatCameraKind,
  GPUSplatOrthographicCamera,
  GPUSplatPerspectiveCamera,
  GPUSplatRasterGrid,
  GPUSplatSliceCamera,
  SplatLookAtCameraProps,
  SplatNadirCameraProps,
  SplatSliceCameraProps,
  SplatVerticalSection,
  SplatVerticalSectionCameraProps
} from '@luma-contributors/analysis/splat-analysis';

it('exports camera and grid helpers while keeping construction validators internal', () => {
  expect(splat).toMatchObject({
    getGPUSplatCameraParameterValues: expect.any(Function),
    getRasterGridAffineFromSplatGrid: expect.any(Function),
    getSplatLookAtCamera: expect.any(Function),
    getSplatNadirCamera: expect.any(Function),
    getSplatSliceCamera: expect.any(Function),
    getSplatVerticalSectionCamera: expect.any(Function),
    GPU_SPLAT_CAMERA_PARAMETER_LENGTH: 24,
    GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS: 8192
  });
  expect(splat).not.toHaveProperty('validateSplatCamera');
  expect(splat).not.toHaveProperty('validateSplatRasterGrid');
  expect(splat).not.toHaveProperty('validateSplatImageSize');

  expectTypeOf(splat.getGPUSplatCameraParameterValues).parameter(0).toEqualTypeOf<GPUSplatCamera>();
  expectTypeOf<GPUSplatCamera['kind']>().toEqualTypeOf<GPUSplatCameraKind>();
  expectTypeOf(splat.getRasterGridAffineFromSplatGrid)
    .parameter(0)
    .toEqualTypeOf<GPUSplatRasterGrid>();
  expectTypeOf(splat.getSplatLookAtCamera).toEqualTypeOf<
    (props: SplatLookAtCameraProps) => GPUSplatPerspectiveCamera
  >();
  expectTypeOf(splat.getSplatNadirCamera).toEqualTypeOf<
    (grid: GPUSplatRasterGrid, props: SplatNadirCameraProps) => GPUSplatOrthographicCamera
  >();
  expectTypeOf(splat.getSplatSliceCamera).toEqualTypeOf<
    (props: SplatSliceCameraProps) => GPUSplatSliceCamera
  >();
  expectTypeOf(splat.getSplatVerticalSectionCamera).toEqualTypeOf<
    (props: SplatVerticalSectionCameraProps) => SplatVerticalSection
  >();
});

it('exports named inputs for the circle operation and regression readers', () => {
  expectTypeOf<
    ConstructorParameters<typeof CPUMaximumInscribedCircleOperation>[0]
  >().toEqualTypeOf<CPUMaximumInscribedCircleOperationProps>();
  expectTypeOf<
    Parameters<typeof getGPUOrdinaryLeastSquaresModelResult>[0]
  >().toEqualTypeOf<GPUOrdinaryLeastSquaresReadbackInput>();
  expectTypeOf<
    Parameters<typeof getGPUSpatialTwoStageLeastSquaresModelResult>[0]
  >().toEqualTypeOf<GPUSpatialTwoStageLeastSquaresReadbackInput>();
  expectTypeOf<
    Parameters<typeof getGPUSpatialErrorGMModelResult>[0]
  >().toEqualTypeOf<GPUSpatialErrorGMReadbackInput>();
});
