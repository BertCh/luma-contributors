// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_ADAM_STEP_MAXIMUM_ITERATIONS,
  GPU_ADAM_STEP_PARAMETER_LENGTH
} from '@luma-contributors/analysis/analysis-core';

import {
  GPUSplatCoverage,
  GPUSplatTrainingProjection,
  GPUSplatTrainingProjectionAdjoint,
  GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH,
  GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS,
  GPUSplatTrainingStep,
  GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_TRAINING_MAXIMUM_SPLATS,
  GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS,
  GPU_SPLAT_TRAINING_WEIGHT_LENGTH,
  getSplatTileLayout,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_COVERAGE_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_TILE_SIZE,
  GPU_SPLAT_MAXIMUM_TILE_SPLATS
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeTrainingProjectionViews({view}: KernelAuditContext, splatCount: number) {
  return {
    positions: view('float32x3', splatCount),
    covariances: view('float32', splatCount * GPU_SPLAT_TRAINING_PROJECTION_COVARIANCE_LENGTH),
    camera: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH)
  };
}

function makeTrainingProjectionStatus({view}: KernelAuditContext) {
  return {
    complete: view('uint32', 1),
    invalidCount: view('uint32', 1),
    approximation: view('uint32', 1)
  };
}

function buildTrainingProjection(
  context: KernelAuditContext,
  {splatCount = GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS, missingAppearanceRow = false} = {}
): void {
  const {view, graph, construct} = context;
  graph.add(
    construct(GPUSplatTrainingProjection, {
      ...makeTrainingProjectionViews(context, splatCount),
      appearance: view('float32x4', splatCount - Number(missingAppearanceRow)),
      output: {
        depths: view('float32', splatCount),
        weights: view('float32', splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH),
        validity: view('uint32', splatCount),
        status: makeTrainingProjectionStatus(context)
      }
    })
  );
}

function buildTrainingProjectionAdjoint(
  context: KernelAuditContext,
  {
    splatCount = GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS,
    includeDepth = true,
    missingValidityRow = false
  } = {}
): void {
  const {view, graph, construct} = context;
  graph.add(
    construct(GPUSplatTrainingProjectionAdjoint, {
      ...makeTrainingProjectionViews(context, splatCount),
      projectionValidity: view('uint32', splatCount - Number(missingValidityRow)),
      projectedGradients: view('float32', splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH),
      ...(includeDepth ? {depthAdjoints: view('float32', splatCount)} : {}),
      output: {
        gradients: view('float32', splatCount * GPU_SPLAT_TRAINING_PROJECTION_GRADIENT_LENGTH),
        cameraGradients: view('float32', GPU_SPLAT_TRAINING_PROJECTION_CAMERA_GRADIENT_LENGTH),
        status: makeTrainingProjectionStatus(context)
      }
    })
  );
}

function buildTraining(
  {graph, construct, view}: KernelAuditContext,
  {
    width = GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS,
    height = GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS,
    splatCount = GPU_SPLAT_TRAINING_MAXIMUM_SPLATS,
    maximumTileSplats = GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS,
    maximumIterations = GPU_ADAM_STEP_MAXIMUM_ITERATIONS
  } = {}
): void {
  const pixelCount = width * height;
  const weightCount = splatCount * GPU_SPLAT_TRAINING_WEIGHT_LENGTH;
  graph.add(
    construct(GPUSplatTrainingStep, {
      search: 'exhaustive',
      width,
      height,
      depths: view('float32', splatCount),
      targetColors: view('float32x3', pixelCount),
      maximumTileSplats,
      maximumIterations,
      optimizerParameters: view('float32', GPU_ADAM_STEP_PARAMETER_LENGTH),
      output: {
        renderedColors: view('float32x3', pixelCount),
        loss: view('float32', 1),
        gradients: view('float32', weightCount),
        optimizerGradients: view('float32', weightCount),
        status: {
          complete: view('uint32', 1),
          invalidCount: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          approximation: view('uint32', 1)
        },
        optimizer: {
          weights: view('float32', weightCount),
          firstMoment: view('float32', weightCount),
          secondMoment: view('float32', weightCount),
          lossHistory: view('float32', maximumIterations + 1),
          status: {
            iterationCount: view('uint32', 1),
            converged: view('uint32', 1),
            iterationLimitReached: view('uint32', 1),
            invalidCount: view('uint32', 1)
          }
        }
      }
    })
  );
}

function buildCoverage(
  context: KernelAuditContext,
  overrides: {
    bindingOverflow?: boolean;
    onePixel?: boolean;
    extraRecordRow?: boolean;
    frameRowCount?: number;
    width?: number;
    height?: number;
    tileSize?: number;
    maximumTileSplats?: number;
  } = {}
): void {
  const {graph, view, maximumRows} = context;
  const width = overrides.onePixel ? 1 : GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const height = overrides.onePixel
    ? 1
    : maximumRows(4) / width + Number(overrides.bindingOverflow ?? false);
  const tileSize = overrides.onePixel ? 1 : GPU_SPLAT_MAXIMUM_TILE_SIZE;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount =
    maximumRows(4 * GPU_SPLAT_FRAME_RECORD_STRIDE) + Number(overrides.extraRecordRow ?? false);
  const pixels = width * height;
  const coverage = context.construct(GPUSplatCoverage, {
    frame: {
      cameraKind: 'perspective',
      width: overrides.width ?? width,
      height: overrides.height ?? height,
      tileSize: overrides.tileSize ?? tileSize,
      rowCount: overrides.frameRowCount ?? rowCount,
      records: view(
        'float32',
        (overrides.frameRowCount === undefined ? rowCount : 1) * GPU_SPLAT_FRAME_RECORD_STRIDE
      ),
      tileOffsets: view('uint32', tileCount + 1),
      sceneRows: view('uint32', overrides.onePixel ? 1 : maximumRows(4)),
      cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
      status: {
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        precisionCullCount: view('uint32', 1),
        overflow: view('uint32', 1)
      }
    },
    parameters: view('float32', GPU_SPLAT_COVERAGE_PARAMETER_LENGTH),
    maximumTileSplats: overrides.maximumTileSplats ?? GPU_SPLAT_MAXIMUM_TILE_SPLATS,
    output: {
      opacity: view('float32', pixels),
      transmittance: view('float32', pixels),
      alphaSum: view('float32', pixels),
      count: view('uint32', pixels),
      validity: view('uint32', pixels),
      status: {candidateOverflow: view('uint32', 1)}
    }
  });
  graph.add(coverage);
}

/** Core-binding maximum coverage, plus one refusal above each construction-time shape cap. */
export const SPLAT_COMPOSITE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatCoverage',
    name: 'all outputs and core binding maximum with 8192-pixel width',
    build: context => buildCoverage(context)
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'width one above 8192',
    build: context => buildCoverage(context, {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'height one above 8192',
    build: context => buildCoverage(context, {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'tile edge one above 64',
    build: context => buildCoverage(context, {tileSize: GPU_SPLAT_MAXIMUM_TILE_SIZE + 1})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'walk cap one above 65536',
    build: context => buildCoverage(context, {maximumTileSplats: GPU_SPLAT_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'first raster row above the core binding limit',
    build: context => buildCoverage(context, {bindingOverflow: true})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'one-pixel image at the frame-record binding maximum',
    build: context => buildCoverage(context, {onePixel: true})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'frame records one row above the core binding maximum',
    build: context => buildCoverage(context, {onePixel: true, extraRecordRow: true})
  },
  {
    exportName: 'GPUSplatCoverage',
    name: 'frame row count metadata one above uint32',
    build: context => buildCoverage(context, {onePixel: true, frameRowCount: 0x100000000})
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'maximum image, splats, tile candidates and Adam history',
    build: context => buildTraining(context)
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'width one above 256',
    build: context =>
      buildTraining(context, {width: GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'height one above 256',
    build: context =>
      buildTraining(context, {height: GPU_SPLAT_TRAINING_MAXIMUM_IMAGE_AXIS_PIXELS + 1})
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'splat count one above 256',
    build: context => buildTraining(context, {splatCount: GPU_SPLAT_TRAINING_MAXIMUM_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'tile candidate cap one above 64',
    build: context =>
      buildTraining(context, {maximumTileSplats: GPU_SPLAT_TRAINING_MAXIMUM_TILE_SPLATS + 1})
  },
  {
    exportName: 'GPUSplatTrainingStep',
    name: 'maximumIterations one above 10000',
    build: context =>
      buildTraining(context, {maximumIterations: GPU_ADAM_STEP_MAXIMUM_ITERATIONS + 1})
  },
  {
    exportName: 'GPUSplatTrainingProjection',
    name: 'maximum splats and all outputs',
    build: context => buildTrainingProjection(context)
  },
  {
    exportName: 'GPUSplatTrainingProjection',
    name: 'splat count one above 256',
    build: context =>
      buildTrainingProjection(context, {
        splatCount: GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS + 1
      })
  },
  {
    exportName: 'GPUSplatTrainingProjection',
    name: 'appearance one row short',
    build: context => buildTrainingProjection(context, {missingAppearanceRow: true})
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'maximum splats with depth adjoints',
    build: context => buildTrainingProjectionAdjoint(context)
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'maximum splats without depth adjoints',
    build: context => buildTrainingProjectionAdjoint(context, {includeDepth: false})
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'splat count one above 256',
    build: context =>
      buildTrainingProjectionAdjoint(context, {
        splatCount: GPU_SPLAT_TRAINING_PROJECTION_MAXIMUM_SPLATS + 1
      })
  },
  {
    exportName: 'GPUSplatTrainingProjectionAdjoint',
    name: 'projection validity one row short',
    build: context => buildTrainingProjectionAdjoint(context, {missingValidityRow: true})
  }
];
