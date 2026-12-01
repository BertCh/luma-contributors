// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getSplatNadirCamera,
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
  GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS,
  GPU_SPLAT_MAXIMUM_VOXEL_CELLS,
  GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH,
  GPUSplatTSDFFusion,
  type GPUSplatTSDFFusionProps
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';
import {SPLAT_TSDF_REJECTIONS} from './rejections-splat-tsdf';

function makeFusionProps(
  context: KernelAuditContext,
  alignWidthToCap: boolean,
  useRuntimeParameters: boolean
): GPUSplatTSDFFusionProps {
  const longAxis = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;
  const shortAxis = Math.floor(context.maximumRows(4) / longAxis);
  const [width, height] = alignWidthToCap ? [longAxis, shortAxis] : [shortAxis, longAxis];
  const cells = GPU_SPLAT_MAXIMUM_VOXEL_CELLS;
  const axis = GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS;
  const {view} = context;
  const camera = useRuntimeParameters
    ? {
        cameraKind: 'perspective' as const,
        cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH)
      }
    : {
        camera: getSplatNadirCamera(
          {westEdge: 0, northEdge: 0, width, height, cellSize: 1},
          {topElevation: 100, bottomElevation: -100}
        )
      };
  const makeObservationStatus = () => ({
    candidateOverflow: view('uint32', 1),
    overflow: view('uint32', 1),
    complete: view('uint32', 1),
    precisionCullCount: view('uint32', 1)
  });
  return {
    depthKind: 'z',
    width,
    height,
    depth: view('float32', width * height),
    validity: view('uint32', width * height),
    depthStatus: makeObservationStatus(),
    pixelWeights: view('float32', width * height),
    weightStatus: makeObservationStatus(),
    ...camera,
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [axis, cells / axis, 1]},
    truncation: 2,
    maximumWeight: 32,
    parameters: useRuntimeParameters
      ? view('float32', GPU_SPLAT_TSDF_FUSION_PARAMETER_LENGTH)
      : undefined,
    reset: true,
    output: {
      distances: view('float32', cells),
      weights: view('float32', cells),
      status: {
        count: view('uint32', 1),
        nonfiniteDepthCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        invalidParameters: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
}

type RejectedShape = Partial<Pick<GPUSplatTSDFFusionProps, 'width' | 'height' | 'grid'>>;

function buildRejectedShape(context: KernelAuditContext, change: RejectedShape) {
  const {view} = context;
  const props: GPUSplatTSDFFusionProps = {
    depthKind: 'z',
    width: 1,
    height: 1,
    depth: view('float32', 1),
    validity: view('uint32', 1),
    camera: getSplatNadirCamera(
      {westEdge: 0, northEdge: 0, width: 1, height: 1, cellSize: 1},
      {topElevation: 1, bottomElevation: 0}
    ),
    grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [1, 1, 1]},
    truncation: 1,
    maximumWeight: 1,
    output: {
      distances: view('float32', 1),
      weights: view('float32', 1),
      status: {
        count: view('uint32', 1),
        nonfiniteDepthCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        invalidParameters: view('uint32', 1),
        complete: view('uint32', 1)
      }
    }
  };
  context.graph.add(context.construct(GPUSplatTSDFFusion, {...props, ...change}));
}

const rejectedShapes: RejectedShape[] = [
  {width: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1},
  {height: GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1},
  {
    grid: {
      origin: [0, 0, 0],
      cellSize: 1,
      dimensions: [GPU_SPLAT_MAXIMUM_VOXEL_AXIS_CELLS + 1, 1, 1]
    }
  },
  // 3 * 2761 * 4051 = 33,554,433, with every axis below the axis limit.
  {grid: {origin: [0, 0, 0], cellSize: 1, dimensions: [3, 2761, 4051]}}
];

/** Both maximal core-device camera variants and the above-limit refusal cases. */
export const SPLAT_TSDF_CASES: KernelAuditCase[] = [
  ...[true, false].map(
    (perspective): KernelAuditCase => ({
      exportName: 'GPUSplatTSDFFusion',
      name: perspective
        ? 'perspective at maximum width and voxel capacity with runtime parameters'
        : 'orthographic at maximum height and voxel capacity with literal parameters',
      build: context => {
        const props = makeFusionProps(context, perspective, perspective);
        context.graph.add(context.construct(GPUSplatTSDFFusion, props));
      }
    })
  ),
  ...SPLAT_TSDF_REJECTIONS.map(({exportName, name}, index) => ({
    exportName,
    name,
    build: (context: KernelAuditContext) => buildRejectedShape(context, rejectedShapes[index])
  }))
];
