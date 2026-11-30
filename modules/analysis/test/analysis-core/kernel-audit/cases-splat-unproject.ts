// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatDepthToPointCloud,
  type GPUSplatDepthToPointCloudProps
} from '../../../src/splat-analysis/operations/gpu-splat-depth-to-point-cloud';
import {
  GPU_SPLAT_CAMERA_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS
} from '../../../src/splat-analysis/operations/splat-limits';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const EXPORT_NAME = 'GPUSplatDepthToPointCloud';
const AXIS_MAXIMUM = GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS;

type CompactProps = Extract<
  GPUSplatDepthToPointCloudProps,
  {compact: true; depthKind: 'z' | 'range'}
>;

function makeProps(
  {view}: KernelAuditContext,
  width: number,
  height: number,
  stride = 1,
  capacity = Math.ceil(width / stride) * Math.ceil(height / stride),
  includeAttributes = true
): CompactProps {
  const pixelCount = width * height;
  return {
    width,
    height,
    stride,
    cameraKind: 'perspective',
    depthKind: 'z',
    cameraParameters: view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH),
    depth: view('float32', pixelCount),
    validity: view('uint32', pixelCount),
    depthStatus: {
      overflow: view('uint32', 1),
      candidateOverflow: view('uint32', 1),
      complete: view('uint32', 1)
    },
    ...(includeAttributes
      ? {
          normals: view('float32x3', pixelCount),
          normalValidity: view('uint32', pixelCount),
          normalStatus: {
            overflow: view('uint32', 1),
            candidateOverflow: view('uint32', 1),
            complete: view('uint32', 1)
          },
          colors: view('float32x4', pixelCount),
          colorValidity: view('uint32', pixelCount),
          colorStatus: {
            overflow: view('uint32', 1),
            candidateOverflow: view('uint32', 1),
            complete: view('uint32', 1)
          },
          normalSpace: 'camera'
        }
      : {}),
    compact: true,
    output: {
      positions: view('float32x3', capacity),
      ids: view('uint32', capacity),
      ...(includeAttributes
        ? {
            normals: view('float32x3', capacity),
            normalValidity: view('uint32', capacity),
            colors: view('float32x4', capacity),
            colorValidity: view('uint32', capacity)
          }
        : {}),
      status: {
        invalidDepthCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        count: view('uint32', 1),
        requiredCount: view('uint32', 1),
        overflow: view('uint32', 1)
      }
    }
  };
}

function buildCompactPositions(context: KernelAuditContext, width: number, height: number): void {
  context.graph.add(
    context.construct(GPUSplatDepthToPointCloud, makeProps(context, width, height, 1, 1, false))
  );
}

/** Maximal WebGPU core binding configurations and one-step refusals for unprojection. */
export const SPLAT_UNPROJECT_CASES: KernelAuditCase[] = [
  {
    exportName: EXPORT_NAME,
    name: 'maximum width and compact capacity with full RGBA and rotated normals',
    build(context) {
      const height = Math.floor(context.maximumRows(16) / AXIS_MAXIMUM);
      const props = makeProps(context, AXIS_MAXIMUM, height);
      context.graph.add(context.construct(GPUSplatDepthToPointCloud, props));
    }
  },
  {
    exportName: EXPORT_NAME,
    name: 'maximum height and stride with fixed orthographic output',
    build(context) {
      const width = Math.floor(context.maximumRows(16) / AXIS_MAXIMUM);
      const props = makeProps(context, width, AXIS_MAXIMUM, AXIS_MAXIMUM);
      const {
        positions,
        normals,
        normalValidity,
        colors,
        colorValidity,
        status: {invalidDepthCount, candidateOverflow}
      } = props.output;
      context.graph.add(
        context.construct(GPUSplatDepthToPointCloud, {
          ...props,
          cameraKind: 'orthographic',
          depthKind: 'z',
          compact: false,
          output: {
            positions,
            normals,
            normalValidity,
            colors,
            colorValidity,
            validity: context.view('uint32', 1),
            status: {invalidDepthCount, candidateOverflow}
          }
        })
      );
    }
  },
  ...(['width', 'height', 'stride'] as const).map(property => ({
    exportName: EXPORT_NAME,
    name: `${property}-above-maximum`,
    build(context: KernelAuditContext) {
      const props = {...makeProps(context, 2, 2), [property]: AXIS_MAXIMUM + 1};
      context.graph.add(context.construct(GPUSplatDepthToPointCloud, props));
    }
  })),
  {
    exportName: EXPORT_NAME,
    name: 'capacity-above-sampled-count',
    build(context) {
      context.graph.add(
        context.construct(GPUSplatDepthToPointCloud, makeProps(context, 2, 2, 1, 5))
      );
    }
  },
  {
    exportName: EXPORT_NAME,
    name: 'camera-parameters-one-word-above-length',
    build(context) {
      const props = makeProps(context, 2, 2);
      const cameraParameters = context.view('float32', GPU_SPLAT_CAMERA_PARAMETER_LENGTH + 1);
      context.graph.add(context.construct(GPUSplatDepthToPointCloud, {...props, cameraParameters}));
    }
  },
  {
    exportName: EXPORT_NAME,
    name: 'rgba-binding-one-word-above-maximum',
    build(context) {
      const width = Math.floor(context.maximumRows(16) / AXIS_MAXIMUM);
      const props = makeProps(context, width, AXIS_MAXIMUM);
      const buffer = context.buffer(context.device.limits.maxStorageBufferBindingSize + 4);
      const colors = context.graph.createDataView(buffer, {
        format: 'float32x4',
        byteOffset: 4,
        length: width * AXIS_MAXIMUM
      });
      context.graph.add(context.construct(GPUSplatDepthToPointCloud, {...props, colors}));
    }
  },
  {
    exportName: EXPORT_NAME,
    name: 'compact positions at the core scratch maximum',
    build: context => buildCompactPositions(context, 4097, 2730)
  },
  {
    exportName: EXPORT_NAME,
    name: 'compact positions one sampled pixel above the core scratch maximum',
    build: context => buildCompactPositions(context, 4051, 2761)
  }
];
