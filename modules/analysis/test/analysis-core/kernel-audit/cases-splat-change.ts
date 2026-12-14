// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {
  GPUSplatChangeDetection,
  GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  type GPUSplatChangeDetectionProps
} from '../../../src/splat-analysis/operations/gpu-splat-change-detection';
import {GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS} from '../../../src/splat-analysis/operations/splat-limits';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

type MakeChangeView = <Format extends 'float32' | 'uint32' | 'float32x4'>(
  format: Format,
  length: number
) => GraphDataView<Format>;

/** Creates packed, distinct views for the fully wired elevation configuration. */
export function createSplatChangeAuditProps(
  view: MakeChangeView,
  width: number,
  height: number
): Extract<GPUSplatChangeDetectionProps, {surfaceKind: 'elevation'}> {
  const length = width * height;
  const status = () => ({
    candidateOverflow: view('uint32', 1),
    overflow: view('uint32', 1),
    complete: view('uint32', 1)
  });
  const epoch = () => ({
    surface: view('float32', length),
    validity: view('uint32', length),
    variance: view('float32', length),
    varianceValidity: view('uint32', length),
    opacity: view('float32', length),
    opacityValidity: view('uint32', length),
    colors: view('float32x4', length),
    colorValidity: view('uint32', length),
    status: status(),
    surfaceStatus: status(),
    varianceStatus: status(),
    opacityStatus: status(),
    colorStatus: status()
  });
  return {
    width,
    height,
    surfaceKind: 'elevation',
    before: epoch(),
    after: epoch(),
    parameters: view('float32', GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH),
    output: {
      difference: view('float32', length),
      levelOfDetection: view('float32', length),
      significance: view('float32', length),
      changeClass: view('uint32', length),
      validity: view('uint32', length),
      colorDifference: view('float32', length),
      colorChanged: view('uint32', length),
      status: {
        changedCount: view('uint32', 1),
        gainCount: view('uint32', 1),
        lossCount: view('uint32', 1),
        nonfinitePixelCount: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        gainVolume: view('float32', 1),
        lossVolume: view('float32', 1)
      }
    }
  };
}

/** A maximal configuration with every output and each upper-limit refusal. */
export const SPLAT_CHANGE_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatChangeDetection',
    name: 'maximum pixels, width and every optional raster and volume',
    build(context) {
      const props = createSplatChangeAuditProps(
        context.view,
        GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS,
        512
      );
      context.graph.add(context.construct(GPUSplatChangeDetection, props));
    }
  },
  ...(
    [
      ['width-above-maximum', GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1, 1],
      ['height-above-maximum', 1, GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS + 1],
      ['pixels-above-maximum', 1985, 2113]
    ] as const
  ).map(([name, width, height]) => ({
    exportName: 'GPUSplatChangeDetection',
    name,
    build(context: KernelAuditContext) {
      // Dimensions are rejected before validating the raster layouts.
      const props = {...createSplatChangeAuditProps(context.view, 1, 1), width, height};
      context.graph.add(context.construct(GPUSplatChangeDetection, props));
    }
  }))
];
