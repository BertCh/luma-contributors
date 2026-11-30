// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatPrincipalAxes,
  GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE,
  GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS,
  GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function buildPrincipalAxes({graph, view, construct}: KernelAuditContext, rows: number) {
  graph.add(
    construct(GPUSplatPrincipalAxes, {
      scene: {
        positions: view('float32x3', rows),
        scales: view('float32x3', rows),
        rotations: view('float32x4', rows),
        opacities: view('float32', rows),
        mask: view('uint32', rows)
      },
      parameters: view('float32', GPU_SPLAT_PRINCIPAL_AXES_PARAMETER_LENGTH),
      output: {
        eigenvalues: view('float32x3', rows),
        majorAxes: view('float32x3', rows),
        middleAxes: view('float32x3', rows),
        minorAxes: view('float32x3', rows),
        covariances: view('float32', rows * GPU_SPLAT_PRINCIPAL_AXES_COVARIANCE_STRIDE),
        anisotropy: view('float32x3', rows),
        rowStatus: view('uint32', rows),
        status: {invalidCount: view('uint32', 1)}
      }
    })
  );
}

/** Maximum shape and above-cap companion for the splat covariance and axes contributor. */
export const SPLAT_AXES_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatPrincipalAxes',
    name: 'maximum packed scene with all outputs',
    build: context => buildPrincipalAxes(context, GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS)
  },
  {
    exportName: 'GPUSplatPrincipalAxes',
    name: 'scene row count one above the binding cap',
    build: context => buildPrincipalAxes(context, GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS + 1)
  }
];
