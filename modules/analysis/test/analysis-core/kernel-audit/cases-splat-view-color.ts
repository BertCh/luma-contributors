// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSHRotation,
  GPUSplatViewColor,
  GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH,
  GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH
} from '@luma-contributors/analysis/splat-analysis';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

const DEGREE = 3;
const COEFFICIENT_COUNT = (DEGREE + 1) ** 2;
const MAXIMUM_ROW_COUNT = 699050;

function makeBatch({view}: KernelAuditContext, rowCount: number) {
  return {
    degree: DEGREE,
    coefficients: view('float32x3', rowCount * COEFFICIENT_COUNT),
    mask: view('uint32', rowCount)
  } as const;
}

function makeResult({view}: KernelAuditContext, rowCount: number) {
  return {validity: view('uint32', rowCount), status: {invalidCount: view('uint32', 1)}};
}

export const SPLAT_VIEW_COLOR_CASES: KernelAuditCase[] = [
  {name: 'masked degree 3 at the portable row cap', rowCount: MAXIMUM_ROW_COUNT},
  {name: 'degree 3 one row above the portable cap', rowCount: MAXIMUM_ROW_COUNT + 1}
].flatMap(({name, rowCount}) => [
  {
    exportName: 'GPUSplatViewColor',
    name,
    build: (context: KernelAuditContext) => {
      const {construct, graph, view} = context;
      graph.add(
        construct(GPUSplatViewColor, {
          ...makeBatch(context, rowCount),
          positions: view('float32x3', rowCount),
          parameters: view('float32', GPU_SPLAT_VIEW_COLOR_PARAMETER_LENGTH),
          output: {...makeResult(context, rowCount), colors: view('float32x4', rowCount)}
        })
      );
    }
  },
  {
    exportName: 'GPUSplatSHRotation',
    name,
    build: (context: KernelAuditContext) => {
      const {construct, graph, view} = context;
      graph.add(
        construct(GPUSplatSHRotation, {
          ...makeBatch(context, rowCount),
          parameters: view('float32', GPU_SPLAT_SH_ROTATION_PARAMETER_LENGTH),
          output: {
            ...makeResult(context, rowCount),
            coefficients: view('float32x3', rowCount * COEFFICIENT_COUNT)
          }
        })
      );
    }
  }
]);
