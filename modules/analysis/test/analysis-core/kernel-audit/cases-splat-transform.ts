// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPUSplatSelection,
  GPUSplatTransform,
  GPU_SPLAT_SELECTION_MAXIMUM_CLASSES,
  GPU_SPLAT_SELECTION_PARAMETER_LENGTH,
  GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH,
  type GPUSplatScene,
  type GPUSplatSelectionProps,
  type GPUSplatTransformProps
} from '@luma-contributors/analysis/splat-analysis';
import {GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS} from '../../../src/splat-analysis/operations/gpu-splat-transform-validity';
import type {KernelAuditCase, KernelAuditContext} from './kernel-audit-context';

function makeScene({view}: KernelAuditContext, rows: number): GPUSplatScene {
  return {
    positions: view('float32x3', rows, 'positions'),
    scales: view('float32x3', rows, 'scales'),
    rotations: view('float32x4', rows, 'rotations'),
    opacities: view('float32', rows, 'opacities'),
    semanticIds: view('uint32', rows, 'classes'),
    mask: view('uint32', rows, 'mask')
  };
}

function makeTransformProps(context: KernelAuditContext, rows: number): GPUSplatTransformProps {
  const {view} = context;
  return {
    scene: makeScene(context, rows),
    parameters: view('float32', GPU_SPLAT_TRANSFORM_PARAMETER_LENGTH, 'parameters'),
    output: {
      positions: view('float32x3', rows, 'output-positions'),
      scales: view('float32x3', rows, 'output-scales'),
      rotations: view('float32x4', rows, 'output-rotations'),
      status: {invalidCount: view('uint32', 1, 'invalid-count')}
    }
  };
}

function makeSelectionProps(
  context: KernelAuditContext,
  rows: number,
  classCapacity: number
): GPUSplatSelectionProps {
  const {view} = context;
  return {
    scene: makeScene(context, rows),
    criteria: {
      box: true,
      sphere: true,
      opacityRange: true,
      largestScaleRange: true,
      classes: {mode: 'exclude', capacity: classCapacity}
    },
    regionMode: 'extent',
    parameters: view('uint32', GPU_SPLAT_SELECTION_PARAMETER_LENGTH, 'parameters'),
    output: {
      mask: view('uint32', rows, 'output-mask'),
      status: {
        keptCount: view('uint32', 1, 'kept-count'),
        invalidCount: view('uint32', 1, 'invalid-count')
      }
    }
  };
}

/** Maximum portable Transform and Selection shapes and one refusal per named cap. */
export const SPLAT_TRANSFORM_CASES: KernelAuditCase[] = [
  {
    exportName: 'GPUSplatTransform',
    name: 'masked similarity at the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatTransform,
          makeTransformProps(context, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatTransform',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatTransform,
          makeTransformProps(context, GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1)
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'all criteria in extent mode at the portable row and class caps',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(
            context,
            GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS,
            GPU_SPLAT_SELECTION_MAXIMUM_CLASSES
          )
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one row above the portable row cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(
            context,
            GPU_SPLAT_TRANSFORM_MAXIMUM_ROWS + 1,
            GPU_SPLAT_SELECTION_MAXIMUM_CLASSES
          )
        )
      );
    }
  },
  {
    exportName: 'GPUSplatSelection',
    name: 'one entry above the semantic class cap',
    build: context => {
      context.graph.add(
        context.construct(
          GPUSplatSelection,
          makeSelectionProps(context, 1, GPU_SPLAT_SELECTION_MAXIMUM_CLASSES + 1)
        )
      );
    }
  }
];
