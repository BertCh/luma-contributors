// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPURasterQualityMask,
  GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH,
  MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT
} from '../../../src/raster-analysis/quality-mask/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import type {KernelAuditCase} from '../../analysis-core/kernel-audit/kernel-audit-context';
import type {KernelAuditRejection} from '../../analysis-core/kernel-audit/kernel-audit-rejection-type';

const ABOVE_CELL_LIMIT = 'one cell above the packed plane limit';

export const RASTER_QUALITY_MASK_AUDIT_REJECTION_CONTRACTS = {
  [`GPURasterQualityMask ${ABOVE_CELL_LIMIT}`]: {
    phase: 'construction',
    validation: {
      code: 'INTEGER_RANGE',
      path: 'grid cell count',
      received: MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT + 1,
      expected: {maximum: MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT},
      id: 'raster-quality-mask',
      contributor: 'raster-quality-mask'
    }
  }
} as const satisfies Record<string, Pick<KernelAuditRejection, 'phase' | 'validation'>>;

export const RASTER_QUALITY_MASK_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPURasterQualityMask',
    name: 'signed buffer with full packed planes, nodata, explicit validity and diagnostic status',
    build(context) {
      const {graph, view} = context;
      const length = MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT;
      graph.add(
        context.construct(GPURasterQualityMask, {
          grid: makeGPURasterMetadata({width: length, height: 1}),
          input: {
            id: 'flags',
            format: 'sint32',
            storage: {kind: 'buffer', values: view('sint32', length)},
            validity: view('uint32', length),
            noDataValue: -0x80000000
          },
          parameters: view('uint32', GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH),
          output: {
            outputMask: view('uint32', length),
            validity: view('uint32', length),
            status: {invalidInput: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterQualityMask',
    name: 'packed integer texture channel with nodata, explicit validity and diagnostic status',
    build(context) {
      const {graph, view, texture} = context;
      const width = 37;
      const height = 19;
      const length = width * height;
      graph.add(
        context.construct(GPURasterQualityMask, {
          grid: makeGPURasterMetadata({width, height}),
          input: {
            id: 'flags',
            format: 'uint32',
            storage: {
              kind: 'texture',
              view: graph.createTextureView(texture('rgba32uint', width, height)),
              channel: 3
            },
            validity: view('uint32', length),
            noDataValue: 0xffffffff
          },
          parameters: view('uint32', GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH),
          output: {
            outputMask: view('uint32', length),
            validity: view('uint32', length),
            status: {invalidInput: view('uint32', 1)}
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterQualityMask',
    name: ABOVE_CELL_LIMIT,
    build(context) {
      const {view} = context;
      // Tiny ports are sufficient because the grid limit is checked before layout validation.
      context.construct(GPURasterQualityMask, {
        grid: makeGPURasterMetadata({width: MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT + 1, height: 1}),
        input: {
          id: 'flags',
          format: 'uint32',
          storage: {kind: 'buffer', values: view('uint32', 1)}
        },
        parameters: view('uint32', GPU_RASTER_QUALITY_MASK_PARAMETER_LENGTH),
        output: {outputMask: view('uint32', 1), validity: view('uint32', 1)}
      });
    }
  }
];

export const RASTER_QUALITY_MASK_AUDIT_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPURasterQualityMask',
    name: ABOVE_CELL_LIMIT,
    kind: 'binding',
    limit: MAXIMUM_RASTER_QUALITY_MASK_CELL_COUNT,
    rejects: /^Error: raster-quality-mask grid cell count must be at most /
  }
];
