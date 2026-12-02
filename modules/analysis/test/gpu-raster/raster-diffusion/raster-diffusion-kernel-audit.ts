// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer} from '@luma.gl/core';
import {
  GPURasterDiffusion,
  GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS,
  GPU_RASTER_DIFFUSION_PARAMETER_LENGTH
} from '../../../src/raster-analysis/raster-diffusion/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import type {KernelAuditCase} from '../../analysis-core/kernel-audit/kernel-audit-context';
import type {KernelAuditRejection} from '../../analysis-core/kernel-audit/kernel-audit-rejection-type';

function importAuditState(graph: Parameters<KernelAuditCase['build']>[0]['graph'], length: number) {
  const handle = graph.importBuffer({
    id: 'persistent-state',
    byteLength: length * 4,
    usage: Buffer.STORAGE
  });
  return graph.createDataView(handle, {format: 'float32', length});
}

const ABOVE_FACE_STORAGE_LIMIT = 'one cell above the core face storage limit';

export const RASTER_DIFFUSION_AUDIT_CASES: readonly KernelAuditCase[] = [
  {
    exportName: 'GPURasterDiffusion',
    name: 'Neumann Jacobi with maximal face storage, maximal update budget and every status',
    build(context) {
      const {graph, view} = context;
      const width = 4096;
      const height = Math.floor(context.maximumRows(16) / width);
      const cellCount = width * height;
      graph.add(
        context.construct(GPURasterDiffusion, {
          grid: makeGPURasterMetadata({width, height}),
          state: {
            id: 'state',
            format: 'float32',
            validity: view('uint32', cellCount),
            storage: {kind: 'buffer', values: importAuditState(graph, cellCount)}
          },
          diffusivity: {
            id: 'diffusivity',
            format: 'uint32',
            scale: 0.5,
            validity: view('uint32', cellCount),
            storage: {kind: 'buffer', values: view('uint32', cellCount)}
          },
          source: {
            id: 'source',
            format: 'float32',
            storage: {
              kind: 'texture',
              view: graph.createTextureView(context.texture('r32float', width, height))
            }
          },
          parameters: view('float32', GPU_RASTER_DIFFUSION_PARAMETER_LENGTH),
          method: 'implicit-jacobi',
          maximumTimeStep: 1,
          maximumDiffusivity: 65536,
          maximumIterations: GPU_RASTER_DIFFUSION_MAXIMUM_ITERATIONS,
          stepCount: 1,
          output: {
            alternate: view('float32', cellCount),
            massBalance: view('float32', 4),
            status: {
              converged: view('uint32', 1),
              complete: view('uint32', 1),
              iterationCount: view('uint32', 1),
              iterationLimitReached: view('uint32', 1),
              approximation: view('uint32', 1),
              invalidCount: view('uint32', 1),
              massConserved: view('uint32', 1)
            }
          }
        })
      );
    }
  },
  {
    exportName: 'GPURasterDiffusion',
    name: ABOVE_FACE_STORAGE_LIMIT,
    build(context) {
      const {graph, view} = context;
      const width = context.maximumRows(16) + 1;
      const contributor = context.construct(GPURasterDiffusion, {
        grid: makeGPURasterMetadata({width, height: 1}),
        state: {
          id: 'state',
          format: 'float32',
          storage: {kind: 'buffer', values: importAuditState(graph, width)}
        },
        parameters: view('float32', GPU_RASTER_DIFFUSION_PARAMETER_LENGTH),
        maximumTimeStep: 0.25,
        maximumDiffusivity: 1,
        stepCount: 1,
        output: {alternate: view('float32', width), status: {converged: view('uint32', 1)}}
      });
      context.declare(() => graph.add(contributor));
    }
  }
];

export const RASTER_DIFFUSION_AUDIT_REJECTIONS: readonly KernelAuditRejection[] = [
  {
    exportName: 'GPURasterDiffusion',
    name: ABOVE_FACE_STORAGE_LIMIT,
    kind: 'binding',
    phase: 'declaration',
    limit: 134217728,
    rejects:
      /^Error: raster-diffusion four packed face weights per cell scratch needs .* \(limit 134217728\)/
  }
];
