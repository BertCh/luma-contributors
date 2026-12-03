// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUTerrainDepressionFillPage} from '../../src/gpu-terrain/paged-depression-fill/gpu-terrain-depression-fill-page';
import {TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE} from '../../src/gpu-terrain/paged-depression-fill/terrain-paged-depression-fill';
import {TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE} from '../../src/gpu-terrain/terrain-processing/branching-flow-paging/index';
import {createTerrainBranchingFlowNodes} from '../../src/gpu-terrain/terrain-processing/gpu-terrain-branching-flow';

import {COVERAGE_TERRAIN_CASES} from './kernel-audit/cases-coverage-terrain';
import {
  auditKernelCase,
  formatKernelAuditFindings,
  getKernelAuditResultFailures
} from './kernel-audit/kernel-audit-runner';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('coverage-terrain', COVERAGE_TERRAIN_CASES);

it('audits the internal depression-fill page at maximum size with offset views', () => {
  const result = auditKernelCase({
    exportName: 'GPUTerrainDepressionFillPage',
    name: 'maximum page with offset views for all six bindings',
    build: ({graph, buffer}) => {
      const side = TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE;
      const cellCount = side * side;
      const levelCount = 4 * side - 4 + 2; // Perimeter, outlet and page token.
      const byteOffset = 256;
      const offsetView = <Format extends 'uint32' | 'float32'>(
        format: Format,
        length: number,
        name: string
      ) =>
        graph.createDataView(buffer(byteOffset + length * 4, name), {format, length, byteOffset});
      graph.add(
        new GPUTerrainDepressionFillPage({
          id: 'paged-depression-fill',
          keys: offsetView('uint32', cellCount, 'keys'),
          labels: offsetView('uint32', cellCount, 'labels'),
          spillLevels: offsetView('uint32', levelCount, 'spill-levels'),
          completion: offsetView('uint32', 1, 'completion'),
          output: {
            id: 'filled-elevation',
            format: 'float32',
            storage: {kind: 'buffer', values: offsetView('float32', cellCount, 'filled-elevation')},
            validity: offsetView('uint32', cellCount, 'validity')
          }
        })
      );
    }
  });
  const failures = getKernelAuditResultFailures(result);
  expect(failures, formatKernelAuditFindings(failures)).toEqual([]);
  expect(result.nodeCount).toBe(1);
});

it('audits the internal branching-flow page with its maximum padded grid', () => {
  const result = auditKernelCase({
    exportName: 'TerrainPagedBranchingFlow',
    name: 'maximum page with fixed halo state and publication token',
    build: ({graph, view}) => {
      const tileSize = TERRAIN_BRANCHING_MAXIMUM_TILE_SIZE;
      const paddedSize = tileSize + 2;
      const count = paddedSize * paddedSize;
      const {nodes} = createTerrainBranchingFlowNodes(
        graph,
        {
          id: 'paged-branching-flow-audit',
          grid: {
            width: paddedSize,
            height: paddedSize,
            affine: [1, 0, 0, 0, -1, 0],
            pixelInterpretation: 'area'
          },
          mode: 'transport',
          maximumIterations: tileSize * tileSize,
          fractions: view('float32', count * 8),
          values: view('float32', count),
          validity: view('uint32', count),
          output: {
            values: view('float32', count),
            status: view('uint32', count),
            unresolvedCount: view('uint32', 1)
          }
        },
        {state: view('uint32', count), token: view('uint32', 1), completion: view('uint32', 1)}
      );
      for (const node of nodes) graph.add(node);
    }
  });
  const failures = getKernelAuditResultFailures(result);
  expect(failures, formatKernelAuditFindings(failures)).toEqual([]);
});
