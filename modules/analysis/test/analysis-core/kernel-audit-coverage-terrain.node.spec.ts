// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {GPUTerrainDepressionFillPage} from '../../src/gpu-terrain/paged-depression-fill/gpu-terrain-depression-fill-page';
import {TERRAIN_DEPRESSION_MAXIMUM_TILE_SIZE} from '../../src/gpu-terrain/paged-depression-fill/terrain-paged-depression-fill';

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
