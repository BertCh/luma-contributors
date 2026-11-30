// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {expect, it} from 'vitest';
import {GPUCellMeasures} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-cell-measures';
import {quadbinTileToCell} from '../cell-aggregation/cell-aggregation-oracle';
import {GPUCellMeasuresOperation} from '../../../src/gpu-spatial-analysis/cell-indexing/gpu-cell-measures-operation';
import {createOutputOracleFixture} from '../cell-topology/output-oracle-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {H3_MEASURES_FIXTURES} from './h3-measures-fixtures';

for (const optional of ['perimeters', 'edgeLengths', 'pentagons', undefined] as const) {
  for (const includeAreas of optional ? [false, true] : [true]) {
    it(`writes Python H3 measures through operation lowering with ${optional ?? 'no extra port'}, areas ${includeAreas}`, async () => {
      const device = await getWebGPUTestDevice();
      requireTestDevice(device);
      const fixture = createOutputOracleFixture(device);
      // Python h3 4.5.0 fixture provenance is recorded in h3-measures-fixtures.ts.
      // A low-resolution hexagon, a distorted pentagon and a seven-edge face crossing
      // discriminate edge order, stride padding, perimeter truncation and pentagon flags.
      const references = ['8097fffffffffff', '81083ffffffffff', '81af7ffffffffff'].map(
        key => H3_MEASURES_FIXTURES.find(row => row[0] === key)!
      );
      const keys = references.map(row => BigInt(`0x${row[0]}`));
      const cells = fixture.input(
        'cells',
        'uint32x2',
        Uint32Array.from(keys.flatMap(key => [Number(key & 0xffffffffn), Number(key >> 32n)]))
      );
      const areas = includeAreas ? fixture.output('areas', 'float32', 3) : undefined;
      const selected = optional
        ? fixture.output(
            'selected',
            optional === 'pentagons' ? 'uint32' : 'float32',
            optional === 'edgeLengths' ? 30 : 3
          )
        : undefined;
      const operation = new GPUCellMeasuresOperation({
        family: 'h3',
        cells: 'cells',
        rowCount: 3,
        units: 'kilometers',
        maximumEdgeCount: 10,
        output: {
          ...(optional === 'perimeters'
            ? {perimeters: 'selected'}
            : optional === 'edgeLengths'
              ? {edgeLengths: 'selected'}
              : optional === 'pentagons'
                ? {pentagons: 'selected'}
                : {areas: 'areas'}),
          ...(includeAreas ? {areas: 'areas'} : {})
        }
      });
      // Use the operation's public deferred construction with poisoned caller-owned outputs;
      // the existing operation matrix additionally exercises GPUGraph's mixed executor.
      const views = {cells, areas, ...(optional ? {[optional]: selected} : {})};
      fixture.graph.add(
        operation.createContributor(port => views[port as keyof typeof views] as never)
      );
      const compiled = fixture.graph.compile();
      try {
        const actual = await fixture.submitTwice(compiled, async () => ({
          areas: areas ? await fixture.readRows([areas]) : [],
          selected: selected ? await fixture.readRows([selected]) : []
        }));
        const expected =
          optional === 'perimeters'
            ? references.map(row => row[2])
            : optional === 'pentagons'
              ? references.map(row => row[5])
              : optional === 'edgeLengths'
                ? references.flatMap(row => [...row[6], ...Array(10 - row[3]).fill(0)])
                : [];
        for (const [values, literals] of [
          [actual.areas, references.map(row => row[1])],
          [actual.selected, expected]
        ]) {
          values.forEach((value, index) => {
            // f32 boundary projections at resolution 1: 2e-4 relative covers their
            // documented fallback error, far below a missing edge or wrong normalization.
            expect(Number.isFinite(value)).toBe(true);
            if (literals[index] === 0 || (optional === 'pentagons' && values === actual.selected))
              expect(value).toBe(literals[index]);
            else expect(Math.abs(value / literals[index] - 1)).toBeLessThan(2e-4);
          });
        }
      } finally {
        compiled.destroy();
        fixture.destroy();
      }
    });
  }
}

it.each([
  's2',
  'quadbin'
] as const)('%s count and pentagon outputs overwrite prefilled subviews', async family => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const validKey = family === 's2' ? 1n << 60n : quadbinTileToCell(2, 2, 26);
  for (const precision of ['float32', 'double-single'] as const) {
    for (const selection of ['counts', 'pentagons', 'both', 'metric'] as const) {
      const fixture = createOutputOracleFixture(device);
      const cells = fixture.input(
        'cells',
        'uint32x2',
        Uint32Array.of(Number(validKey & 0xffffffffn), Number(validKey >> 32n), 0, 0)
      );
      const edgeCounts =
        selection !== 'pentagons' ? fixture.output('counts', 'uint32', 2) : undefined;
      const pentagons =
        selection !== 'counts' ? fixture.output('pentagons', 'uint32', 2) : undefined;
      const areas = selection === 'metric' ? fixture.output('areas', 'float32', 2) : undefined;
      fixture.graph.add(
        new GPUCellMeasures({
          family,
          precision,
          cells,
          output: edgeCounts ? {edgeCounts, pentagons, areas} : {pentagons: pentagons!}
        })
      );
      const compiled = fixture.graph.compile();
      try {
        const result = await fixture.submitTwice(compiled, async () => ({
          counts: edgeCounts ? await fixture.read(edgeCounts) : undefined,
          pentagons: pentagons ? await fixture.read(pentagons) : undefined,
          areas: areas ? await fixture.read(areas) : undefined
        }));
        if (edgeCounts) expect(result.counts).toEqual([4, 0]);
        if (pentagons) expect(result.pentagons).toEqual([0, 0]);
        if (areas) {
          expect(result.areas?.[0]).toBeGreaterThan(0);
          expect(result.areas?.[1]).toBe(0);
        }
      } finally {
        compiled.destroy();
        fixture.destroy();
      }
    }
  }
});

it('H3 count-only outputs retain distortion counts beyond the edge stride', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = createOutputOracleFixture(device);
  const key = 0x81083ffffffffffn; // Distorted Class III pentagon, ten boundary vertices.
  const cells = fixture.input(
    'cells',
    'uint32x2',
    Uint32Array.of(Number(key & 0xffffffffn), Number(key >> 32n), 0, 0)
  );
  const counts = fixture.output('counts', 'uint32', 2);
  fixture.graph.add(
    new GPUCellMeasures({
      family: 'h3',
      maximumEdgeCount: 6,
      cells,
      output: {edgeCounts: counts}
    })
  );
  const compiled = fixture.graph.compile();
  try {
    expect(await fixture.submitTwice(compiled, () => fixture.read(counts))).toEqual([10, 0]);
  } finally {
    compiled.destroy();
    fixture.destroy();
  }
});
