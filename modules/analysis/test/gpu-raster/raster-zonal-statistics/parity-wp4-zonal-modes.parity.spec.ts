// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {it} from 'vitest';
import {
  GPURasterZonalStatistics,
  type GPURasterZonalStatisticsProps
} from '../../../src/raster-analysis/raster-zonal-statistics/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {zonalCases, decodePackedNumbers} from '../../oracles/parity-wp4-round3-fixtures';
import {ParityRasterGraph} from '../../oracles/parity-wp4-round3-graph';
import {compareRasterParity} from '../../oracles/parity-wp4-compare';
import {readFloat32, readUint32, submitGraph} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {ZONAL_PARITY_FIXTURE_COLUMNS} from './raster-zonal-statistics-oracle';

for (const scene of zonalCases) {
  for (const sumOrder of ['sorted', 'atomic'] as const) {
    for (const outputNames of [
      ['cellCount'],
      ['validCount', 'sum'],
      ['cellCount', 'validCount', 'sum', 'maximum'],
      ['cellCount', 'validCount', 'sum', 'mean', 'minimum', 'maximum']
    ] as const) {
      it(`GPURasterZonalStatistics SciPy parity: ${scene.name}/${sumOrder}/${outputNames.join(',')}`, async () => {
        const device = await getWebGPUTestDevice();
        requireTestDevice(device);
        const [zones, values, validity] = await Promise.all([
          decodePackedNumbers(scene.zones),
          decodePackedNumbers(scene.values),
          decodePackedNumbers(scene.validity)
        ]);
        const fixture = new ParityRasterGraph(device, scene.name);
        const {graph} = fixture;
        const outputs = {
          cellCount: fixture.output('cell-counts', 'uint32', scene.zoneCapacity),
          validCount: fixture.output('value-counts', 'uint32', scene.zoneCapacity),
          sum: fixture.output('sums', 'float32', scene.zoneCapacity),
          mean: fixture.output('means', 'float32', scene.zoneCapacity),
          minimum: fixture.output('minimums', 'float32', scene.zoneCapacity),
          maximum: fixture.output('maximums', 'float32', scene.zoneCapacity),
          weightSum: fixture.output('weight-sums', 'float32', scene.zoneCapacity),
          sampleVariance: fixture.output('variances', 'float32', scene.zoneCapacity),
          standardDeviation: fixture.output('standard-deviations', 'float32', scene.zoneCapacity)
        };
        const overflow = fixture.output('overflow', 'uint32', 1);
        const selectedColumns = Object.fromEntries(
          outputNames.map(name => [name, outputs[name].view])
        );
        const selectedOutput: GPURasterZonalStatisticsProps['output'] =
          outputNames[0] === 'cellCount'
            ? {...selectedColumns, cellCount: outputs.cellCount.view}
            : {...selectedColumns, validCount: outputs.validCount.view};
        graph.add(
          new GPURasterZonalStatistics({
            grid: makeGPURasterMetadata({width: scene.width, height: scene.height}),
            zones: fixture.input('zones', 'uint32', new Uint32Array(zones)),
            values: {
              id: 'values',
              format: 'float32',
              storage: {
                kind: 'buffer',
                values: fixture.input('values', 'float32', new Float32Array(values))
              },
              validity: fixture.input('validity', 'uint32', new Uint32Array(validity)),
              scale: scene.scale,
              offset: scene.offset,
              noDataValue: scene.noDataValue
            },
            zoneCapacity: scene.zoneCapacity,
            ignoredZone: scene.ignoredZone,
            sumOrder,
            output: {
              ...selectedOutput,
              status: {overflow: overflow.view}
            }
          })
        );
        const compiled = graph.compile();
        const compare = (
          metric: string,
          actual: ArrayLike<number>,
          expected: ArrayLike<number>,
          profile: 'E' | 'S'
        ) =>
          compareRasterParity(
            'GPURasterZonalStatistics',
            `${scene.name}/${sumOrder}/${outputNames.join(',')}`,
            scene.reference,
            metric,
            actual,
            expected,
            profile
          );
        try {
          submitGraph(device, compiled, undefined);
          for (const name of ['cellCount', 'validCount'] as const) {
            if (!outputNames.some(selected => selected === name)) continue;
            compare(
              name,
              await readUint32(outputs[name].buffer, scene.zoneCapacity),
              scene.expected[ZONAL_PARITY_FIXTURE_COLUMNS[name]],
              'E'
            );
          }
          for (const name of [
            'sum',
            'mean',
            'minimum',
            'maximum',
            'weightSum',
            'sampleVariance',
            'standardDeviation'
          ] as const) {
            if (!outputNames.some(selected => selected === name)) continue;
            compare(
              name,
              await readFloat32(outputs[name].buffer, scene.zoneCapacity),
              // JSON null and string values were decoded at the fixture boundary.
              scene.expected[ZONAL_PARITY_FIXTURE_COLUMNS[name]],
              'S'
            );
          }
          compare('overflow', await readUint32(overflow.buffer, 1), [scene.overflow], 'E');
        } finally {
          compiled.destroy();
          fixture.destroy();
        }
      });
    }
  }
}
