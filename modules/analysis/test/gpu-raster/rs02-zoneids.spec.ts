// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {importGraphBuffer} from '../../src/analysis-core/kernels/gpu-contributor-utils';
import {encodeRasterFractionalZoneIds} from '../../src/raster-analysis/fractional-categorical-statistics/index';
import {GPURasterFractionalCategoricalStatistics} from '../../src/raster-analysis/gpu-raster-fractional-categorical-statistics';
import {getGPURasterFractionalCoverageParameterValues} from '../../src/raster-analysis/gpu-raster-fractional-coverage';
import {
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../utils/require-test-device';
import {
  ACTIVE_COUNT,
  CATEGORY_CAPACITY,
  CELL_AREA,
  CELL_CATEGORIES,
  CELL_IDS,
  CELL_VALIDITY,
  FRACTIONS,
  MISSING_ZONE_ID,
  referenceFractionalZoneStatistics,
  ZONE_DICTIONARY,
  ZONE_IDS
} from './rs02-zoneids-reference';

it.each([
  'tiled',
  'exact'
] as const)('maps sparse and string-derived zones in %s mode and resets on replay', async mode => {
  const testDevice = await getWebGPUTestDevice();
  requireTestDevice(testDevice);
  const device = testDevice;
  const graph = new GPUCommandGraph(device);
  const buffers: ReturnType<typeof createOutputBuffer>[] = [];
  const guard = 1234;
  const prefixWords = 3;
  const suffixWords = 2;
  function allocate<Format extends 'uint32' | 'float32'>(
    id: string,
    format: Format,
    values: readonly number[],
    spareRows = 0
  ) {
    const length = values.length + spareRows;
    const buffer = createOutputBuffer(device, length + prefixWords + suffixWords);
    buffers.push(buffer);
    const backing =
      format === 'uint32'
        ? new Uint32Array(length + prefixWords + suffixWords)
        : new Float32Array(length + prefixWords + suffixWords);
    backing.fill(guard);
    backing.set(values, prefixWords);
    buffer.write(backing);
    const base = importGraphBuffer(graph, id, buffer, format);
    const byteOffset = prefixWords * Uint32Array.BYTES_PER_ELEMENT;
    const view = graph.createDataView(base.buffer, {format, byteOffset, length});
    return {
      format,
      view,
      write(next: readonly number[]) {
        expect(next).toHaveLength(values.length);
        buffer.write(
          format === 'uint32' ? Uint32Array.from(next) : Float32Array.from(next),
          byteOffset
        );
      },
      async read() {
        const contents = await (format === 'uint32' ? readUint32(buffer) : readFloat32(buffer));
        expect(contents.slice(0, prefixWords)).toEqual(Array(prefixWords).fill(guard));
        expect(contents.slice(prefixWords + values.length)).toEqual(
          Array(spareRows + suffixWords).fill(guard)
        );
        return contents.slice(prefixWords, prefixWords + values.length);
      }
    };
  }

  let compiled: ReturnType<typeof graph.compile> | undefined;
  try {
    // Eighteen entries exercise the binary portion of the upstream lower bound (cutoff 16).
    const unusedZones =
      mode === 'tiled' ? Array.from({length: 14}, (_, index) => 100 + index * 10) : [];
    const addUnusedZones = (sourceDictionary: readonly number[]) => [
      sourceDictionary[0],
      ...unusedZones,
      ...sourceDictionary.slice(1)
    ];
    const initialDictionary = addUnusedZones(ZONE_DICTIONARY);
    const zoneCount = initialDictionary.length;
    const validZones = Array<number>(zoneCount).fill(1);
    const grid = {
      width: 4,
      height: 1,
      affine: [CELL_AREA, 0, 0, 0, -1, 1] as const,
      pixelInterpretation: 'area' as const
    };
    const dictionary = allocate('dictionary', 'uint32', initialDictionary);
    const zoneIds = allocate('zone-ids', 'uint32', ZONE_IDS);
    const zoneValidity = allocate('zone-validity', 'uint32', validZones);
    const count = allocate('count', 'uint32', [ACTIVE_COUNT]);
    const requiredCount = allocate('required-count', 'uint32', [ACTIVE_COUNT]);
    const overflow = allocate('overflow', 'uint32', [0]);
    const complete = allocate('complete', 'uint32', [1]);
    const categoryRows = Array<number>(zoneCount * CATEGORY_CAPACITY).fill(guard);
    const zoneRows = Array<number>(zoneCount).fill(guard);
    const destinations = {
      coverageSums: allocate('coverage-sums', 'float32', categoryRows, 1),
      classAreas: allocate('class-areas', 'float32', categoryRows, 1),
      proportions: allocate('proportions', 'float32', categoryRows, 1),
      coveredArea: allocate('covered-area', 'float32', zoneRows, 1),
      validArea: allocate('valid-area', 'float32', zoneRows, 1),
      missingArea: allocate('missing-area', 'float32', zoneRows, 1),
      majority: allocate('majority', 'uint32', zoneRows, 1),
      minority: allocate('minority', 'uint32', zoneRows, 1),
      validity: allocate('validity', 'uint32', zoneRows, 1),
      sourceZoneIds: allocate('source-zone-ids', 'uint32', zoneRows, 1),
      denseZoneRows: allocate('dense-zone-rows', 'uint32', zoneRows, 1),
      invalidCount: allocate('invalid-count', 'uint32', [guard])
    };
    const parameters = allocate('parameters', 'float32', [
      ...getGPURasterFractionalCoverageParameterValues(grid)
    ]);
    graph.add(
      new GPURasterFractionalCategoricalStatistics({
        grid,
        parameters: parameters.view,
        input: {
          id: 'categories',
          format: 'uint32',
          storage: {kind: 'buffer', values: allocate('categories', 'uint32', CELL_CATEGORIES).view},
          validity: allocate('mask', 'uint32', CELL_VALIDITY).view
        },
        zoneCount,
        categoryCapacity: CATEGORY_CAPACITY,
        zoneDictionary: dictionary.view,
        mode,
        tupleTileSize: mode === 'tiled' ? 3 : undefined,
        coverage: {
          zoneIds: zoneIds.view,
          cellIds: allocate('cells', 'uint32', CELL_IDS).view,
          fractions: allocate('fractions', 'float32', FRACTIONS).view,
          zoneValidity: zoneValidity.view,
          status: {
            count: count.view,
            requiredCount: requiredCount.view,
            overflow: overflow.view,
            complete: complete.view
          }
        },
        output: {
          coverageSums: destinations.coverageSums.view,
          classAreas: destinations.classAreas.view,
          proportions: destinations.proportions.view,
          coveredArea: destinations.coveredArea.view,
          validArea: destinations.validArea.view,
          missingArea: destinations.missingArea.view,
          majority: destinations.majority.view,
          minority: destinations.minority.view,
          validity: destinations.validity.view,
          sourceZoneIds: destinations.sourceZoneIds.view,
          denseZoneRows: destinations.denseZoneRows.view,
          status: {invalidCount: destinations.invalidCount.view}
        }
      })
    );
    const execution = graph.compile();
    compiled = execution;

    async function submitAndCheck(reference: ReturnType<typeof referenceFractionalZoneStatistics>) {
      submitGraph(device, execution, undefined);
      for (const name of Object.keys(destinations) as (keyof typeof destinations)[]) {
        const actual = await destinations[name].read();
        // The fixture uses exact binary fractions, including all nonempty area proportions.
        expect(actual, name).toEqual(reference[name]);
      }
    }

    async function checkFrame(
      sourceDictionary: readonly number[],
      sourceZoneIds: readonly number[],
      liveCount: number,
      validGeometry = validZones,
      overflowed = false
    ) {
      dictionary.write(sourceDictionary);
      zoneIds.write(sourceZoneIds);
      zoneValidity.write(validGeometry);
      count.write([liveCount]);
      requiredCount.write([liveCount + Number(overflowed)]);
      overflow.write([Number(overflowed)]);
      await submitAndCheck(
        referenceFractionalZoneStatistics(
          sourceDictionary,
          sourceZoneIds,
          liveCount,
          validGeometry,
          !overflowed
        )
      );
    }

    await checkFrame(initialDictionary, ZONE_IDS, ACTIVE_COUNT);
    // Tuple 9 is the only live tuple in the short final tile. Its east class-0 area is 0.25 * 2.
    const eastClassRow = (zoneCount - 2) * CATEGORY_CAPACITY;
    expect((await destinations.classAreas.read())[eastClassRow]).toBe(0.5);

    complete.write([0]);
    await submitAndCheck(
      referenceFractionalZoneStatistics(
        initialDictionary,
        ZONE_IDS,
        ACTIVE_COUNT,
        validZones,
        false
      )
    );
    complete.write([1]);
    await submitAndCheck(
      referenceFractionalZoneStatistics(initialDictionary, ZONE_IDS, ACTIVE_COUNT, validZones)
    );

    const unknown = [...ZONE_IDS];
    unknown[0] = 3;
    unknown[4] = 8;
    unknown[7] = MISSING_ZONE_ID;
    await checkFrame(initialDictionary, unknown, ACTIVE_COUNT);
    await checkFrame(
      addUnusedZones([7, 4000000001, 4000000000, 0xfffffffe]),
      ZONE_IDS,
      ACTIVE_COUNT
    );
    await checkFrame(addUnusedZones([7, 4000000000, 4000000000, MISSING_ZONE_ID]), ZONE_IDS, 0);

    // Re-establish the original mapping before replaying with the ranks of north and west swapped.
    await checkFrame(initialDictionary, ZONE_IDS, ACTIVE_COUNT);
    const labels = [
      'north',
      'west',
      'east',
      'north',
      'south',
      'east',
      'west',
      'south',
      'south',
      'east',
      ''
    ];
    const encoded = encodeRasterFractionalZoneIds(
      labels,
      new Map([
        ['east', 2147483649],
        ['south', 0xfffffffe],
        ['west', 2147483648],
        ['north', 2]
      ])
    );
    const stringDictionary = addUnusedZones([...encoded.zoneDictionary]);
    const stringZoneIds = [...encoded.zoneIds];
    const formerNorthClassRow = (zoneCount - 3) * CATEGORY_CAPACITY;
    const beforeSwap = await destinations.classAreas.read();
    await checkFrame(stringDictionary, stringZoneIds, ACTIVE_COUNT);
    const afterSwap = await destinations.classAreas.read();
    expect(beforeSwap.slice(0, 2)).toEqual([1.5, 0.5]);
    expect(beforeSwap.slice(formerNorthClassRow, formerNorthClassRow + 2)).toEqual([1, 1]);
    expect(afterSwap.slice(0, 2)).toEqual([1, 1]);
    expect(afterSwap.slice(formerNorthClassRow, formerNorthClassRow + 2)).toEqual([1.5, 0.5]);

    const failedNorthGeometry = [...validZones];
    failedNorthGeometry[0] = 0;
    await checkFrame(stringDictionary, stringZoneIds, 5, failedNorthGeometry);
    await checkFrame(initialDictionary, ZONE_IDS, ACTIVE_COUNT, validZones, true);
    await checkFrame(initialDictionary, ZONE_IDS, 0);
  } finally {
    compiled?.destroy();
    for (const buffer of buffers) buffer.destroy();
  }
});
