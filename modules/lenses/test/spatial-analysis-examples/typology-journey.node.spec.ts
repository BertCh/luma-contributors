// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {convertGeoArrowVectorCellToGeoJSON} from '@loaders.gl/core/geoarrow';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it, vi} from 'vitest';
import {
  makeTypologyFixtureTable,
  makeTypologySquare,
  prepareTypologyJourney,
  TYPOLOGY_JOURNEY_FIXTURE,
  type TypologyIndicatorRow
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey-data';
import {
  materializeTypologyJourney,
  runTypologyJourney
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey.compute';
import scene from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey.scene';
import {
  TYPOLOGY_MISSING_COLOR,
  TYPOLOGY_UNRESOLVED_COLOR
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey.style';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {
  canonicalMembership,
  enumerateReferencePartitions,
  INTERLEAVED_ROOK_ROWS,
  INTERLEAVED_SPOPT_MEMBERSHIP,
  INTERLEAVED_SSD,
  referenceConnected,
  referenceStandardized,
  REFERENCE_INDICATORS,
  REFERENCE_NEIGHBORHOOD_IDS,
  REFERENCE_ROOK_ROWS,
  SPOPT_MEMBERSHIP
} from './typology-journey-reference';

const {neighborhoods, indicatorRows} = TYPOLOGY_JOURNEY_FIXTURE;

describe('typology journey input', () => {
  it('joins the shuffled inputs by ID and preserves the polygon with no match', () => {
    const {geometry, joined, offsets, neighbors} = prepareTypologyJourney();
    expect(joined.map(row => row.id)).toEqual(REFERENCE_NEIGHBORHOOD_IDS);
    expect(joined.map(row => row.indicators)).toEqual(REFERENCE_INDICATORS);
    expect(geometry.map(row => row.id)).toEqual([
      'Elm',
      'Cedar',
      'Grove',
      'Alder',
      'Forge',
      'Birch',
      'Dock'
    ]);
    expect(geometry.find(row => row.id === 'Grove')).toMatchObject({
      indicators: null,
      polygon: [
        [
          [0.001, 0.002],
          [0.002, 0.002],
          [0.002, 0.003],
          [0.001, 0.003],
          [0.001, 0.002]
        ]
      ]
    });
    expect([...offsets]).toEqual([0, 2, 5, 7, 9, 12, 14]);
    expect([...neighbors]).toEqual(REFERENCE_ROOK_ROWS.flat());
    const reversed = prepareTypologyJourney({
      neighborhoods: makeTypologyFixtureTable([...geometry].reverse()),
      indicatorRows: [...indicatorRows].reverse()
    });
    expect(reversed.joined.map(({id, indicators}) => ({id, indicators}))).toEqual(
      joined.map(({id, indicators}) => ({id, indicators}))
    );
    expect(reversed.offsets).toEqual(offsets);
    expect(reversed.neighbors).toEqual(neighbors);
    expect(reversed.geometry.map(row => row.id)).toEqual(geometry.map(row => row.id).reverse());
  });

  it('preserves an irregular GeoArrow polygon and its attributes on the map and in the result table', () => {
    const geometry = prepareTypologyJourney().geometry;
    const irregular = [
      [
        [0, 0.001],
        [0.001, 0.001],
        [0.001, 0.002],
        [0, 0.002],
        [-0.0004, 0.0015],
        [0, 0.001]
      ]
    ];
    const polygonTable = makeTypologyFixtureTable(
      geometry.map(row => (row.id === 'Alder' ? {...row, polygon: irregular} : row))
    );
    const prepared = prepareTypologyJourney({neighborhoods: polygonTable, indicatorRows});
    expect([...prepared.neighbors]).toEqual(REFERENCE_ROOK_ROWS.flat());
    const result = materializeTypologyJourney(
      prepared,
      Float32Array.from(referenceStandardized().flat()),
      {
        validCount: 6,
        validity: Uint32Array.of(1, 1, 1, 1, 1, 1),
        sourceRows: Uint32Array.of(0, 1, 2, 3, 4, 5),
        status: {complete: 1}
      },
      {
        labels: Uint32Array.of(0, 0, 0, 3, 3, 3),
        regionCount: 2,
        objective: 6,
        status: {complete: 1}
      }
    );
    expect(result.status.complete).toBe(1);
    expect(result.map[3]).toMatchObject({id: 'Alder', polygon: irregular, classIndex: 0});
    expect(result.table.getChild('id')?.toArray()).toEqual(polygonTable.getChild('id')?.toArray());
    expect(result.table.getChild('typologyClass')?.get(2)).toBeNull();
    expect(result.table.getChild('typologyClass')?.get(3)).toBe(0);
    expect(
      result.table.schema.fields
        .find(field => field.name === 'geometry')
        ?.metadata.get('ARROW:extension:name')
    ).toBe('geoarrow.polygon');
    const polygons = result.table.getChild('geometry');
    expect(polygons && convertGeoArrowVectorCellToGeoJSON(polygons, 3, 'geoarrow.polygon')).toEqual(
      {type: 'Polygon', coordinates: irregular}
    );
  });

  it('excludes a partial row from all columns and the induced graph', () => {
    const input = {
      neighborhoods,
      indicatorRows: indicatorRows.map(
        (row): TypologyIndicatorRow =>
          row.id === 'Birch' ? {...row, values: [70, 102, Infinity, 7]} : row
      )
    };
    const result = prepareTypologyJourney(input);
    expect(result.joined.map(row => row.id)).toEqual(['Alder', 'Cedar', 'Dock', 'Elm', 'Forge']);
    expect(result.geometry.find(row => row.id === 'Birch')?.indicators).toBeNull();
    expect([...result.offsets]).toEqual([0, 1, 2, 4, 6, 8]);
    expect([...result.neighbors]).toEqual([2, 4, 0, 3, 2, 4, 1, 3]);
  });

  it('preserves within-column differences below a raw float32 ULP and refuses out-of-range differences', () => {
    const input = {
      neighborhoods,
      indicatorRows: indicatorRows.map((row): TypologyIndicatorRow => {
        const index = REFERENCE_NEIGHBORHOOD_IDS.indexOf(row.id);
        const [, bus, shops, constant] = row.values;
        return index === -1 ? row : {...row, values: [1 + index * 1e-8, bus, shops, constant]};
      })
    };
    const prepared = prepareTypologyJourney(input);
    expect(prepared.joined.map(row => Math.fround(row.indicators[0]))).toEqual([1, 1, 1, 1, 1, 1]);
    expect([...prepared.columns[0]]).toEqual(
      Array.from({length: 6}, (_, index) => Math.fround(1 + index * 1e-8 - 1))
    );
    const outside = indicatorRows.map((row): TypologyIndicatorRow => {
      if (row.id === 'Alder') return {...row, values: [-3e38, 96, 27, 7]};
      if (row.id === 'Birch') return {...row, values: [3e38, 102, 30, 7]};
      return row;
    });
    expect(() => prepareTypologyJourney({neighborhoods, indicatorRows: outside})).toThrow(
      'typology-journey indicatorRows nonzero differences from the first matched row must fit normal float32'
    );
  });

  it('refuses out-of-bounds shapes, missing columns and an undersized complete-case population', () => {
    expect(() =>
      prepareTypologyJourney({neighborhoods: neighborhoods.slice(0, 3), indicatorRows})
    ).toThrow('typology-journey neighborhoods length must be an integer in [4, 16]');
    expect(() =>
      prepareTypologyJourney({neighborhoods: neighborhoods.select(['geometry']), indicatorRows})
    ).toThrow('typology-journey neighborhoods must supply a string id column');
    expect(() =>
      prepareTypologyJourney({neighborhoods: neighborhoods.select(['id']), indicatorRows})
    ).toThrow(
      'typology-journey neighborhoods geometry must be a native XY GeoArrow Polygon column'
    );
    expect(() =>
      prepareTypologyJourney({neighborhoods, indicatorRows: indicatorRows.slice(0, 3)})
    ).toThrow('typology-journey complete neighborhoods count must be an integer in [4, 16]');
    expect(() =>
      prepareTypologyJourney({
        neighborhoods,
        indicatorRows: [{id: 'Alder', values: [100] as unknown as TypologyIndicatorRow['values']}]
      })
    ).toThrow('typology-journey indicatorRows values must have exactly four indicators');
  });

  it('refuses ambiguous identities and unusable polygon rings', () => {
    expect(() =>
      prepareTypologyJourney({neighborhoods, indicatorRows: [...indicatorRows, indicatorRows[0]]})
    ).toThrow('typology-journey indicatorRows IDs must be nonempty and unique');
    const {geometry} = prepareTypologyJourney();
    expect(() =>
      prepareTypologyJourney({
        neighborhoods: makeTypologyFixtureTable([
          ...geometry,
          {id: 'Alder', polygon: makeTypologySquare(3, 0)}
        ]),
        indicatorRows
      })
    ).toThrow('typology-journey neighborhoods IDs must be nonempty and unique strings');
    expect(() =>
      prepareTypologyJourney({
        neighborhoods: makeTypologyFixtureTable([
          ...geometry,
          {
            id: 'Degenerate',
            polygon: [
              [
                [0, 0],
                [1, 1],
                [0, 0],
                [0, 0]
              ]
            ]
          }
        ]),
        indicatorRows
      })
    ).toThrow('typology-journey neighborhoods geometry must contain a nonempty polygon');
  });
});

it('has a hand-checkable constant column and a unique contiguous minimum-SSD partition', () => {
  const standard = referenceStandardized();
  expect(standard.map(row => row[3])).toEqual([0, 0, 0, 0, 0, 0]);
  expect(standard[0][0]).toBeCloseTo(5 / Math.sqrt(18), 12);
  expect(standard[4][1]).toBeCloseTo(-6 / Math.sqrt(18), 12);
  const [best, next] = enumerateReferencePartitions();
  expect(canonicalMembership(best.membership)).toEqual(canonicalMembership(SPOPT_MEMBERSHIP));
  expect(best.objective).toBeCloseTo(6, 12);
  expect(next.objective).toBeGreaterThan(best.objective);
});

it('forces a different cut when the attribute groups alternate along the spanning path', () => {
  const [unrestricted] = enumerateReferencePartitions(null);
  expect(canonicalMembership(unrestricted.membership)).toEqual(SPOPT_MEMBERSHIP);
  expect(unrestricted.objective).toBeCloseTo(6, 12);
  for (const group of unrestricted.membership) {
    expect(
      referenceConnected(
        group.map(id => REFERENCE_NEIGHBORHOOD_IDS.indexOf(id)),
        INTERLEAVED_ROOK_ROWS
      )
    ).toBe(false);
  }
  // On a path, the only spanning tree is the graph itself and every connected bipartition cuts one edge.
  const [treeCut, next] = enumerateReferencePartitions(INTERLEAVED_ROOK_ROWS);
  expect(canonicalMembership(treeCut.membership)).toEqual(INTERLEAVED_SPOPT_MEMBERSHIP);
  expect(treeCut.objective).toBeCloseTo(INTERLEAVED_SSD, 12);
  expect(next.objective).toBeGreaterThan(treeCut.objective);
});

it('declares readout-only story steps and keys both map states', () => {
  expect(scene.story).toHaveLength(4);
  for (const step of scene.story) expect(step.controls).toEqual([]);
  const [complete] = scene.legends({}, {complete: true});
  expect(complete).toMatchObject({
    kind: 'categories',
    entries: [{label: 'Class 1'}, {label: 'Class 2'}, {label: 'Missing indicators'}]
  });
  const [incomplete] = scene.legends({}, {complete: false});
  expect(incomplete).toMatchObject({
    kind: 'categories',
    entries: [
      {label: 'Matched, class unavailable', color: TYPOLOGY_UNRESOLVED_COLOR},
      {label: 'Missing indicators', color: TYPOLOGY_MISSING_COLOR}
    ]
  });
  expect(scene.story.find(step => step.id === 'regions')?.textAlternative).toContain('dark gray');
});

it('keeps readback resources alive until a held sibling settles after the first failure', async () => {
  const device = createNullWebGPUDevice();
  const failure = new Error('Injected typology readback failure');
  const events: string[] = [];
  let markSiblingStarted!: () => void;
  const siblingStarted = new Promise<void>(resolve => {
    markSiblingStarted = resolve;
  });
  let releaseSibling!: () => void;
  const siblingGate = new Promise<void>(resolve => {
    releaseSibling = resolve;
  });
  // NullDevice can exercise buffer readback and disposal without compiling GPU pipelines.
  const compilation = vi.spyOn(GPUCommandGraph.prototype, 'compileAsync').mockResolvedValueOnce({
    id: 'typology-journey',
    encode: vi.fn(),
    destroy: vi.fn()
  } as unknown as CompiledGPUCommandGraph);
  const createBuffer = device.createBuffer.bind(device);
  const allocation = vi.spyOn(device, 'createBuffer').mockImplementation(props => {
    const buffer = createBuffer(props);
    if (buffer.id === 'typology-journey-standardized-rows') {
      vi.spyOn(buffer, 'mapAndReadAsync').mockRejectedValueOnce(failure);
    }
    if (buffer.id === 'typology-journey-covariance') {
      const destroy = buffer.destroy.bind(buffer);
      vi.spyOn(buffer, 'destroy').mockImplementation(() => {
        events.push('sibling buffer disposed');
        destroy();
      });
      const mapAndRead = buffer.mapAndReadAsync.bind(buffer);
      vi.spyOn(buffer, 'mapAndReadAsync').mockImplementationOnce(async (decode, offset, length) => {
        markSiblingStarted();
        const result = await mapAndRead(decode, offset, length);
        await siblingGate;
        events.push('sibling read settled');
        return result;
      });
    }
    return buffer;
  });
  const outcome = runTypologyJourney(device).then(
    () => undefined,
    (error: unknown) => {
      events.push('failure reported');
      return error;
    }
  );
  try {
    expect(await Promise.race([siblingStarted.then(() => 'sibling started'), outcome])).toBe(
      'sibling started'
    );
    // Drain the already-rejected read's microtasks while keeping the sibling blocked.
    await new Promise<void>(resolve => {
      setTimeout(resolve, 0);
    });
    expect(events).toEqual([]);
    releaseSibling();
    expect(await outcome).toBe(failure);
    expect(events).toEqual(['sibling read settled', 'sibling buffer disposed', 'failure reported']);
  } finally {
    releaseSibling();
    await outcome;
    allocation.mockRestore();
    compilation.mockRestore();
    device.destroy();
  }
});
