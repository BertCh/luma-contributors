// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {readPackedBuffer} from '@luma-contributors/analysis/analysis-core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  createGraphBufferImporter,
  submitGraph
} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/graph-buffers';
import {SpatialAnalysisResources} from '../../../../examples/deck/spatial-analysis-showcase/src/engine/resources';
import {
  makeTypologyFixtureTable,
  makeTypologySquare,
  prepareTypologyJourney,
  TYPOLOGY_JOURNEY_FIXTURE,
  type TypologyIndicatorRow
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey-data';
import {runTypologyJourney} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey.compute';
import {
  declareTypologyJourney,
  type TypologyJourneyGraphProps
} from '../../../../examples/deck/spatial-analysis-showcase/src/scenes/typology-journey/typology-journey-graph';
import {requireTestDevice} from '../../../analysis/src/testing/require-test-device';
import {
  canonicalMembership,
  enumerateReferencePartitions,
  INTERLEAVED_PATH,
  INTERLEAVED_ROOK_ROWS,
  INTERLEAVED_SPOPT_MEMBERSHIP,
  INTERLEAVED_SSD,
  referenceConnected,
  referenceNearConstantZScores,
  referenceScores,
  referenceStandardized,
  REFERENCE_EIGENVALUES,
  REFERENCE_EXPLAINED_VARIANCE,
  REFERENCE_NEIGHBORHOOD_IDS,
  REFERENCE_PROJECTOR,
  SPOPT_MEMBERSHIP
} from './typology-journey-reference';

function expectFloatArray(
  actual: ArrayLike<number>,
  expected: readonly number[],
  tolerance: number
) {
  expect(actual.length).toBe(expected.length);
  expected.forEach((value, index) => {
    // An unexpected NaN or infinity also fails this absolute error bound.
    expect(Math.abs(actual[index] - value)).toBeLessThan(tolerance);
  });
}

it('matches complete-case standardization, the PCA subspace and the spatial partition', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTypologyJourney(device);
  const {pca, regionalization} = result;
  expect(result.joinedIds).toEqual(REFERENCE_NEIGHBORHOOD_IDS);
  expect(result.status.complete).toBe(1);
  expect(pca.status).toMatchObject({
    validity: 1,
    complete: 1,
    converged: 1,
    iterationLimitReached: 0
  });
  expect(pca.validCount).toBe(6);
  expect([...pca.validity]).toEqual([1, 1, 1, 1, 1, 1]);
  expect([...pca.sourceRows]).toEqual([0, 1, 2, 3, 4, 5]);
  expectFloatArray(result.standardized, referenceStandardized().flat(), 3e-5);
  expectFloatArray(pca.eigenvalues, REFERENCE_EIGENVALUES, 3e-5);
  expectFloatArray(pca.explainedVarianceRatio, REFERENCE_EXPLAINED_VARIANCE, 3e-5);
  expectFloatArray(pca.mean, [0, 0, 0, 0], 3e-5);
  expectFloatArray(
    pca.covariance,
    [6 / 5, 14 / 15, 0, 0, 14 / 15, 6 / 5, 0, 0, 0, 0, 6 / 5, 0, 0, 0, 0, 0],
    3e-5
  );

  // Compare V^T V for component-major loadings. Flipping a component sign preserves the projector.
  const projector = Array.from({length: 16}, (_, index) => {
    const row = Math.floor(index / 4);
    const column = index % 4;
    return (
      pca.loadings[row] * pca.loadings[column] + pca.loadings[4 + row] * pca.loadings[4 + column]
    );
  });
  expectFloatArray(projector, REFERENCE_PROJECTOR, 3e-5);

  // The score Gram matrix checks the actual projection and row order without choosing signs.
  const scores = referenceScores();
  const expectedGram = scores.flatMap(left =>
    scores.map(right => left[0] * right[0] + left[1] * right[1])
  );
  const gram = expectedGram.map((_, index) => {
    const row = 2 * Math.floor(index / 6);
    const column = 2 * (index % 6);
    return pca.scores[row] * pca.scores[column] + pca.scores[row + 1] * pca.scores[column + 1];
  });
  expectFloatArray(gram, expectedGram, 1e-4);
  // Anchor the ordered score columns to their own loading and mean, even if a sign flips.
  const scoresFromLoadings = REFERENCE_NEIGHBORHOOD_IDS.flatMap((_, row) =>
    [0, 1].map(component =>
      [0, 1, 2, 3].reduce(
        (sum, column) =>
          sum +
          (result.standardized[row * 4 + column] - pca.mean[column]) *
            pca.loadings[component * 4 + column],
        0
      )
    )
  );
  expectFloatArray(pca.scores, scoresFromLoadings, 1e-4);
  const scoreCovariance = [0, 1].flatMap(left =>
    [0, 1].map(
      right =>
        REFERENCE_NEIGHBORHOOD_IDS.reduce(
          (sum, _, row) => sum + pca.scores[row * 2 + left] * pca.scores[row * 2 + right],
          0
        ) / 5
    )
  );
  expectFloatArray(scoreCovariance, [pca.eigenvalues[0], 0, 0, pca.eigenvalues[1]], 1e-4);

  expect(regionalization.status).toEqual({
    complete: 1,
    inputIncomplete: 0,
    invalidCount: 0,
    unresolvedCount: 0
  });
  expect(regionalization.regionCount).toBe(2);
  // Pre-projection regionalization has the same membership here, but the SSD is 22/3 instead of 6.
  expect(Math.abs(regionalization.objective - 6)).toBeLessThan(1e-4);
  expect(canonicalMembership(result.classProfiles.map(profile => profile.neighborhoodIds))).toEqual(
    canonicalMembership(SPOPT_MEMBERSHIP)
  );
  expect(result.classProfiles.map(profile => profile.count)).toEqual([3, 3]);
  expect(result.classProfiles.map(profile => profile.mean)).toEqual([
    [90, 98, 30, 7],
    [10, 82, 30, 7]
  ]);
  expectFloatArray(
    result.classProfiles.flatMap(profile => profile.standardizedMean),
    [4 / Math.sqrt(18), 4 / Math.sqrt(18), 0, 0, -4 / Math.sqrt(18), -4 / Math.sqrt(18), 0, 0],
    3e-5
  );
  expect(result.map.map(({id, classIndex}) => [id, classIndex])).toEqual([
    ['Elm', 1],
    ['Cedar', 0],
    ['Grove', null],
    ['Alder', 0],
    ['Forge', 1],
    ['Birch', 0],
    ['Dock', 1]
  ]);
  expect(result.map.find(neighborhood => neighborhood.id === 'Grove')?.indicators).toBeNull();
  expect(
    Array.from({length: 7}, (_, row) => result.table.getChild('typologyClass')?.get(row))
  ).toEqual([1, 0, null, 0, 1, 0, 1]);
}, 120_000);

it('keeps the variation of a near-constant binary64 indicator through upload', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const {neighborhoods, indicatorRows} = TYPOLOGY_JOURNEY_FIXTURE;
  const result = await runTypologyJourney(device, {
    input: {
      neighborhoods,
      indicatorRows: indicatorRows.map((row): TypologyIndicatorRow => {
        const index = REFERENCE_NEIGHBORHOOD_IDS.indexOf(row.id);
        const [, bus, shops, constant] = row.values;
        return index === -1 ? row : {...row, values: [1 + index * 1e-8, bus, shops, constant]};
      })
    }
  });
  expect(result.pca.validCount).toBe(6);
  const firstColumn = result.joinedIds.map((_, row) => result.standardized[row * 4]);
  expectFloatArray(firstColumn, referenceNearConstantZScores(), 3e-5);
}, 120_000);

it('matches the spopt tree cut when the unconstrained groups are disconnected', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTypologyJourney(device, {
    input: {
      neighborhoods: makeTypologyFixtureTable(
        INTERLEAVED_PATH.map((id, column) => ({id, polygon: makeTypologySquare(column, 0)}))
      ),
      indicatorRows: TYPOLOGY_JOURNEY_FIXTURE.indicatorRows
    }
  });
  const [unrestricted] = enumerateReferencePartitions(null);
  for (const group of unrestricted.membership) {
    expect(
      referenceConnected(
        group.map(id => REFERENCE_NEIGHBORHOOD_IDS.indexOf(id)),
        INTERLEAVED_ROOK_ROWS
      )
    ).toBe(false);
  }
  expect(result.status.complete).toBe(1);
  expect(canonicalMembership(result.classProfiles.map(profile => profile.neighborhoodIds))).toEqual(
    INTERLEAVED_SPOPT_MEMBERSHIP
  );
  expect(Math.abs(result.regionalization.objective - INTERLEAVED_SSD)).toBeLessThan(2e-4);
  expect(result.regionalization.objective).toBeGreaterThan(unrestricted.objective);
}, 120_000);

it('keeps the raw REDCAP result when a finite PCA iterate is uncertified', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTypologyJourney(device, {maximumIterations: 0});
  expect(result.pca.status).toMatchObject({validity: 1, complete: 0, iterationLimitReached: 1});
  expect(result.pca.scores.every(Number.isFinite)).toBe(true);
  expect(result.regionalization.status.complete).toBe(1);
  expect(result.regionalization.regionCount).toBe(2);
  expect(Number.isFinite(result.regionalization.objective)).toBe(true);
  expect(new Set(result.regionalization.labels).size).toBe(2);
  expect(result.regionalization.labels.every(label => label < 6)).toBe(true);
  expect(result.status.complete).toBe(0);
  expect(result.classProfiles).toEqual([]);
  expect(result.map.every(neighborhood => neighborhood.classIndex === null)).toBe(true);
}, 120_000);

it('keeps the geometry and suppresses profiles when no contiguous cut meets the row floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const result = await runTypologyJourney(device, {
    input: {
      neighborhoods: makeTypologyFixtureTable(
        prepareTypologyJourney().geometry.map(({id}, row) => ({
          id,
          polygon: makeTypologySquare(row * 3, 0)
        }))
      ),
      indicatorRows: TYPOLOGY_JOURNEY_FIXTURE.indicatorRows
    }
  });
  expect(result.pca.status.complete).toBe(1);
  expect(result.regionalization.status).toEqual({
    complete: 0,
    inputIncomplete: 0,
    invalidCount: 0,
    unresolvedCount: 0
  });
  expect(result.status.complete).toBe(0);
  expect(result.regionalization.objective).toBeNaN();
  expect(result.regionalization.regionCount).toBe(0);
  expect([...result.regionalization.labels]).toEqual(new Array(6).fill(0xffffffff));
  expect(result.classProfiles).toEqual([]);
  expect(result.map).toHaveLength(7);
  expect(result.map.every(neighborhood => neighborhood.classIndex === null)).toBe(true);
  expect(
    result.map.filter(neighborhood => neighborhood.indicators === null).map(row => row.id)
  ).toEqual(['Grove']);
}, 120_000);

it('retries refused graph declarations and overwrites REDCAP destinations on infeasible replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const resources = new SpatialAnalysisResources(device, 'typology-replay');
  try {
    const graph = new GPUCommandGraph<undefined>(device, {id: 'typology-replay'});
    const importView = createGraphBufferImporter(graph);
    const {columns, offsets, neighbors} = prepareTypologyJourney();
    const uploadColumn = (column: number) =>
      importView(resources.createBuffer(`indicator-${column}`, columns[column]), 'float32');
    const offsetsBuffer = resources.createBuffer('offsets', offsets);
    const scratch = <Format extends 'float32' | 'uint32'>(
      name: string,
      format: Format,
      length = 1
    ) => createTransientView(graph, name, format, length);
    const diagnostics = {
      labels: resources.createBuffer('labels', 6 * 4),
      regionCount: resources.createBuffer('region-count', 4),
      objective: resources.createBuffer('objective', 4),
      complete: resources.createBuffer('complete', 4),
      inputIncomplete: resources.createBuffer('input-incomplete', 4),
      invalidCount: resources.createBuffer('invalid-count', 4),
      unresolvedCount: resources.createBuffer('unresolved-count', 4)
    };
    const props: TypologyJourneyGraphProps = {
      id: 'typology-replay',
      columns: [uploadColumn(0), uploadColumn(1), uploadColumn(2), uploadColumn(3)],
      weights: {
        offsets: importView(offsetsBuffer, 'uint32'),
        neighbors: importView(resources.createBuffer('neighbors', neighbors), 'uint32'),
        weights: importView(
          resources.createBuffer('weights', new Float32Array(neighbors.length).fill(1)),
          'float32'
        )
      },
      parameters: importView(resources.createBuffer('parameters', Uint32Array.of(2, 2)), 'uint32'),
      output: {
        standardized: scratch('standardized', 'float32', 24),
        pca: {
          covariance: scratch('covariance', 'float32', 16),
          mean: scratch('mean', 'float32', 4),
          eigenvalues: scratch('eigenvalues', 'float32', 2),
          loadings: scratch('loadings', 'float32', 8),
          explainedVarianceRatio: scratch('explained-variance', 'float32', 2),
          scores: scratch('scores', 'float32', 12),
          validity: scratch('validity', 'uint32', 6),
          sourceRows: scratch('source-rows', 'uint32', 6),
          validCount: scratch('valid-count', 'uint32'),
          status: {
            validity: scratch('fit-validity', 'uint32'),
            complete: scratch('fit-complete', 'uint32'),
            converged: scratch('fit-converged', 'uint32'),
            iterationCount: scratch('iteration-count', 'uint32'),
            iterationLimitReached: scratch('iteration-limit', 'uint32')
          }
        },
        regionalization: {
          labels: importView(diagnostics.labels, 'uint32'),
          regionCount: importView(diagnostics.regionCount, 'uint32'),
          objective: importView(diagnostics.objective, 'float32'),
          status: {
            complete: importView(diagnostics.complete, 'uint32'),
            inputIncomplete: importView(diagnostics.inputIncomplete, 'uint32'),
            invalidCount: importView(diagnostics.invalidCount, 'uint32'),
            unresolvedCount: importView(diagnostics.unresolvedCount, 'uint32')
          }
        }
      }
    };
    const invalidObjective = scratch('wrong-objective-length', 'float32', 2);
    const add = vi.spyOn(graph, 'add');
    const allocate = vi.spyOn(graph, 'createTransientBuffer');
    try {
      expect(() => declareTypologyJourney(graph, {...props, maximumIterations: 33})).toThrow(
        /typology-replay-pca maximumIterations.*\[0, 32\]/
      );
      expect(() =>
        declareTypologyJourney(graph, {
          ...props,
          output: {
            ...props.output,
            regionalization: {...props.output.regionalization, objective: invalidObjective}
          }
        })
      ).toThrow(/typology-replay-redcap output\.objective must have 1 rows/);
      expect(add).not.toHaveBeenCalled();
      expect(allocate).not.toHaveBeenCalled();
      declareTypologyJourney(graph, {...props, maximumIterations: 32});
      expect(add).toHaveBeenCalled();
    } finally {
      add.mockRestore();
      allocate.mockRestore();
    }
    const compiled = resources.track(await graph.compileAsync());
    submitGraph(device, compiled);
    expect((await readPackedBuffer(diagnostics.complete, 0, 'uint32', 1))[0]).toBe(1);
    expect((await readPackedBuffer(diagnostics.regionCount, 0, 'uint32', 1))[0]).toBe(2);
    expect((await readPackedBuffer(diagnostics.objective, 0, 'float32', 1))[0]).toBeCloseTo(6, 4);
    expect([...(await readPackedBuffer(diagnostics.labels, 0, 'uint32', 6))]).toEqual([
      0, 0, 0, 3, 3, 3
    ]);

    // Keep the successful result in the destinations and seed the remaining zero diagnostics.
    offsetsBuffer.write(new Uint32Array(offsets.length));
    diagnostics.inputIncomplete.write(Uint32Array.of(17));
    diagnostics.invalidCount.write(Uint32Array.of(17));
    diagnostics.unresolvedCount.write(Uint32Array.of(17));
    submitGraph(device, compiled);
    for (const buffer of [
      diagnostics.regionCount,
      diagnostics.complete,
      diagnostics.inputIncomplete,
      diagnostics.invalidCount,
      diagnostics.unresolvedCount
    ]) {
      expect((await readPackedBuffer(buffer, 0, 'uint32', 1))[0]).toBe(0);
    }
    expect((await readPackedBuffer(diagnostics.objective, 0, 'float32', 1))[0]).toBeNaN();
    expect([...(await readPackedBuffer(diagnostics.labels, 0, 'uint32', 6))]).toEqual(
      new Array(6).fill(0xffffffff)
    );
  } finally {
    resources.destroy();
  }
}, 120_000);
