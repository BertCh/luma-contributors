// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUH3ToRaster,
  GPURasterToH3,
  getGPURasterCellExchangeParameterValues,
  type GPUH3ToRasterProps,
  type GPURasterToH3Props
} from '../../../src/gpu-spatial-analysis/raster-cell-exchange/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import fixture from './projected-h3-fixture.json';
import {
  projectedCell,
  projectedGrid,
  rectangle,
  shearedPointGrid,
  spatialContext
} from './raster-cell-exchange-fixtures';
import {
  aggregatePolygon,
  burnPolygonRows,
  sampleCenter,
  toWorld
} from './raster-cell-exchange-reference';

function createProps() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let identifier = 0;
  const view = <Format extends 'uint32' | 'uint32x2' | 'float32' | 'float32x2'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `exchange-test-${identifier++}`, format, length);
  const geometry = {
    cells: view('uint32x2', 2),
    boundaries: view('float32x2', 12),
    boundaryCounts: view('uint32', 2),
    boundaryStride: 6
  };
  const grid = shearedPointGrid;
  const parameters = view('float32', 8);
  const forward: GPURasterToH3Props = {
    id: 'forward',
    grid,
    spatialContext,
    geometry,
    parameters,
    input: {id: 'band', format: 'float32', storage: {kind: 'buffer', values: view('float32', 6)}},
    centerSampling: {positions: view('float32x2', 2), mask: view('uint32', 2)},
    tupleCapacity: 12,
    candidateCapacity: 12,
    output: {
      mean: view('float32', 2),
      validity: view('uint32', 2),
      cellArea: view('float32', 2),
      coveredArea: view('float32', 2),
      validArea: view('float32', 2),
      status: {
        complete: view('uint32', 1),
        candidateOverflow: view('uint32', 1),
        approximation: view('uint32', 1),
        unresolvedCount: view('uint32', 1)
      },
      coverage: {status: {candidateOverflow: view('uint32', 1), overflow: view('uint32', 1)}}
    }
  };
  const reverse: GPUH3ToRasterProps = {
    id: 'reverse',
    grid,
    spatialContext,
    geometry,
    parameters,
    values: forward.output.mean,
    mask: forward.output.validity,
    inputComplete: forward.output.status.complete,
    crossingCapacity: 16,
    output: {
      values: view('float32', 6),
      validity: view('uint32', 6),
      cellRows: view('uint32', 6),
      status: {complete: view('uint32', 1), candidateOverflow: view('uint32', 1)}
    }
  };
  return {graph, forward, reverse, view};
}

it('checks partial, masked and full polygon support against a hand-computed affine case', () => {
  const grid = shearedPointGrid;
  const polygon = rectangle(grid, -0.5, 0.25, 1.25, 1.25);
  const values = [2, 6, 10, 18, 34, 66];
  const validity = [1, 1, 1, 0, 1, 1];
  // Cell area 4. Overlap in rows 0 and 1 is 3, 0.75, 1 and 0.25 square units.
  expect(aggregatePolygon(grid, polygon, values, validity)).toEqual({
    cellArea: 7,
    coveredArea: 5,
    validArea: 4,
    mean: (3 * 2 + 0.75 * 6 + 0.25 * 34) / 4
  });
  expect(
    aggregatePolygon(
      grid,
      polygon,
      values.map(() => 11),
      validity
    ).mean
  ).toBe(11);
  expect(sampleCenter(grid, toWorld(grid, [1, 1]), values, validity)).toBe(34);
  expect(sampleCenter(grid, toWorld(grid, [3, 1]), values, validity)).toBeNaN();
  expect(sampleCenter(grid, toWorld(grid, [0.5, 1.5]), values, validity)).toBeNaN();

  const left = rectangle(grid, 0, 0, 1.5, 2);
  const right = rectangle(grid, 1.5, 0, 3, 2);
  expect(burnPolygonRows(grid, [left, right], [11, 22], [1, 1]).cellRows).toEqual([
    0, 1, 1, 0, 1, 1
  ]);
});

it('checks the independent binary64 reference on the committed H3 polygon', () => {
  const reference = aggregatePolygon(
    projectedGrid,
    projectedCell,
    fixture.values,
    fixture.validity
  );
  for (const field of ['mean', 'coveredArea', 'validArea', 'cellArea'] as const) {
    expect(Math.abs(reference[field] / fixture.expected[field] - 1)).toBeLessThan(1e-12);
  }
  expect(reference.validArea).toBeLessThan(reference.coveredArea);
  expect(reference.coveredArea).toBeLessThan(reference.cellArea);
});

it('refuses invalid affine, CRS, geometry, sampling views, capacities and destinations', () => {
  const {forward, reverse, view} = createProps();
  const build = (changes: Partial<GPURasterToH3Props>) =>
    new GPURasterToH3({...forward, ...changes});
  const gridWithoutAffine = {
    width: forward.grid.width,
    height: forward.grid.height,
    pixelInterpretation: forward.grid.pixelInterpretation,
    coordinateReferenceSystem: forward.grid.coordinateReferenceSystem
  };
  expect(() => build({grid: gridWithoutAffine as GPURasterToH3Props['grid']})).toThrow(
    /^forward grid.affine must have six finite coefficients/
  );
  expect(
    () => new GPUH3ToRaster({...reverse, grid: gridWithoutAffine as GPUH3ToRasterProps['grid']})
  ).toThrow(/^reverse grid.affine must have six finite coefficients/);
  expect(() =>
    build({input: {id: 'missing-storage', format: 'float32'} as GPURasterToH3Props['input']})
  ).toThrow(/^forward input.storage must be a raster band buffer or texture/);
  expect(() => build({grid: {...forward.grid, width: 0}})).toThrow(
    /^forward grid dimensions must be positive integers/
  );
  expect(() => build({grid: {...forward.grid, width: 8388609}})).toThrow(/^forward grid.width/);
  expect(() => build({grid: {...forward.grid, affine: [1, 1, 0, 1, 1, 0]}})).toThrow(
    /^forward grid.affine must pack/
  );
  expect(() =>
    build({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
  ).toThrow(/^forward spatialContext must declare planar/);
  expect(() =>
    build({grid: {...forward.grid, coordinateReferenceSystem: {authority: 'EPSG:32610'}}})
  ).toThrow(/^forward spatialContext.frame.crs must match/);
  expect(() =>
    build({
      grid: {...forward.grid, coordinateReferenceSystem: {authority: 'EPSG:4326'}},
      spatialContext: {...spatialContext, frame: {...spatialContext.frame!, crs: 'EPSG:4326'}}
    })
  ).toThrow(/^forward spatialContext.frame.crs must be projected/);
  expect(() => build({parameters: view('float32', 7)})).toThrow(/^forward parameters length.*8/);
  expect(() => build({geometry: {...forward.geometry, boundaryStride: 12}})).toThrow(
    /^forward geometry.boundaryStride.*11/
  );
  expect(() => build({geometry: {...forward.geometry, cells: view('uint32x2', 0)}})).toThrow(
    /^forward geometry.cells length.*1/
  );
  expect(() => build({geometry: {...forward.geometry, boundaryCounts: view('uint32', 1)}})).toThrow(
    /^forward geometry.boundaryCounts must have 2 rows/
  );
  expect(() => build({geometry: {...forward.geometry, boundaries: view('float32x2', 10)}})).toThrow(
    /^forward geometry.boundaries must have 12 rows/
  );
  expect(() =>
    build({centerSampling: {positions: view('float32x2', 3), mask: view('uint32', 2)}})
  ).toThrow(/^forward centerSampling.positions must have 2 rows/);
  expect(() =>
    build({centerSampling: {positions: view('float32x2', 2), mask: view('uint32', 1)}})
  ).toThrow(/^forward centerSampling.mask must have 2 rows/);
  expect(() => build({tupleCapacity: 65537})).toThrow(/^forward tupleCapacity.*65536/);
  expect(() => build({candidateCapacity: -1})).toThrow(/^forward candidateCapacity.*4194304/);
  expect(() => build({output: {...forward.output, validity: view('uint32', 1)}})).toThrow(
    /^forward output.validity must have 2 rows/
  );
  expect(() => build({output: {...forward.output, coveredArea: forward.output.mean}})).toThrow(
    /^forward outputs must not share buffers/
  );
  expect(() =>
    build({
      output: {...forward.output, status: {...forward.output.status, complete: view('uint32', 2)}}
    })
  ).toThrow(/^forward output.status.complete must have 1 rows/);
  expect(() =>
    build({
      output: {
        ...forward.output,
        status: {
          ...forward.output.status,
          invalidCount: view('uint32', 1)
        } as GPURasterToH3Props['output']['status']
      }
    })
  ).toThrow(/^forward output.status.invalidCount must be one of/);
  expect(() => new GPUH3ToRaster({...reverse, crossingCapacity: 1})).toThrow(
    /^reverse crossingCapacity.*2/
  );
  expect(
    () =>
      new GPUH3ToRaster({
        ...reverse,
        output: {
          ...reverse.output,
          status: {...reverse.output.status, unresolvedCount: view('uint32', 2)}
        }
      })
  ).toThrow(/^reverse output.status.unresolvedCount must have 1 rows/);
  expect(
    () =>
      new GPUH3ToRaster({
        ...reverse,
        grid: {...reverse.grid, width: 8388609, height: 1}
      })
  ).toThrow(/^reverse grid.width must be at most 8388608/);
  expect(() => new GPUH3ToRaster({...reverse, values: view('float32', 3)})).toThrow(
    /^reverse values must have 2 rows/
  );
  expect(() => new GPUH3ToRaster({...reverse, mask: view('uint32', 1)})).toThrow(
    /^reverse mask must have 2 rows/
  );
  expect(() => new GPUH3ToRaster({...reverse, inputComplete: view('uint32', 2)})).toThrow(
    /^reverse inputComplete must have 1 rows/
  );
  expect(
    () => new GPUH3ToRaster({...reverse, output: {...reverse.output, cellRows: view('uint32', 5)}})
  ).toThrow(/^reverse output.cellRows must have 6 rows/);
  expect(
    () =>
      new GPUH3ToRaster({
        ...reverse,
        output: {
          ...reverse.output,
          status: {...reverse.output.status, complete: reverse.inputComplete!}
        }
      })
  ).toThrow(/^reverse outputs must not share buffers with inputs/);
});

it('packs projected origins once and declares bounded, snapshot-stable kernels', () => {
  const relative = getGPURasterCellExchangeParameterValues(shearedPointGrid, [10, 20]);
  expect(Array.from(relative)).toEqual([0, 0, 2, 1, 0, -2, -4, 0]);

  const {graph, forward, reverse} = createProps();
  const bandStorage = forward.input.storage;
  const affine = forward.grid.affine;
  let bandStorageReads = 0;
  let affineReads = 0;
  Object.defineProperty(forward.input, 'storage', {
    get: () => {
      bandStorageReads++;
      return bandStorage;
    }
  });
  // Use separate metadata because the fixture gives both contributors the same grid object.
  const forwardGrid = {...forward.grid};
  Object.defineProperty(forwardGrid, 'affine', {
    get: () => {
      affineReads++;
      return affine;
    }
  });
  const contributor = new GPURasterToH3({...forward, grid: forwardGrid});
  expect(bandStorageReads).toBe(1);
  expect(affineReads).toBe(1);
  forward.geometry.boundaryStride = 11;
  forward.centerSampling = undefined;
  const reverseContributor = new GPUH3ToRaster({...reverse, geometry: contributor.props.geometry});
  const forwardNodes = contributor.getCommandNodes(graph);
  const reverseNodes = reverseContributor.getCommandNodes(graph);
  expect(forwardNodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(reverseNodes.length).toBeLessThanOrEqual(reverseContributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources([...forwardNodes, ...reverseNodes]);
  expect(sources.get('forward-prepare-cell-rings')).toContain('BOUNDARY_STRIDE: u32 = 6u');
  expect(sources.get('forward-pack-cell-rings')).toContain('corner < end - start');
  expect(sources.get('forward-sample-centers')).toContain('coordinate.y * 3u');
  expect(sources.get('forward-sample-centers')).not.toContain('snapToLattice');
  expect(sources.get('reverse-prepare-cell-rings')).toContain('atomicAdd(&unresolvedCount');
  expect(sources.get('reverse-publish-complete')).toContain(
    'unresolvedCount[unresolvedCountOffset] == 0u'
  );
  expect(sources.get('reverse-gather-values')).toContain('row < 2u');
  expect(sources.get('reverse-gather-values')).toContain(
    'winnerRows[winnerRowsOffset + index] = 0xffffffffu'
  );
  for (const kernel of sources.configurations) {
    if (/^(forward|reverse)-(?!internal)/.test(kernel.id)) {
      expect(getStorageBindingCount(kernel.source), kernel.id).toBeLessThanOrEqual(8);
    }
  }
});

it('uses numbered scratch when the position ID is occupied', () => {
  const {graph, forward} = createProps();
  createTransientView(graph, 'forward-internal-positions', 'float32x2', 12);
  new GPURasterToH3(forward).getCommandNodes(graph);
  expect(() => createTransientView(graph, 'forward-internal-positions-1', 'float32x2', 12)).toThrow(
    'already in use'
  );
});
