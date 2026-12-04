// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPURasterSpatialSuperResolution,
  type GPURasterSpatialSuperResolutionProps
} from '../../../src/raster-analysis/image-height-surface/spatial-super-resolution/gpu-raster-spatial-super-resolution';
import {
  getGPURasterSpatialSuperResolutionGrid,
  getGPURasterSpatialSuperResolutionParameterValues
} from '../../../src/raster-analysis/image-height-surface/spatial-super-resolution/spatial-super-resolution-parameters';
import {
  createKernelAuditContext,
  getAuditResourceCounts
} from '../../analysis-core/kernel-audit/kernel-audit-context';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  CENTER_IMPULSE,
  computeSpatialSuperResolutionOracle,
  CONSTANT_FIELD,
  DISTINCT_PHASE_COEFFICIENTS,
  LINEAR_RAMP,
  PHASE_COEFFICIENTS
} from './spatial-super-resolution-oracle';

const GRID = {
  width: 3,
  height: 3,
  affine: [9, 3, 8000000, -6, 12, -6000000] as const,
  pixelInterpretation: 'area' as const,
  coordinateReferenceSystem: {authority: 'EPSG:3857'}
};

it('keeps a sheared area footprint and both pixel interpretations’ source centers', () => {
  const area = getGPURasterSpatialSuperResolutionGrid(GRID);
  const point = getGPURasterSpatialSuperResolutionGrid({...GRID, pixelInterpretation: 'point'});
  expect(area).toMatchObject({width: 9, height: 9, affine: [3, 1, 8000000, -2, 4, -6000000]});
  expect(point).toMatchObject({width: 7, height: 7, affine: area.affine});
  expect(area.coordinateReferenceSystem).toEqual(GRID.coordinateReferenceSystem);
  // Source area center (2.5, 1.5) and refined area center (7.5, 4.5) have the same world position.
  expect([
    area.affine[0] * 7.5 + area.affine[1] * 4.5 + area.affine[2],
    area.affine[3] * 7.5 + area.affine[4] * 4.5 + area.affine[5]
  ]).toEqual([8000027, -5999997]);
  expect(getGPURasterSpatialSuperResolutionGrid({...point, width: 1, height: 1})).toMatchObject({
    width: 1,
    height: 1
  });
});

it('checks the oracle against hand-derived flat, linear, clipped residual and nodata values', () => {
  const settings = {
    width: 3,
    height: 3,
    coefficients: PHASE_COEFFICIENTS,
    maximumAbsoluteResidual: 2
  };
  const constant = computeSpatialSuperResolutionOracle({...settings, values: CONSTANT_FIELD});
  expect(Array.from(constant.values)).toEqual(Array<number>(81).fill(7.25));
  expect(constant.synthesized.reduce((sum, value) => sum + value, 0)).toBe(72);

  const ramp = computeSpatialSuperResolutionOracle({...settings, values: LINEAR_RAMP});
  const rampRow = [-2, -2, -1, 0, 1, 2, 3, 4, 4];
  for (const [column, expected] of rampRow.entries()) {
    expect(Math.abs(ramp.values[36 + column] - expected)).toBeLessThanOrEqual(1e-6);
  }
  expect(ramp.values[8]).toBeCloseTo(10, 6); // clamped to the top/right source center.
  expect(ramp.values[2 * 9 + 3]).toBeCloseTo(4, 6); // 4 + 3*(2/3) - 6*(1/3).

  const impulse = computeSpatialSuperResolutionOracle({...settings, values: CENTER_IMPULSE});
  expect(impulse.values[4 * 9 + 4]).toBe(12);
  expect(impulse.synthesized[4 * 9 + 4]).toBe(0);
  expect(impulse.values[3 * 9 + 4]).toBe(10); // 8 + clamp(-0.5 * -6).
  expect(impulse.values[4 * 9 + 5]).toBe(6); // 8 + clamp(1 * -6).
  expect(impulse.values[5 * 9 + 5]).toBeCloseTo(22 / 3, 6);
  expect(impulse.values[4 * 9 + 3]).toBe(8); // zero gain west of the center.

  const validity = [1, 1, 1, 0, 4, 1, 1, 1, 1];
  const masked = computeSpatialSuperResolutionOracle({
    ...settings,
    values: CENTER_IMPULSE,
    validity
  });
  expect(masked.values[4 * 9 + 3]).toBeNaN();
  expect(masked.synthesized[4 * 9 + 3]).toBe(0);
  expect(masked.values[4 * 9 + 4]).toBe(12);
  expect(masked.values[3 * 9 + 4]).toBe(9.5); // valid vertical residual, missing horizontal leg.
});

it('checks all eight phases against the unclipped center impulse', () => {
  const actual = computeSpatialSuperResolutionOracle({
    width: 3,
    height: 3,
    values: CENTER_IMPULSE,
    coefficients: DISTINCT_PHASE_COEFFICIENTS,
    maximumAbsoluteResidual: 8
  });
  // The four diagonal baselines are 16/3, the cardinal baselines are 8, and curvature is -6.
  const phaseIndices = [30, 31, 32, 39, 41, 48, 49, 50];
  const expected = [34 / 3, 12.5, 25 / 3, 9.5, 6.5, 7 / 3, 3.5, -2 / 3];
  for (const [phase, index] of phaseIndices.entries()) {
    expect(Math.abs(actual.values[index] - expected[phase])).toBeLessThanOrEqual(1e-6);
  }
});

it('preserves raw nodata payloads in the oracle and classifies validity independently', () => {
  const sourceWords = Uint32Array.of(0x40c00000, 0x3dcccccd, 0x7fc12345);
  const result = computeSpatialSuperResolutionOracle({
    width: 3,
    height: 1,
    pixelInterpretation: 'point',
    values: new Float32Array(sourceWords.buffer),
    validity: [0, 1, 1],
    noDataValue: 0.1,
    coefficients: PHASE_COEFFICIENTS,
    maximumAbsoluteResidual: 2
  });
  const outputWords = new Uint32Array(result.values.buffer);
  expect([outputWords[0], outputWords[3], outputWords[6]]).toEqual(Array.from(sourceWords));
  expect(outputWords[1]).toBe(0x7fc00000);
  expect(Array.from(result.validity)).toEqual([0, 0, 0, 0, 0, 0, 0]);
  expect(Array.from(result.synthesized)).toEqual([0, 0, 0, 0, 0, 0, 0]);
});

it('packs eight row-major gains and rejects unusable residual settings', () => {
  const options = {coefficients: PHASE_COEFFICIENTS, maximumAbsoluteResidual: 2};
  expect(Array.from(getGPURasterSpatialSuperResolutionParameterValues(options))).toEqual([
    ...PHASE_COEFFICIENTS,
    2
  ]);
  const pack = getGPURasterSpatialSuperResolutionParameterValues;
  expect(() => pack({...options, coefficients: [1]})).toThrow(
    /^gpu-raster-spatial-super-resolution coefficients must contain exactly 8/
  );
  expect(() => pack({...options, coefficients: [NaN, ...PHASE_COEFFICIENTS.slice(1)]})).toThrow(
    /^gpu-raster-spatial-super-resolution coefficients\[0\] must be a finite number/
  );
  expect(() => pack({...options, coefficients: [2, ...PHASE_COEFFICIENTS.slice(1)]})).toThrow(
    /^gpu-raster-spatial-super-resolution coefficients\[0\] must be a finite number/
  );
  for (const sign of [-1, 1]) {
    expect(() =>
      pack({
        ...options,
        coefficients: [sign * 2 ** -127, ...PHASE_COEFFICIENTS.slice(1)]
      })
    ).toThrow(/^gpu-raster-spatial-super-resolution coefficients\[0\] must encode as zero/);
    const smallestNormal = sign * 2 ** -126;
    expect(
      pack({
        ...options,
        coefficients: [smallestNormal, ...PHASE_COEFFICIENTS.slice(1)]
      })[0]
    ).toBe(smallestNormal);
  }
  for (const maximumAbsoluteResidual of [-2, Infinity]) {
    expect(() => pack({...options, maximumAbsoluteResidual})).toThrow(
      /^gpu-raster-spatial-super-resolution maximumAbsoluteResidual must be a finite number/
    );
  }
  expect(() => pack({...options, maximumAbsoluteResidual: 2 ** -130})).toThrow(
    /^gpu-raster-spatial-super-resolution maximumAbsoluteResidual must be zero/
  );
});

function createConstructionFixture() {
  const context = createKernelAuditContext('spatial-super-resolution');
  const {view} = context;
  const props: GPURasterSpatialSuperResolutionProps = {
    grid: {...GRID, affine: [...GRID.affine]},
    source: {
      id: 'source',
      format: 'float32',
      storage: {kind: 'buffer', values: view('float32', 9)},
      validity: view('uint32', 9)
    },
    parameters: view('float32', 9),
    output: {
      values: view('float32', 81),
      validity: view('uint32', 81),
      synthesized: view('uint32', 81),
      status: {complete: view('uint32', 1), approximation: view('uint32', 1)}
    }
  };
  return {context, props};
}

it('refuses bad grid, packed ports and overlapping destinations before declaring nodes', () => {
  const {context, props} = createConstructionFixture();
  const {view, device} = context;
  const {grid, source, output} = props;
  try {
    const reject = (changes: Partial<GPURasterSpatialSuperResolutionProps>, message: RegExp) =>
      expect(() => new GPURasterSpatialSuperResolution({...props, ...changes})).toThrow(
        new RegExp(`^gpu-raster-spatial-super-resolution ${message.source}`)
      );
    reject({grid: undefined}, /grid must supply raster metadata/);
    reject({grid: {...grid, width: 0}}, /grid dimensions must be positive integers/);
    reject(
      {grid: {...grid, width: 24000, height: 24000}},
      /refined grid cell count must be at most/
    );
    reject({grid: {...grid, affine: [1, 2, 0, 2, 4, 0]}}, /grid.affine must have finite nonzero/);
    reject({grid: {...grid, affine: [NaN, 0, 0, 0, 1, 0]}}, /grid affine must be six finite/);
    reject(
      {grid: {...grid, affine: undefined} as unknown as typeof grid},
      /grid.affine must contain six/
    );
    reject(
      {grid: {...grid, pixelInterpretation: 'none'} as unknown as typeof grid},
      /grid.pixelInterpretation must be 'area' or 'point'/
    );
    reject({source: undefined}, /source must supply a packed float32 buffer/);
    reject(
      {source: {...source, storage: undefined} as unknown as typeof source},
      /source must supply a packed float32 buffer/
    );
    reject(
      {source: {...source, storage: {kind: 'texture'}} as unknown as typeof source},
      /source.storage.kind must be buffer/
    );
    reject({source: {...source, id: ''}}, /source.id must be nonempty/);
    reject({source: {...source, scale: 2}}, /source.scale must be 1/);
    reject({source: {...source, offset: 1}}, /source.offset must be 0/);
    reject(
      {source: {...source, noDataValue: Infinity}},
      /source.noDataValue must be a finite number/
    );
    reject({source: {...source, validity: view('uint32', 8)}}, /source.validity must have 9 rows/);
    reject(
      {source: {...source, storage: {kind: 'buffer', values: view('float32', 8)}}},
      /source.storage.values must have 9 rows/
    );
    reject({parameters: view('float32', 8)}, /parameters must have 9 rows/);
    reject({output: undefined}, /output must supply/);
    reject(
      {output: {...output, status: undefined} as unknown as typeof output},
      /output.status must supply/
    );
    reject({output: {...output, values: view('float32', 80)}}, /output.values must have 81 rows/);
    reject(
      {output: {...output, validity: view('uint32', 80)}},
      /output.validity must have 81 rows/
    );
    reject(
      {output: {...output, synthesized: view('uint32', 82)}},
      /output.synthesized must have 81 rows/
    );
    reject(
      {output: {...output, status: {...output.status, complete: view('uint32', 2)}}},
      /output.status.complete must have 1 rows/
    );
    reject(
      {output: {...output, status: {...output.status, approximation: view('uint32', 2)}}},
      /output.status.approximation must have 1 rows/
    );
    reject(
      {
        output: {
          ...output,
          status: {...output.status, overflow: view('uint32', 1)} as typeof output.status
        }
      },
      /output.status.overflow/
    );
    reject({parameters: view('uint32', 9) as unknown as typeof props.parameters}, /parameters /);
    reject(
      {
        parameters: context.graph.createDataView(output.values.buffer, {
          format: 'float32',
          length: 9
        })
      },
      /outputs must not share buffers with inputs: output.values conflicts with parameters/
    );
    reject(
      {output: {...output, synthesized: output.validity}},
      /output\.validity chunk 0 and output\.synthesized chunk 0 aligned binding byte ranges must not overlap/
    );
    const before = getAuditResourceCounts(context);
    const contributor = new GPURasterSpatialSuperResolution(props);
    expect(getAuditResourceCounts(context)).toEqual(before);
    expect(contributor.getCommandNodes(context.graph)).toHaveLength(2);
  } finally {
    device.destroy();
  }
});

it('captures mutable construction maps and declares fixed-support integer-anchor WGSL', () => {
  const {context, props} = createConstructionFixture();
  try {
    const {values, status} = props.output;
    const contributor = new GPURasterSpatialSuperResolution(props);
    props.grid.width = 1;
    props.grid.pixelInterpretation = 'point';
    props.source.storage.values = context.view('float32', 1);
    props.output.values = context.view('float32', 1);
    props.output.status = {
      complete: context.view('uint32', 2),
      approximation: status.approximation
    };
    expect(contributor.outputGrid.width).toBe(9);
    expect(contributor.outputBand.storage.values).toBe(values);
    const nodes = contributor.getCommandNodes(context.graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const [prepare, publish] = getGPUCommandNodeKernelSources(nodes);
    expect(prepare.source).not.toContain('4294967296u');
    expect(prepare.constants?.['INVOCATION_COUNT']).toBe(1);
    expect(prepare.source).toContain('parameters[parametersOffset + 7u]');
    expect(prepare.source).toContain('parameters[parametersOffset + 8u]');
    expect(getStorageBindingCount(prepare.source)).toBe(3);
    expect(getStorageBindingCount(publish.source)).toBe(7);
    expect(publish.source).toContain('sourceValues: array<u32>');
    expect(publish.source).toContain('values: array<u32>');
    expect(publish.source.match(/\bfn isFiniteValueBits\(/g) ?? []).toHaveLength(1);
    expect(publish.source).toContain('return isFiniteValueBits(word)');
    expect(publish.source).not.toContain('isFiniteWord');
    expect(publish.source).toContain('values[valuesOffset + index] = word;');
    expect(publish.source).toContain('validity[validityOffset + index] = u32(isSourceWordUsable');
    expect(publish.source).toContain('synthesized[synthesizedOffset + index] = 0u;');
    expect(publish.source).not.toMatch(
      /\b(?:(?:for|while|workgroupBarrier|atomic\w*)\s*\(|loop\s*\{)/
    );
  } finally {
    context.device.destroy();
  }
});

it('refuses incomplete reference wiring and a same-shape reference shifted by one world unit', () => {
  const {context, props} = createConstructionFixture();
  const {view, device} = context;
  try {
    const grid = getGPURasterSpatialSuperResolutionGrid(GRID);
    const table = (count: number) => ({
      metrics: view('float32x4', count),
      counts: view('uint32x4', count),
      diagnostics: view('uint32x4', count)
    });
    const reference: NonNullable<GPURasterSpatialSuperResolutionProps['reference']> = {
      grid: {...grid, affine: [3, 1, 8000001, -2, 4, -6000000]},
      band: {
        id: 'reference',
        format: 'float32',
        storage: {kind: 'buffer', values: view('float32', 81)}
      },
      tileSize: 3,
      parameters: view('float32', 2),
      output: {
        tiles: table(9),
        global: table(1),
        status: {
          validity: view('uint32', 1),
          complete: view('uint32', 1),
          invalidCount: view('uint32', 1)
        }
      }
    };
    const rejectReference = (changes: Partial<typeof reference>, message: RegExp) =>
      expect(
        () =>
          new GPURasterSpatialSuperResolution({
            ...props,
            reference: {...reference, ...changes}
          })
      ).toThrow(new RegExp(`^gpu-raster-spatial-super-resolution ${message.source}`));
    rejectReference({}, /reference.grid dimensions, pixel interpretation, affine and CRS/);
    rejectReference({grid: undefined}, /reference.grid must supply raster metadata/);
    rejectReference(
      {grid: {...grid, affine: undefined} as unknown as typeof grid},
      /reference.grid.affine must contain six finite values/
    );
    rejectReference({band: undefined}, /reference.band must supply raster storage/);
    rejectReference(
      {band: {...reference.band, storage: undefined} as unknown as typeof reference.band},
      /reference.band must supply raster storage/
    );
    rejectReference({output: undefined}, /reference.output must supply tiles, global and status/);
    rejectReference(
      {output: {...reference.output, global: undefined} as unknown as typeof reference.output},
      /reference.output must supply tiles, global and status/
    );
    rejectReference(
      {grid, parameters: view('float32', 1)},
      /reference parameters must have 2 rows/
    );
    rejectReference({grid, tileSize: 65}, /reference tileSize must be an integer in \[1, 64\]/);
    const storage = reference.band.storage;
    let storageReads = 0;
    const band = Object.defineProperty({...reference.band}, 'storage', {
      get() {
        storageReads++;
        return storageReads === 1 ? storage : undefined;
      }
    });
    const contributor = new GPURasterSpatialSuperResolution({
      ...props,
      reference: {...reference, grid, band}
    });
    expect(contributor.getCommandNodes(context.graph)).toHaveLength(
      contributor.estimatedCommandNodeCount
    );
    expect(storageReads).toBe(1);
  } finally {
    device.destroy();
  }
});
