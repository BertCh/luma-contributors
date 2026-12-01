// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatCoverage,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  getGPUSplatCoverageParameterValues,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  expectCoverageValue,
  makeCoverageViews,
  uploadCoverageFrame,
  uploadReferenceCoverageFrame
} from './gpu-splat-coverage-test-utils';
import {compositeSplatImageOnCPU} from './reference/splat-reference';
import {
  packSplatTestScene,
  SPLAT_TEST_EMPTY_SCENE,
  SPLAT_TEST_INVALID_SCENE,
  SPLAT_TEST_ISOTROPIC_SCENE,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TWO_SHEETS_SCENE
} from './reference/splat-test-scenes';

const image = {width: 7, height: 5, tileSize: 2};
const principalPoint = [3.5, 2.5] as const;
const perspective: GPUSplatCamera = {
  ...SPLAT_TEST_PERSPECTIVE_CAMERA,
  principalPoint,
  focalLength: [7, 7]
};
const orthographic: GPUSplatCamera = {
  kind: 'orthographic',
  viewMatrix: perspective.viewMatrix,
  principalPoint,
  pixelSize: [0.5, 0.5],
  near: 0,
  far: 8
};
const slice: GPUSplatCamera = {
  kind: 'slice',
  viewMatrix: perspective.viewMatrix,
  principalPoint,
  pixelSize: [0.5, 0.5]
};

it.each([
  perspective,
  orthographic,
  slice
])('matches the float64 reference for $kind', async camera => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    // A tilted anisotropic row tests the cross term in Q; the two centred rows share the tile.
    const scene = packSplatTestScene({
      positions: [0, 0.5, 0, 0, 0.25, 0, 0.42, 0.7, -0.38],
      scales: [0.4, 0.45, 0.4, 0.37, 0.5, 0.37, 0.41, 0.36, 0.09],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, Math.cos(0.27), 0, Math.sin(0.27), 0],
      opacities: [0.9, 0.4, 0.63]
    });
    const source = uploadReferenceCoverageFrame(fixture, scene, camera, image);
    const frame = source.reference;
    const minimumAlpha = 0.039;
    const minimumOpacity = 0.41;
    const exhaustive = compositeSplatImageOnCPU(frame, {minimumAlpha: 0, transmittanceFloor: 0});
    for (const [pixel, composite] of exhaustive.entries()) {
      for (const {row, alpha} of composite.contributions) {
        expect(
          Math.abs(alpha - minimumAlpha) / minimumAlpha,
          `${camera.kind} pixel ${pixel} row ${row}: alpha ${alpha}`
        ).toBeGreaterThan(1e-3);
      }
    }
    const expected = compositeSplatImageOnCPU(frame, {minimumAlpha});
    const coverage = makeCoverageViews(fixture, expected.length);
    const parameters = fixture.view(
      'float32',
      getGPUSplatCoverageParameterValues({minimumAlpha, minimumOpacity})
    );
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.port,
        parameters: parameters.view,
        output: coverage.output
      })
    );
    await fixture.run();
    const [opacity, transmittance, alphaSum, count, validity, candidateOverflow] =
      await Promise.all([
        readFloats(coverage.opacity.buffer, 12),
        readFloats(coverage.transmittance.buffer),
        readFloats(coverage.alphaSum.buffer),
        readIntegers(coverage.count.buffer),
        readIntegers(coverage.validity.buffer),
        readIntegers(coverage.candidateOverflow.buffer, 4)
      ]);
    for (const [pixel, sample] of expected.entries()) {
      const label = `${camera.kind} pixel ${pixel}`;
      expectCoverageValue(opacity[pixel], sample.opacity, `${label} opacity`);
      expectCoverageValue(transmittance[pixel], sample.transmittance, `${label} transmittance`);
      expectCoverageValue(
        alphaSum[pixel],
        sample.contributions.reduce((sum, entry) => sum + entry.alpha, 0),
        `${label} alphaSum`
      );
      expect(count[pixel], `${label} count`).toBe(sample.contributions.length);
      expect(validity[pixel], `${label} validity, opacity ${sample.opacity}`).toBe(
        Number(
          sample.contributions.some(({weight}) => weight > 0) && sample.opacity >= minimumOpacity
        )
      );
    }
    expect(candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {scene: {...SPLAT_TEST_ISOTROPIC_SCENE, opacities: [1]}, expectedOpacity: 0.99, expectedCount: 1},
  {scene: SPLAT_TEST_TWO_SHEETS_SCENE, expectedOpacity: 0.94, expectedCount: 2},
  {scene: SPLAT_TEST_EMPTY_SCENE, expectedOpacity: 0, expectedCount: 0},
  {scene: SPLAT_TEST_INVALID_SCENE, expectedOpacity: 0, expectedCount: 0}
])('covers capped amplitude, stacked sheets, and empty or unusable rows ($expectedOpacity)', async ({
  scene,
  expectedOpacity,
  expectedCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {...perspective, principalPoint: [0.5, 0.5] as const};
    const source = uploadReferenceCoverageFrame(fixture, packSplatTestScene(scene), camera, {
      width: 1,
      height: 1
    });
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(new GPUSplatCoverage({frame: source.port, output: coverage.output}));
    await fixture.run();
    // An uncapped alpha gives 1. Summing or taking the maximum of the two sheets' alphas
    // gives 1.3 or 0.9. Their correct centre opacity is 1 - (1 - 0.4) * (1 - 0.9).
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[0],
      expectedOpacity,
      'centre opacity'
    );
    expect(await readIntegers(coverage.count.buffer)).toEqual([expectedCount]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([Number(expectedCount > 0)]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('reports cap and frame overflow, then clears both and rewrites all rasters on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {...perspective, principalPoint: [0.5, 0.5] as const};
    const source = uploadReferenceCoverageFrame(
      fixture,
      packSplatTestScene(SPLAT_TEST_TWO_SHEETS_SCENE),
      camera,
      {width: 1, height: 1}
    );
    const coverage = makeCoverageViews(fixture, 1);
    const parameters = fixture.view('float32', getGPUSplatCoverageParameterValues());
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.port,
        parameters: parameters.view,
        maximumTileSplats: 1,
        output: coverage.output
      })
    );
    await fixture.run();
    // The input scene has the back sheet in row zero; the first listed splat is the near sheet.
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[0],
      0.4,
      'cap 1 front-sheet opacity'
    );
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([1]);
    expect(await readIntegers(coverage.count.buffer)).toEqual([1]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([1]);

    source.tileOffsets.buffer.write(new Uint32Array([0, 1]), 8);
    source.count.buffer.write(new Uint32Array([1]));
    source.overflow.buffer.write(new Uint32Array([1]));
    parameters.buffer.write(getGPUSplatCoverageParameterValues({minimumOpacity: 0.7}));
    await fixture.run();
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[0],
      0.4,
      'short frame opacity'
    );
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([1]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([0]);

    source.overflow.buffer.write(new Uint32Array([0]));
    source.requiredCount.buffer.write(new Uint32Array([1]));
    parameters.buffer.write(getGPUSplatCoverageParameterValues({minimumAlpha: 0.5}));
    await fixture.run();
    expectCoverageValue((await readFloats(coverage.opacity.buffer, 12))[0], 0, 'filtered opacity');
    expectCoverageValue(
      (await readFloats(coverage.transmittance.buffer))[0],
      1,
      'filtered transmittance'
    );
    expectCoverageValue((await readFloats(coverage.alphaSum.buffer))[0], 0, 'filtered alphaSum');
    expect(await readIntegers(coverage.count.buffer)).toEqual([0]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([0]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('stops a perspective walk below the floor and keeps all listed alphas on a slice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const results: {
      camera: GPUSplatCamera;
      expectedCount: number;
      coverage: ReturnType<typeof makeCoverageViews>;
    }[] = [];
    for (const [cameraBase, expectedCount] of [
      [perspective, 3],
      [slice, 4]
    ] as const) {
      const camera = {...cameraBase, principalPoint: [0.5, 0.5] as const};
      // Identical projected records deliberately exercise the walk independently of projection.
      // T = 0.02^3 < 1e-4 after three contributions, while 0.02^2 > 1e-4.
      const source = uploadCoverageFrame(
        fixture,
        {
          width: 1,
          height: 1,
          tileSize: 1,
          records: new Float32Array(
            [0.98, 0.98, 0.98, 0.4].flatMap((amplitude, row) => [
              0.5,
              0.5,
              row + 1,
              1,
              0,
              1,
              amplitude,
              1
            ])
          ),
          tileOffsets: new Uint32Array([0, 4]),
          sceneRows: new Uint32Array([0, 1, 2, 3]),
          count: 4,
          requiredCount: 4,
          overflow: 0
        },
        camera
      );
      const coverage = makeCoverageViews(fixture, 1);
      fixture.graph.add(
        new GPUSplatCoverage({
          id: `coverage-${camera.kind}`,
          frame: source.port,
          output: coverage.output
        })
      );
      results.push({camera, expectedCount, coverage});
    }
    await fixture.run();
    for (const {camera, expectedCount, coverage} of results) {
      expect(
        await readIntegers(coverage.count.buffer),
        `${camera.kind} contributing count`
      ).toEqual([expectedCount]);
      expectCoverageValue(
        (await readFloats(coverage.alphaSum.buffer))[0],
        3 * 0.98 + (expectedCount === 4 ? 0.4 : 0),
        `${camera.kind} alphaSum`
      );
      expectCoverageValue(
        (await readFloats(coverage.opacity.buffer, 12))[0],
        1 - 0.02 ** 3 * (expectedCount === 4 ? 0.6 : 1),
        `${camera.kind} opacity`
      );
    }
  } finally {
    fixture.destroy();
  }
});

function uploadSinglePixelRows(
  fixture: ReturnType<typeof makeSpatialFixture>,
  camera: GPUSplatCamera,
  records: Float32Array
) {
  const count = records.length / GPU_SPLAT_FRAME_RECORD_STRIDE;
  const reference = {
    cameraKind: camera.kind,
    width: 1,
    height: 1,
    tileSize: 1,
    rowCount: count,
    records,
    recordsFloat64: Float64Array.from(records),
    tileOffsets: new Uint32Array([0, count]),
    sceneRows: Uint32Array.from({length: count}, (_, row) => row),
    count,
    requiredCount: count,
    overflow: 0,
    invalidCount: 0
  };
  return {...uploadCoverageFrame(fixture, reference, camera), reference};
}

function getCentredRecords(count: number, getAmplitude: (row: number) => number): Float32Array {
  const records = new Float32Array(count * GPU_SPLAT_FRAME_RECORD_STRIDE);
  for (let row = 0; row < count; row++) {
    records.set(
      [0.5, 0.5, row + 1, 1, 0, 1, getAmplitude(row), 3],
      row * GPU_SPLAT_FRAME_RECORD_STRIDE
    );
  }
  return records;
}

it('visits the third row when two capped rows leave transmittance at the floor', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadSinglePixelRows(
      fixture,
      perspective,
      getCentredRecords(3, row => (row < 2 ? 1 : 0.5))
    );
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(new GPUSplatCoverage({frame: source.port, output: coverage.output}));
    await fixture.run();
    expect(await readIntegers(coverage.count.buffer), '0.01 squared is at the floor').toEqual([3]);
    expectCoverageValue(
      (await readFloats(coverage.alphaSum.buffer))[0],
      2.48,
      'alphaSum includes the third row'
    );
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[0],
      0.99995,
      'opacity after the third row'
    );
    const [transmittance] = await readFloats(coverage.transmittance.buffer);
    expect(
      Math.abs(transmittance - 0.00005),
      `transmittance ${transmittance}, expected 0.00005`
    ).toBeLessThanOrEqual(1e-9);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'diagonally dominant', meanX: -44.5, conicA: 1024, conicB: -1023.9998779296875},
  {name: 'pivoted', meanX: -22, conicA: 4096, conicB: -2047.999755859375}
])('keeps the narrow principal coefficient of a $name slice conic', async ({
  meanX,
  conicA,
  conicB
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadSinglePixelRows(
      fixture,
      slice,
      new Float32Array([meanX, -44.5, 0, conicA, conicB, 1024, 1, 272])
    );
    const parameters = fixture.view(
      'float32',
      getGPUSplatCoverageParameterValues({minimumAlpha: 0.83})
    );
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: source.port,
        parameters: parameters.view,
        output: coverage.output
      })
    );
    await fixture.run();
    // Expanding the nearly cancelling terms in float32 can give alpha 0.8825 instead of 0.781.
    expect(await readIntegers(coverage.count.buffer), 'alpha is below 0.83').toEqual([0]);
    expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([0]);
    parameters.buffer.write(getGPUSplatCoverageParameterValues({minimumAlpha: 0.75}));
    await fixture.run();
    // In both records, the diagonal part cancels exactly when B is rounded to the adjacent
    // power of two. The remaining cross term gives Q = 0.494384765625.
    expect(await readIntegers(coverage.count.buffer)).toEqual([1]);
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[0],
      Math.exp(-0.5 * 0.494384765625),
      'principal-axis opacity'
    );
  } finally {
    fixture.destroy();
  }
});

it.each([
  {name: 'default equality', count: 1, amplitude: Math.fround(1 / 255), settings: undefined},
  {
    name: 'a normal alpha below the addition residual scaling range',
    count: 1,
    amplitude: 2 ** -104,
    settings: {minimumAlpha: 2 ** -104, minimumOpacity: 2 ** -104}
  },
  {
    name: 'weak accumulation',
    count: 4096,
    amplitude: 2 ** -26,
    settings: {minimumAlpha: 0, minimumOpacity: 0.00003}
  }
])('retains low opacity and validity for $name', async ({count, amplitude, settings}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadSinglePixelRows(
      fixture,
      perspective,
      getCentredRecords(count, () => amplitude)
    );
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({frame: source.port, ...settings, output: coverage.output})
    );
    await fixture.run();
    const [opacity] = await readFloats(coverage.opacity.buffer, 12);
    const expected = -Math.expm1(count * Math.log1p(-amplitude));
    if (count === 1) {
      const [oracle] = compositeSplatImageOnCPU(source.reference, settings);
      expect(oracle.opacity).toBe(amplitude);
      expect(opacity, 'one accepted alpha equals the packed validity threshold').toBe(amplitude);
      expect(await readFloats(coverage.alphaSum.buffer)).toEqual([amplitude]);
    } else {
      // Subtracting rounded complements from one loses all 4096 contributions.
      expect(
        Math.abs(opacity - expected),
        `weak opacity ${opacity}, expected ${expected}`
      ).toBeLessThanOrEqual(1e-9);
    }
    expect(await readIntegers(coverage.count.buffer)).toEqual([count]);
    expect(
      await readIntegers(coverage.validity.buffer),
      `opacity ${opacity}, expected validity one`
    ).toEqual([1]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('sums a populated slice to within one alphaSum ULP', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const count = 4096;
    const amplitude = Math.fround(0.9);
    const source = uploadSinglePixelRows(
      fixture,
      slice,
      getCentredRecords(count, () => amplitude)
    );
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(new GPUSplatCoverage({frame: source.port, output: coverage.output}));
    await fixture.run();
    const [alphaSum] = await readFloats(coverage.alphaSum.buffer);
    const expected = count * amplitude;
    // The exact result is 3686.39990234375, with one float32 ULP of 2^-12.
    expect(
      Math.abs(alphaSum - expected),
      `slice alphaSum ${alphaSum}, expected ${expected}`
    ).toBeLessThanOrEqual(2 ** -12);
    expect(await readIntegers(coverage.count.buffer)).toEqual([count]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'weak attenuation after half opacity',
    rowCount: 4096,
    amplitude: (row: number) => (row === 0 ? 0.5 : 2 ** -26),
    settings: {minimumAlpha: 0, minimumOpacity: 0.500015},
    expectedCount: 4096
  },
  {
    name: 'weak attenuation at the capped floor tie',
    rowCount: 4,
    amplitude: (row: number) => [1, 1, 2 ** -26, 0.5][row],
    settings: {minimumAlpha: 0},
    expectedCount: 3
  },
  {
    name: 'ordinary alphas near the floor',
    rowCount: 16,
    amplitude: () => 0.45883044600486755,
    settings: {},
    expectedCount: 16
  }
])('preserves transmittance and the ordered stop row for $name', async ({
  name,
  rowCount,
  amplitude,
  settings,
  expectedCount
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadSinglePixelRows(
      fixture,
      perspective,
      getCentredRecords(rowCount, amplitude)
    );
    const [reference] = compositeSplatImageOnCPU(source.reference, settings);
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({frame: source.port, ...settings, output: coverage.output})
    );
    await fixture.run();
    expect(reference.contributions).toHaveLength(expectedCount);
    expect(
      await readIntegers(coverage.count.buffer),
      `${name}: reference T ${reference.transmittance}`
    ).toEqual([expectedCount]);
    expect(
      await readIntegers(coverage.validity.buffer),
      `${name}: reference opacity ${reference.opacity}`
    ).toEqual([1]);
    const [opacity] = await readFloats(coverage.opacity.buffer, 12);
    const [transmittance] = await readFloats(coverage.transmittance.buffer);
    expect(
      Math.abs(opacity - reference.opacity),
      `${name}: opacity ${opacity}, expected ${reference.opacity}`
    ).toBeLessThanOrEqual(1e-7);
    expect(
      Math.abs(transmittance - reference.transmittance),
      `${name}: T ${transmittance}, expected ${reference.transmittance}`
    ).toBeLessThanOrEqual(1e-7);
    expectCoverageValue(
      (await readFloats(coverage.alphaSum.buffer))[0],
      reference.contributions.reduce((sum, visit) => sum + visit.alpha, 0),
      `${name}: alphaSum`
    );
  } finally {
    fixture.destroy();
  }
});

it('carries displacement subtraction residuals along a thin diagonal slice conic', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const source = uploadSinglePixelRows(
      fixture,
      slice,
      new Float32Array([
        -63.500003814697266, -63.515621185302734, 0, 4096, -4095.999755859375, 4096, 1, 192
      ])
    );
    const [reference] = compositeSplatImageOnCPU(source.reference);
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({frame: source.port, minimumOpacity: 0.2231, output: coverage.output})
    );
    await fixture.run();
    const [opacity] = await readFloats(coverage.opacity.buffer, 12);
    // Rounding the two displacements first would give 0.22307569, below the validity threshold.
    expectCoverageValue(opacity, reference.opacity, 'opacity of the packed thin conic');
    expect(
      await readIntegers(coverage.validity.buffer),
      `opacity ${opacity}, reference ${reference.opacity}`
    ).toEqual([1]);
  } finally {
    fixture.destroy();
  }
});
