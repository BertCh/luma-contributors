// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getSplatSliceCamera,
  getSplatTileLayout,
  getSplatVerticalSectionCamera,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  GPUSplatCoverage,
  GPUSplatFrame,
  GPUSplatToVoxelGrid,
  type GPUSplatSliceCamera
} from '@luma-contributors/analysis/splat-analysis';
import {GPUSplatAttributeRaster} from '../../src/splat-analysis/operations/gpu-splat-attribute-raster';
import {
  getGPUSplatCrossSectionParameterValues,
  getGPUSplatCrossSectionPosition,
  GPUSplatCrossSection,
  type GPUSplatCrossSectionSettings
} from '../../src/splat-analysis/operations/gpu-splat-cross-section';
import {
  getSplatCompositeNodes,
  prepareSplatComposite
} from '../../src/splat-analysis/operations/splat-composite-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import fieldOracle from './gpu-splat-cross-section-oracle.json';
import {
  LEGACY_ATTRIBUTE_SUM_WGSL,
  LEGACY_SECTION_COLOR_SUM_WGSL
} from './reference/legacy-splat-weighted-sum-wgsl';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  getSplatTestTerrainElevation,
  makeSplatTestRandomScene,
  packSplatTestColorsAsUnorm8,
  packSplatTestScene,
  SPLAT_TEST_TERRAIN_BOX,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';
import {
  CROSS_SECTION_CANCELLATION,
  CROSS_SECTION_OPPOSITE_WORD_CANCELLATION,
  ROUNDED_PRODUCT_CANCELLATION
} from './reference/splat-weighted-sum-oracle';

const FLOAT_TOLERANCE = 3e-5;
const MISSING = 0xffffffff;
const DEFAULT_SETTINGS = {minimumAlpha: 1 / 255, minimumOpacity: 1 / 255};
type Fixture = ReturnType<typeof makeSpatialFixture>;
type SectionSize = {width: number; height: number};

function expectFloat(actual: number, expected: number, label: string, tolerance = FLOAT_TOLERANCE) {
  expect(Number.isFinite(actual), `${label} must be finite, received ${actual}`).toBe(true);
  expect(
    Math.abs(actual - expected),
    `${label}: received ${actual}, expected ${expected}`
  ).toBeLessThanOrEqual(tolerance);
}

async function withFixture(run: (fixture: Fixture) => Promise<void>) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    await run(fixture);
  } finally {
    fixture.destroy();
  }
}

function addSection(
  fixture: Fixture,
  referenceScene: SplatReferenceScene,
  camera: GPUSplatSliceCamera,
  {width, height}: SectionSize,
  options: {
    thresholds?: GPUSplatCrossSectionSettings;
    maximumTileSplats?: number;
    pairCapacity?: number;
    supportSigma?: number;
    unormColors?: boolean;
    minimal?: boolean;
    fixedThresholds?: boolean;
    aliasOccupancyWithScene?: boolean;
  } = {}
) {
  const packed = packSplatTestScene(referenceScene);
  const rowCount = packed.opacities.length;
  const rotationWords = fixture.view('float32', rowCount ? packed.rotations : new Float32Array(4));
  const colors =
    packed.colors && !options.unormColors ? fixture.view('float32', packed.colors) : undefined;
  const unormColors =
    packed.colors && options.unormColors ? packSplatTestColorsAsUnorm8(packed.colors) : undefined;
  const unormColorWords = unormColors
    ? fixture.view('uint32', new Uint32Array(unormColors.buffer))
    : undefined;
  const mask = packed.mask ? fixture.view('uint32', packed.mask) : undefined;
  const opacityWords = fixture.view('float32', packed.opacities);
  const scene = {
    positions: fixture.view('float32x3', packed.positions).view,
    scales: fixture.view('float32x3', packed.scales).view,
    rotations: fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: rowCount
    }),
    opacities: opacityWords.view,
    colors: colors
      ? fixture.graph.createDataView(colors.view.buffer, {format: 'float32x4', length: rowCount})
      : unormColorWords
        ? fixture.graph.createDataView(unormColorWords.view.buffer, {
            format: 'unorm8x4',
            length: rowCount
          })
        : undefined,
    semanticIds: packed.semanticIds
      ? fixture.view('uint32', packed.semanticIds, 4).view
      : undefined,
    mask: mask?.view
  };
  const tileSize = 8;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
  const frameOverflow = fixture.view('uint32', new Uint32Array(1));
  const pairCapacity = options.pairCapacity ?? rowCount * tileCount;
  const recordWords = fixture.view(
    'float32',
    new Float32Array(Math.max(1, rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
  ).view;
  const pairWords = fixture.view('uint32', new Uint32Array(Math.max(1, pairCapacity))).view;
  const frame = new GPUSplatFrame({
    scene,
    width,
    height,
    tileSize,
    cameraKind: camera.kind,
    cameraParameters: cameraParameters.view,
    supportSigma: options.supportSigma,
    output: {
      records: rowCount
        ? recordWords
        : fixture.graph.createDataView(recordWords.buffer, {
            format: 'float32',
            length: 0,
            byteOffset: 4
          }),
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows: pairCapacity
        ? pairWords
        : fixture.graph.createDataView(pairWords.buffer, {
            format: 'uint32',
            length: 0,
            byteOffset: 4
          }),
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: frameOverflow.view
      }
    }
  });

  const pixelCount = width * height;
  const floatRaster = (stride: number, offset = 0) =>
    fixture.view('float32', new Float32Array(pixelCount * stride).fill(NaN), offset);
  const integerRaster = () => fixture.view('uint32', new Uint32Array(pixelCount).fill(123));
  const fieldDensity = floatRaster(1, 12);
  const occupancy = floatRaster(1, 4);
  const colorWords = floatRaster(4, 8);
  const validity = integerRaster();
  const contributingCount = integerRaster();
  const dominantFieldRows = integerRaster();
  const dominantFieldSemanticIds = integerRaster();
  const candidateOverflow = fixture.view('uint32', new Uint32Array([123]), 4);
  const thresholds = {...DEFAULT_SETTINGS, ...options.thresholds};
  const parameters = fixture.view('float32', getGPUSplatCrossSectionParameterValues(thresholds));
  fixture.graph.add(frame);
  fixture.graph.add(
    new GPUSplatCrossSection({
      frame: frame.port,
      scene: options.minimal && !options.aliasOccupancyWithScene ? undefined : scene,
      ...(options.fixedThresholds ? thresholds : {parameters: parameters.view}),
      maximumTileSplats: options.maximumTileSplats,
      output: {
        fieldDensity: fieldDensity.view,
        occupancy: options.aliasOccupancyWithScene ? scene.opacities : occupancy.view,
        validity: validity.view,
        ...(options.minimal
          ? {}
          : {
              contributingCount: contributingCount.view,
              colors: scene.colors
                ? fixture.graph.createDataView(colorWords.view.buffer, {
                    format: 'float32x4',
                    length: pixelCount,
                    byteOffset: 8
                  })
                : undefined,
              dominantFieldRows: dominantFieldRows.view,
              dominantFieldSemanticIds: scene.semanticIds
                ? dominantFieldSemanticIds.view
                : undefined
            }),
        status: {candidateOverflow: candidateOverflow.view}
      }
    })
  );
  return {
    frame,
    cameraParameters,
    opacityWords,
    rotationWords,
    sourceColorWords: colors,
    frameOverflow,
    parameters,
    mask,
    packed,
    scene,
    thresholds,
    tileSize,
    fieldDensity,
    occupancy,
    colorWords,
    validity,
    contributingCount,
    dominantFieldRows,
    dominantFieldSemanticIds,
    candidateOverflow
  };
}

function centeredSlice(
  size: number,
  pixelSize: number,
  columnDirection: readonly [number, number, number] = [1, 0, 0],
  rowDirection: readonly [number, number, number] = [0, 1, 0],
  origin: readonly [number, number, number] = [0, 0, 0]
): GPUSplatSliceCamera {
  const camera = getSplatSliceCamera({origin, columnDirection, rowDirection, pixelSize});
  return {...camera, principalPoint: [size / 2, size / 2]};
}

function makeSingleSplat(scales: readonly [number, number, number]): SplatReferenceScene {
  return {positions: [0, 0, 0], scales, rotations: [1, 0, 0, 0], opacities: [0.8]};
}

it('labels the packed slice plane that the frame samples', () =>
  withFixture(async fixture => {
    const normalScale = 2 ** -15;
    const planeElevation = 1000;
    const camera = getSplatSliceCamera({
      origin: [0, 0, planeElevation + normalScale],
      columnDirection: [1, 0, 0],
      rowDirection: [0, 1, 0],
      pixelSize: 1
    });
    const section = addSection(
      fixture,
      {...makeSingleSplat([1, 1, normalScale]), positions: [0.5, 0.5, planeElevation]},
      camera,
      {width: 1, height: 1}
    );
    await fixture.run();
    const position = getGPUSplatCrossSectionPosition(camera, 0, 0);
    expect(position).toEqual([0.5, 0.5, planeElevation]);
    const distanceInSigmas = (position[2] - planeElevation) / normalScale;
    // The packed translation is exactly -1000. At the centred pixel Q = 0, so
    // there is only the normal attenuation. Using the authored plane gives exp(-1/2).
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([
      Math.fround(0.8 * Math.exp(-0.5 * distanceInSigmas ** 2))
    ]);
    expect(await readIntegers(section.validity.buffer)).toEqual([1]);
  }));

it.each([
  {name: 'quarter complement', alphas: [0.75, 0.75 - 2 ** -24], threshold: 0.9375},
  {
    name: 'two float32 0.6 alphas',
    alphas: [Math.fround(0.6), Math.fround(0.6)],
    threshold: 0.8400000333786011
  }
])('agrees with coverage at the $name opacity boundary and on replay', ({alphas, threshold}) =>
  withFixture(async fixture => {
    const section = addSection(
      fixture,
      {
        positions: [0, 0, 0, 0, 0, 0],
        scales: [1, 1, 1, 1, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: alphas,
        colors: [1, 0, 0, 1, 0, 1, 0, 1],
        semanticIds: [7, 9]
      },
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {thresholds: {minimumOpacity: threshold}}
    );
    const coverageOpacity = fixture.view('float32', new Float32Array([NaN]));
    const coverageValidity = fixture.view('uint32', new Uint32Array([123]));
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: section.frame.port,
        parameters: section.parameters.view,
        output: {
          opacity: coverageOpacity.view,
          validity: coverageValidity.view,
          status: {candidateOverflow: fixture.view('uint32', new Uint32Array(1)).view}
        }
      })
    );
    const exactOpacity = 1 - (1 - alphas[0]) * (1 - alphas[1]);
    expect(exactOpacity).toBeLessThan(threshold);
    expect(Math.fround(exactOpacity)).toBe(threshold);
    await fixture.run();
    expect(await readFloats(coverageOpacity.buffer)).toEqual([threshold]);
    expect(await readIntegers(coverageValidity.buffer)).toEqual([0]);
    expect(await readIntegers(section.validity.buffer)).toEqual([0]);
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([0]);
    expect(await readFloats(section.occupancy.buffer, 4)).toEqual([0]);
    expect(await readFloats(section.colorWords.buffer, 8)).toEqual([0, 0, 0, 0]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([0]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([MISSING]);
    expect(await readIntegers(section.dominantFieldSemanticIds.buffer)).toEqual([MISSING]);

    // Two exact quarters of remaining transparency multiply to 1/16.
    section.opacityWords.buffer.write(new Float32Array([0.75, 0.75]));
    section.parameters.buffer.write(
      getGPUSplatCrossSectionParameterValues({minimumOpacity: 0.9375})
    );
    await fixture.run();
    expect(await readIntegers(coverageValidity.buffer)).toEqual([1]);
    expect(await readIntegers(section.validity.buffer)).toEqual([1]);
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([1.5]);
    expect(await readFloats(section.occupancy.buffer, 4)).toEqual([0.9375]);
    expect(await readFloats(section.colorWords.buffer, 8)).toEqual([0.5, 0.5, 0, 0.9375]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([2]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([0]);
    expect(await readIntegers(section.dominantFieldSemanticIds.buffer)).toEqual([7]);

    section.opacityWords.buffer.write(new Float32Array(2));
    section.parameters.buffer.write(
      getGPUSplatCrossSectionParameterValues({minimumAlpha: 0, minimumOpacity: 0})
    );
    await fixture.run();
    expect(await readIntegers(coverageValidity.buffer), 'zero-weight visits').toEqual([0]);
    expect(await readIntegers(section.validity.buffer), 'zero-weight visits').toEqual([0]);
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([0]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([0]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([MISSING]);
  }));

it('keeps field density and field dominance distinct from capped products on the same slice', () =>
  withFixture(async fixture => {
    const section = addSection(
      fixture,
      {
        positions: [0, 0, 0, 0, 0, 0],
        scales: [1, 1, 1, 1, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [0.995, 1],
        semanticIds: [7, 9],
        mask: [1, 1]
      },
      centeredSlice(1, 1),
      {width: 1, height: 1}
    );
    const scalar = () => fixture.view('float32', new Float32Array([NaN]));
    const word = () => fixture.view('uint32', new Uint32Array([123]));
    const alphaSum = scalar();
    const coverageOpacity = scalar();
    const attributeRows = word();
    const attributeClasses = word();
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: section.frame.port,
        output: {
          opacity: coverageOpacity.view,
          alphaSum: alphaSum.view,
          status: {candidateOverflow: word().view}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatAttributeRaster({
        frame: section.frame.port,
        scene: section.scene,
        output: {
          dominantRows: attributeRows.view,
          dominantSemanticIds: attributeClasses.view,
          validity: word().view,
          status: {candidateOverflow: word().view}
        }
      })
    );
    await fixture.run();
    // Both alphas cap at the same float32 value. The uncapped sum rounds only after addition.
    expect(await readFloats(alphaSum.buffer)).toEqual([Math.fround(2 * Math.fround(0.99))]);
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([
      Math.fround(Math.fround(0.995) + 1)
    ]);
    expect(await readIntegers(attributeRows.buffer)).toEqual([0]);
    expect(await readIntegers(attributeClasses.buffer)).toEqual([7]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([1]);
    expect(await readIntegers(section.dominantFieldSemanticIds.buffer)).toEqual([9]);

    section.mask!.buffer.write(new Uint32Array([0, 1]));
    await fixture.run();
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([1]);
    expect(await readFloats(alphaSum.buffer)).toEqual([Math.fround(0.99)]);
    expect(await readFloats(coverageOpacity.buffer)).toEqual([Math.fround(0.99)]);
    expect(await readFloats(section.occupancy.buffer, 4)).toEqual([Math.fround(0.99)]);
  }));

it('samples the isotropic cross section and attenuates every pixel for a one-sigma offset', () =>
  withFixture(async fixture => {
    const size = 9;
    const camera = centeredSlice(size, 0.25);
    const section = addSection(
      fixture,
      makeSingleSplat([1, 1, 1]),
      camera,
      {width: size, height: size},
      {minimal: true}
    );
    await fixture.run();
    const centered = await readFloats(section.fieldDensity.buffer, 12);
    const offsetCamera = centeredSlice(size, 0.25, [1, 0, 0], [0, 1, 0], [0, 0, 1]);
    section.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(offsetCamera));
    await fixture.run();
    const offset = await readFloats(section.fieldDensity.buffer, 12);
    // Projecting instead of restricting drops the off-plane exp(-1/2) factor.
    for (let pixel = 0; pixel < centered.length; pixel++) {
      const column = pixel % size;
      const row = Math.floor(pixel / size);
      const [horizontal, vertical] = getGPUSplatCrossSectionPosition(camera, column, row);
      const expected = 0.8 * Math.exp(-0.5 * (horizontal ** 2 + vertical ** 2));
      expectFloat(centered[pixel], expected, `centred density at ${column},${row}`);
      expectFloat(offset[pixel], expected * Math.exp(-0.5), `offset density at ${column},${row}`);
    }
    expect(centered.every(value => value > 0)).toBe(true);
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
  }));

function getHalfMaximumWidth(density: number[], center: number, stride: number, step: number) {
  const half = density[center] / 2;
  for (let sample = 1; sample <= 20; sample++) {
    const upper = density[center + sample * stride];
    if (upper <= half) {
      const lower = density[center + (sample - 1) * stride];
      return 2 * step * (sample - 1 + (lower - half) / (lower - upper));
    }
  }
  throw new Error(
    `No half-maximum crossing for stride ${stride}, centre density ${density[center]}`
  );
}

it('recovers the long and short half-maximum widths and the sign of a rotated ellipse', () =>
  withFixture(async fixture => {
    const size = 41;
    const step = 0.25;
    const middle = Math.floor(size / 2);
    const center = middle * size + middle;
    const camera = centeredSlice(size, step);
    const section = addSection(
      fixture,
      makeSingleSplat([3, 1, 1]),
      camera,
      {width: size, height: size},
      {minimal: true}
    );
    const shortWidth = 2 * Math.sqrt(2 * Math.log(2));
    // Linear interpolation on this 0.25-unit sample grid has <0.012 scene-unit error.
    const widthTolerance = 0.012;
    await fixture.run();
    const along = await readFloats(section.fieldDensity.buffer, 12);
    expectFloat(
      getHalfMaximumWidth(along, center, 1, step),
      3 * shortWidth,
      'long width',
      widthTolerance
    );
    expectFloat(
      getHalfMaximumWidth(along, center, size, step),
      shortWidth,
      'short width',
      widthTolerance
    );

    section.cameraParameters.buffer.write(
      getGPUSplatCameraParameterValues(centeredSlice(size, step, [0, 1, 0], [0, 0, 1]))
    );
    await fixture.run();
    const across = await readFloats(section.fieldDensity.buffer, 12);
    expectFloat(
      getHalfMaximumWidth(across, center, 1, step),
      shortWidth,
      'circular column width',
      widthTolerance
    );
    expectFloat(
      getHalfMaximumWidth(across, center, size, step),
      shortWidth,
      'circular row width',
      widthTolerance
    );

    section.cameraParameters.buffer.write(getGPUSplatCameraParameterValues(camera));
    section.rotationWords.buffer.write(
      new Float32Array([Math.cos(Math.PI / 8), 0, 0, Math.sin(Math.PI / 8)])
    );
    await fixture.run();
    const rotated = await readFloats(section.fieldDensity.buffer, 12);
    // A transposed quaternion rotation reverses the conic cross term and swaps these samples.
    expectFloat(rotated[center + 4 * size + 4], 0.8 * Math.exp(-1 / 9), 'positive diagonal');
    expectFloat(rotated[center + 4 * size - 4], 0.8 * Math.exp(-1), 'negative diagonal');
  }));

it('locates the sloping ground and elevated box in a vertical section', () =>
  withFixture(async fixture => {
    const vertical = getSplatVerticalSectionCamera({
      start: [0, 3.5],
      end: [8, 3.5],
      topElevation: 6,
      bottomElevation: 0,
      pixelSize: 0.125
    });
    const {camera, width, height} = vertical;
    const section = addSection(fixture, SPLAT_TEST_TERRAIN_SCENE, camera, vertical);
    await fixture.run();
    const density = await readFloats(section.fieldDensity.buffer, 12);
    const semantic = await readIntegers(section.dominantFieldSemanticIds.buffer);
    for (let column = 0; column < width; column++) {
      let groundRow = -1;
      let groundDensity = 0;
      for (let row = 28; row < height; row++) {
        const value = density[row * width + column];
        expect(Number.isFinite(value), `ground scan at ${column},${row} received ${value}`).toBe(
          true
        );
        if (value > groundDensity) {
          groundRow = row;
          groundDensity = value;
        }
      }
      expect(groundDensity, `column ${column} ground peak ${groundDensity}`).toBeGreaterThan(0.25);
      const [east, north, elevation] = getGPUSplatCrossSectionPosition(camera, column, groundRow);
      // Ground splats are discrete one-unit samples, with shift up to half a cell plus
      // half a section pixel. The plane rises one eighth scene unit per eastward cell.
      expectFloat(
        elevation,
        getSplatTestTerrainElevation(east, north),
        `ground elevation at east ${east}`,
        0.125
      );
      expect(semantic[groundRow * width + column], `ground class at east ${east}`).toBe(0);
      const boxRow = 12;
      const boxIndex = boxRow * width + column;
      if (east >= SPLAT_TEST_TERRAIN_BOX.minimum[0] && east <= SPLAT_TEST_TERRAIN_BOX.maximum[0]) {
        expect(semantic[boxIndex], `box class at east ${east}`).toBe(1);
        expect(density[boxIndex], `box density at east ${east}`).toBeGreaterThan(0.4);
      }
      if (column === 0 || column === width - 1) {
        expect(semantic[boxIndex], `box-height class outside box at east ${east}`).toBe(MISSING);
      }
    }
  }));

it('matches the independent float64 3D Gaussian field and the seeded float64 compositing oracle', () =>
  withFixture(async fixture => {
    const size = {width: 13, height: 9};
    const camera = getSplatSliceCamera({
      origin: [-1.85, 3.4, 1.75],
      columnDirection: [0.6, 0.8, 0],
      rowDirection: [0, 0, -1],
      pixelSize: 0.4
    });
    const supportSigma = 8;
    const section = addSection(fixture, makeSplatTestRandomScene(), camera, size, {
      thresholds: {minimumAlpha: 1e-7, minimumOpacity: 0},
      supportSigma
    });
    await fixture.run();
    const [density, occupancy, colors, count, validity, dominantFieldRows, semantic] =
      await Promise.all([
        readFloats(section.fieldDensity.buffer, 12),
        readFloats(section.occupancy.buffer, 4),
        readFloats(section.colorWords.buffer, 8),
        readIntegers(section.contributingCount.buffer),
        readIntegers(section.validity.buffer),
        readIntegers(section.dominantFieldRows.buffer),
        readIntegers(section.dominantFieldSemanticIds.buffer)
      ]);
    const reference = computeSplatFrameOnCPU(section.packed, camera, {
      ...size,
      tileSize: section.tileSize,
      supportSigma
    });
    const minimumAlpha = Math.fround(section.thresholds.minimumAlpha);
    const expectedImage = compositeSplatImageOnCPU(reference, {minimumAlpha, ordered: false});
    const packedCamera = getGPUSplatCameraParameterValues(camera);
    // The shared scene has opacity < 0.9, so its uncapped field values equal these reference alphas.
    for (const [pixel, expected] of expectedImage.entries()) {
      const column = pixel % size.width;
      const row = Math.floor(pixel / size.width);
      const label = `pixel ${column},${row}`;
      const [east, north, elevation] = getGPUSplatCrossSectionPosition(camera, column, row);
      const cameraCoordinate = (axis: number) =>
        packedCamera[axis] * east +
        packedCamera[4 + axis] * north +
        packedCamera[8 + axis] * elevation +
        packedCamera[12 + axis];
      // Forward-project the label through the packed camera. These scene coordinates and
      // reciprocal pixel scales are single-digit, so 1e-12 covers float64 roundoff.
      expectFloat(
        cameraCoordinate(0) * packedCamera[16] + packedCamera[18],
        column + 0.5,
        `${label} column`,
        1e-12
      );
      expectFloat(
        cameraCoordinate(1) * packedCamera[17] + packedCamera[19],
        row + 0.5,
        `${label} row`,
        1e-12
      );
      expectFloat(cameraCoordinate(2), 0, `${label} plane distance`, 1e-12);
      // The GPU clips individual tails below 1e-7; even 200 omitted tails cost at most 2e-5.
      expectFloat(density[pixel], fieldOracle.density[pixel], `${label} direct 3D density`, 1e-4);

      let total = 0;
      let transmittance = 1;
      let best = -1;
      let bestRow = MISSING;
      const rgb = [0, 0, 0];
      for (const {row: sourceRow, alpha} of expected.contributions) {
        total += alpha;
        transmittance *= 1 - alpha;
        if (alpha > best || (alpha === best && sourceRow < bestRow)) {
          best = alpha;
          bestRow = sourceRow;
        }
        for (let channel = 0; channel < 3; channel++) {
          rgb[channel] += alpha * section.packed.colors![4 * sourceRow + channel];
        }
      }
      expectFloat(density[pixel], total, `${label} restricted density`);
      expectFloat(occupancy[pixel], 1 - transmittance, `${label} occupancy`);
      for (let channel = 0; channel < 3; channel++) {
        // Relative weight error is largest in the far tails where the total is near the cutoff.
        expectFloat(
          colors[4 * pixel + channel],
          total ? rgb[channel] / total : 0,
          `${label} colour channel ${channel}`,
          1e-4
        );
      }
      expectFloat(colors[4 * pixel + 3], 1 - transmittance, `${label} colour alpha`);
      expect(count[pixel], `${label} count`).toBe(expected.contributions.length);
      expect(validity[pixel], `${label} validity`).toBe(total > 0 ? 1 : 0);
      expect(dominantFieldRows[pixel], `${label} row`).toBe(bestRow);
      expect(semantic[pixel], `${label} semantic ID`).toBe(
        bestRow === MISSING ? MISSING : section.packed.semanticIds![bestRow]
      );
    }
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
  }));

function makeStrongScene(): SplatReferenceScene {
  return {
    positions: new Array<number>(12).fill(0),
    scales: new Array<number>(12).fill(1),
    rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
    opacities: [0.995, 1, 1, 0.992],
    colors: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0],
    semanticIds: [23, 17, 29, 11],
    mask: [1, 1, 1, 1]
  };
}

it('uses uncapped density, colour weights and dominance after saturation and republishes thresholds', () =>
  withFixture(async fixture => {
    const section = addSection(
      fixture,
      makeStrongScene(),
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {unormColors: true}
    );
    async function readOutput() {
      const [density, occupancy, colors, count, validity, rows, classes, overflow] =
        await Promise.all([
          readFloats(section.fieldDensity.buffer, 12),
          readFloats(section.occupancy.buffer, 4),
          readFloats(section.colorWords.buffer, 8),
          readIntegers(section.contributingCount.buffer),
          readIntegers(section.validity.buffer),
          readIntegers(section.dominantFieldRows.buffer),
          readIntegers(section.dominantFieldSemanticIds.buffer),
          readIntegers(section.candidateOverflow.buffer, 4)
        ]);
      return {density, occupancy, colors, count, validity, rows, classes, overflow};
    }

    await fixture.run();
    const first = await readOutput();
    // Capping the field, terminating on opacity, or using capped alpha for dominance all fail.
    const total = 0.995 + 1 + 1 + 0.992;
    expectFloat(first.density[0], total, 'uncapped field');
    expectFloat(first.occupancy[0], 1 - 0.01 ** 4, 'capped complement product');
    const expectedColors = [
      (0.995 + 0.992) / total,
      (1 + 0.992) / total,
      (1 + 0.992) / total,
      1 - 0.01 ** 4
    ];
    for (let channel = 0; channel < expectedColors.length; channel++) {
      expectFloat(first.colors[channel], expectedColors[channel], `unorm8 colour ${channel}`, 1e-6);
    }
    expect(first.count).toEqual([4]);
    expect(first.validity).toEqual([1]);
    expect(first.rows).toEqual([1]);
    expect(first.classes).toEqual([17]);
    expect(first.overflow).toEqual([0]);

    section.mask!.buffer.write(new Uint32Array([1, 0, 0, 0]));
    section.parameters.buffer.write(getGPUSplatCrossSectionParameterValues({minimumOpacity: 1}));
    await fixture.run();
    expect(await readOutput()).toEqual({
      density: [0],
      occupancy: [0],
      colors: [0, 0, 0, 0],
      count: [0],
      validity: [0],
      rows: [MISSING],
      classes: [MISSING],
      overflow: [0]
    });
    section.parameters.buffer.write(getGPUSplatCrossSectionParameterValues({minimumOpacity: 0.5}));
    await fixture.run();
    const third = await readOutput();
    expectFloat(third.density[0], 0.995, 'restored density after threshold change');
    expectFloat(third.occupancy[0], 0.99, 'single saturated occupancy', 1e-6);
    expectFloat(third.colors[3], 0.99, 'single saturated colour alpha', 1e-6);
    expect(third.count).toEqual([1]);
    expect(third.validity).toEqual([1]);
    expect(third.rows).toEqual([0]);
    expect(third.classes).toEqual([23]);

    section.mask!.buffer.write(new Uint32Array([0, 1, 0, 0]));
    section.parameters.buffer.write(
      getGPUSplatCrossSectionParameterValues({minimumAlpha: 1, minimumOpacity: 0})
    );
    await fixture.run();
    const aboveCap = await readOutput();
    expect(aboveCap.count, 'eligibility applies the shared capped-alpha threshold').toEqual([0]);
    expect(aboveCap.validity).toEqual([0]);
    expect(aboveCap.density).toEqual([0]);
  }));

it('flags frame overflow and the independent tile cap, then clears status and outputs on replay', () =>
  withFixture(async fixture => {
    const section = addSection(
      fixture,
      makeStrongScene(),
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {maximumTileSplats: 1, pairCapacity: 2}
    );
    await fixture.run();
    expect(await readIntegers(section.frameOverflow.buffer), 'frame dropped two pairs').toEqual([
      1
    ]);
    expect(
      await readIntegers(section.candidateOverflow.buffer, 4),
      'frame and tile are truncated'
    ).toEqual([1]);

    section.mask!.buffer.write(new Uint32Array([1, 1, 0, 0]));
    await fixture.run();
    expect(await readIntegers(section.frameOverflow.buffer), 'frame fits both rows').toEqual([0]);
    expect(
      await readIntegers(section.candidateOverflow.buffer, 4),
      'tile remains truncated'
    ).toEqual([1]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([1]);
    expectFloat((await readFloats(section.fieldDensity.buffer, 12))[0], 0.995, 'kept prefix');

    section.mask!.buffer.write(new Uint32Array([0, 0, 0, 0]));
    await fixture.run();
    expect(await readIntegers(section.candidateOverflow.buffer, 4), 'cleared overflow').toEqual([
      0
    ]);
    expect(await readIntegers(section.validity.buffer)).toEqual([0]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([0]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([MISSING]);
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([0]);
    expect(await readFloats(section.occupancy.buffer, 4)).toEqual([0]);
  }));

it('reports frame pair loss with a tile that fits the walk cap', () =>
  withFixture(async fixture => {
    const section = addSection(
      fixture,
      makeStrongScene(),
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {pairCapacity: 1, maximumTileSplats: 2}
    );
    await fixture.run();
    expect(await readIntegers(section.frameOverflow.buffer), 'frame dropped three pairs').toEqual([
      1
    ]);
    expect(
      await readIntegers(section.candidateOverflow.buffer, 4),
      'tile fits but frame is truncated'
    ).toEqual([1]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([1]);
  }));

it('rejects the scalar occupancy view when it would overwrite off-plane scene opacity', () =>
  withFixture(async fixture => {
    const scene = {...makeSingleSplat([1, 1, 1]), positions: [0, 0, 1], opacities: [1]};
    expect(() =>
      addSection(
        fixture,
        scene,
        centeredSlice(1, 1),
        {width: 1, height: 1},
        {
          minimal: true,
          aliasOccupancyWithScene: true
        }
      )
    ).toThrow(
      /^gpu-splat-cross-section outputs must not share buffers with inputs: output\.occupancy conflicts with scene\.opacities/
    );
  }));

it.each([
  {name: 'zero pair capacity', rowCount: 1, pairCapacity: 0, overflow: 1},
  {name: 'zero scene rows', rowCount: 0, pairCapacity: 1, overflow: 0}
])('publishes an empty section for $name with an unbindable empty view', ({
  rowCount,
  pairCapacity,
  overflow
}) =>
  withFixture(async fixture => {
    const scene = rowCount
      ? makeSingleSplat([1, 1, 1])
      : {
          positions: [],
          scales: [],
          rotations: [],
          opacities: []
        };
    const section = addSection(
      fixture,
      scene,
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {
        pairCapacity
      }
    );
    await fixture.run();
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([0]);
    expect(await readFloats(section.occupancy.buffer, 4)).toEqual([0]);
    expect(await readIntegers(section.validity.buffer)).toEqual([0]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([0]);
    expect(await readIntegers(section.dominantFieldRows.buffer)).toEqual([MISSING]);
    expect(await readIntegers(section.frameOverflow.buffer), 'frame status').toEqual([overflow]);
    expect(await readIntegers(section.candidateOverflow.buffer, 4), 'section status').toEqual([
      overflow
    ]);
  }));

it('retains 32 half-ULP contributions after 128 unit splats in density and RGB', () =>
  withFixture(async fixture => {
    const strongCount = 128;
    const faintCount = 32;
    const faintOpacity = 2 ** -17;
    const rowCount = strongCount + faintCount;
    const scene = {
      positions: new Array<number>(3 * rowCount).fill(0),
      scales: new Array<number>(3 * rowCount).fill(1),
      rotations: Array.from({length: rowCount}, () => [1, 0, 0, 0]).flat(),
      opacities: Array.from({length: rowCount}, (_, row) => (row < strongCount ? 1 : faintOpacity)),
      colors: Array.from({length: rowCount}, () => [1, 0.5, 0.25, 1]).flat()
    };
    const section = addSection(
      fixture,
      scene,
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {
        thresholds: {minimumAlpha: faintOpacity},
        fixedThresholds: true
      }
    );
    await fixture.run();
    // At 128, ties-to-even drops each faint term in a plain float32 sum. Even with a
    // corrected denominator, a plain RGB numerator would return a red value below 1.
    expectFloat(
      (await readFloats(section.fieldDensity.buffer, 12))[0],
      strongCount + faintCount * faintOpacity,
      'density including all half-ULP terms',
      2e-5
    );
    const colors = await readFloats(section.colorWords.buffer, 8);
    for (const [channel, expected] of [1, 0.5, 0.25].entries()) {
      expectFloat(colors[channel], expected, `weighted colour channel ${channel}`, 2e-7);
    }
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([rowCount]);
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
  }));

it('keeps a finite weighted RGB mean when the unscaled numerator overflows', () =>
  withFixture(async fixture => {
    const red = 2 ** 127;
    expect(Math.fround(red + red)).toBe(Infinity);
    const section = addSection(
      fixture,
      {
        positions: [0, 0, 0, 0, 0, 0],
        scales: [1, 1, 1, 1, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [1, 1],
        colors: [red, Infinity, -4, 1, red, 6, NaN, 1]
      },
      centeredSlice(1, 1),
      {width: 1, height: 1}
    );
    await fixture.run();
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([2]);
    expect(await readIntegers(section.validity.buffer)).toEqual([1]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([2]);
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
    const colors = await readFloats(section.colorWords.buffer, 8);
    expect(colors.slice(0, 3)).toEqual([red, 3, -2]);
  }));

it('preserves the visit-order color residual after cancelling large weighted terms', () =>
  withFixture(async fixture => {
    const red = [2 ** 112, -(2 ** 111), 1, 2 ** 25, -(2 ** 25)];
    const section = addSection(
      fixture,
      {
        positions: new Array<number>(red.length * 3).fill(0),
        scales: new Array<number>(red.length * 3).fill(1),
        rotations: red.flatMap(() => [1, 0, 0, 0]),
        opacities: [0.5, 1, 1, 1, 1],
        colors: red.flatMap(value => [value, -value, 0, 1])
      },
      centeredSlice(1, 1),
      {width: 1, height: 1}
    );

    await fixture.run();

    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([4.5]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([red.length]);
    const colors = await readFloats(section.colorWords.buffer, 8);
    expectFloat(colors[0], 1 / 4.5, 'red residual', 2e-7);
    expectFloat(colors[1], -1 / 4.5, 'green residual', 2e-7);
    expect(colors[2]).toBe(0);
  }));

it.each([
  {
    name: 'two zero words',
    ...CROSS_SECTION_CANCELLATION,
    blue: [...CROSS_SECTION_CANCELLATION.colors.slice(0, 4), 2 ** -78, 2 ** -103, -(2 ** -78)]
  },
  {
    name: 'opposite nonzero words',
    ...CROSS_SECTION_OPPOSITE_WORD_CANCELLATION,
    blue: CROSS_SECTION_OPPOSITE_WORD_CANCELLATION.colors
  }
])(
  'returns to unscaled color when the overflowing prefix leaves $name',
  ({colors, mean, density, blue}) =>
    withFixture(async fixture => {
      const section = addSection(
        fixture,
        {
          positions: colors.flatMap(() => [0, 0, 0]),
          scales: colors.flatMap(() => [1, 1, 1]),
          rotations: colors.flatMap(() => [1, 0, 0, 0]),
          opacities: colors.map(() => 1),
          colors: colors.flatMap((value, row) => [value, -value, blue[row], 0])
        },
        centeredSlice(1, 1),
        {width: 1, height: 1}
      );
      await fixture.run();
      // Keeping blue scaled after either cancelling prefix would put its residual below
      // the rounding-correction cutoff for a 25-bit exponent gap.
      const occupancy = Math.fround(1 - (1 / 100) ** colors.length);
      expect(await readFloats(section.colorWords.buffer, 8)).toEqual([
        mean,
        -mean,
        Math.fround(2 ** -103 / density),
        occupancy
      ]);
      expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([density]);
      expect(await readFloats(section.occupancy.buffer, 4)).toEqual([occupancy]);
      expect(await readIntegers(section.validity.buffer)).toEqual([1]);
      expect(await readIntegers(section.contributingCount.buffer)).toEqual([density]);
      expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
    })
);

it('matches the same-device legacy float32 words for ordinary product cancellation', () =>
  withFixture(async fixture => {
    const {alpha, value} = ROUNDED_PRODUCT_CANCELLATION;
    const section = addSection(
      fixture,
      {
        positions: [0, 0, 0, 0, 0, 0],
        scales: [1, 1, 1, 1, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [alpha, alpha],
        colors: [value, -value, 1, 1, -value, value, 1, 1]
      },
      centeredSlice(1, 1),
      {width: 1, height: 1}
    );
    const {graph, view} = fixture;
    const legacyColors = view('float32', new Float32Array(4).fill(NaN), 8);
    const legacyDensity = view('float32', Float32Array.of(NaN), 12);
    const legacySectionStatus = view('uint32', Uint32Array.of(123), 4);
    const legacySection = prepareSplatComposite({
      id: 'legacy-section-products',
      operation: 'GPUSplatCrossSection',
      frame: section.frame.port,
      parameters: section.parameters.view,
      inputs: {colorValues: section.scene.colors!},
      outputs: {
        fieldDensity: legacyDensity.view,
        colors: graph.createDataView(legacyColors.view.buffer, {
          format: 'float32x4',
          length: 1,
          byteOffset: 8
        })
      },
      candidateOverflow: legacySectionStatus.view,
      includePreciseCompositing: true,
      declarations: LEGACY_SECTION_COLOR_SUM_WGSL,
      initialize: /* wgsl */ `
var densitySum = vec2f(0.0);
let emptyColorSum = SplatSectionColorAccumulator(
  vec2f(0.0), false, 0x1.fffffep127f, -0x1.fffffep127f);
var redSum = emptyColorSum;
var greenSum = emptyColorSum;
var blueSum = emptyColorSum;`,
      visit: /* wgsl */ `
addSplatCompensated(&densitySum, rawAlpha);
if (rawAlpha > 0.0) {
  let sourceColor = readColorValues(row).rgb;
  let finite = vec3<bool>(
    isSplatFinite(sourceColor.r), isSplatFinite(sourceColor.g), isSplatFinite(sourceColor.b)
  );
  let color = select(vec3f(0.0), sourceColor, finite);
  let weightedColor = rawAlpha * color;
  redSum = addSplatSectionColor(redSum, color.r, weightedColor.r);
  greenSum = addSplatSectionColor(greenSum, color.g, weightedColor.g);
  blueSum = addSplatSectionColor(blueSum, color.b, weightedColor.b);
}`,
      finish: /* wgsl */ `
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, readParameters(1u), roundingMask);
let totalDensity = getSplatCompensated(densitySum);
writeFieldDensity(index, select(0.0, totalDensity, valid));
var rgb = vec3f(0.0);
if (valid && totalDensity >= 0x1p-126f) {
  let red = finishSplatSectionColorSum(redSum, totalDensity);
  let green = finishSplatSectionColorSum(greenSum, totalDensity);
  let blue = finishSplatSectionColorSum(blueSum, totalDensity);
  let colorSum = vec3f(red.x, green.x, blue.x);
  let mean = colorSum / totalDensity;
  rgb = vec3f(
    restoreSplatSectionColor(redSum, mean.r, red.y),
    restoreSplatSectionColor(greenSum, mean.g, green.y),
    restoreSplatSectionColor(blueSum, mean.b, blue.y)
  );
}
writeColors(index, vec4f(rgb, select(0.0, opacity, valid)));`
    });
    for (const node of getSplatCompositeNodes(graph, legacySection)) graph.add(node);

    const attribute = fixture.view('float32', Float32Array.of(value, -value)).view;
    const rasters = (['none', 'opacity'] as const).map(normalization => {
      const values = fixture.view('float32', Float32Array.of(NaN));
      const validity = fixture.view('uint32', Uint32Array.of(0));
      const candidateOverflow = fixture.view('uint32', Uint32Array.of(123));
      fixture.graph.add(
        new GPUSplatAttributeRaster({
          id: `rounded-products-${normalization}`,
          frame: section.frame.port,
          attribute,
          normalization,
          parameters: section.parameters.view,
          output: {
            values: values.view,
            validity: validity.view,
            status: {candidateOverflow: candidateOverflow.view}
          }
        })
      );
      const legacyValues = view('float32', Float32Array.of(NaN));
      const legacyValidity = view('uint32', Uint32Array.of(123));
      const legacyStatus = view('uint32', Uint32Array.of(123));
      const normalize = normalization === 'opacity';
      const legacyRaster = prepareSplatComposite({
        id: `legacy-attribute-products-${normalization}`,
        operation: 'GPUSplatAttributeRaster',
        frame: section.frame.port,
        parameters: section.parameters.view,
        inputs: {attributeValues: attribute},
        outputs: {values: legacyValues.view, validity: legacyValidity.view},
        candidateOverflow: legacyStatus.view,
        includePreciseCompositing: true,
        declarations: LEGACY_ATTRIBUTE_SUM_WGSL,
        initialize: /* wgsl */ `
var attributeSum0 = SplatAttributeAccumulator(
  vec2f(0.0), vec2f(0.0), 0x1.fffffep127f, -0x1.fffffep127f);
var attributeWeights = vec2f(0.0);
var skippedAttribute = false;`,
        visit: /* wgsl */ `
let positiveWeight = isSplatWeightGreater(visitWeight, vec2f(0.0));
if (positiveWeight) {
  let value = readAttributeValues(row);
  if (isSplatFinite(value)) {
    addSplatAttributeValue(&attributeSum0, value, weight);
    addSplatCompensated(&attributeWeights, weight);
  } else {
    skippedAttribute = true;
  }
}`,
        finish: /* wgsl */ `
let minimumOpacity = readParameters(1u);
let valid = hasPositiveWeight && splatReachesOpacity(remainingTransparency, minimumOpacity, roundingMask);
var validityWord = select(0u, 1u, valid);
var result = 0.0;
if (valid) {
  validityWord |= select(0u, 2u, skippedAttribute);
  let attributeWeight = getSplatCompensated(attributeWeights);
  if (attributeWeight >= 0x1p-126f) {
    let value = getSplatAttributeResult(attributeSum0, ${normalize ? 'attributeWeight' : '1.0'}, ${normalize});
    if (isSplatFinite(value)) {
      result = value;
    } else {
      validityWord |= 4u;
    }
  } else {
    validityWord |= 8u;
  }
}
writeValues(index, result);
writeValidity(index, validityWord);`
      });
      for (const node of getSplatCompositeNodes(graph, legacyRaster)) graph.add(node);
      return {values, validity, candidateOverflow, legacyValues, legacyValidity, legacyStatus};
    });
    await fixture.run();

    // Compare raw words because fusing can leave a residual and zero has two encodings.
    expect(await readIntegers(section.colorWords.buffer, 8)).toEqual(
      await readIntegers(legacyColors.buffer, 8)
    );
    expect(await readIntegers(section.fieldDensity.buffer, 12)).toEqual(
      await readIntegers(legacyDensity.buffer, 12)
    );
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual(
      await readIntegers(legacySectionStatus.buffer, 4)
    );
    const [, , , occupancy] = await readFloats(section.colorWords.buffer, 8);
    expect(occupancy).toBe(Math.fround(1 - (1 - alpha) ** 2));
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([2 * alpha]);
    expect(await readIntegers(section.validity.buffer)).toEqual([1]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([2]);
    expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
    for (const raster of rasters) {
      expect(await readIntegers(raster.values.buffer)).toEqual(
        await readIntegers(raster.legacyValues.buffer)
      );
      expect(await readIntegers(raster.validity.buffer)).toEqual(
        await readIntegers(raster.legacyValidity.buffer)
      );
      expect(await readIntegers(raster.candidateOverflow.buffer)).toEqual(
        await readIntegers(raster.legacyStatus.buffer)
      );
    }
  }));

it('preserves a large color times a tiny normal alpha in both slice products', () =>
  withFixture(async fixture => {
    const large = 2 ** 127;
    const thresholds = {minimumAlpha: 0, minimumOpacity: 0};
    const section = addSection(
      fixture,
      {
        positions: [0, 0, 0, 0, 0, 0],
        scales: [1, 1, 1, 1, 1, 1],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [2 ** -120, 0.5],
        colors: [large, -large, 0, 1, 0, 0, 0, 1]
      },
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {thresholds}
    );
    const values = fixture.view('float32', Float32Array.of(NaN));
    const validity = fixture.view('uint32', Uint32Array.of(0));
    fixture.graph.add(
      new GPUSplatAttributeRaster({
        ...thresholds,
        frame: section.frame.port,
        attribute: fixture.view('float32', Float32Array.of(large, 0)).view,
        normalization: 'none',
        output: {
          values: values.view,
          validity: validity.view,
          status: {candidateOverflow: fixture.view('uint32', Uint32Array.of(0)).view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    expect(await readFloats(values.buffer)).toEqual([128]);
    expect(await readIntegers(section.validity.buffer)).toEqual([1]);
    expect(await readIntegers(section.contributingCount.buffer)).toEqual([2]);
    expect(await readFloats(section.colorWords.buffer, 8)).toEqual([256, -256, 0, 0.5]);
  }));

it('preserves the ordinary weighted RGB words across signed colour and weight combinations', () =>
  withFixture(async fixture => {
    const opacities = [1, 0.5, 0.25, 0.25];
    const section = addSection(
      fixture,
      {
        positions: new Array<number>(12).fill(0),
        scales: new Array<number>(12).fill(1),
        rotations: opacities.flatMap(() => [1, 0, 0, 0]),
        opacities,
        colors: new Array<number>(16).fill(1)
      },
      centeredSlice(1, 1),
      {width: 1, height: 1}
    );
    for (let sample = 0; sample < 12; sample++) {
      const colors = Float32Array.from({length: 16}, (_, index) => {
        if (index % 4 === 3) return 1;
        return (((sample * 13 + index * 7) % 57) - 28) * 2 ** ((sample % 7) - 3);
      });
      section.sourceColorWords!.buffer.write(colors);
      await fixture.run();

      // The old expression is the compensated sum of float32 products, divided by
      // the raw density. These dyadic products and sums are exact in any visit order.
      const previous = Float32Array.from([0, 1, 2, 3], channel => {
        if (channel === 3) return 1 - (1 / 100) * 0.5 * 0.75 * 0.75;
        const numerator = opacities.reduce(
          (sum, weight, row) => sum + Math.fround(weight * colors[4 * row + channel]),
          0
        );
        return numerator / 2;
      });
      expect(await readIntegers(section.colorWords.buffer, 8), `sample ${sample}`).toEqual(
        Array.from(new Uint32Array(previous.buffer))
      );
      expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([2]);
      expect(await readFloats(section.occupancy.buffer, 4)).toEqual([previous[3]]);
      expect(await readIntegers(section.validity.buffer)).toEqual([1]);
      expect(await readIntegers(section.candidateOverflow.buffer, 4)).toEqual([0]);
    }
  }));

it('compares coincident section and voxel density with a below-threshold splat', () =>
  withFixture(async fixture => {
    const opacity = 1 / 512;
    const scene = {...makeSingleSplat([1, 1, 1]), opacities: [opacity]};
    const section = addSection(
      fixture,
      scene,
      centeredSlice(1, 1),
      {width: 1, height: 1},
      {
        thresholds: {minimumOpacity: 0}
      }
    );
    const voxelDensity = fixture.view('float32', new Float32Array([NaN]));
    const integer = () => fixture.view('uint32', new Uint32Array([123]));
    const voxelCount = integer();
    const voxelOverflow = integer();
    fixture.graph.add(
      new GPUSplatToVoxelGrid({
        scene: section.scene,
        grid: {origin: [-0.5, -0.5, -0.5], cellSize: 1, dimensions: [1, 1, 1]},
        output: {
          density: voxelDensity.view,
          count: voxelCount.view,
          status: {
            candidateOverflow: voxelOverflow.view,
            invalidCount: integer().view,
            approximation: integer().view,
            unresolvedCount: integer().view
          }
        }
      })
    );
    await fixture.run();
    expect(await readFloats(section.fieldDensity.buffer, 12)).toEqual([0]);
    expect(await readIntegers(section.validity.buffer)).toEqual([0]);
    expectFloat(
      (await readFloats(voxelDensity.buffer))[0],
      opacity,
      'in-support voxel density',
      1e-7
    );
    expect(await readIntegers(voxelCount.buffer)).toEqual([0]);
    expect(await readIntegers(voxelOverflow.buffer)).toEqual([0]);

    section.parameters.buffer.write(
      getGPUSplatCrossSectionParameterValues({minimumAlpha: 0, minimumOpacity: 0})
    );
    await fixture.run();
    expectFloat(
      (await readFloats(section.fieldDensity.buffer, 12))[0],
      opacity,
      'section with matching inclusion',
      1e-7
    );
  }));
