// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  getGPUSplatCameraParameterValues,
  getGPUSplatOrthomosaicParameterValues,
  getRasterGridAffineFromSplatGrid,
  getSplatNadirCamera,
  getSplatTileLayout,
  GPUSplatCoverage,
  GPUSplatFrame,
  GPUSplatOrthomosaic,
  GPU_SPLAT_DEFAULT_MINIMUM_ALPHA,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  type GPUSplatOrthomosaicOutput,
  type GPUSplatOrthomosaicProps,
  type GPUSplatRasterGrid
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import packedOracle from './gpu-splat-orthomosaic-oracle.json';
import {
  compositeSplatImageOnCPU,
  computeSplatFrameOnCPU,
  type SplatReferenceScene
} from './reference/splat-reference';
import {
  packSplatTestColorsAsUnorm8,
  packSplatTestScene,
  SPLAT_TEST_TERRAIN_GRID,
  SPLAT_TEST_TERRAIN_NADIR_CAMERA,
  SPLAT_TEST_TERRAIN_SCENE
} from './reference/splat-test-scenes';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type PackedScene = ReturnType<typeof packSplatTestScene> & {colors: Float32Array};

const COLOR_OFFSET = 12;
// Flat, centred closed forms have exact projection and exp(0). The largest RGB is 1.5
// and opacity is at least 0.4. Budget 32 half-ULPs at unit scale for input, weight, sum,
// and normalization roundings.
const CLOSED_FORM_COLOR_TOLERANCE = 32 * 2 ** -24;
// In the terrain fixture, squared pixel distances above 5 miss the alpha cutoff. There
// are at most 21 eligible terrain rows plus 18 box rows. With u = 2^-24, budgeting 8u
// relative conic error and 4u for exp and alpha multiplication gives about 7u absolute
// per alpha (max(s * exp(-s)) = 1/e). Both opacity and premultiplied RGB vary by at most
// the sum of alpha errors. Dividing by opacity >= 0.95 and allowing accumulation and
// UNORM decoding roundoff gives 4e-5 for these particular normalized channels.
const TERRAIN_COLOR_TOLERANCE = 4e-5;
const SINGLE_PIXEL_GRID = {westEdge: 0, northEdge: 1, cellSize: 1, width: 1, height: 1};
const TWO_SHEETS: SplatReferenceScene = {
  // The bottom sheet is row 0, so both bottom-up and row-order compositing give blue first.
  positions: [0.5, 0.5, 2, 0.5, 0.5, 5],
  scales: [0.7, 0.7, 0.03, 0.7, 0.7, 0.03],
  rotations: [1, 0, 0, 0, 1, 0, 0, 0],
  opacities: [0.9, 0.4],
  // Input colour alpha is irrelevant, even when transparent or nonfinite.
  colors: [0, 0, 1, 0, 1, 0, 0, Number.NaN]
};

function packReferenceScene(scene: SplatReferenceScene): PackedScene {
  const packed = packSplatTestScene(scene);
  if (!packed.colors) throw new Error('orthomosaic test scene needs a colour column');
  return {...packed, colors: packed.colors};
}

function uploadScene(fixture: Fixture, packed: PackedScene) {
  const rowCount = packed.opacities.length;
  const rotations = fixture.view('float32', packed.rotations);
  const colors = fixture.view('float32', packed.colors, COLOR_OFFSET);
  const opacities = fixture.view('float32', packed.opacities);
  const mask = fixture.view('uint32', packed.mask ?? new Uint32Array(rowCount).fill(1));
  return {
    scene: {
      positions: fixture.view('float32x3', packed.positions).view,
      scales: fixture.view('float32x3', packed.scales).view,
      rotations: fixture.graph.createDataView(rotations.view.buffer, {
        format: 'float32x4',
        length: rowCount
      }),
      opacities: opacities.view,
      colors: fixture.graph.createDataView(colors.view.buffer, {
        format: 'float32x4',
        length: rowCount,
        byteOffset: COLOR_OFFSET
      }),
      mask: mask.view
    },
    colors,
    opacities,
    mask
  };
}

function addFrame(
  fixture: Fixture,
  scene: ReturnType<typeof uploadScene>['scene'],
  grid: GPUSplatRasterGrid,
  {
    tileSize = 4,
    pairCapacity,
    lowPassVariance
  }: {
    tileSize?: number;
    pairCapacity?: number;
    lowPassVariance?: number;
  } = {}
) {
  const {width, height} = grid;
  const {tileCount} = getSplatTileLayout(width, height, tileSize);
  const rowCount = scene.positions.length;
  const camera = getSplatNadirCamera(grid, {topElevation: 8, bottomElevation: 0});
  const overflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const frame = new GPUSplatFrame({
    scene,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    width,
    height,
    tileSize,
    lowPassVariance,
    output: {
      records: fixture.view('float32', new Float32Array(rowCount * GPU_SPLAT_FRAME_RECORD_STRIDE))
        .view,
      tileOffsets: fixture.view('uint32', new Uint32Array(tileCount + 1)).view,
      sceneRows: fixture.view('uint32', new Uint32Array(pairCapacity ?? rowCount * tileCount)).view,
      status: {
        count: fixture.view('uint32', new Uint32Array(1)).view,
        requiredCount: fixture.view('uint32', new Uint32Array(1)).view,
        overflow: overflow.view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame, overflow};
}

function addMosaic(
  fixture: Fixture,
  props: Omit<GPUSplatOrthomosaicProps, 'output'>,
  packColors = true
) {
  const pixels = props.frame.width * props.frame.height;
  const colors = fixture.view(
    'float32',
    new Float32Array(4 * pixels).fill(Number.NaN),
    COLOR_OFFSET
  );
  const validity = fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff));
  const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]));
  const packedColors = packColors
    ? fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff), 4)
    : undefined;
  const output: GPUSplatOrthomosaicOutput = {
    colors: fixture.graph.createDataView(colors.view.buffer, {
      format: 'float32x4',
      length: pixels,
      byteOffset: COLOR_OFFSET
    }),
    validity: validity.view,
    packedColors: packedColors?.view,
    status: {candidateOverflow: candidateOverflow.view}
  };
  fixture.graph.add(new GPUSplatOrthomosaic({...props, output}));
  return {colors, validity, packedColors, candidateOverflow};
}

async function readMosaic(mosaic: ReturnType<typeof addMosaic>) {
  const [colors, validity, packedColors, candidateOverflow] = await Promise.all([
    readFloats(mosaic.colors.buffer, COLOR_OFFSET),
    readIntegers(mosaic.validity.buffer),
    mosaic.packedColors ? readIntegers(mosaic.packedColors.buffer, 4) : undefined,
    readIntegers(mosaic.candidateOverflow.buffer)
  ]);
  return {colors, validity, packedColors, candidateOverflow};
}

function expectRgba(
  colors: number[],
  pixel: number,
  expected: readonly number[],
  context: string,
  tolerance = CLOSED_FORM_COLOR_TOLERANCE
) {
  const actual = colors.slice(4 * pixel, 4 * pixel + 4);
  expect(actual.length, `${context}, pixel ${pixel} RGBA ${actual}`).toBe(4);
  for (const [channel, wanted] of expected.entries()) {
    const message = `${context}, pixel ${pixel}, channel ${channel}: got ${actual}, expected ${expected}`;
    expect(Number.isFinite(actual[channel]), message).toBe(true);
    expect(Math.abs(actual[channel] - wanted), message).toBeLessThanOrEqual(tolerance);
  }
}

it('composites red above blue, packs linear and sRGB, and replays settings and colours', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const uploaded = uploadScene(fixture, packReferenceScene(TWO_SHEETS));
    const {frame} = addFrame(fixture, uploaded.scene, SINGLE_PIXEL_GRID);
    const parameters = fixture.view('float32', getGPUSplatOrthomosaicParameterValues());
    const inputs = {frame: frame.port, scene: uploaded.scene, parameters: parameters.view};
    const premultiplied = addMosaic(fixture, {...inputs, id: 'linear', premultiplied: true});
    const straight = addMosaic(fixture, {...inputs, id: 'srgb', packedColorTransfer: 'srgb'});

    await fixture.run();
    let [linearResult, srgbResult] = await Promise.all([
      readMosaic(premultiplied),
      readMosaic(straight)
    ]);
    // A bottom-up walk would leave only 0.04 red. The top red sheet leaves 0.6 transmission
    // for blue, which contributes 0.6 * 0.9 = 0.54, giving total opacity 0.94.
    expectRgba(linearResult.colors, 0, [0.4, 0, 0.54, 0.94], 'red in front, premultiplied');
    expectRgba(srgbResult.colors, 0, [0.4 / 0.94, 0, 0.54 / 0.94, 0.94], 'red in front, straight');
    expect(linearResult.packedColors, 'linear RGBA8 from two sheets').toEqual([
      packedOracle.premultipliedLinear
    ]);
    expect(srgbResult.packedColors, 'sRGB RGBA8 from two sheets').toEqual([
      packedOracle.straightSrgb
    ]);
    for (const result of [linearResult, srgbResult]) {
      expect(result.validity, 'two sheets exceed the default opacity threshold').toEqual([1]);
      expect(result.candidateOverflow, 'untruncated two sheets').toEqual([0]);
    }

    parameters.buffer.write(getGPUSplatOrthomosaicParameterValues({minimumAlpha: 0.5}));
    uploaded.opacities.buffer.write(new Float32Array([0.875, 0.4]));
    await fixture.run();
    [linearResult, srgbResult] = await Promise.all([
      readMosaic(premultiplied),
      readMosaic(straight)
    ]);
    expect(linearResult.colors, 'red below replayed minimumAlpha').toEqual([0, 0, 0.875, 0.875]);
    expect(srgbResult.colors, 'blue straight after replay').toEqual([0, 0, 1, 0.875]);
    expect(linearResult.packedColors, 'blue-only linear RGBA8 after replay').toEqual([
      packedOracle.blueOnlyLinear
    ]);
    expect(srgbResult.packedColors, 'blue-only sRGB RGBA8 after replay').toEqual([
      packedOracle.blueOnlySrgb
    ]);

    parameters.buffer.write(getGPUSplatOrthomosaicParameterValues());
    uploaded.opacities.buffer.write(new Float32Array([0.9, 0.4]));
    uploaded.colors.buffer.write(
      new Float32Array([1.5, 0.002, -0.1, 1, 1.5, 0.002, -0.1, 0]),
      COLOR_OFFSET
    );
    await fixture.run();
    srgbResult = await readMosaic(straight);
    expectRgba(
      srgbResult.colors,
      0,
      [1.5, 0.002, -0.1, 0.94],
      'linear float retains extended range'
    );
    expect(
      srgbResult.packedColors,
      'packing clamps red and blue and uses the sRGB toe for green'
    ).toEqual([packedOracle.extendedSrgb]);

    parameters.buffer.write(getGPUSplatOrthomosaicParameterValues({minimumOpacity: 0.95}));
    await fixture.run();
    for (const result of await Promise.all([readMosaic(premultiplied), readMosaic(straight)])) {
      expect(result.colors, 'raised minimumOpacity clears every float channel').toEqual([
        0, 0, 0, 0
      ]);
      expect(result.packedColors, 'raised minimumOpacity clears the packed pixel').toEqual([0]);
      expect(result.validity, 'raised minimumOpacity clears validity').toEqual([0]);
      expect(result.candidateOverflow, 'raised minimumOpacity leaves the walk untruncated').toEqual(
        [0]
      );
    }
  } finally {
    fixture.destroy();
  }
});

it('keeps a sub-threshold pixel invalid when float32 output opacity would round up', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {positions, scales, rotations} = TWO_SHEETS;
    const backOpacity = 0.75 - 2 ** -24;
    const minimumOpacity = 0.9375;
    const uploaded = uploadScene(
      fixture,
      packReferenceScene({
        positions,
        scales,
        rotations,
        opacities: [backOpacity, 0.75],
        colors: [1, 0, 0, 0, 1, 0, 0, 0]
      })
    );
    const {frame} = addFrame(fixture, uploaded.scene, SINGLE_PIXEL_GRID);
    const mosaic = addMosaic(fixture, {frame: frame.port, scene: uploaded.scene, minimumOpacity});

    // T = 0.25 * (0.25 + 2^-24), so opacity is 0.9375 - 2^-26.
    // Comparing the rounded raster alpha would admit the first submission.
    const opacity = 1 - (1 - 0.75) * (1 - backOpacity);
    expect(opacity).toBe(minimumOpacity - 2 ** -26);
    expect(Math.fround(opacity)).toBe(minimumOpacity);
    await fixture.run();
    let result = await readMosaic(mosaic);
    expect(result.validity, `opacity ${opacity} is below ${minimumOpacity}`).toEqual([0]);
    expect(result.colors, 'below-cutoff floating pixel').toEqual([0, 0, 0, 0]);
    expect(result.packedColors, 'below-cutoff packed pixel').toEqual([0]);
    expect(result.candidateOverflow).toEqual([0]);

    uploaded.opacities.buffer.write(Float32Array.of(0.75, 0.75));
    await fixture.run();
    result = await readMosaic(mosaic);
    expect(result.validity, 'exact opacity 1 - 0.25² meets the cutoff').toEqual([1]);
    expect(result.colors, 'equal-cutoff floating pixel').toEqual([1, 0, 0, minimumOpacity]);
    expect(result.packedColors, 'red 255 and alpha round(0.9375 * 255) = 239').toEqual([
      0xef0000ff
    ]);
    expect(result.candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('agrees with coverage at the shared opacity boundary and rejects a zero-weight walk', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const alpha = Math.fround(0.6);
    const minimumOpacity = 0.8400000333786011;
    const exactOpacity = 1 - (1 - alpha) ** 2;
    expect(exactOpacity).toBeLessThan(minimumOpacity);
    expect(Math.fround(exactOpacity)).toBe(minimumOpacity);
    const uploaded = uploadScene(
      fixture,
      packReferenceScene({
        ...TWO_SHEETS,
        positions: [0.5, 0.5, 2, 0.5, 0.5, 2],
        opacities: [alpha, alpha],
        colors: [1, 0, 0, 0, 1, 0, 0, 0]
      })
    );
    const {frame} = addFrame(fixture, uploaded.scene, SINGLE_PIXEL_GRID);
    const parameters = fixture.view(
      'float32',
      getGPUSplatOrthomosaicParameterValues({minimumOpacity})
    );
    const inputs = {frame: frame.port, parameters: parameters.view};
    const mosaic = addMosaic(fixture, {...inputs, scene: uploaded.scene});
    const opacity = fixture.view('float32', Float32Array.of(Number.NaN));
    const validity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const count = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const candidateOverflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatCoverage({
        ...inputs,
        output: {
          opacity: opacity.view,
          validity: validity.view,
          count: count.view,
          status: {candidateOverflow: candidateOverflow.view}
        }
      })
    );

    await fixture.run();
    expect(await readFloats(opacity.buffer), 'stored opacity rounds to the cutoff').toEqual([
      minimumOpacity
    ]);
    expect(await readIntegers(validity.buffer), 'coverage uses the unrounded cutoff').toEqual([0]);
    let result = await readMosaic(mosaic);
    expect(result.validity, 'mosaic uses the same cutoff as coverage').toEqual([0]);
    expect(result.colors).toEqual([0, 0, 0, 0]);
    expect(result.packedColors).toEqual([0]);

    parameters.buffer.write(
      getGPUSplatOrthomosaicParameterValues({minimumAlpha: 0, minimumOpacity: 0})
    );
    await fixture.run();
    expect(await readIntegers(validity.buffer)).toEqual([1]);
    result = await readMosaic(mosaic);
    expect(result.validity).toEqual([1]);
    expectRgba(result.colors, 0, [1, 0, 0, minimumOpacity], 'positive weight at a zero cutoff');

    uploaded.opacities.buffer.write(Float32Array.of(0, 0));
    await fixture.run();
    expect(await readIntegers(count.buffer), 'both zero-alpha rows pass the alpha cutoff').toEqual([
      2
    ]);
    expect(await readFloats(opacity.buffer)).toEqual([0]);
    expect(await readIntegers(validity.buffer)).toEqual([0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    result = await readMosaic(mosaic);
    expect(result.validity).toEqual([0]);
    expect(result.colors).toEqual([0, 0, 0, 0]);
    expect(result.packedColors).toEqual([0]);
    expect(result.candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('preserves the packed red byte contributed by forty individually faint rows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const rows = Array.from({length: 41}, (_, row) => ({
      opacity: row === 0 ? 0.75 : 0.01,
      red: row === 0 ? 0.933333 : 0.00001
    }));
    const packed = packReferenceScene({
      positions: rows.flatMap(() => [0.5, 0.5, 2]),
      scales: rows.flatMap(() => [1, 1, 1]),
      rotations: rows.flatMap(() => [1, 0, 0, 0]),
      opacities: rows.map(({opacity}) => opacity),
      colors: rows.flatMap(({red}) => [red, 0, 0, 0])
    });
    const {scene} = uploadScene(fixture, packed);
    const {frame} = addFrame(fixture, scene, SINGLE_PIXEL_GRID);
    const mosaic = addMosaic(fixture, {frame: frame.port, scene, premultiplied: true});

    // All centres coincide with the pixel centre. At equal depth, the leading row is
    // followed by forty rows of alpha a. Their total weight is 0.25 * (1 - (1-a)^40).
    const tailTransmission = (1 - packed.opacities[1]) ** 40;
    const red = 0.75 * packed.colors[0] + 0.25 * (1 - tailTransmission) * packed.colors[4];
    const opacity = 1 - 0.25 * tailTransmission;
    const expectedByte = Math.round(255 * red);
    expect(expectedByte).toBe(179);
    expect(Math.round(255 * 0.75 * packed.colors[0]), 'dropping the faint rows gives 178').toBe(
      178
    );

    await fixture.run();
    const result = await readMosaic(mosaic);
    expectRgba(result.colors, 0, [red, 0, 0, opacity], 'forty faint red rows');
    expect(result.validity, 'all rows are in the visible pixel').toEqual([1]);
    const packedPixel = result.packedColors?.[0];
    expect(packedPixel, `packed linear RGBA8 word for red ${red}`).toBeDefined();
    expect(packedPixel, `red ${red}, opacity ${opacity}`).toBe(
      ((Math.round(opacity * 255) << 24) | expectedByte) >>> 0
    );
    expect(result.candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('samples the advertised affine when the west edge rounds in the packed view matrix', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {
      westEdge: 4096 + 2 ** -12,
      northEdge: 0.125,
      cellSize: 0.125,
      width: 1,
      height: 1
    };
    const packed = packReferenceScene({
      positions: [4096.0625, 0.0625, 2],
      scales: [0.001, 0.001, 0.001],
      rotations: [1, 0, 0, 0],
      opacities: [0.8],
      colors: [1, 0, 0, 0]
    });
    const {scene} = uploadScene(fixture, packed);
    const {frame} = addFrame(fixture, scene, grid, {lowPassVariance: 0});
    const parameters = fixture.view(
      'float32',
      getGPUSplatOrthomosaicParameterValues({minimumOpacity: 0.79})
    );
    const mosaic = addMosaic(fixture, {frame: frame.port, scene, parameters: parameters.view});
    const {affine} = getRasterGridAffineFromSplatGrid(grid);
    const east = affine[2] + 0.5 * affine[0];
    const north = affine[5] + 0.5 * affine[4];
    const squaredDistance =
      ((east - packed.positions[0]) / packed.scales[0]) ** 2 +
      ((north - packed.positions[1]) / packed.scales[1]) ** 2;
    const opacity = packed.opacities[0] * Math.exp(-0.5 * squaredDistance);
    expect(east).toBe(4096.062744140625);
    expect(opacity).toBeLessThan(0.79);
    // A camera that drops the edge residual samples the splat centre and obtains 0.8.
    await fixture.run();
    let result = await readMosaic(mosaic);
    expect(
      result.validity,
      `expected opacity ${opacity} at affine centre (${east}, ${north})`
    ).toEqual([0]);
    expect(result.colors, 'the affine sample falls below the threshold').toEqual([0, 0, 0, 0]);
    expect(result.packedColors, 'the below-threshold packed sample is zero').toEqual([0]);

    parameters.buffer.write(getGPUSplatOrthomosaicParameterValues({minimumOpacity: 0.7}));
    await fixture.run();
    result = await readMosaic(mosaic);
    expect(result.validity, 'replayed lower threshold admits the affine sample').toEqual([1]);
    // This one off-centre sample spends the closed-form budget on covariance, the
    // well-conditioned exponent at Q = 0.0596 and a single normalization.
    expectRgba(result.colors, 0, [1, 0, 0, opacity], 'opacity at affine centre');
    expect(result.candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uses the image width as the row stride on a rectangular grid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: 0, northEdge: 2, cellSize: 1, width: 3, height: 2};
    const {scene} = uploadScene(
      fixture,
      packReferenceScene({
        positions: [2.5, 1.5, 2],
        scales: [0.1, 0.1, 0.1],
        rotations: [1, 0, 0, 0],
        opacities: [1],
        colors: [1, 0, 0, 0]
      })
    );
    const {frame} = addFrame(fixture, scene, grid, {lowPassVariance: 0});
    const mosaic = addMosaic(fixture, {frame: frame.port, scene, premultiplied: true}, false);
    await fixture.run();
    const result = await readMosaic(mosaic);
    const expected = Array.from({length: 24}, () => 0);
    expected[8] = Math.fround(0.99);
    expected[11] = Math.fround(0.99);
    expect(result.validity, 'column 2, row 0 occupies index 2, one of six pixels').toEqual([
      0, 0, 1, 0, 0, 0
    ]);
    expect(result.colors, 'centred capped alpha equals premultiplied red exactly').toEqual(
      expected
    );
    expect(result.candidateOverflow).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('maps four locally georeferenced splats to their north-up cells and clears empty cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const grid = {westEdge: -6, northEdge: 10, cellSize: 2, width: 3, height: 3};
    const referenceScene: SplatReferenceScene = {
      positions: [-5, 9, 3, -1, 9, 3, -5, 5, 3, -1, 5, 3],
      scales: Array.from({length: 12}, () => 0.1),
      rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [1, 1, 1, 1],
      colors: [1, Number.NaN, Infinity, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 0, 0]
    };
    const {scene} = uploadScene(fixture, packReferenceScene(referenceScene));
    const {frame} = addFrame(fixture, scene, grid, {tileSize: 2, lowPassVariance: 0});
    const mosaic = addMosaic(fixture, {frame: frame.port, scene}, false);
    await fixture.run();
    const result = await readMosaic(mosaic);

    // Column = (east - westEdge) / cellSize; row = (northEdge - north) / cellSize.
    // These four colours catch either an east/west or north/south reversal.
    expectRgba(
      result.colors,
      0,
      [1, 0, 0, 0.99],
      'northwest red; nonfinite RGB components are zero'
    );
    expectRgba(result.colors, 2, [0, 1, 0, 0.99], 'northeast green');
    expectRgba(result.colors, 6, [0, 0, 1, 0.99], 'southwest blue');
    expectRgba(result.colors, 8, [1, 1, 0, 0.99], 'southeast yellow');
    expect(result.validity, 'north-up validity raster').toEqual([1, 0, 1, 0, 0, 0, 1, 0, 1]);
    for (const pixel of [1, 3, 4, 5, 7]) {
      expect(result.colors.slice(4 * pixel, 4 * pixel + 4), `empty pixel ${pixel}`).toEqual([
        0, 0, 0, 0
      ]);
    }
    expect(result.candidateOverflow, 'untruncated quadrants').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('matches float64 terrain colour blends for float32x4 and unorm8x4 input', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const packed = packReferenceScene(SPLAT_TEST_TERRAIN_SCENE);
    const {scene} = uploadScene(fixture, packed);
    const grid = SPLAT_TEST_TERRAIN_GRID;
    const tileSize = 4;
    const {frame} = addFrame(fixture, scene, grid, {tileSize});
    const bytes = packSplatTestColorsAsUnorm8(packed.colors);
    const bytesView = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
    const words = Uint32Array.from({length: scene.colors.length}, (_, row) =>
      bytesView.getUint32(row * 4, true)
    );
    const unormWords = fixture.view('uint32', words, 4);
    const unormColors = fixture.graph.createDataView(unormWords.view.buffer, {
      format: 'unorm8x4',
      length: scene.colors.length,
      byteOffset: 4
    });
    const floatMosaic = addMosaic(fixture, {id: 'float-terrain', frame: frame.port, scene}, false);
    const unormMosaic = addMosaic(
      fixture,
      {id: 'unorm-terrain', frame: frame.port, scene: {colors: unormColors}},
      false
    );

    await fixture.run();
    const [floatResult, unormResult] = await Promise.all([
      readMosaic(floatMosaic),
      readMosaic(unormMosaic)
    ]);
    const referenceFrame = computeSplatFrameOnCPU(packed, SPLAT_TEST_TERRAIN_NADIR_CAMERA, {
      ...grid,
      tileSize
    });
    const threshold = Math.fround(GPU_SPLAT_DEFAULT_MINIMUM_ALPHA);
    const composites = compositeSplatImageOnCPU(referenceFrame, {minimumAlpha: threshold});
    const validity = composites.map(({opacity}) => Number(opacity >= threshold));
    const unormChannels = Float64Array.from(bytes, byte => byte / 255);
    expect(floatResult.validity, 'float32 terrain validity raster').toEqual(validity);
    expect(unormResult.validity, 'unorm terrain validity raster').toEqual(validity);
    for (const [pixel, {contributions, opacity}] of composites.entries()) {
      for (const [result, base, label] of [
        [floatResult, packed.colors, 'float32x4'],
        [unormResult, unormChannels, 'unorm8x4']
      ] as const) {
        const rgb = [0, 1, 2].map(channel =>
          validity[pixel]
            ? contributions.reduce(
                (sum, {row, weight}) => sum + weight * base[row * 4 + channel],
                0
              ) / opacity
            : 0
        );
        expectRgba(
          result.colors,
          pixel,
          [...rgb, validity[pixel] ? opacity : 0],
          `terrain float64 oracle, ${label}`,
          TERRAIN_COLOR_TOLERANCE
        );
      }
      for (let channel = 0; channel < 4; channel++) {
        const index = pixel * 4 + channel;
        expect(
          Math.abs(floatResult.colors[index] - unormResult.colors[index]),
          `terrain pixel ${pixel}, channel ${channel}: float ${floatResult.colors[index]}, unorm ${unormResult.colors[index]}`
        ).toBeLessThanOrEqual(1 / 255);
      }
    }
    expect(floatResult.candidateOverflow, 'float32 terrain coverage').toEqual([0]);
    expect(unormResult.candidateOverflow, 'unorm terrain coverage').toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('reports frame and tile loss independently and resets the status and output on replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const uploaded = uploadScene(
      fixture,
      packReferenceScene({
        positions: [0.5, 0.5, 5, 0.5, 0.5, 2, 0.5, 0.5, 1],
        scales: [0.7, 0.7, 0.03, 0.7, 0.7, 0.03, 0.7, 0.7, 0.03],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [0.4, 0.9, 0.75],
        colors: [1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0]
      })
    );
    const {frame, overflow} = addFrame(fixture, uploaded.scene, SINGLE_PIXEL_GRID, {
      pairCapacity: 2
    });
    const inputs = {frame: frame.port, scene: uploaded.scene, premultiplied: true};
    const frameLimited = addMosaic(
      fixture,
      {...inputs, id: 'frame-limited', maximumTileSplats: 2},
      false
    );
    const tileLimited = addMosaic(
      fixture,
      {...inputs, id: 'tile-limited', maximumTileSplats: 1},
      false
    );
    for (const [mask, frameFlag, tileFlag] of [
      [[1, 1, 1], 1, 1],
      [[1, 1, 0], 0, 1],
      [[1, 0, 0], 0, 0],
      [[0, 0, 0], 0, 0]
    ] as const) {
      uploaded.mask.buffer.write(Uint32Array.from(mask));
      await fixture.run();
      const [frameResult, tileResult] = await Promise.all([
        readMosaic(frameLimited),
        readMosaic(tileLimited)
      ]);
      expect(await readIntegers(overflow.buffer), `frame overflow with mask ${mask}`).toEqual([
        frameFlag
      ]);
      expect(frameResult.candidateOverflow, `propagated frame overflow with mask ${mask}`).toEqual([
        frameFlag
      ]);
      expect(
        tileResult.candidateOverflow,
        `propagated frame or tile overflow with mask ${mask}`
      ).toEqual([tileFlag]);
      if (mask[0]) {
        expectRgba(
          frameResult.colors,
          0,
          mask[1] ? [0.4, 0, 0.54, 0.94] : [0.4, 0, 0, 0.4],
          `frame prefix with mask ${mask}`
        );
        expectRgba(tileResult.colors, 0, [0.4, 0, 0, 0.4], `tile prefix with mask ${mask}`);
        expect(frameResult.validity, `frame prefix validity with mask ${mask}`).toEqual([1]);
        expect(tileResult.validity, `tile prefix validity with mask ${mask}`).toEqual([1]);
      } else {
        for (const result of [frameResult, tileResult]) {
          expect(result.colors, 'all splats masked clears the RGBA pixel').toEqual([0, 0, 0, 0]);
          expect(result.validity, 'all splats masked clears validity').toEqual([0]);
        }
      }
    }
  } finally {
    fixture.destroy();
  }
});
