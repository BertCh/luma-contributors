// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {
  GPUSplatAttributeRaster,
  GPUSplatContribution,
  GPUSplatCoverage,
  GPUSplatCrossSection,
  GPUSplatDepth,
  GPUSplatFrame,
  getGPUSplatCameraParameterValues,
  getGPUSplatCoverageParameterValues,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {
  getSplatCompositeNodes,
  prepareSplatComposite
} from '../../src/splat-analysis/operations/splat-composite-nodes';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import {
  allocateCoverageFrame,
  expectCoverageValue,
  makeCoverageViews,
  uploadReferenceCoverageFrame
} from './gpu-splat-coverage-test-utils';
import {unprojectSplatPositionOnCPU} from './reference/splat-reference';
import {
  packSplatTestScene,
  SPLAT_TEST_PERSPECTIVE_CAMERA,
  SPLAT_TEST_TWO_SHEETS_SCENE
} from './reference/splat-test-scenes';

const CENTRED_ORTHOGRAPHIC_CAMERA = {
  kind: 'orthographic',
  viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
  pixelSize: [1, 1],
  principalPoint: [0, 0],
  near: 0,
  far: 1001
} as const satisfies GPUSplatCamera;

function addSinglePixelFrame(
  fixture: ReturnType<typeof makeSpatialFixture>,
  depths: readonly number[],
  amplitudes: readonly number[],
  camera: GPUSplatCamera = CENTRED_ORTHOGRAPHIC_CAMERA,
  center: readonly [number, number] = [0.5, 0.5]
) {
  const packed = packSplatTestScene({
    positions: depths.flatMap(depth => [...center, depth]),
    scales: depths.flatMap(() => [1, 1, 1]),
    rotations: depths.flatMap(() => [1, 0, 0, 0]),
    opacities: amplitudes
  });
  const {graph} = fixture;
  const rotations = fixture.view('float32', packed.rotations);
  const opacities = fixture.view('float32', packed.opacities);
  const scene = {
    positions: fixture.view('float32x3', packed.positions).view,
    scales: fixture.view('float32x3', packed.scales).view,
    rotations: graph.createDataView(rotations.view.buffer, {
      format: 'float32x4',
      length: depths.length
    }),
    opacities: opacities.view
  };
  const frame = new GPUSplatFrame({
    scene,
    width: 1,
    height: 1,
    tileSize: 1,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    lowPassVariance: 0,
    output: allocateCoverageFrame(fixture, 1, 1, 1, depths.length, depths.length)
  });
  graph.add(frame);
  return {frame, opacities, packed, scene};
}

it('composes GPU frame and GPU coverage on two parallel sheets and replays the packed camera', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const width = 3;
    const height = 3;
    const tileSize = 2;
    const camera = {
      ...SPLAT_TEST_PERSPECTIVE_CAMERA,
      principalPoint: [1.5, 1.5] as const,
      focalLength: [3, 3] as const
    };
    const cameraParameters = fixture.view('float32', getGPUSplatCameraParameterValues(camera));
    const packed = packSplatTestScene(SPLAT_TEST_TWO_SHEETS_SCENE);
    // The scalar fixture owns the uploaded buffer; describe its data as packed quaternion rows.
    const rotationWords = fixture.view('float32', packed.rotations);
    const rotations = fixture.graph.createDataView(rotationWords.view.buffer, {
      format: 'float32x4',
      length: 2
    });
    const scene = {
      positions: fixture.view('float32x3', packed.positions).view,
      scales: fixture.view('float32x3', packed.scales).view,
      rotations,
      opacities: fixture.view('float32', packed.opacities).view
    };
    const frame = new GPUSplatFrame({
      scene,
      width,
      height,
      tileSize,
      cameraKind: camera.kind,
      cameraParameters: cameraParameters.view,
      output: allocateCoverageFrame(fixture, width, height, tileSize, 2, 8)
    });
    const coverage = makeCoverageViews(fixture, width * height);
    const cappedCoverage = makeCoverageViews(fixture, width * height);
    const parameters = fixture.view('float32', getGPUSplatCoverageParameterValues());
    fixture.graph.add(frame);
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        parameters: parameters.view,
        output: coverage.output
      })
    );
    fixture.graph.add(
      new GPUSplatCoverage({
        id: 'capped-coverage',
        frame: frame.port,
        parameters: parameters.view,
        maximumTileSplats: 1,
        output: cappedCoverage.output
      })
    );
    await fixture.run();
    // A sum or maximum of the two alphas would return 1.3 or 0.9 instead of 1 - 0.6 * 0.1.
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[4],
      0.94,
      'two sheets projected at centre'
    );
    expect((await readIntegers(coverage.count.buffer))[4]).toBe(2);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
    // The far sheet comes first in scene rows. Only the GPU's sorted CSR puts the 0.4 sheet first.
    expectCoverageValue(
      (await readFloats(cappedCoverage.opacity.buffer, 12))[4],
      0.4,
      'capped composite takes the front sheet despite its later scene row'
    );
    expect((await readIntegers(cappedCoverage.count.buffer))[4]).toBe(1);
    expect(await readIntegers(cappedCoverage.candidateOverflow.buffer, 4)).toEqual([1]);

    cameraParameters.buffer.write(getGPUSplatCameraParameterValues({...camera, near: 3}));
    await fixture.run();
    expectCoverageValue(
      (await readFloats(coverage.opacity.buffer, 12))[4],
      0.9,
      'replayed near plane culls front sheet'
    );
    expect((await readIntegers(coverage.count.buffer))[4]).toBe(1);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
    expectCoverageValue(
      (await readFloats(cappedCoverage.opacity.buffer, 12))[4],
      0.9,
      'capped replay takes the remaining far sheet'
    );
    expect((await readIntegers(cappedCoverage.count.buffer))[4]).toBe(1);
    expect(await readIntegers(cappedCoverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: '0.9375',
    amplitudes: [0.75, 0.75 - 2 ** -24],
    minimumOpacity: 0.9375,
    equalReplay: [0.75, 0.75]
  },
  {
    name: 'float32 0.84',
    amplitudes: [Math.fround(0.6), Math.fround(0.6)],
    minimumOpacity: 0.8400000333786011
  }
])('keeps coverage invalid below $name even when opacity rounds to it', async ({
  amplitudes,
  minimumOpacity,
  equalReplay
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, opacities} = addSinglePixelFrame(fixture, [2, 5], amplitudes);
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({frame: frame.port, minimumOpacity, output: coverage.output})
    );
    const exact = 1 - (1 - amplitudes[0]) * (1 - amplitudes[1]);
    expect(exact).toBeLessThan(minimumOpacity);
    expect(Math.fround(exact)).toBe(minimumOpacity);
    await fixture.run();
    expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([minimumOpacity]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([0]);
    if (equalReplay) {
      opacities.buffer.write(Float32Array.from(equalReplay));
      await fixture.run();
      expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([minimumOpacity]);
      expect(await readIntegers(coverage.validity.buffer)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it('requires positive weight for validity at zero opacity and reports capped slice alpha', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      kind: 'slice',
      viewMatrix: CENTRED_ORTHOGRAPHIC_CAMERA.viewMatrix,
      pixelSize: [1, 1],
      principalPoint: [0, 0]
    } as const;
    const {frame, opacities} = addSinglePixelFrame(fixture, [0, 0], [0.995, 1], camera);
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        minimumAlpha: 0,
        minimumOpacity: 0,
        output: coverage.output
      })
    );
    const semantics = fixture.view('uint32', Uint32Array.of(7, 9));
    const classes = fixture.view('float32', new Float32Array(2).fill(NaN));
    const winners = fixture.graph.createDataView(classes.view.buffer, {
      format: 'float32x2',
      length: 1
    });
    const overflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const plan = prepareSplatComposite({
      id: 'slice-field-and-alpha-winners',
      frame: frame.port,
      includePreciseCompositing: true,
      inputs: {semantics: semantics.view},
      outputs: {winners},
      candidateOverflow: overflow.view,
      initialize: /* wgsl */ `
var bestAlpha = vec2f(0.0);
var bestField = 0.0;
var alphaClass = 0u;
var fieldClass = 0u;`,
      visit: /* wgsl */ `
if (isSplatWeightGreater(visitWeight, bestAlpha)) {
  bestAlpha = visitWeight;
  alphaClass = readSemantics(row);
}
if (rawAlpha > bestField) {
  bestField = rawAlpha;
  fieldClass = readSemantics(row);
}`,
      finish: 'writeWinners(index, vec2f(f32(alphaClass), f32(fieldClass)));'
    });
    for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
    await fixture.run();
    // The uncapped field would sum to 1.995. Both rows saturate in an alpha sum.
    expect(await readFloats(coverage.alphaSum.buffer)).toEqual([Math.fround(1.98)]);
    expect(
      await readFloats(classes.buffer),
      'capped tie picks row 0, larger raw field picks row 1'
    ).toEqual([7, 9]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([1]);

    opacities.buffer.write(Float32Array.of(0, 1));
    await fixture.run();
    expect(await readFloats(coverage.alphaSum.buffer)).toEqual([Math.fround(0.99)]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([1]);

    opacities.buffer.write(Float32Array.of(0, 0));
    await fixture.run();
    expect(await readIntegers(coverage.count.buffer)).toEqual([2]);
    expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([0]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('uploads packed depth ties in the same order as a real frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...CENTRED_ORTHOGRAPHIC_CAMERA,
      viewMatrix: CENTRED_ORTHOGRAPHIC_CAMERA.viewMatrix.map((value, word) =>
        word === 14 ? 1000 : value
      )
    };
    const {frame, packed} = addSinglePixelFrame(fixture, [2 ** -16, 0], [0.25, 0.75], camera);
    const fixtureFrame = uploadReferenceCoverageFrame(fixture, packed, camera, {
      width: 1,
      height: 1,
      tileSize: 1,
      lowPassVariance: 0
    });
    expect([...fixtureFrame.reference.sceneRows]).toEqual([1, 0]);
    const coverage = [frame.port, fixtureFrame.port].map((port, index) => {
      const views = makeCoverageViews(fixture, 1);
      fixture.graph.add(
        new GPUSplatCoverage({
          id: `packed-tie-${index}`,
          frame: port,
          maximumTileSplats: 1,
          output: views.output
        })
      );
      return views;
    });
    await fixture.run();
    expect(await readIntegers(fixtureFrame.sceneRows.buffer, 4)).toEqual([0, 1]);
    for (const [index, views] of coverage.entries()) {
      expect(await readFloats(views.opacity.buffer, 12), `frame ${index} uses row zero`).toEqual([
        0.25
      ]);
      expect(await readIntegers(views.candidateOverflow.buffer, 4)).toEqual([1]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'repaired x axis',
    axis: 0,
    scale: Math.fround(1.00004),
    sceneX: 8191.5,
    near: 0,
    far: 1001,
    depth: 2
  },
  {
    name: 'rounded x axis',
    axis: 0,
    scale: 1 + 2 ** -25,
    sceneX: 8191.5,
    near: 0,
    far: 1001,
    depth: 2
  },
  {
    name: 'rounded z axis at the near plane',
    axis: 10,
    scale: 1 - 2 ** -26,
    sceneX: 0,
    near: 1,
    far: 2,
    depth: 1
  },
  {
    name: 'rounded far plane',
    axis: 0,
    scale: 1 + 2 ** -25,
    sceneX: 8191.5,
    near: 0,
    far: 2 - 2 ** -25,
    depth: 2
  }
])('matches packed fixture records to real Frame for $name', async ({
  axis,
  scale,
  sceneX,
  near,
  far,
  depth
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const camera = {
      ...CENTRED_ORTHOGRAPHIC_CAMERA,
      viewMatrix: CENTRED_ORTHOGRAPHIC_CAMERA.viewMatrix.map((word, index) =>
        index === axis ? scale : word
      ),
      principalPoint: [0.5 - sceneX, 0.5] as const,
      near,
      far
    };
    const {frame, packed} = addSinglePixelFrame(fixture, [depth], [0.75], camera, [sceneX, 0]);
    const uploaded = uploadReferenceCoverageFrame(fixture, packed, camera, {
      width: 1,
      height: 1,
      tileSize: 1,
      lowPassVariance: 0
    });
    const frameRecords = frame.port.records.buffer.defaultBuffer;
    const frameCamera = frame.port.cameraParameters.buffer.defaultBuffer;
    const frameCount = frame.port.status.count.buffer.defaultBuffer;
    if (
      !(frameRecords instanceof Buffer) ||
      !(frameCamera instanceof Buffer) ||
      !(frameCount instanceof Buffer)
    ) {
      throw new Error('Expected caller-owned Frame record, camera and count buffers');
    }
    await fixture.run();
    const real = await readFloats(frameRecords);
    const packedCamera = await readFloats(uploaded.cameraParameters.buffer);
    expect(packedCamera).toEqual(await readFloats(frameCamera));
    expect(packedCamera[axis]).toBe(1);
    expect(packedCamera.slice(20, 22)).toEqual([Math.fround(near), Math.fround(far)]);
    expect(await readIntegers(frameCount)).toEqual([1]);
    expect(await readIntegers(uploaded.count.buffer)).toEqual([1]);
    expect(await readIntegers(uploaded.sceneRows.buffer, 4)).toEqual([0]);
    expect(real.slice(0, 3)).toEqual([0.5, 0.5, depth]);
    expect((await readFloats(uploaded.records.buffer, 16)).slice(0, 3)).toEqual(real.slice(0, 3));
    expect(unprojectSplatPositionOnCPU(camera, [real[0], real[1]], real[2])).toEqual([
      sceneX,
      0,
      depth
    ]);
  } finally {
    fixture.destroy();
  }
});

it('sums both words of seven capped alphas on a real slice', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addSinglePixelFrame(
      fixture,
      new Array<number>(7).fill(0),
      new Array<number>(7).fill(1),
      {
        kind: 'slice',
        viewMatrix: CENTRED_ORTHOGRAPHIC_CAMERA.viewMatrix,
        pixelSize: [1, 1],
        principalPoint: [0, 0]
      }
    );
    const coverage = makeCoverageViews(fixture, 1);
    fixture.graph.add(new GPUSplatCoverage({frame: frame.port, output: coverage.output}));
    await fixture.run();
    // Seven copies of the high word alone round to 6.930000305175781.
    expect(await readFloats(coverage.alphaSum.buffer)).toEqual([Math.fround(7 * 0.99)]);
    expect(await readIntegers(coverage.count.buffer)).toEqual([7]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it('rounds the capped rear weight identically in both hook modes and Contribution', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame, scene} = addSinglePixelFrame(fixture, [1, 2], [0.125, 1]);
    const weights = fixture.view('float32', new Float32Array(2).fill(NaN));
    const maximumWeights = fixture.view('float32', new Float32Array(2).fill(NaN));
    const counts = fixture.view('uint32', new Uint32Array(2).fill(0xffffffff));
    const mask = fixture.view('uint32', new Uint32Array(2));
    const keptCount = fixture.view('uint32', Uint32Array.of(0));
    const overflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    fixture.graph.add(
      new GPUSplatContribution({
        frame: frame.port,
        scene,
        output: {
          weights: weights.view,
          maximumWeights: maximumWeights.view,
          pixelCounts: counts.view,
          mask: mask.view,
          status: {keptCount: keptCount.view, candidateOverflow: overflow.view}
        }
      })
    );
    const probes = [false, true].map(includePreciseCompositing => {
      const sample = fixture.view('float32', Float32Array.of(NaN));
      const plan = prepareSplatComposite({
        id: `capped-weight-${includePreciseCompositing}`,
        frame: frame.port,
        includePreciseCompositing,
        outputs: {sample: sample.view},
        candidateOverflow: fixture.view('uint32', Uint32Array.of(0xffffffff)).view,
        visit: 'if (row == 1u) { writeSample(index, weight); }',
        finish: ''
      });
      for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
      return sample.buffer;
    });
    await fixture.run();
    // The rear blend is 0.875 × decimal 0.99. Using only the high word can give 0x3f5dc290.
    for (const [index, buffer] of probes.entries()) {
      expect(await readIntegers(buffer), `hook mode ${index}`).toEqual([0x3f5dc28f]);
    }
    expect(await readIntegers(weights.buffer)).toEqual([0x3e000000, 0x3f5dc28f]);
    expect(await readIntegers(maximumWeights.buffer)).toEqual([0x3e000000, 0x3f5dc28f]);
    expect(await readIntegers(counts.buffer)).toEqual([1, 1]);
    expect(await readIntegers(overflow.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  4, 64
])('keeps an opacity cutoff of one unreachable across three slice products (%i rows)', async rowCount => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addSinglePixelFrame(
      fixture,
      new Array<number>(rowCount).fill(0),
      new Array<number>(rowCount).fill(1),
      {
        kind: 'slice',
        viewMatrix: CENTRED_ORTHOGRAPHIC_CAMERA.viewMatrix,
        pixelSize: [1, 1],
        principalPoint: [0, 0]
      }
    );
    const {graph} = fixture;
    const coverage = makeCoverageViews(fixture, 1);
    const fieldDensity = fixture.view('float32', Float32Array.of(NaN));
    const occupancy = fixture.view('float32', Float32Array.of(NaN));
    const sectionValidity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const attributeValidity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const dominantRows = fixture.view('uint32', Uint32Array.of(0));
    const sectionLoss = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const attributeLoss = fixture.view('uint32', Uint32Array.of(0xffffffff));
    graph.add(
      new GPUSplatCoverage({
        frame: frame.port,
        minimumOpacity: 1,
        output: coverage.output
      })
    );
    graph.add(
      new GPUSplatCrossSection({
        frame: frame.port,
        minimumOpacity: 1,
        output: {
          fieldDensity: fieldDensity.view,
          occupancy: occupancy.view,
          validity: sectionValidity.view,
          status: {candidateOverflow: sectionLoss.view}
        }
      })
    );
    graph.add(
      new GPUSplatAttributeRaster({
        frame: frame.port,
        minimumOpacity: 1,
        output: {
          dominantRows: dominantRows.view,
          validity: attributeValidity.view,
          status: {candidateOverflow: attributeLoss.view}
        }
      })
    );
    await fixture.run();
    // The real product .01 ** rowCount is positive for both lists. Four rows already round
    // the raster opacity to one. At 64 rows the float32 transmittance also rounds to zero.
    expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([1]);
    expect(await readFloats(coverage.transmittance.buffer)).toEqual([
      Math.fround(0.01 ** rowCount)
    ]);
    expect(await readIntegers(coverage.count.buffer)).toEqual([rowCount]);
    expect(await readFloats(fieldDensity.buffer)).toEqual([0]);
    expect(await readFloats(occupancy.buffer)).toEqual([0]);
    expect(await readIntegers(dominantRows.buffer)).toEqual([0xffffffff]);
    expect(await readIntegers(coverage.validity.buffer)).toEqual([0]);
    expect(await readIntegers(sectionValidity.buffer)).toEqual([0]);
    expect(await readIntegers(attributeValidity.buffer)).toEqual([0]);
    expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
    expect(await readIntegers(sectionLoss.buffer)).toEqual([0]);
    expect(await readIntegers(attributeLoss.buffer)).toEqual([0]);
  } finally {
    fixture.destroy();
  }
});

it.each([
  {depths: [2], amplitudes: [1], threshold: 0.99, firstDepth: 2},
  {depths: [1], amplitudes: [1], threshold: 0.99, firstDepth: 1},
  {depths: [2, 5, 9], amplitudes: [0.4375, 0.2143658846616745, 1], threshold: 0.5, firstDepth: 5},
  {depths: [2, 3, 5], amplitudes: [0.4375, 0.2143658846616745, 1], threshold: 0.5, firstDepth: 3}
])('uses the decimal cap for surface crossings and winners at depths $depths', async ({
  depths,
  amplitudes,
  threshold,
  firstDepth
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addSinglePixelFrame(fixture, depths, amplitudes);
    const first = fixture.view('float32', Float32Array.of(NaN));
    const firstValidity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const winner = fixture.view('float32', Float32Array.of(NaN));
    const winnerValidity = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const depthLoss = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const dominantRows = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const dominantSemanticIds = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const attributeValidity = fixture.view('uint32', Uint32Array.of(0));
    const attributeLoss = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const semanticIds = fixture.view(
      'uint32',
      Uint32Array.from(depths, (_, row) => 7 + row)
    );
    fixture.graph.add(
      new GPUSplatDepth({
        frame: frame.port,
        firstSurfaceOpacity: threshold,
        output: {
          firstSurface: {depth: first.view, validity: firstValidity.view},
          maximumWeight: {depth: winner.view, validity: winnerValidity.view},
          status: {candidateOverflow: depthLoss.view}
        }
      })
    );
    fixture.graph.add(
      new GPUSplatAttributeRaster({
        frame: frame.port,
        scene: {semanticIds: semanticIds.view},
        output: {
          dominantRows: dominantRows.view,
          dominantSemanticIds: dominantSemanticIds.view,
          validity: attributeValidity.view,
          status: {candidateOverflow: attributeLoss.view}
        }
      })
    );
    const coverage = depths.length === 1 ? makeCoverageViews(fixture, 1) : undefined;
    if (coverage) {
      fixture.graph.add(
        new GPUSplatCoverage({
          frame: frame.port,
          minimumOpacity: threshold,
          output: coverage.output
        })
      );
    }
    await fixture.run();
    // A single capped row reaches .99 at equality. With three rows the last weight is
    // .43749999797903, so row zero's .4375 wins. Their high words alone are identical.
    expect(await readFloats(first.buffer)).toEqual([firstDepth]);
    expect(await readIntegers(firstValidity.buffer)).toEqual([1]);
    expect(await readFloats(winner.buffer)).toEqual([depths[0]]);
    expect(await readIntegers(winnerValidity.buffer)).toEqual([1]);
    expect(await readIntegers(dominantRows.buffer)).toEqual([0]);
    expect(await readIntegers(dominantSemanticIds.buffer)).toEqual([7]);
    expect(await readIntegers(depthLoss.buffer)).toEqual([0]);
    expect(await readIntegers(attributeLoss.buffer)).toEqual([0]);
    if (coverage) {
      expect(await readFloats(coverage.opacity.buffer, 12)).toEqual([Math.fround(0.99)]);
      expect(await readFloats(coverage.alphaSum.buffer)).toEqual([Math.fround(0.99)]);
      expect(await readFloats(coverage.transmittance.buffer)).toEqual([Math.fround(0.01)]);
      expect(await readIntegers(coverage.validity.buffer)).toEqual([1]);
      expect(await readIntegers(coverage.count.buffer)).toEqual([1]);
      expect(await readIntegers(coverage.candidateOverflow.buffer, 4)).toEqual([0]);
    }
  } finally {
    fixture.destroy();
  }
});

it('retains the same tiny-alpha transparency without precise hook values', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const alpha = 2 ** -104;
    const {frame} = addSinglePixelFrame(fixture, [2], [alpha]);
    const results = [false, true].map(includePreciseCompositing => {
      const result = fixture.view('float32', new Float32Array(3).fill(NaN));
      const samples = fixture.graph.createDataView(result.view.buffer, {
        format: 'float32x3',
        length: 1
      });
      const overflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
      const plan = prepareSplatComposite({
        id: `tiny-alpha-${includePreciseCompositing}`,
        frame: frame.port,
        minimumAlpha: 0,
        includePreciseCompositing,
        outputs: {samples},
        candidateOverflow: overflow.view,
        finish: 'writeSamples(index, vec3f(opacity, remainingTransparency));'
      });
      for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
      return result.buffer;
    });
    await fixture.run();
    for (const result of results) {
      expect(await readFloats(result)).toEqual([alpha, 1, -alpha]);
    }
  } finally {
    fixture.destroy();
  }
});

it.each([
  {
    name: 'image crossing',
    depths: [2, 5, 9],
    amplitudes: [7 / 256, 0.4859437644481659, 0.5],
    first: 9,
    winner: 5
  },
  {
    name: 'geospatial crossing from a rounded prefix',
    depths: [1, 4, 8],
    amplitudes: [0.25, 0.3333333134651184, 0.5],
    first: 8,
    winner: 8
  },
  {
    name: 'geospatial crossing from a rounded weight',
    depths: [1, 4, 8],
    amplitudes: [0.03125, 0.4838709533214569, 0.5],
    first: 8,
    winner: 4
  },
  {
    name: 'ray crossing',
    depths: [1, 2, 3],
    amplitudes: [0.009999999776482582, 0.49494948983192444, 0.75],
    first: 3,
    winner: 2
  },
  {
    name: 'winner in the weight residual',
    depths: [2, 5],
    amplitudes: [0.25, Math.fround(1 / 3)],
    first: 5,
    winner: 5
  },
  {
    name: 'floor below its rounded high word',
    depths: [2, 2, 2, 2],
    amplitudes: [1, 1, 2 ** -26, 0.5],
    cap: 3,
    first: 2,
    winner: 2,
    count: 3,
    overCap: true
  },
  {
    name: 'cap before any stop',
    depths: [2, 5],
    amplitudes: [0, 1],
    cap: 1,
    first: 0,
    winner: 0,
    count: 1,
    overCap: true,
    wouldContinue: true
  }
])('exposes precise hook decisions on a real frame for $name', async ({
  depths,
  amplitudes,
  cap,
  first,
  winner,
  count = amplitudes.length,
  overCap = false,
  wouldContinue = false
}) => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  try {
    const {frame} = addSinglePixelFrame(fixture, depths, amplitudes);
    const settings = fixture.view('float32', Float32Array.of(0, 0.5));
    const result = fixture.view('float32', new Float32Array(4).fill(NaN));
    const decisions = fixture.graph.createDataView(result.view.buffer, {
      format: 'float32x4',
      length: 1
    });
    const overflow = fixture.view('uint32', Uint32Array.of(0xffffffff));
    const plan = prepareSplatComposite({
      id: 'precise-composite-probe',
      frame: frame.port,
      parameters: settings.view,
      maximumTileSplats: cap,
      includePreciseCompositing: true,
      candidateOverflow: overflow.view,
      outputs: {decisions},
      initialize: /* wgsl */ `
var firstDepth = 0.0;
var winnerDepth = 0.0;
var winnerWeight = vec2f(0.0);`,
      visit: /* wgsl */ `
if (isSplatWeightGreater(visitWeight, vec2f(0.0))) {
  if (firstDepth == 0.0 && splatReachesOpacity(transparencyAfterVisit, readParameters(1u), roundingMask)) {
    firstDepth = depth;
  }
  if (isSplatWeightGreater(visitWeight, winnerWeight)) {
    winnerDepth = depth;
    winnerWeight = visitWeight;
  }
}`,
      finish: /* wgsl */ `
writeDecisions(index, vec4f(firstDepth, winnerDepth, f32(contributionCount), select(0.0, 1.0, truncated && walkWouldContinue)));`
    });
    for (const node of getSplatCompositeNodes(fixture.graph, plan)) fixture.graph.add(node);
    await fixture.run();
    expect(await readFloats(result.buffer), 'first crossing, winner, count, local loss').toEqual([
      first,
      winner,
      count,
      Number(wouldContinue)
    ]);
    expect(await readIntegers(overflow.buffer), 'global candidate loss').toEqual([Number(overCap)]);
  } finally {
    fixture.destroy();
  }
});
