// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUParameterBuffer} from '@luma-contributors/analysis/analysis-core';
import {
  GPUSplatChangeDetection,
  GPUSplatCoverage,
  GPUSplatDepth,
  GPUSplatDepthVariance,
  GPUSplatFrame,
  GPUSplatOrthomosaic,
  GPUSplatToDSM,
  GPU_SPLAT_CHANGE_CLASS_NO_DATA,
  GPU_SPLAT_CHANGE_CLASS_UNCHANGED,
  GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE,
  GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
  GPU_SPLAT_FRAME_RECORD_STRIDE,
  getGPUSplatCameraParameterValues,
  getGPUSplatChangeDetectionParameterValues,
  getSplatNadirCamera,
  type GPUSplatCamera
} from '@luma-contributors/analysis/splat-analysis';
import {expect, it} from 'vitest';
import {requireTestDevice} from '../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../spatial-test-utils';
import oracle from './gpu-splat-change-detection-oracle.json';
import type {SplatReferenceScene} from './reference/splat-reference';

type Fixture = ReturnType<typeof makeSpatialFixture>;
type Epoch = typeof oracle.before | typeof oracle.after;
type Expected = typeof oracle.initial.expected;

function makeEpoch(fixture: Fixture, initial: Epoch) {
  const asFloats = (values: readonly (number | null)[]) =>
    Float32Array.from(values, value => value ?? NaN);
  const surface = fixture.view('float32', asFloats(initial.surface), 4);
  const validity = fixture.view('uint32', new Uint32Array(initial.validity), 4);
  const variance = fixture.view('float32', asFloats(initial.variance), 4);
  const opacity = fixture.view('float32', asFloats(initial.opacity), 4);
  const colorBacking = fixture.view('float32', asFloats(initial.colors), 16);
  const colors = fixture.graph.createDataView(colorBacking.view.buffer, {
    format: 'float32x4',
    length: initial.validity.length,
    byteOffset: 16
  });
  return {
    ports: {
      surface: surface.view,
      validity: validity.view,
      variance: variance.view,
      opacity: opacity.view,
      colors
    },
    write(epoch: Epoch) {
      surface.buffer.write(asFloats(epoch.surface), 4);
      validity.buffer.write(new Uint32Array(epoch.validity), 4);
      variance.buffer.write(asFloats(epoch.variance), 4);
      opacity.buffer.write(asFloats(epoch.opacity), 4);
      colorBacking.buffer.write(asFloats(epoch.colors), 16);
    }
  };
}

function makeOutput(fixture: Fixture, pixels: number) {
  const floatRaster = () => fixture.view('float32', new Float32Array(pixels).fill(NaN), 4);
  const integerRaster = () => fixture.view('uint32', new Uint32Array(pixels).fill(0xffffffff), 4);
  const statusScalar = () => fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
  const difference = floatRaster();
  const levelOfDetection = floatRaster();
  const significance = floatRaster();
  const colorDifference = floatRaster();
  const changeClass = integerRaster();
  const validity = integerRaster();
  const colorChanged = integerRaster();
  const changedCount = statusScalar();
  const gainCount = statusScalar();
  const lossCount = statusScalar();
  const nonfinitePixelCount = statusScalar();
  const gainVolume = fixture.view('float32', new Float32Array([NaN]), 4);
  const lossVolume = fixture.view('float32', new Float32Array([NaN]), 4);
  return {
    views: {
      difference,
      levelOfDetection,
      significance,
      changeClass,
      validity,
      colorDifference,
      colorChanged,
      changedCount,
      gainCount,
      lossCount,
      nonfinitePixelCount,
      gainVolume,
      lossVolume
    },
    ports: {
      difference: difference.view,
      levelOfDetection: levelOfDetection.view,
      significance: significance.view,
      changeClass: changeClass.view,
      validity: validity.view,
      colorChanged: colorChanged.view,
      colorDifference: colorDifference.view,
      status: {
        changedCount: changedCount.view,
        gainCount: gainCount.view,
        lossCount: lossCount.view,
        nonfinitePixelCount: nonfinitePixelCount.view,
        gainVolume: gainVolume.view,
        lossVolume: lossVolume.view
      }
    }
  };
}

function expectClose(
  actual: number[],
  expected: readonly number[],
  tolerance: number,
  label: string
) {
  expect(actual.length, label).toBe(expected.length);
  for (const [index, target] of expected.entries()) {
    const value = actual[index];
    const message = `${label} pixel ${index}: got ${value}, expected ${target} ± ${tolerance}`;
    expect(Number.isFinite(value), message).toBe(true);
    expect(Math.abs(value - target), message).toBeLessThanOrEqual(tolerance);
  }
}

async function checkOracle(
  views: ReturnType<typeof makeOutput>['views'],
  expected: Expected,
  frame: string
) {
  for (const name of ['validity', 'changeClass', 'colorChanged'] as const) {
    const actual = await readIntegers(views[name].buffer, 4);
    expect(actual, `${frame} ${name}: got ${actual}, expected ${expected[name]}`).toEqual(
      expected[name]
    );
  }
  for (const name of ['changedCount', 'gainCount', 'lossCount', 'nonfinitePixelCount'] as const) {
    const actual = await readIntegers(views[name].buffer, 4);
    expect(actual, `${frame} ${name}: got ${actual}, expected ${expected.status[name]}`).toEqual([
      expected.status[name]
    ]);
  }
  // These tolerances cover float32 input conversion and arithmetic against the float64 oracle.
  for (const name of [
    'difference',
    'levelOfDetection',
    'significance',
    'colorDifference'
  ] as const) {
    expectClose(await readFloats(views[name].buffer, 4), expected[name], 4e-6, `${frame} ${name}`);
  }
  for (const name of ['gainVolume', 'lossVolume'] as const) {
    expectClose(
      await readFloats(views[name].buffer, 4),
      [expected.status[name]],
      1e-5,
      `${frame} ${name}`
    );
  }
}

it('classifies a 4 by 4 survey, negates signed change on swap, and reclassifies on confidence replay', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'change-settings',
    format: 'float32',
    length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
    values: getGPUSplatChangeDetectionParameterValues(oracle.initial.settings)
  });
  try {
    const before = makeEpoch(fixture, oracle.before);
    const after = makeEpoch(fixture, oracle.after);
    const output = makeOutput(fixture, 16);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 4,
        height: 4,
        surfaceKind: 'elevation',
        before: before.ports,
        after: after.ports,
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    await fixture.run();
    await checkOracle(output.views, oracle.initial.expected, 'initial');

    // sqrt(0.25 + 0.75) * 2 = 2. Differences 2.01 and 1.99 straddle it.
    // A kernel using only one epoch's variance classifies both as gain. For pixel 15 the
    // threshold is exactly 2 (variances 1 and 0). >= in place of > misclassifies this tie.
    const classes = await readIntegers(output.views.changeClass.buffer, 4);
    expect(classes, `initial classes: ${classes}`).toEqual([
      1, 0, 2, 3, 4, 5, 5, 0, 1, 2, 0, 0, 5, 0, 2, 0
    ]);
    expectClose(
      await readFloats(output.views.gainVolume.buffer, 4),
      [3 * (2.01 + 1)],
      1e-5,
      'hand fill'
    );
    expectClose(
      await readFloats(output.views.lossVolume.buffer, 4),
      [3 * (-3 - 2 - 2.01)],
      1e-5,
      'hand cut'
    );
    expect(
      await readIntegers(output.views.nonfinitePixelCount.buffer, 4),
      'valid NaN surface and opacity only'
    ).toEqual([2]);
    const colorFlags = await readIntegers(output.views.colorChanged.buffer, 4);
    expect([colorFlags[0], colorFlags[7], colorFlags[11]], `color flags: ${colorFlags}`).toEqual([
      0, 1, 0
    ]);

    before.write(oracle.after);
    after.write(oracle.before);
    await fixture.run();
    await checkOracle(output.views, oracle.swapped, 'swapped');
    const swappedClasses = await readIntegers(output.views.changeClass.buffer, 4);
    const reversedClasses = [0, 2, 1, 4, 3, 5];
    expect(swappedClasses, `swapped classes: ${swappedClasses}`).toEqual(
      classes.map(code => reversedClasses[code])
    );
    expectClose(
      await readFloats(output.views.difference.buffer, 4),
      oracle.initial.expected.difference.map(value => -value),
      4e-6,
      'negated difference'
    );
    expectClose(
      await readFloats(output.views.gainVolume.buffer, 4),
      [-oracle.initial.expected.status.lossVolume],
      1e-5,
      'reversed gain'
    );

    before.write(oracle.before);
    after.write(oracle.after);
    parameters.write(getGPUSplatChangeDetectionParameterValues(oracle.replay.settings));
    await fixture.run();
    await checkOracle(output.views, oracle.replay.expected, 'confidence replay');

    // All pixels now mask both epochs. Counts, volumes, and formerly valid rasters must clear.
    const masked = {...oracle.before, validity: Array<number>(16).fill(0)};
    before.write(masked);
    after.write(masked);
    await fixture.run();
    const zero = Array<number>(16).fill(0);
    await checkOracle(
      output.views,
      {
        difference: zero,
        levelOfDetection: zero,
        significance: zero,
        colorDifference: zero,
        changeClass: Array<number>(16).fill(5),
        validity: zero,
        colorChanged: zero,
        status: {
          changedCount: 0,
          gainCount: 0,
          lossCount: 0,
          nonfinitePixelCount: 0,
          gainVolume: 0,
          lossVolume: 0
        }
      },
      'both masked'
    );
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('detects all nonzero depth changes at zero LoD and uses registration error without variances', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'depth-change-settings',
    format: 'float32',
    length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
    values: getGPUSplatChangeDetectionParameterValues({confidenceMultiplier: 2})
  });
  try {
    const depthMetadata = {
      depthKind: 'z',
      cameraKind: 'perspective',
      splatDepth: 'center'
    } as const;
    const before = {
      ...depthMetadata,
      surface: fixture.view('float32', new Float32Array([3, 3, 3, 3])).view,
      validity: fixture.view('uint32', new Uint32Array([1, 1, 1, 1])).view
    };
    const after = {
      ...depthMetadata,
      surface: fixture.view('float32', new Float32Array([4, 2, 3, 3.125])).view,
      validity: fixture.view('uint32', new Uint32Array([1, 1, 1, 1])).view
    };
    const {views, ports} = makeOutput(fixture, 4);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 4,
        height: 1,
        surfaceKind: 'depth',
        before,
        after,
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          difference: ports.difference,
          levelOfDetection: ports.levelOfDetection,
          changeClass: ports.changeClass,
          validity: ports.validity,
          significance: ports.significance,
          status: {
            changedCount: ports.status.changedCount,
            gainCount: ports.status.gainCount,
            lossCount: ports.status.lossCount,
            nonfinitePixelCount: ports.status.nonfinitePixelCount
          }
        }
      })
    );
    await fixture.run();
    const limit = GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE;
    expect(
      await readIntegers(views.changeClass.buffer, 4),
      'strict comparison at zero LoD'
    ).toEqual([1, 2, 0, 1]);
    expectClose(await readFloats(views.levelOfDetection.buffer, 4), [0, 0, 0, 0], 0, 'zero LoD');
    expectClose(
      await readFloats(views.significance.buffer, 4),
      [limit, -limit, 0, limit],
      0,
      'finite zero-LoD z'
    );
    expect(await readIntegers(views.changedCount.buffer, 4), 'zero LoD changed count').toEqual([3]);

    // With no variances, 2 * sqrt(0.75²) = 1.5 and the z denominator is 0.75.
    parameters.write(
      getGPUSplatChangeDetectionParameterValues({confidenceMultiplier: 2, registrationError: 0.75})
    );
    await fixture.run();
    expect(await readIntegers(views.changeClass.buffer, 4), 'registration only').toEqual([
      0, 0, 0, 0
    ]);
    expectClose(
      await readFloats(views.levelOfDetection.buffer, 4),
      [1.5, 1.5, 1.5, 1.5],
      1e-6,
      'registration LoD'
    );
    expectClose(
      await readFloats(views.significance.buffer, 4),
      [4 / 3, -4 / 3, 0, 1 / 6],
      1e-6,
      'registration z'
    );
    expect(
      await readIntegers(views.changedCount.buffer, 4),
      'registration-only count cleared'
    ).toEqual([0]);

    parameters.write(getGPUSplatChangeDetectionParameterValues({minimumLevelOfDetection: 1e-12}));
    await fixture.run();
    expectClose(
      await readFloats(views.significance.buffer, 4),
      [limit, -limit, 0, limit],
      0,
      'finite clamped z for a nonzero detection level'
    );
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

it('adds both volume signs across workgroups and clears the requested volumes at zero area', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'volume-settings',
    format: 'float32',
    length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
    values: getGPUSplatChangeDetectionParameterValues({cellArea: 2})
  });
  try {
    const pixels = 17 * 17;
    const validity = fixture.view('uint32', new Uint32Array(pixels).fill(1));
    const before = fixture.view('float32', new Float32Array(pixels));
    const after = fixture.view(
      'float32',
      Float32Array.from({length: pixels}, (_, index) => (index % 3 === 0 ? 1 : -2))
    );
    const {views, ports} = makeOutput(fixture, pixels);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 17,
        height: 17,
        surfaceKind: 'elevation',
        parameters: parameters.importToGraph(fixture.graph),
        before: {surface: before.view, validity: validity.view},
        after: {surface: after.view, validity: validity.view},
        output: {
          difference: ports.difference,
          levelOfDetection: ports.levelOfDetection,
          changeClass: ports.changeClass,
          validity: ports.validity,
          significance: ports.significance,
          status: ports.status
        }
      })
    );
    await fixture.run();
    // In indices 0 to 288, 97 multiples of 3 gain 2 cubic units each and 192 others lose 4.
    // An accumulator that publishes only from workgroup zero cannot match these exact totals.
    expect(await readIntegers(views.changedCount.buffer, 4), 'all 289 rows changed').toEqual([289]);
    expect(await readIntegers(views.gainCount.buffer, 4), 'gain labels across groups').toEqual([
      97
    ]);
    expect(await readIntegers(views.lossCount.buffer, 4), 'loss labels across groups').toEqual([
      192
    ]);
    expectClose(await readFloats(views.gainVolume.buffer, 4), [194], 0, 'all gain terms');
    expectClose(await readFloats(views.lossVolume.buffer, 4), [-768], 0, 'all loss terms');

    parameters.write(getGPUSplatChangeDetectionParameterValues({cellArea: 0}));
    await fixture.run();
    expect(await readIntegers(views.changedCount.buffer, 4), 'area changes volume only').toEqual([
      289
    ]);
    expectClose(await readFloats(views.gainVolume.buffer, 4), [0], 0, 'disabled fill');
    expectClose(await readFloats(views.lossVolume.buffer, 4), [0], 0, 'disabled cut');
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
});

async function withChangeFixture(
  settings: Parameters<typeof getGPUSplatChangeDetectionParameterValues>[0],
  run: (fixture: Fixture, parameters: GPUParameterBuffer<'float32'>) => Promise<void>
) {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const fixture = makeSpatialFixture(device);
  const parameters = new GPUParameterBuffer(device, {
    id: 'review-settings',
    format: 'float32',
    length: GPU_SPLAT_CHANGE_DETECTION_PARAMETER_LENGTH,
    values: getGPUSplatChangeDetectionParameterValues(settings)
  });
  try {
    await run(fixture, parameters);
  } finally {
    fixture.destroy();
    parameters.destroy();
  }
}

function makeValidSurface(fixture: Fixture, values: number[]) {
  const surface = fixture.view('float32', Float32Array.from(values));
  const validity = fixture.view('uint32', new Uint32Array(values.length).fill(1));
  return {surface, ports: {surface: surface.view, validity: validity.view}};
}

function makeColors(fixture: Fixture, values: number[]) {
  const backing = fixture.view('float32', Float32Array.from(values), 16);
  return fixture.graph.createDataView(backing.view.buffer, {
    format: 'float32x4',
    length: values.length / 4,
    byteOffset: 16
  });
}

function elevationOutput(fixture: Fixture, length: number) {
  const {views, ports} = makeOutput(fixture, length);
  const {difference, levelOfDetection, changeClass, validity, significance, status} = ports;
  return {
    views,
    ports: {difference, levelOfDetection, changeClass, validity, significance, status}
  };
}

function surveyFloat(fixture: Fixture) {
  return fixture.view('float32', Float32Array.of(NaN));
}

function surveyScalar(fixture: Fixture) {
  return fixture.view('uint32', Uint32Array.of(0xffffffff));
}

function addSurveyFrame(
  fixture: Fixture,
  id: string,
  camera: GPUSplatCamera,
  input: SplatReferenceScene,
  width = 1
) {
  const length = input.opacities.length;
  const colors = makeColors(fixture, Array.from({length}, () => [1, 0, 0, 1]).flat());
  const positions = fixture.view('float32x3', Float32Array.from(input.positions));
  const scene = {
    positions: positions.view,
    scales: fixture.view('float32x3', Float32Array.from(input.scales)).view,
    rotations: makeColors(fixture, Array.from(input.rotations)),
    opacities: fixture.view('float32', Float32Array.from(input.opacities)).view,
    colors
  };
  const frame = new GPUSplatFrame({
    id: `${id}-frame`,
    scene,
    cameraKind: camera.kind,
    cameraParameters: fixture.view('float32', getGPUSplatCameraParameterValues(camera)).view,
    width,
    height: 1,
    tileSize: 1,
    lowPassVariance: 0,
    output: {
      records: fixture.view('float32', new Float32Array(length * GPU_SPLAT_FRAME_RECORD_STRIDE))
        .view,
      tileOffsets: fixture.view('uint32', new Uint32Array(width + 1)).view,
      pairRows: fixture.view('uint32', new Uint32Array(length * width)).view,
      status: {
        count: surveyScalar(fixture).view,
        requiredCount: surveyScalar(fixture).view,
        overflow: surveyScalar(fixture).view
      }
    }
  });
  fixture.graph.add(frame);
  return {frame: frame.port, scene, positions};
}

function singleCellCamera(westEdge = 0) {
  return getSplatNadirCamera(
    {westEdge, northEdge: 1, cellSize: 1, width: 1, height: 1},
    {topElevation: 10, bottomElevation: 0}
  );
}

function addSurveySurface(
  fixture: Fixture,
  id: string,
  source: ReturnType<typeof addSurveyFrame>,
  maximumTileSplats?: number
) {
  const surface = fixture.view('float32', new Float32Array(source.frame.width).fill(NaN));
  const validity = fixture.view('uint32', new Uint32Array(source.frame.width).fill(0xffffffff));
  const candidateOverflow = surveyScalar(fixture);
  const validCount = surveyScalar(fixture);
  const status = {validCount: validCount.view, candidateOverflow: candidateOverflow.view};
  fixture.graph.add(
    new GPUSplatToDSM({
      id: `${id}-dsm`,
      frame: source.frame,
      scene: source.scene,
      maximumTileSplats,
      output: {elevations: surface.view, validity: validity.view, status}
    })
  );
  return {surface, validity, status, candidateOverflow, validCount};
}

function addSurveyVariance(
  fixture: Fixture,
  id: string,
  source: ReturnType<typeof addSurveyFrame>,
  sampling: 'center' | 'ray-maximum',
  maximumTileSplats?: number
) {
  const variance = surveyFloat(fixture);
  const validity = surveyScalar(fixture);
  const candidateOverflow = surveyScalar(fixture);
  const status = {
    ambiguousCount: surveyScalar(fixture).view,
    candidateOverflow: candidateOverflow.view
  };
  const contributor = new GPUSplatDepthVariance({
    id: `${id}-variance`,
    frame: source.frame,
    ...(sampling === 'ray-maximum'
      ? {splatDepth: sampling, scene: source.scene}
      : {splatDepth: sampling}),
    maximumTileSplats,
    output: {variance: variance.view, validity: validity.view, status}
  });
  fixture.graph.add(contributor);
  return {port: contributor.port, variance, candidateOverflow};
}

it('keeps an equal DSM surface present when only one orthomosaic has usable color', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const camera = singleCellCamera();
    function addEpoch(id: string, opacity: number) {
      const source = addSurveyFrame(fixture, id, camera, {
        positions: [0.5, 0.5, 5],
        scales: [1, 1, 0.5],
        rotations: [1, 0, 0, 0],
        opacities: [opacity]
      });
      const dsm = addSurveySurface(fixture, id, source);
      const colorValidity = surveyScalar(fixture);
      const colors = makeColors(fixture, [NaN, NaN, NaN, NaN]);
      const colorStatus = {candidateOverflow: surveyScalar(fixture).view};
      fixture.graph.add(
        new GPUSplatOrthomosaic({
          id: `${id}-mosaic`,
          ...source,
          minimumOpacity: 0.7,
          output: {colors, validity: colorValidity.view, status: colorStatus}
        })
      );
      const coverage = surveyFloat(fixture);
      const opacityValidity = surveyScalar(fixture);
      const opacityStatus = {candidateOverflow: surveyScalar(fixture).view};
      fixture.graph.add(
        new GPUSplatCoverage({
          id: `${id}-coverage`,
          frame: source.frame,
          minimumOpacity: 0.7,
          output: {opacity: coverage.view, validity: opacityValidity.view, status: opacityStatus}
        })
      );
      return {
        dsm,
        colorValidity,
        opacityValidity,
        ports: {
          surface: dsm.surface.view,
          validity: dsm.validity.view,
          surfaceStatus: dsm.status,
          colors,
          colorValidity: colorValidity.view,
          colorStatus,
          opacity: coverage.view,
          opacityValidity: opacityValidity.view,
          opacityStatus
        }
      };
    }
    const before = addEpoch('before', 0.8);
    const after = addEpoch('after', 0.6);
    const output = makeOutput(fixture, 1);
    const candidateOverflow = surveyScalar(fixture);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'elevation',
        before: before.ports,
        after: after.ports,
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          ...output.ports,
          status: {...output.ports.status, candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    for (const [epoch, validAuxiliary] of [
      [before, 1],
      [after, 0]
    ] as const) {
      expect(await readIntegers(epoch.dsm.validity.buffer)).toEqual([1]);
      expectClose(await readFloats(epoch.dsm.surface.buffer), [5], 1e-6, 'DSM sheet elevation');
      expect(await readIntegers(epoch.colorValidity.buffer)).toEqual([validAuxiliary]);
      expect(await readIntegers(epoch.opacityValidity.buffer)).toEqual([validAuxiliary]);
    }
    expect(await readIntegers(output.views.changeClass.buffer, 4)).toEqual([
      GPU_SPLAT_CHANGE_CLASS_UNCHANGED
    ]);
    expect(await readIntegers(output.views.validity.buffer, 4)).toEqual([1]);
    expect(await readIntegers(output.views.changedCount.buffer, 4)).toEqual([0]);
    expect(await readFloats(output.views.colorDifference.buffer, 4)).toEqual([0]);
    expect(await readIntegers(output.views.colorChanged.buffer, 4)).toEqual([0]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
  });
});

it('combines independent DSM and variance losses on every replay without a caller reduction', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const camera = singleCellCamera();
    const positions = (rearHeight: number) => Float32Array.of(0.5, 0.5, 8, 0.5, 0.5, rearHeight);
    function addEpoch(id: string, rearHeight: number, dsmCap: number, varianceCap: number) {
      const source = addSurveyFrame(fixture, id, camera, {
        positions: Array.from(positions(rearHeight)),
        scales: [1, 1, 0.5, 1, 1, 0.5],
        rotations: [1, 0, 0, 0, 1, 0, 0, 0],
        opacities: [0.8, 0.8]
      });
      const dsm = addSurveySurface(fixture, id, source, dsmCap);
      const variance = addSurveyVariance(fixture, id, source, 'ray-maximum', varianceCap);
      return {
        dsm,
        variance,
        positions: source.positions.buffer,
        ports: {
          surface: dsm.surface.view,
          validity: dsm.validity.view,
          splatDepth: 'ray-maximum' as const,
          surfaceStatus: dsm.status,
          varianceRaster: variance.port
        }
      };
    }
    const before = addEpoch('before', 5, 2, 1);
    const after = addEpoch('after', -5, 1, 2);
    const output = elevationOutput(fixture, 1);
    const candidateOverflow = surveyScalar(fixture);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'elevation',
        before: before.ports,
        after: after.ports,
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          ...output.ports,
          status: {...output.ports.status, candidateOverflow: candidateOverflow.view}
        }
      })
    );
    async function checkLoss(expected: number[]) {
      await fixture.run();
      const actual = await Promise.all(
        [
          before.dsm.candidateOverflow.buffer,
          before.variance.candidateOverflow.buffer,
          after.dsm.candidateOverflow.buffer,
          after.variance.candidateOverflow.buffer,
          candidateOverflow.buffer
        ].map(async buffer => (await readIntegers(buffer))[0])
      );
      expect(actual, 'before DSM and variance, after DSM and variance, combined').toEqual(expected);
    }

    // The nadir camera sees the rear sheet at 5 and clips it at -5 without changing capacity.
    await checkLoss([0, 1, 0, 0, 1]);
    before.positions.write(positions(-5));
    after.positions.write(positions(5));
    await checkLoss([0, 0, 1, 0, 1]);
    after.positions.write(positions(-5));
    await checkLoss([0, 0, 0, 0, 0]);
  });
});

it('pairs the tilted DSM epochs with ray-maximum variance and rejects centre variance', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const camera = singleCellCamera();
    function addEpoch(id: string, height: number) {
      const source = addSurveyFrame(fixture, id, camera, {
        positions: [0, 0.5, height, 0, 0.5, height],
        scales: [1, 1, 0.5, 1, 1, 0.5],
        rotations: [2, 0, -1, 0, 2, 0, 1, 0],
        opacities: [0.9, 0.9]
      });
      const dsm = addSurveySurface(fixture, id, source);
      const variance = addSurveyVariance(fixture, id, source, 'ray-maximum');
      return {
        source,
        variance,
        ports: {
          surface: dsm.surface.view,
          validity: dsm.validity.view,
          surfaceStatus: dsm.status,
          splatDepth: 'ray-maximum' as const,
          varianceRaster: variance.port
        }
      };
    }
    const before = addEpoch('before', 5);
    const after = addEpoch('after', 5.125);
    const center = addSurveyVariance(fixture, 'before-center', before.source, 'center');
    const candidateOverflow = surveyScalar(fixture);
    const output = elevationOutput(fixture, 1);
    const props = {
      width: 1,
      height: 1,
      surfaceKind: 'elevation' as const,
      before: before.ports,
      after: after.ports,
      parameters: parameters.importToGraph(fixture.graph),
      output: {
        ...output.ports,
        status: {...output.ports.status, candidateOverflow: candidateOverflow.view}
      }
    };
    expect(
      () =>
        new GPUSplatChangeDetection({
          ...props,
          before: {...before.ports, varianceRaster: center.port}
        })
    ).toThrow(/before.varianceRaster must match the surface camera kind, z units and splatDepth/);
    fixture.graph.add(new GPUSplatChangeDetection(props));
    await fixture.run();
    // Projected x variance is 13/25. At x=.5 the difference between peaks is 9/13.
    const alpha = 0.9 * Math.exp(-25 / 104);
    const expectedVariance = ((1 - alpha) * (9 / 13) ** 2) / (2 - alpha) ** 2;
    expectClose(await readFloats(center.variance.buffer), [0], 0, 'centre variance');
    for (const epoch of [before, after]) {
      expectClose(
        await readFloats(epoch.variance.variance.buffer),
        [expectedVariance],
        2e-5,
        'ray variance'
      );
    }
    expectClose(
      await readFloats(output.views.difference.buffer, 4),
      [0.125],
      2e-5,
      'elevation difference'
    );
    expectClose(
      await readFloats(output.views.levelOfDetection.buffer, 4),
      [1.96 * Math.sqrt(2 * expectedVariance)],
      2e-5,
      'matched DSM detection level'
    );
    expect(await readIntegers(output.views.changeClass.buffer, 4)).toEqual([
      GPU_SPLAT_CHANGE_CLASS_UNCHANGED
    ]);
  });
});

it('rejects different depth statistics from the same two-layer producer', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const source = addSurveyFrame(fixture, 'statistics', singleCellCamera(), {
      positions: [0.5, 0.5, 8, 0.5, 0.5, 5],
      scales: [1, 1, 0.5, 1, 1, 0.5],
      rotations: [1, 0, 0, 0, 1, 0, 0, 0],
      opacities: [0.4, 0.9]
    });
    const firstSurface = surveyFloat(fixture);
    const expected = surveyFloat(fixture);
    const depth = new GPUSplatDepth({
      frame: source.frame,
      output: {
        firstSurface: {depth: firstSurface.view, validity: surveyScalar(fixture).view},
        expected: {depth: expected.view, validity: surveyScalar(fixture).view},
        status: {candidateOverflow: surveyScalar(fixture).view}
      }
    });
    fixture.graph.add(depth);
    if (!depth.port.firstSurface || !depth.port.expected) throw new Error('Depth products missing');
    const {ports} = elevationOutput(fixture, 1);
    const {changedCount, gainCount, lossCount, nonfinitePixelCount} = ports.status;
    const props = {
      width: 1,
      height: 1,
      surfaceKind: 'depth' as const,
      before: {depthRaster: depth.port.firstSurface},
      after: {depthRaster: depth.port.expected},
      parameters: parameters.importToGraph(fixture.graph),
      output: {
        ...ports,
        status: {
          changedCount,
          gainCount,
          lossCount,
          nonfinitePixelCount,
          candidateOverflow: surveyScalar(fixture).view
        }
      }
    };
    expect(() => new GPUSplatChangeDetection(props)).toThrow(
      'before.depthRaster.statistic and after.depthRaster.statistic must match'
    );
    await fixture.run();
    expectClose(await readFloats(firstSurface.buffer), [5], 0, 'first surface');
    // The 0.4 front visit misses the 0.5 crossing. The back blending weight is 0.6 × 0.9.
    expectClose(
      await readFloats(expected.buffer),
      [(0.4 * 2 + 0.54 * 5) / 0.94],
      1e-6,
      'expected depth'
    );
  });
});

it('uses the real typed Depth raster with the variance of its opposed ray peaks', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const camera = singleCellCamera(0.5);
    const cosine = Math.cos(Math.PI / 8);
    const sine = Math.sin(Math.PI / 8);
    function addEpoch(id: string, elevation: number) {
      const source = addSurveyFrame(fixture, id, camera, {
        positions: [0, 0.5, elevation, 0, 0.5, elevation],
        scales: [2, 1, 1, 2, 1, 1],
        rotations: [cosine, 0, -sine, 0, cosine, 0, sine, 0],
        opacities: [0.9, 0.9]
      });
      const depth = new GPUSplatDepth({
        id: `${id}-depth`,
        ...source,
        splatDepth: 'ray-maximum',
        output: {
          firstSurface: {depth: surveyFloat(fixture).view, validity: surveyScalar(fixture).view},
          status: {candidateOverflow: surveyScalar(fixture).view}
        }
      });
      fixture.graph.add(depth);
      if (!depth.port.firstSurface) throw new Error('first-surface depth port is missing');
      return {
        depthRaster: depth.port.firstSurface,
        varianceRaster: addSurveyVariance(fixture, id, source, 'ray-maximum').port
      };
    }
    const before = addEpoch('before', 5);
    const after = addEpoch('after', 5.125);
    const {views, ports} = elevationOutput(fixture, 1);
    const candidateOverflow = surveyScalar(fixture);
    const {changedCount, gainCount, lossCount, nonfinitePixelCount} = ports.status;
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'depth',
        before,
        after,
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          ...ports,
          status: {
            changedCount,
            gainCount,
            lossCount,
            nonfinitePixelCount,
            candidateOverflow: candidateOverflow.view
          }
        }
      })
    );
    await fixture.run();
    // One unit east, the slopes are ±.6 and the projected x variance is 2.5.
    const alpha = 0.9 * Math.exp(-0.2);
    const expectedVariance = ((1 - alpha) * 1.2 ** 2) / (2 - alpha) ** 2;
    expectClose(
      await readFloats(views.difference.buffer, 4),
      [-0.125],
      2e-5,
      'signed depth change'
    );
    expectClose(
      await readFloats(views.levelOfDetection.buffer, 4),
      [1.96 * Math.sqrt(2 * expectedVariance)],
      2e-5,
      'matched depth detection level'
    );
    expect(await readIntegers(views.changeClass.buffer, 4)).toEqual([
      GPU_SPLAT_CHANGE_CLASS_UNCHANGED
    ]);
  });
});

it('drops nonpositive perspective z and keeps signed orthographic z', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [0, -1, -1]);
    const after = makeValidSurface(fixture, [1, 0, -2]);
    const settings = parameters.importToGraph(fixture.graph);
    const results = [];
    for (const cameraKind of ['perspective', 'orthographic'] as const) {
      const {views, ports} = elevationOutput(fixture, 3);
      const {changedCount, gainCount, lossCount, nonfinitePixelCount} = ports.status;
      const metadata = {depthKind: 'z', splatDepth: 'center', cameraKind} as const;
      fixture.graph.add(
        new GPUSplatChangeDetection({
          id: cameraKind,
          width: 3,
          height: 1,
          surfaceKind: 'depth',
          before: {...before.ports, ...metadata},
          after: {...after.ports, ...metadata},
          parameters: settings,
          output: {...ports, status: {changedCount, gainCount, lossCount, nonfinitePixelCount}}
        })
      );
      results.push(views.changeClass.buffer);
    }
    await fixture.run();
    expect(await readIntegers(results[0], 4)).toEqual([
      3,
      GPU_SPLAT_CHANGE_CLASS_NO_DATA,
      GPU_SPLAT_CHANGE_CLASS_NO_DATA
    ]);
    expect(await readIntegers(results[1], 4)).toEqual([1, 1, 2]);
  });
});

it('rejects a real off-axis perspective range raster paired with z variance', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const source = addSurveyFrame(
      fixture,
      'range',
      {
        kind: 'perspective',
        viewMatrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
        focalLength: [1, 1],
        principalPoint: [-0.5, 0.5],
        near: 0.5,
        far: 10
      },
      {
        positions: [2, 0, 2],
        scales: [1, 1, 1],
        rotations: [1, 0, 0, 0],
        opacities: [0.8]
      }
    );
    const range = surveyFloat(fixture);
    const depth = new GPUSplatDepth({
      id: 'range-depth',
      frame: source.frame,
      depthKind: 'range',
      output: {
        firstSurface: {depth: range.view, validity: surveyScalar(fixture).view},
        status: {candidateOverflow: surveyScalar(fixture).view}
      }
    });
    fixture.graph.add(depth);
    if (!depth.port.firstSurface) throw new Error('first-surface depth port is missing');
    const epoch = {
      depthRaster: depth.port.firstSurface,
      varianceRaster: addSurveyVariance(fixture, 'range', source, 'center').port
    };
    const {ports} = elevationOutput(fixture, 1);
    const {changedCount, gainCount, lossCount, nonfinitePixelCount} = ports.status;
    expect(
      () =>
        new GPUSplatChangeDetection({
          width: 1,
          height: 1,
          surfaceKind: 'depth',
          before: epoch,
          after: epoch,
          parameters: parameters.importToGraph(fixture.graph),
          output: {
            ...ports,
            status: {
              changedCount,
              gainCount,
              lossCount,
              nonfinitePixelCount,
              candidateOverflow: surveyScalar(fixture).view
            }
          }
        })
    ).toThrow(/before.depthKind must be 'z'/);
    await fixture.run();
    expectClose(await readFloats(range.buffer), [2 * Math.sqrt(2)], 2e-6, 'off-axis range');
  });
});

it('keeps neighboring variances on opposite sides of a strict detection tie', async () => {
  await withChangeFixture({confidenceMultiplier: 2, cellArea: 1}, async (fixture, parameters) => {
    const varianceValues = new Float32Array([0.28125, 0.2812499701976776]);
    const beforeVariance = fixture.view('float32', varianceValues);
    const afterVariance = fixture.view('float32', varianceValues);
    const before = makeValidSurface(fixture, [0, 0]);
    const after = makeValidSurface(fixture, [1.5, 1.5]);
    const output = elevationOutput(fixture, 2);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 2,
        height: 1,
        surfaceKind: 'elevation',
        before: {...before.ports, variance: beforeVariance.view},
        after: {...after.ports, variance: afterVariance.view},
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    await fixture.run();
    // 2 * sqrt(2 * 0.28125) = 1.5 exactly. Lowering each variance by one float32 ULP
    // gives the predecessor of 1.5. Rounding sqrt(variance) per epoch merges both inputs.
    const levels = [1.5, 1.4999998807907104];
    expectClose(
      await readFloats(output.views.levelOfDetection.buffer, 4),
      levels,
      0,
      'neighboring detection levels'
    );
    expect(
      await readIntegers(output.views.changeClass.buffer, 4),
      'exact tie followed by a gain'
    ).toEqual([0, 1]);
    expect(
      await readIntegers(output.views.gainCount.buffer, 4),
      'only the second pixel contributed'
    ).toEqual([1]);
    expectClose(await readFloats(output.views.gainVolume.buffer, 4), [1.5], 0, 'strict-tie fill');
  });
});

it('reads shared DSM loss once and keeps valid cells, changes and nonfinite pixels separate', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const camera = getSplatNadirCamera(
      {westEdge: 0, northEdge: 1, cellSize: 1, width: 2, height: 1},
      {topElevation: 10, bottomElevation: 0}
    );
    const source = addSurveyFrame(
      fixture,
      'tallies',
      camera,
      {
        positions: [1.5, 0.5, 5],
        scales: [0.1, 0.1, 0.5],
        rotations: [1, 0, 0, 0],
        opacities: [0.8]
      },
      2
    );
    const dsm = addSurveySurface(fixture, 'tallies', source);
    const staleLoss = fixture.view('uint32', Uint32Array.of(1)).view;
    let lossReads = 0;
    Object.defineProperty(dsm.status, 'candidateOverflow', {
      get() {
        lossReads += 1;
        return lossReads === 1 ? dsm.candidateOverflow.view : staleLoss;
      }
    });
    const opacity = fixture.view('float32', Float32Array.of(0, 0.8));
    const epoch = {
      surface: dsm.surface.view,
      validity: dsm.validity.view,
      surfaceStatus: dsm.status
    };
    const {views, ports} = elevationOutput(fixture, 2);
    const candidateOverflow = surveyScalar(fixture);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 2,
        height: 1,
        surfaceKind: 'elevation',
        before: {...epoch, opacity: opacity.view},
        after: epoch,
        parameters: parameters.importToGraph(fixture.graph),
        output: {...ports, status: {...ports.status, candidateOverflow: candidateOverflow.view}}
      })
    );
    await fixture.run();
    expect(lossReads).toBe(1);
    expect(await readFloats(dsm.surface.buffer)).toEqual([0, 5]);
    expect(await readIntegers(dsm.validity.buffer)).toEqual([0, 1]);
    expect(await readIntegers(dsm.validCount.buffer)).toEqual([1]);
    expect(await readIntegers(candidateOverflow.buffer)).toEqual([0]);
    expect(await readIntegers(views.changeClass.buffer, 4)).toEqual([5, 0]);
    expect(await readIntegers(views.changedCount.buffer, 4)).toEqual([0]);
    expect(await readIntegers(views.nonfinitePixelCount.buffer, 4)).toEqual([0]);

    opacity.buffer.write(Float32Array.of(0, NaN));
    await fixture.run();
    expect(await readIntegers(dsm.validCount.buffer)).toEqual([1]);
    expect(await readIntegers(views.changeClass.buffer, 4)).toEqual([5, 5]);
    expect(await readIntegers(views.changedCount.buffer, 4)).toEqual([0]);
    expect(await readIntegers(views.nonfinitePixelCount.buffer, 4)).toEqual([1]);
  });
});

it('counts only nonfinite epoch inputs while withholding finite domain errors', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [10, 10, NaN]);
    const after = makeValidSurface(fixture, [10, 10, 2]);
    const opacity = fixture.view('float32', new Float32Array([1.125, NaN, 1]));
    const output = elevationOutput(fixture, 3);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 3,
        height: 1,
        surfaceKind: 'elevation',
        before: {...before.ports, opacity: opacity.view},
        after: after.ports,
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    await fixture.run();
    expect(
      await readIntegers(output.views.changeClass.buffer, 4),
      'finite bad opacity, NaN opacity and NaN surface are no-data'
    ).toEqual([5, 5, 5]);
    expect(
      await readIntegers(output.views.nonfinitePixelCount.buffer, 4),
      'the NaN opacity and NaN surface each contribute one pixel'
    ).toEqual([2]);
    expect(
      await readIntegers(output.views.validity.buffer, 4),
      'none of the pixels are comparable'
    ).toEqual([0, 0, 0]);
  });
});

it('reports upstream loss evidence alongside available changes and rewrites the flag on replay', async () => {
  await withChangeFixture({cellArea: 1}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [10]);
    const after = makeValidSurface(fixture, [12]);
    const upstreamCandidates = fixture.view('uint32', new Uint32Array([1]), 4);
    const upstreamOverflow = fixture.view('uint32', new Uint32Array([0]), 4);
    const upstreamComplete = fixture.view('uint32', new Uint32Array([1]), 4);
    const clearFlag = fixture.view('uint32', Uint32Array.of(0)).view;
    const completeFlag = fixture.view('uint32', Uint32Array.of(1)).view;
    const candidateOverflow = fixture.view('uint32', new Uint32Array([0xffffffff]), 4);
    const output = elevationOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'elevation',
        before: {
          ...before.ports,
          status: {
            candidateOverflow: upstreamCandidates.view,
            overflow: clearFlag,
            complete: completeFlag
          },
          // Eight loss inputs force two dispatches. Only the final input can be in the second.
          surfaceStatus: {candidateOverflow: clearFlag, overflow: clearFlag, complete: completeFlag}
        },
        after: {
          ...after.ports,
          status: {overflow: upstreamOverflow.view, complete: upstreamComplete.view}
        },
        parameters: parameters.importToGraph(fixture.graph),
        output: {
          ...output.ports,
          status: {...output.ports.status, candidateOverflow: candidateOverflow.view}
        }
      })
    );
    await fixture.run();
    expect(await readIntegers(candidateOverflow.buffer, 4), 'candidate loss from before').toEqual([
      1
    ]);
    expect(
      await readIntegers(output.views.changeClass.buffer, 4),
      'available surface still gives a gain'
    ).toEqual([1]);
    expect(
      await readIntegers(output.views.changedCount.buffer, 4),
      'available change count'
    ).toEqual([1]);
    expectClose(
      await readFloats(output.views.gainVolume.buffer, 4),
      [2],
      0,
      'available volume with loss evidence'
    );

    upstreamCandidates.buffer.write(new Uint32Array([0]), 4);
    await fixture.run();
    expect(
      await readIntegers(candidateOverflow.buffer, 4),
      'replayed clear upstream signals'
    ).toEqual([0]);

    upstreamComplete.buffer.write(new Uint32Array([0]), 4);
    await fixture.run();
    expect(await readIntegers(candidateOverflow.buffer, 4), 'complete = 0 carries loss').toEqual([
      1
    ]);

    upstreamComplete.buffer.write(new Uint32Array([1]), 4);
    upstreamOverflow.buffer.write(new Uint32Array([1]), 4);
    await fixture.run();
    expect(
      await readIntegers(candidateOverflow.buffer, 4),
      'overflow from after carries loss'
    ).toEqual([1]);
  });
});

it('withholds significance for missing variance and skips individually masked auxiliary samples', async () => {
  await withChangeFixture({}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [10, 10]);
    const after = makeValidSurface(fixture, [11, 11]);
    const variance = fixture.view('float32', new Float32Array([0, 0]));
    const varianceValidity = fixture.view('uint32', new Uint32Array([0, 1]));
    const colors = makeColors(fixture, [0, 0, 0.25, 1, 0, 0, 0, 0]);
    const beforeColors = makeColors(fixture, [0, 0, 0, 1, 0, 0, 0, 1]);
    const colorValidity = fixture.view('uint32', new Uint32Array([1, 0]));
    const opacity = fixture.view('float32', new Float32Array([1, NaN]));
    const opacityValidity = fixture.view('uint32', new Uint32Array([1, 0]));
    const output = makeOutput(fixture, 2);
    const participating = {
      variance: variance.view,
      varianceValidity: varianceValidity.view,
      colors,
      colorValidity: colorValidity.view,
      opacity: opacity.view,
      opacityValidity: opacityValidity.view
    };
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 2,
        height: 1,
        surfaceKind: 'elevation',
        before: {...before.ports, colors: beforeColors},
        after: {...after.ports, ...participating},
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    await fixture.run();
    expect(
      await readIntegers(output.views.changeClass.buffer, 4),
      'missing variance withholds significance, while missing color and opacity leave the surface comparison valid'
    ).toEqual([5, 1]);
    expect(
      await readIntegers(output.views.changedCount.buffer, 4),
      'neither pixel is classified as appeared or disappeared'
    ).toEqual([1]);
    expect(
      await readIntegers(output.views.nonfinitePixelCount.buffer, 4),
      'no-data masks are not nonfinite input'
    ).toEqual([0]);
    expectClose(
      await readFloats(output.views.significance.buffer, 4),
      [0, GPU_SPLAT_CHANGE_DETECTION_MAXIMUM_SIGNIFICANCE],
      0,
      'missing variance withholds only the uncertainty-based result'
    );
    expectClose(
      await readFloats(output.views.difference.buffer, 4),
      [1, 1],
      0,
      'measured differences'
    );

    expectClose(
      await readFloats(output.views.colorDifference.buffer, 4),
      [0.25, 0],
      0,
      'color distance obeys its own mask even when variance is missing'
    );

    varianceValidity.buffer.write(new Uint32Array([1, 1]));
    colorValidity.buffer.write(new Uint32Array([1, 1]));
    await fixture.run();
    expect(
      await readIntegers(output.views.changeClass.buffer, 4),
      'genuine zero variance with valid coverage'
    ).toEqual([1, 1]);
    expect(
      await readIntegers(output.views.changedCount.buffer, 4),
      'both samples became present'
    ).toEqual([2]);
  });
});

it('combines registration error with two nonzero capture variances', async () => {
  await withChangeFixture(
    {confidenceMultiplier: 1, registrationError: 4},
    async (fixture, parameters) => {
      const before = makeValidSurface(fixture, [0]);
      const after = makeValidSurface(fixture, [4.5]);
      const beforeVariance = fixture.view('float32', new Float32Array([4]));
      const afterVariance = fixture.view('float32', new Float32Array([5]));
      const output = elevationOutput(fixture, 1);
      fixture.graph.add(
        new GPUSplatChangeDetection({
          width: 1,
          height: 1,
          surfaceKind: 'elevation',
          before: {...before.ports, variance: beforeVariance.view},
          after: {...after.ports, variance: afterVariance.view},
          parameters: parameters.importToGraph(fixture.graph),
          output: output.ports
        })
      );
      await fixture.run();
      // sqrt(4 + 5 + 4²) = 5. A kernel using registration error only without variance gives 3.
      expectClose(
        await readFloats(output.views.levelOfDetection.buffer, 4),
        [5],
        0,
        'combined LoD'
      );
      expect(await readIntegers(output.views.changeClass.buffer, 4), '4.5 is within LoD 5').toEqual(
        [0]
      );
      expect(
        await readIntegers(output.views.changedCount.buffer, 4),
        'no combined-uncertainty gain'
      ).toEqual([0]);
    }
  );
});

it('detects blue-only change and observes an exact color threshold tie on replay', async () => {
  await withChangeFixture({colorChangeThreshold: 0.125}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [10]);
    const after = makeValidSurface(fixture, [10]);
    const output = makeOutput(fixture, 1);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 1,
        height: 1,
        surfaceKind: 'elevation',
        before: {...before.ports, colors: makeColors(fixture, [0, 0, 0, 1])},
        after: {...after.ports, colors: makeColors(fixture, [0, 0, 0.25, 1])},
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    await fixture.run();
    expectClose(
      await readFloats(output.views.colorDifference.buffer, 4),
      [0.25],
      0,
      'blue-only distance'
    );
    expect(await readIntegers(output.views.colorChanged.buffer, 4), 'blue exceeds 0.125').toEqual([
      1
    ]);
    expect(await readIntegers(output.views.changeClass.buffer, 4), 'surface unchanged').toEqual([
      0
    ]);

    parameters.write(getGPUSplatChangeDetectionParameterValues({colorChangeThreshold: 0.25}));
    await fixture.run();
    expectClose(
      await readFloats(output.views.colorDifference.buffer, 4),
      [0.25],
      0,
      'distance after threshold replay'
    );
    expect(
      await readIntegers(output.views.colorChanged.buffer, 4),
      'threshold tie clears flag'
    ).toEqual([0]);
  });
});

it('rounds the fixed-point volume once in either raster order', async () => {
  await withChangeFixture({cellArea: 1}, async (fixture, parameters) => {
    const before = makeValidSurface(fixture, [0, 0, 0, 0]);
    const after = makeValidSurface(fixture, [1, 0.1, 0.1, 0.1]);
    const output = elevationOutput(fixture, 4);
    fixture.graph.add(
      new GPUSplatChangeDetection({
        width: 4,
        height: 1,
        surfaceKind: 'elevation',
        before: before.ports,
        after: after.ports,
        parameters: parameters.importToGraph(fixture.graph),
        output: output.ports
      })
    );
    // A rounded float32 sum of the forward terms can give 1.3000000715255737.
    const onceRounded = 1.2999999523162842;
    await fixture.run();
    expectClose(
      await readFloats(output.views.gainVolume.buffer, 4),
      [onceRounded],
      0,
      'forward volume'
    );

    after.surface.buffer.write(new Float32Array([0.1, 0.1, 0.1, 1]));
    await fixture.run();
    expectClose(
      await readFloats(output.views.gainVolume.buffer, 4),
      [onceRounded],
      0,
      'reversed volume'
    );
  });
});
