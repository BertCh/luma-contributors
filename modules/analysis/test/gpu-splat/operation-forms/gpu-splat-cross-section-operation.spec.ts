// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {CPUAnalysisOperation} from '../../../src/analysis-core/operations/cpu-analysis-operation';
import {GPUGraph, gpuGraph} from '@luma.gl/graph/api';
import {GPUVector, getGPUVectorFormatInfo} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {
  getCPUOperationFloat32Rows,
  getCPUOperationUint32Rows
} from '../../../src/analysis-core/operations/cpu-operation-rows';
import {GPUSplatCrossSectionOperation} from '../../../src/splat-analysis/operation-forms/index';
import {
  getGPUSplatCrossSectionParameterValues,
  GPUSplatCrossSection,
  type GPUSplatCrossSectionOutput
} from '../../../src/splat-analysis/operations/gpu-splat-cross-section';
import {
  getGPUSplatCameraParameterValues,
  getSplatSliceCamera
} from '../../../src/splat-analysis/operations/splat-camera';
import {requireTestDevice} from '../../../src/testing/require-test-device';
import {makeSpatialFixture, readFloats, readIntegers} from '../../spatial-test-utils';
import {runOperationGraph, type OperationGraphInput} from '../../utils/mixed-execution-test-utils';
import {getSectionOperationProps} from './splat-cross-section-operation-fixture';
import {
  FULL_SECTION_TILES,
  measureSectionOnCPU,
  MISSING_SECTION_ROW,
  projectSectionRecords,
  SECTION,
  SECTION_GAUSSIANS,
  SECTION_PRECISION_GAUSSIANS,
  SECTION_SETTINGS,
  SECTION_THRESHOLD_GAUSSIANS
} from './splat-cross-section-reference';

const PIXEL_COUNT = SECTION.width * SECTION.height;
const FLOAT_TOLERANCE = 2e-6;

type SectionCase = {
  name: string;
  tiles: readonly (readonly number[])[];
  capacity: number;
  requiredCount: number;
  overflow: number;
  precisionCullCount: number;
  precisionCulledRow?: number;
  maximumTileSplats?: number;
  gaussians?: typeof SECTION_GAUSSIANS;
  settings?: typeof SECTION_SETTINGS;
  packedColors: boolean;
  expectedLoss: number;
};

const SECTION_CASES: SectionCase[] = [
  {
    name: 'a complete frame with three spare pair slots and packed RGBA8',
    tiles: FULL_SECTION_TILES,
    capacity: 7,
    requiredCount: 4,
    overflow: 0,
    precisionCullCount: 0,
    packedColors: true,
    expectedLoss: 0
  },
  {
    name: 'a one-slot frame publishing its available prefix',
    // The frame clamps in scene-row order before sorting the kept pairs by depth.
    tiles: [[0], []],
    capacity: 1,
    requiredCount: 4,
    overflow: 1,
    precisionCullCount: 0,
    packedColors: false,
    expectedLoss: 1
  },
  {
    name: 'a walk cap admitting only the first row of each tile',
    tiles: FULL_SECTION_TILES,
    capacity: 7,
    requiredCount: 4,
    overflow: 0,
    precisionCullCount: 0,
    maximumTileSplats: 1,
    packedColors: true,
    expectedLoss: 1
  },
  {
    name: 'a projection loss with equal live and required counts',
    tiles: [[0], [0]],
    capacity: 7,
    requiredCount: 2,
    overflow: 0,
    precisionCullCount: 1,
    precisionCulledRow: 1,
    gaussians: SECTION_PRECISION_GAUSSIANS,
    packedColors: false,
    expectedLoss: 1
  },
  ...[0.5, 0.6].map(minimumOpacity => ({
    name: `two 0.3 contributions at minimum occupancy ${minimumOpacity}`,
    tiles: [
      [0, 1],
      [0, 1]
    ],
    capacity: 7,
    requiredCount: 4,
    overflow: 0,
    precisionCullCount: 0,
    gaussians: SECTION_THRESHOLD_GAUSSIANS,
    settings: {minimumAlpha: 0.2, minimumOpacity},
    packedColors: false,
    expectedLoss: 0
  }))
];

function makeInputs(scenario: SectionCase) {
  const {gaussians = SECTION_GAUSSIANS, settings = SECTION_SETTINGS} = scenario;
  const [firstTile, secondTile] = scenario.tiles;
  const liveCount = firstTile.length + secondTile.length;
  // Fill the spare slots with a valid and dominant row. It changes both density and count
  // if the last tile walks through physical capacity instead of stopping at its CSR end.
  const rowIndices = new Uint32Array(scenario.capacity);
  rowIndices.set([...firstTile, ...secondTile]);
  const camera = getSplatSliceCamera(SECTION);
  const rgba = scenario.packedColors
    ? {format: 'uint32' as const, values: Uint32Array.of(0xff0000ff, 0xffff0000)}
    : {
        format: 'float32x4' as const,
        values: Float32Array.from(gaussians.flatMap(gaussian => [...gaussian.rgb, 1]))
      };
  return {
    camera: {format: 'float32', values: getGPUSplatCameraParameterValues(camera)},
    projectedGaussians: {
      format: 'float32',
      values: projectSectionRecords(gaussians, scenario.precisionCulledRow)
    },
    tileOffsets: {format: 'uint32', values: Uint32Array.of(0, firstTile.length, liveCount)},
    tileSceneRows: {format: 'uint32', values: rowIndices},
    livePairs: {format: 'uint32', values: Uint32Array.of(liveCount)},
    requiredPairs: {format: 'uint32', values: Uint32Array.of(scenario.requiredCount)},
    pairCapacityLoss: {format: 'uint32', values: Uint32Array.of(scenario.overflow)},
    precisionCulls: {format: 'uint32', values: Uint32Array.of(scenario.precisionCullCount)},
    invalidGaussians: {format: 'uint32', values: Uint32Array.of(0)},
    pixelFlags: {format: 'uint32', values: Uint32Array.of(1, 0, 1, 0, 0, 1)},
    sectionThresholds: {
      format: 'float32',
      values: getGPUSplatCrossSectionParameterValues(settings)
    },
    positions: {
      format: 'float32x3',
      values: Float32Array.from(gaussians.flatMap(gaussian => gaussian.center))
    },
    scales: {
      format: 'float32x3',
      values: Float32Array.from(gaussians.flatMap(gaussian => gaussian.scales))
    },
    rotations: {format: 'float32x4', values: Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0)},
    opacities: {
      format: 'float32',
      values: Float32Array.from(gaussians, gaussian => gaussian.opacity)
    },
    rgba,
    classes: {
      format: 'uint32',
      values: Uint32Array.from(gaussians, gaussian => gaussian.semanticId)
    },
    mask: {format: 'uint32', values: Uint32Array.of(1, 1)}
  } satisfies Record<string, OperationGraphInput>;
}

async function measureDirectly(
  device: Device,
  inputs: ReturnType<typeof makeInputs>,
  scenario: SectionCase
) {
  const fixture = makeSpatialFixture(device);
  const {graph, view} = fixture;
  const floatOutput = (components = 1) =>
    view('float32', new Float32Array(PIXEL_COUNT * components).fill(NaN));
  const integerOutput = (length = PIXEL_COUNT) => view('uint32', new Uint32Array(length).fill(123));
  const fieldDensity = floatOutput();
  const occupancy = floatOutput();
  const validity = integerOutput();
  const colors = floatOutput(4);
  const dominantFieldRows = integerOutput();
  const dominantFieldSemanticIds = integerOutput();
  const contributingCount = integerOutput();
  const candidateOverflow = integerOutput(1);
  try {
    const rowCount = SECTION_GAUSSIANS.length;
    const colorWords =
      inputs.rgba.format === 'uint32'
        ? view('uint32', inputs.rgba.values)
        : view('float32', inputs.rgba.values);
    const output: GPUSplatCrossSectionOutput = {
      fieldDensity: fieldDensity.view,
      occupancy: occupancy.view,
      validity: validity.view,
      colors: graph.createDataView(colors.view.buffer, {format: 'float32x4', length: PIXEL_COUNT}),
      dominantFieldRows: dominantFieldRows.view,
      dominantFieldSemanticIds: dominantFieldSemanticIds.view,
      contributingCount: contributingCount.view,
      status: {candidateOverflow: candidateOverflow.view}
    };
    const frameStatus = {
      count: view('uint32', inputs.livePairs.values).view,
      requiredCount: view('uint32', inputs.requiredPairs.values).view,
      overflow: view('uint32', inputs.pairCapacityLoss.values).view,
      precisionCullCount: view('uint32', inputs.precisionCulls.values).view,
      invalidCount: view('uint32', inputs.invalidGaussians.values).view,
      pixelFlags: view('uint32', inputs.pixelFlags.values).view
    };
    graph.add(
      new GPUSplatCrossSection({
        frame: {
          width: SECTION.width,
          height: SECTION.height,
          tileSize: SECTION.tileSize,
          rowCount,
          cameraKind: 'slice',
          cameraParameters: view('float32', inputs.camera.values).view,
          records: view('float32', inputs.projectedGaussians.values).view,
          tileOffsets: view('uint32', inputs.tileOffsets.values).view,
          sceneRows: view('uint32', inputs.tileSceneRows.values).view,
          status: frameStatus
        },
        scene: {
          positions: view('float32x3', inputs.positions.values).view,
          scales: view('float32x3', inputs.scales.values).view,
          rotations: graph.createDataView(view('float32', inputs.rotations.values).view.buffer, {
            format: 'float32x4',
            length: rowCount
          }),
          opacities: view('float32', inputs.opacities.values).view,
          colors:
            inputs.rgba.format === 'uint32'
              ? graph.createDataView(colorWords.view.buffer, {format: 'unorm8x4', length: rowCount})
              : graph.createDataView(colorWords.view.buffer, {
                  format: 'float32x4',
                  length: rowCount
                }),
          semanticIds: view('uint32', inputs.classes.values).view,
          mask: view('uint32', inputs.mask.values).view
        },
        parameters: view('float32', inputs.sectionThresholds.values).view,
        maximumTileSplats: scenario.maximumTileSplats,
        output
      })
    );
    await fixture.run();
    return {
      fieldDensity: await readFloats(fieldDensity.buffer),
      occupancy: await readFloats(occupancy.buffer),
      validity: await readIntegers(validity.buffer),
      colors: await readFloats(colors.buffer),
      dominantFieldRows: await readIntegers(dominantFieldRows.buffer),
      dominantFieldSemanticIds: await readIntegers(dominantFieldSemanticIds.buffer),
      contributingCount: await readIntegers(contributingCount.buffer),
      candidateOverflow: await readIntegers(candidateOverflow.buffer)
    };
  } finally {
    fixture.destroy();
  }
}

function expectFiniteFloats(actual: ArrayLike<number>, expected: readonly number[]) {
  expect(actual.length).toBe(expected.length);
  for (const [index, value] of expected.entries()) {
    expect(Number.isFinite(actual[index]), `component ${index}`).toBe(true);
    expect(Math.abs(actual[index] - value), `component ${index}`).toBeLessThanOrEqual(
      FLOAT_TOLERANCE
    );
  }
}

it.each(
  SECTION_CASES
)('matches the direct and independently evaluated section for $name', async scenario => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = getSectionOperationProps();
  props.maximumTileSplats = scenario.maximumTileSplats;
  props.frame.status['pixelFlags'] = 'pixelFlags';
  // A live threshold input must take precedence. Using these initial values would blank the grid.
  props.minimumAlpha = 1;
  props.minimumOpacity = 1;
  const section = new GPUSplatCrossSectionOperation(props);
  const inputs = makeInputs(scenario);
  const profileId = 'select-first-section-column';
  const profile = new CPUAnalysisOperation({
    id: profileId,
    inputs: {
      density: props.output.fieldDensity,
      validity: props.output.validity,
      loss: props.output.status.candidateOverflow
    },
    outputs: {profile: gpuGraph.vector('float32', {length: SECTION.height})},
    execute({inputs: profileInputs}) {
      const density = getCPUOperationFloat32Rows(profileId, profileInputs, 'density');
      const validity = getCPUOperationUint32Rows(profileId, profileInputs, 'validity');
      const loss = getCPUOperationUint32Rows(profileId, profileInputs, 'loss')[0];
      return {
        profile: Float32Array.from({length: SECTION.height}, (_, row) => {
          const pixel = row * SECTION.width;
          return loss === 0 && validity[pixel] ? density[pixel] : NaN;
        })
      };
    }
  });
  // Lowering must keep the snapshotted frame dimensions, names and optional output selection.
  props.frame.height = 1;
  props.frame.status.overflow = 'unbound-overflow';
  props.output.colors = undefined;
  props.scene!.colors = 'unbound-colors';
  const mixed = await runOperationGraph(device, {
    inputs,
    operations: [section, profile],
    outputs: [...Object.values(section.outputs).map(descriptor => descriptor.value), 'profile']
  });
  const direct = await measureDirectly(device, inputs, scenario);
  const reference = measureSectionOnCPU(
    scenario.tiles,
    scenario.maximumTileSplats,
    scenario.gaussians,
    scenario.settings
  );
  for (const [key, descriptor] of Object.entries(section.outputs)) {
    const name = key as keyof typeof direct;
    expect(Array.from(mixed[descriptor.value]), name).toEqual(direct[name]);
    if (name === 'candidateOverflow') {
      expect(direct[name]).toEqual([scenario.expectedLoss]);
    } else if (descriptor.format === 'uint32') {
      expect(direct[name]).toEqual(reference[name]);
    } else {
      expectFiniteFloats(direct[name], reference[name]);
    }
  }
  for (let row = 0; row < SECTION.height; row++) {
    const pixel = row * SECTION.width;
    const value = mixed['profile'][row];
    if (scenario.expectedLoss || !reference.validity[pixel]) {
      expect(value).toBeNaN();
    } else {
      expectFiniteFloats([value], [reference.fieldDensity[pixel]]);
    }
  }
});

it('rewrites caller-owned rasters and loss status from a populated lossy frame to an empty frame', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const props = getSectionOperationProps();
  const {output} = props;
  props.frame.status['pixelFlags'] = 'pixelFlags';
  const section = new GPUSplatCrossSectionOperation(props);
  const graph = new GPUGraph();
  const inputs: Record<string, GPUVector> = {};
  const inputBuffers: Record<string, Buffer> = {};
  const outputTargets: Record<string, GPUVector> = {};
  const outputBuffers: Record<string, Buffer> = {};
  try {
    for (const [name, {format, values}] of Object.entries(makeInputs(SECTION_CASES[1]))) {
      const {components} = getGPUVectorFormatInfo(format);
      const length = values.length / components;
      const buffer = device.createBuffer({data: values, usage: Buffer.STORAGE | Buffer.COPY_DST});
      inputBuffers[name] = buffer;
      inputs[name] = new GPUVector({
        type: 'buffer',
        name,
        buffer,
        format,
        length,
        ownsBuffer: false
      });
      graph.addInput(name, gpuGraph.vector(format, {length}));
    }
    graph.add(section);
    for (const {value, format, length} of Object.values(section.outputs)) {
      const {byteLength} = getGPUVectorFormatInfo(format);
      const buffer = device.createBuffer({
        byteLength: length * byteLength,
        usage: Buffer.STORAGE | Buffer.COPY_SRC
      });
      outputBuffers[value] = buffer;
      outputTargets[value] = new GPUVector({
        type: 'buffer',
        name: value,
        buffer,
        format,
        length,
        ownsBuffer: false
      });
    }
    const compiled = graph.compile(device, {outputs: Object.keys(outputTargets)});
    try {
      const before = await compiled.run({inputs, outputTargets});
      for (const name of Object.keys(outputTargets)) expect(before[name]).toBe(outputTargets[name]);
      expect((await readFloats(outputBuffers[output.fieldDensity]))[0]).toBe(1);
      expect((await readIntegers(outputBuffers[output.validity]))[0]).toBe(1);
      expect((await readIntegers(outputBuffers[output.dominantFieldRows!]))[0]).toBe(0);
      expect((await readIntegers(outputBuffers[output.dominantFieldSemanticIds!]))[0]).toBe(17);
      expect(await readIntegers(outputBuffers[output.status.candidateOverflow])).toEqual([1]);

      inputBuffers['mask'].write(Uint32Array.of(0, 0));
      inputBuffers['projectedGaussians'].write(new Float32Array(16));
      inputBuffers['tileOffsets'].write(Uint32Array.of(0, 0, 0));
      inputBuffers['livePairs'].write(Uint32Array.of(0));
      inputBuffers['requiredPairs'].write(Uint32Array.of(0));
      inputBuffers['pairCapacityLoss'].write(Uint32Array.of(0));
      const after = await compiled.run({inputs, outputTargets});
      for (const name of Object.keys(outputTargets)) expect(after[name]).toBe(outputTargets[name]);
      for (const name of [output.fieldDensity, output.occupancy, output.colors!]) {
        const expectedLength = name === output.colors ? 4 * PIXEL_COUNT : PIXEL_COUNT;
        expect(await readFloats(outputBuffers[name]), name).toEqual(Array(expectedLength).fill(0));
      }
      for (const name of [output.validity, output.contributingCount!]) {
        expect(await readIntegers(outputBuffers[name]), name).toEqual(Array(PIXEL_COUNT).fill(0));
      }
      for (const name of [output.dominantFieldRows!, output.dominantFieldSemanticIds!]) {
        expect(await readIntegers(outputBuffers[name]), name).toEqual(
          Array(PIXEL_COUNT).fill(MISSING_SECTION_ROW)
        );
      }
      expect(await readIntegers(outputBuffers[output.status.candidateOverflow])).toEqual([0]);
    } finally {
      compiled.destroy();
    }
  } finally {
    section.destroy();
    for (const buffer of [...Object.values(inputBuffers), ...Object.values(outputBuffers)]) {
      buffer.destroy();
    }
  }
});
