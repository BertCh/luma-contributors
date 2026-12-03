// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Texture, type Buffer, type Device} from '@luma.gl/core';
import {getWebGPUTestDevice} from '@luma.gl/core/test-utils';
import {GPUCommandGraph, type CompiledGPUCommandGraph} from '@luma.gl/graph/gpu-core';
import type {GPURasterBand} from '@luma.gl/graph/gpu-raster';
import {
  GPUParameterBuffer,
  importGraphBuffer
} from '../../../src/analysis-core/kernels/gpu-contributor-utils';
import {
  GPURasterPansharpen,
  GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH,
  getGPURasterPansharpenParameterValues,
  type GPURasterPansharpenMethod,
  type GPURasterPansharpenSettings
} from '../../../src/raster-analysis/pansharpen/index';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/index';
import {
  createInputBuffer,
  createOutputBuffer,
  readFloat32,
  readUint32,
  submitGraph
} from '../../utils/gpu-contributor-test-utils';
import {requireTestDevice} from '../../utils/require-test-device';
import {
  fuseRasterOnCPU,
  measureRasterOnCPU,
  type PansharpenOracleBand,
  type PansharpenOracleScene
} from './pansharpen-oracle';
import {
  BROVEY_RATIO_OVERFLOW_SCENE,
  BROVEY_SCENE,
  CANCELLING_PAN_BOX_SCENE,
  CANCELLING_REFERENCE_SCENE,
  CANCELLING_WINDOW_QUALITY_SCENE,
  CONSTANT_PAN_SCENE,
  DEGRADED_PAN_SCENE,
  GRAM_SCHMIDT_SCENE,
  IHS_OUTPUT_OVERFLOW_SCENE,
  INTENSITY_VARIANCE_UNDERFLOW_SCENE,
  LARGE_IHS_INTENSITY_SCENE,
  makeQ4BlockScene,
  MASKED_HPF_SCENE,
  MAXIMUM_BOX_CONSTANT_SCENE,
  NARROW_INTENSITY_CONTRAST_SCENE,
  NARROW_PAN_CONTRAST_SCENE,
  NARROW_QUALITY_CONTRAST_SCENE,
  NATIVE_CALIBRATION_SCENE,
  QUATERNION_SCENE,
  SMALL_ERROR_SCENE,
  SMALL_IHS_PAN_SCENE,
  SPECTRAL_ANGLE_SCENE,
  UNEQUAL_WEIGHT_CANCELLATION_SCENE
} from './pansharpen-scenes';

async function withGraph(
  device: Device,
  scene: PansharpenOracleScene,
  method: GPURasterPansharpenMethod,
  check: (
    run: (settings?: GPURasterPansharpenSettings, panValidity?: readonly number[]) => Promise<void>,
    readBand: (band: number) => Promise<number[]>
  ) => Promise<void>,
  options: {
    texturePan?: boolean;
    rmseAbsoluteTolerance?: number;
    invalidFusionCells?: readonly number[];
  } = {}
): Promise<void> {
  const graph = new GPUCommandGraph(device, {id: 'pansharpen-fixture'});
  const resources: (Buffer | Texture)[] = [];
  const {width, height} = scene;
  // A north-increasing affine confirms indexing comes from raster storage order.
  const grid = makeGPURasterMetadata({width, height, origin: [120, 60], rowDirection: 'north'});
  const cellCount = width * height;
  const bandCount = scene.multispectral.length;
  const bandIds = scene.multispectral.map(band => band.id);
  let compiled: CompiledGPUCommandGraph | undefined;
  let parameterBuffer: GPUParameterBuffer<'float32'> | undefined;
  let panMask: Buffer | undefined;
  const allocateOutput = <Format extends 'float32' | 'uint32'>(
    id: string,
    format: Format,
    length: number
  ) => {
    const buffer = createOutputBuffer(device, length);
    resources.push(buffer);
    return {
      view: importGraphBuffer(graph, id, buffer, format, length),
      read: () => (format === 'float32' ? readFloat32(buffer, length) : readUint32(buffer, length))
    };
  };
  const makeBand = (
    name: string,
    spec: PansharpenOracleBand,
    useTexture = false
  ): GPURasterBand => {
    const {id, scale, offset, noDataValue, format = 'float32'} = spec;
    let validity;
    if (spec.validity) {
      const mask = createInputBuffer(device, Uint32Array.from(spec.validity));
      resources.push(mask);
      validity = importGraphBuffer(graph, `${name}-mask`, mask, 'uint32');
      if (name === 'pan') panMask = mask;
    }
    const metadata = {id, validity, scale, offset, noDataValue};
    if (useTexture) {
      const importTexture = <Format extends 'r32uint' | 'r32sint' | 'r32float'>(
        textureFormat: Format,
        data: Uint32Array | Int32Array | Float32Array
      ) => {
        const texture = device.createTexture({
          format: textureFormat,
          width,
          height,
          usage: Texture.SAMPLE | Texture.COPY_DST
        });
        resources.push(texture);
        texture.writeData(data);
        return graph.createTextureView(
          graph.importTexture(
            {id: name, format: textureFormat, width, height, usage: texture.props.usage},
            texture
          )
        );
      };
      if (format === 'uint32')
        return {
          ...metadata,
          format,
          storage: {kind: 'texture', view: importTexture('r32uint', Uint32Array.from(spec.values))}
        };
      if (format === 'sint32')
        return {
          ...metadata,
          format,
          storage: {kind: 'texture', view: importTexture('r32sint', Int32Array.from(spec.values))}
        };
      return {
        ...metadata,
        format,
        storage: {kind: 'texture', view: importTexture('r32float', Float32Array.from(spec.values))}
      };
    }
    const importValues = <BandFormat extends 'float32' | 'uint32' | 'sint32'>(
      bandFormat: BandFormat,
      data: Float32Array | Uint32Array | Int32Array
    ) => {
      const buffer = createInputBuffer(device, data);
      resources.push(buffer);
      return importGraphBuffer(graph, name, buffer, bandFormat);
    };
    if (format === 'uint32')
      return {
        ...metadata,
        format,
        storage: {kind: 'buffer', values: importValues(format, Uint32Array.from(spec.values))}
      };
    if (format === 'sint32')
      return {
        ...metadata,
        format,
        storage: {kind: 'buffer', values: importValues(format, Int32Array.from(spec.values))}
      };
    return {
      ...metadata,
      format,
      storage: {kind: 'buffer', values: importValues(format, Float32Array.from(spec.values))}
    };
  };

  try {
    parameterBuffer = new GPUParameterBuffer(device, {
      id: 'pansharpen-parameters',
      format: 'float32',
      length: GPU_RASTER_PANSHARPEN_PARAMETER_LENGTH
    });
    const bands = bandIds.map((id, index) =>
      allocateOutput(`fused-${id}-${index}`, 'float32', cellCount)
    );
    const validity = allocateOutput('fusion-validity', 'uint32', cellCount);
    const validCount = allocateOutput('fusion-count', 'uint32', 1);
    const reference = scene.reference;
    const metricOutputs = reference && {
      rmse: allocateOutput('rmse', 'float32', bandCount),
      uiqi: allocateOutput('uiqi', 'float32', bandCount),
      meanUiqi: allocateOutput('mean-uiqi', 'float32', 1),
      meanSpectralAngle: allocateOutput('mean-angle', 'float32', 1),
      ergas: allocateOutput('ergas', 'float32', 1),
      q4: bandCount === 4 ? allocateOutput('q4', 'float32', 1) : undefined,
      validCount: allocateOutput('paired-valid-count', 'uint32', 1),
      spectralAngleValidCount: allocateOutput('angle-valid-count', 'uint32', 1)
    };
    graph.add(
      new GPURasterPansharpen({
        method,
        grid,
        panchromatic: makeBand('pan', scene.panchromatic, options.texturePan),
        multispectral: scene.multispectral.map((band, index) => makeBand(`ms-${index}`, band)),
        reference: reference?.map((band, index) => makeBand(`ref-${index}`, band)),
        boxFilterSize: scene.boxFilterSize,
        parameters: parameterBuffer.importToGraph(graph),
        output: {
          bands: bands.map(band => band.view),
          validity: validity.view,
          status: {validCount: validCount.view},
          metrics: metricOutputs && {
            rmse: metricOutputs.rmse.view,
            uiqi: metricOutputs.uiqi.view,
            meanUiqi: metricOutputs.meanUiqi.view,
            meanSpectralAngle: metricOutputs.meanSpectralAngle.view,
            ergas: metricOutputs.ergas.view,
            q4: metricOutputs.q4?.view,
            status: {
              validCount: metricOutputs.validCount.view,
              spectralAngleValidCount: metricOutputs.spectralAngleValidCount.view
            }
          }
        }
      })
    );
    const executable = graph.compile();
    compiled = executable;
    const parameters = parameterBuffer;
    let currentScene = scene;
    await check(
      async (settings = {}, panValidity) => {
        if (panValidity) {
          if (!panMask) throw new Error('replay fixture requires a PAN mask');
          panMask.write(Uint32Array.from(panValidity));
          currentScene = {...scene, panchromatic: {...scene.panchromatic, validity: panValidity}};
        }
        parameters.write(getGPURasterPansharpenParameterValues(bandIds, settings));
        submitGraph(device, executable);
        const fused = fuseRasterOnCPU(currentScene, method, settings);
        // Some methods explicitly refuse extreme intermediates that the float64 oracle can evaluate.
        for (const cell of options.invalidFusionCells ?? []) {
          fused.validCount -= fused.validity[cell];
          fused.validity[cell] = 0;
          for (const band of fused.bands) band[cell] = NaN;
        }
        for (const [index, band] of bands.entries()) {
          expectFloatRows(await band.read(), fused.bands[index], `band ${bandIds[index]}`);
        }
        expect(await validity.read()).toEqual(fused.validity);
        expect(await validCount.read()).toEqual([fused.validCount]);
        if (reference && metricOutputs) {
          const expected = measureRasterOnCPU(fused, currentScene, settings.resolutionRatio);
          for (const name of [
            'rmse',
            'uiqi',
            'meanUiqi',
            'meanSpectralAngle',
            'ergas',
            'q4'
          ] as const) {
            const actual = metricOutputs[name];
            if (actual) {
              const expectedValue = expected[name];
              expectFloatRows(
                await actual.read(),
                Array.isArray(expectedValue) ? expectedValue : [expectedValue],
                name,
                name === 'rmse' ? options.rmseAbsoluteTolerance : undefined
              );
            }
          }
          expect(await metricOutputs.validCount.read()).toEqual([expected.validCount]);
          expect(await metricOutputs.spectralAngleValidCount.read()).toEqual([
            expected.spectralAngleValidCount
          ]);
        }
      },
      band => bands[band].read()
    );
  } finally {
    compiled?.destroy();
    parameterBuffer?.destroy();
    for (const resource of resources.reverse()) resource.destroy();
  }
}

/** 2e-4 absolute and 3e-6 relative for float32 reductions and angular intrinsics. */
function expectFloatRows(
  actual: number[],
  expected: number[],
  field: string,
  absoluteTolerance = 2e-4
): void {
  expect(actual).toHaveLength(expected.length);
  for (const [index, value] of expected.entries()) {
    if (Number.isNaN(value)) {
      expect(actual[index], `${field}[${index}]`).toBeNaN();
    } else {
      expect(Number.isFinite(actual[index]), `${field}[${index}]`).toBe(true);
      expect(Math.abs(actual[index] - value), `${field}[${index}]`).toBeLessThanOrEqual(
        absoluteTolerance + 3e-6 * Math.abs(value)
      );
    }
  }
}

const idealMethods = ['brovey', 'fast-ihs', 'gram-schmidt'] as const;
it.each(idealMethods)('reconstructs the reference from degraded PAN with %s', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, DEGRADED_PAN_SCENE, method, run => run({resolutionRatio: 0.25}));
});

it('uses the Brovey ratio and preserves a zero-intensity spectrum', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, BROVEY_SCENE, 'brovey', run => run());
});

it('replays weighted fast IHS with a calibrated PAN texture and exact native uint32 nodata', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene: PansharpenOracleScene = {
    width: 3,
    height: 1,
    panchromatic: {id: 'pan', values: [4, 9, 10], scale: 2},
    multispectral: [
      {
        id: 'red',
        // The final two values round to the same f32; only the exact sentinel is invalid.
        values: [2, 4294967295, 4294967294],
        noDataValue: 4294967295,
        scale: 2 ** -26,
        format: 'uint32'
      },
      {id: 'nir', values: [3, 5, 9], scale: 2, format: 'sint32'}
    ]
  };
  await withGraph(
    device,
    scene,
    'fast-ihs',
    async run => {
      await run({bandWeights: {nir: 1, red: 3}});
      await run({bandWeights: {red: 1, nir: 3}});
    },
    {texturePan: true}
  );
});

it('matches GS contrast and covariance on jointly supported cells', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, GRAM_SCHMIDT_SCENE, 'gram-schmidt', run => run());
});

it('merges multiple GS and metrics tiles with masked, nonconstant data', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const width = 17;
  const height = 9;
  const values = Array.from({length: width * height}, (_, index) => index);
  const scene: PansharpenOracleScene = {
    width,
    height,
    panchromatic: {
      id: 'pan',
      values: values.map(index => 5 + ((index * 7) % 27)),
      validity: values.map(index => Number(index % 23 !== 0))
    },
    multispectral: [
      {
        id: 'red',
        values: values.map(index => 10 + (index % 13)),
        validity: values.map(index => Number(index % 21 !== 0))
      },
      {id: 'nir', values: values.map(index => 6 + ((index * 3) % 19))}
    ],
    reference: [
      {id: 'red', values: values.map(index => 9 + (index % 13))},
      {
        id: 'nir',
        values: values.map(index => 7 + ((index * 3) % 19)),
        validity: values.map(index => Number(index % 17 !== 0))
      }
    ]
  };
  await withGraph(device, scene, 'gram-schmidt', run =>
    run({bandWeights: {red: 1, nir: 3}, resolutionRatio: 0.5})
  );
});

it('renormalizes a clipped HPF box over valid PAN cells and overwrites stale outputs', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  const scene = {...MASKED_HPF_SCENE, reference: MASKED_HPF_SCENE.multispectral};
  await withGraph(device, scene, 'hpf', async run => {
    await run({injectionGain: 0.5, resolutionRatio: 0.25});
    await run({}, [0, 0, 0, 0]);
    await run({injectionGain: 1.5, resolutionRatio: 0.5}, [1, 2, 0, 1]);
  });
});

it.each(['gram-schmidt', 'hpf'] as const)('keeps a constant scene with %s', async method => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, CONSTANT_PAN_SCENE, method, run => run());
});

it('distinguishes quaternion Q4 from mean per-band UIQI', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, QUATERNION_SCENE, 'hpf', run => run({resolutionRatio: 0.25}));
});

it('counts valid zero spectra for RMSE and excludes them from mean SAM', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, SPECTRAL_ANGLE_SCENE, 'hpf', run => run());
});

it('preserves the two-cell GS identity with a half-ULP PAN mean', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, NARROW_PAN_CONTRAST_SCENE, 'gram-schmidt', run => run());
});

it('keeps spectra for exact and float32-near cancellation with unequal Brovey weights', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, UNEQUAL_WEIGHT_CANCELLATION_SCENE, 'brovey', run =>
    run({bandWeights: {red: 1, nir: 6}})
  );
});

it('injects zero detail into both IHS bands when PAN equals the large weighted intensity', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, LARGE_IHS_INTENSITY_SCENE, 'fast-ihs', run =>
    run({bandWeights: {red: 1, nir: 0}})
  );
});

it('has zero HPF detail at both center and edges of a 17 by 17 constant PAN', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, MAXIMUM_BOX_CONSTANT_SCENE, 'hpf', run => run());
});

it.each([
  'buffer',
  'texture'
] as const)('preserves native one-unit calibration from %s PAN', async storage => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, NATIVE_CALIBRATION_SCENE, 'fast-ihs', run => run(), {
    texturePan: storage === 'texture'
  });
});

it('validates 100 ERGAS and a tiny nonzero RMSE using relative tolerance', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, SMALL_ERROR_SCENE, 'hpf', run => run(), {rmseAbsoluteTolerance: 0});
});

it.each([
  false,
  true
])('averages Q4 blocks and sliding UIQI windows (masked edge: %s)', async maskedEdge => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, makeQ4BlockScene(maskedEdge), 'hpf', run => run());
});

it('preserves adjacent float32 values when scoring UIQI and Q4', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, NARROW_QUALITY_CONTRAST_SCENE, 'hpf', run => run());
});

it('uses centered band differences for GS contrast on a large offset', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, NARROW_INTENSITY_CONTRAST_SCENE, 'gram-schmidt', run => run());
});

it('retains the nonzero reference mean in ERGAS after cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, CANCELLING_REFERENCE_SCENE, 'hpf', run => run());
});

it('preserves the UIQI and Q4 luminance factors when the large terms cancel last', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, CANCELLING_WINDOW_QUALITY_SCENE, 'hpf', run => run());
});

it('reproduces PAN exactly in the only weighted IHS band', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, SMALL_IHS_PAN_SCENE, 'fast-ihs', async (run, readBand) => {
    await run({bandWeights: {red: 1, nir: 0}});
    expect(await readBand(0)).toEqual(SMALL_IHS_PAN_SCENE.panchromatic.values);
  });
});

it('invalidates the Brovey ratio overflow and keeps the ordinary neighbor valid', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, BROVEY_RATIO_OVERFLOW_SCENE, 'brovey', run => run(), {
    invalidFusionCells: [0]
  });
});

it('retains the two-thirds HPF center detail after cancellation', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, CANCELLING_PAN_BOX_SCENE, 'hpf', run => run());
});

it('invalidates nonzero GS intensity contrast below the normal variance range', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, INTENSITY_VARIANCE_UNDERFLOW_SCENE, 'gram-schmidt', run => run(), {
    invalidFusionCells: [0, 1]
  });
});

it('invalidates all IHS output bands and excludes the metrics pair when one band overflows', async () => {
  const device = await getWebGPUTestDevice();
  requireTestDevice(device);
  await withGraph(device, IHS_OUTPUT_OVERFLOW_SCENE, 'fast-ihs', run =>
    run({bandWeights: {red: 0, nir: 1}})
  );
});
