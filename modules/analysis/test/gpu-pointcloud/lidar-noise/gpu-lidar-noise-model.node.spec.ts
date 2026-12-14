// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {getPhilox4x32} from '../../../src/analysis-core/kernels/philox-random';
import {
  getGPULidarNoiseParameterValues,
  GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY,
  GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT,
  GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT,
  GPU_LIDAR_NOISE_PARAMETER_LENGTH,
  GPULidarNoiseModel,
  type GPULidarNoiseModelProps
} from '../../../src/pointcloud-analysis/lidar-noise';
import {LIDAR_NOISE_PARAMETER_WORD} from '../../../src/pointcloud-analysis/lidar-noise/lidar-noise-parameters';
import {
  LIDAR_NOISE_RANDOM_PURPOSE,
  LIDAR_NOISE_RANDOM_STAGE
} from '../../../src/pointcloud-analysis/lidar-noise/lidar-noise-random';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  computeLidarNoiseReference,
  getResidualStatistics,
  makeLidarCalibratedSphereFixture,
  makeLidarDropoutFixture,
  makeLidarEdgeFixture,
  makeLidarPairedDropoutFixture,
  makeLidarPlaneFixture,
  makeLidarSinglePulse,
  makeLidarSphereFixture,
  OS1_SPHERE_CALIBRATION
} from './lidar-noise-reference';

function makeViews(pulseCount = 4, subRayCount = 3, capacity = 5) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32x3' | 'float32' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const scalar = (name: string) => view(name, 'uint32', 1);
  const props = {
    pulseIds: view('pulses', 'uint32', pulseCount),
    directions: view('directions', 'float32x3', pulseCount),
    ranges: view('clean-ranges', 'float32', pulseCount * subRayCount),
    sampleAttributes: view('clean-attributes', 'float32x3', pulseCount * subRayCount),
    mask: view('mask', 'uint32', pulseCount * subRayCount),
    inputStatus: {
      candidateOverflow: scalar('input-candidate-overflow'),
      overflow: scalar('input-overflow'),
      unresolvedCount: scalar('input-unresolved'),
      complete: scalar('input-complete')
    },
    parameters: view('calibration', 'uint32', GPU_LIDAR_NOISE_PARAMETER_LENGTH),
    subRayCount,
    maximumReturns: Math.min(2, subRayCount),
    output: {
      ids: view('ids', 'uint32', capacity),
      positions: view('positions', 'float32x3', capacity),
      ranges: view('ranges', 'float32', capacity),
      intensities: view('intensities', 'float32', capacity),
      sourcePulseRows: view('source-rows', 'uint32', capacity),
      returnNumbers: view('return-numbers', 'uint32', capacity),
      status: {
        count: scalar('count'),
        requiredCount: scalar('required-count'),
        overflow: scalar('overflow'),
        candidateOverflow: scalar('candidate-overflow'),
        complete: scalar('complete'),
        approximation: scalar('approximation'),
        inputIncomplete: scalar('input-incomplete')
      }
    }
  } satisfies GPULidarNoiseModelProps;
  return {graph, view, props};
}

it('refuses invalid shape limits and a geographic or non-native space', () => {
  const {props} = makeViews();
  for (const subRayCount of [0, 1.5, 33]) {
    expect(() => new GPULidarNoiseModel({...props, subRayCount})).toThrow(
      'lidar-noise-model subRayCount must be an integer in [1, 32]'
    );
  }
  for (const maximumReturns of [0, 1.5, 4]) {
    expect(() => new GPULidarNoiseModel({...props, maximumReturns})).toThrow(
      'lidar-noise-model maximumReturns must be an integer in [1, 3]'
    );
  }
  expect(() => new GPULidarNoiseModel({...makeViews(1, 32).props, maximumReturns: 9})).toThrow(
    'lidar-noise-model maximumReturns must be an integer in [1, 8]'
  );
  expect(
    () => new GPULidarNoiseModel(makeViews(GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT + 1, 1).props)
  ).toThrow(
    `lidar-noise-model pulseIds.length must be an integer in [0, ${GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT}]`
  );
  expect(
    () =>
      new GPULidarNoiseModel(
        makeViews(Math.ceil(GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT / 32), 32).props
      )
  ).toThrow(
    `lidar-noise-model pulseIds.length * subRayCount must be at most ${GPU_LIDAR_NOISE_MAXIMUM_SAMPLE_COUNT}`
  );
  expect(
    () => new GPULidarNoiseModel(makeViews(1, 1, GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY + 1).props)
  ).toThrow(
    `lidar-noise-model output.ids.length must be an integer in [0, ${GPU_LIDAR_NOISE_MAXIMUM_OUTPUT_CAPACITY}]`
  );
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow('lidar-noise-model spatialContext does not support longitude-latitude coordinates');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        spatialContext: {coordinateSpace: 'planar', metric: 'none'}
      })
  ).toThrow('lidar-noise-model spatialContext does not support the none metric');
});

it('checks packed input formats and exact lengths at construction', () => {
  const {props, view} = makeViews();
  expect(() => new GPULidarNoiseModel({...props, inputStatus: null as never})).toThrow(
    'lidar-noise-model inputStatus must contain named one-row uint32 views when supplied'
  );
  const formatByInput = {
    directions: 'float32x3',
    ranges: 'float32',
    sampleAttributes: 'float32x3',
    mask: 'uint32',
    parameters: 'uint32'
  } as const;
  for (const name of Object.keys(formatByInput) as (keyof typeof formatByInput)[]) {
    const {length} = props[name];
    const wrongFormat = name === 'mask' || name === 'parameters' ? 'float32' : 'uint32';
    expect(
      () =>
        new GPULidarNoiseModel({
          ...props,
          [name]: view(`wrong-format-${name}`, wrongFormat, length)
        })
    ).toThrow(new RegExp(`^lidar-noise-model ${name} .*packed`));
    expect(
      () =>
        new GPULidarNoiseModel({
          ...props,
          [name]: view(`wrong-length-${name}`, formatByInput[name], length + 1)
        })
    ).toThrow(`lidar-noise-model ${name} must have ${length} rows`);
  }
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        pulseIds: view(
          'wrong-pulse-id-format',
          'float32',
          props.pulseIds.length
        ) as unknown as GraphDataView<'uint32'>
      })
  ).toThrow(/^lidar-noise-model pulseIds .*packed/);
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        inputStatus: {...props.inputStatus, complete: view('wrong-input-length', 'uint32', 2)}
      })
  ).toThrow('lidar-noise-model inputStatus.complete must have 1 rows');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        inputStatus: {
          ...props.inputStatus,
          complete: view('wrong-input-format', 'float32', 1) as unknown as GraphDataView<'uint32'>
        }
      })
  ).toThrow(/^lidar-noise-model inputStatus.complete .*packed/);
});

it('checks compact output formats, scalar shapes, status names and aliasing', () => {
  const {props, view} = makeViews();
  const {output} = props;
  expect(() => new GPULidarNoiseModel({...props, output: undefined as never})).toThrow(
    'lidar-noise-model output must contain packed destinations'
  );
  expect(
    () => new GPULidarNoiseModel({...props, output: {...output, status: undefined as never}})
  ).toThrow('lidar-noise-model output.status must contain named one-row uint32 views');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {...output, status: {...output.status, unresolvedCount: output.status.count}}
      } as GPULidarNoiseModelProps)
  ).toThrow('lidar-noise-model output.status.unresolvedCount is not a supported status view');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {
          ...output,
          positions: view(
            'wrong-output-format',
            'float32',
            output.ids.length
          ) as unknown as GraphDataView<'float32x3'>
        }
      })
  ).toThrow(/^lidar-noise-model output.positions .*packed/);
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {...output, positions: view('wrong-output-length', 'float32x3', 6)}
      })
  ).toThrow('lidar-noise-model output.positions must have 5 rows');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {
          ...output,
          status: {...output.status, approximation: view('wrong-status-length', 'uint32', 2)}
        }
      })
  ).toThrow('lidar-noise-model output.status.approximation must have 1 rows');
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {...output, status: {...output.status, approximation: undefined as never}}
      })
  ).toThrow('lidar-noise-model output.status.approximation must be one packed view');
  const equalCapacity = makeViews(4, 3, 4).props;
  expect(
    () =>
      new GPULidarNoiseModel({
        ...equalCapacity,
        output: {...equalCapacity.output, positions: equalCapacity.directions}
      })
  ).toThrow(
    'lidar-noise-model outputs must not share buffers with inputs: output.positions conflicts with directions'
  );
  expect(
    () =>
      new GPULidarNoiseModel({
        ...props,
        output: {...output, status: {...output.status, approximation: output.status.count}}
      })
  ).toThrow(
    'lidar-noise-model outputs must not share buffers with inputs: output.status.approximation conflicts with output.status.count'
  );
});

it('checks each calibration refusal and packs the seed without losing high bits', () => {
  for (const [name, value] of [
    ['seed', 0x100000000],
    ['beamHalfAngleRadians', Math.PI],
    ['rangeResolution', -1],
    ['rangeSigmaIntercept', -1],
    ['rangeSigmaSlope', 2],
    ['intensityScale', Infinity],
    ['incidenceDropout', -0.1],
    ['reflectanceDropout', 1.1],
    ['scannerOrigin', [0, 0]]
  ] as const) {
    expect(() => getGPULidarNoiseParameterValues({[name]: value})).toThrow(
      new RegExp(`^lidar-noise-model ${name} must`)
    );
  }
  expect(() => getGPULidarNoiseParameterValues({scannerOrigin: [0, NaN, 0]})).toThrow(
    'lidar-noise-model scannerOrigin[1] must be a finite number'
  );
  const words = getGPULidarNoiseParameterValues({
    seed: 0xffffffff,
    beamHalfAngleRadians: Math.PI / 2
  });
  expect(words[0]).toBe(0xffffffff);
  expect(words.length).toBe(GPU_LIDAR_NOISE_PARAMETER_LENGTH);
  expect(new Float32Array(words.buffer)[1]).toBe(Math.fround(Math.PI / 2));
});

it('packs a subnormal gain for a detectable short-range return', () => {
  const settings = {intensityScale: 2 ** -130};
  const words = getGPULidarNoiseParameterValues(settings);
  expect(words[LIDAR_NOISE_PARAMETER_WORD.intensityScale]).toBe(0x00080000);
  const {returns, requiredCount} = computeLidarNoiseReference(
    makeLidarSinglePulse([2 ** -10]),
    settings
  );
  expect(requiredCount).toBe(1);
  expect(returns[0].intensity).toBe(2 ** -110);
});

it('rejects the seeded rare echo using the low eight bits of the dropout word', () => {
  const pulseId = 1598142;
  const input = makeLidarSinglePulse([1], pulseId);
  input.attributes.set([2 ** -15, 2 ** -15, 0]);
  const settings = {seed: 0, incidenceDropout: 1, reflectanceDropout: 1};
  const [dropoutWord] = getPhilox4x32(
    [pulseId, 0, LIDAR_NOISE_RANDOM_STAGE, 0],
    [settings.seed, LIDAR_NOISE_RANDOM_PURPOSE]
  );
  expect(dropoutWord).toBe(86);
  expect(computeLidarNoiseReference(input, settings).requiredCount).toBe(0);
});

it('snapshots the validated shape and ports, audits generated WGSL and bounds the scan nodes', () => {
  const {graph, props, view} = makeViews(4097, 32, 3);
  props.maximumReturns = 8;
  const model = new GPULidarNoiseModel(props);
  props.subRayCount = 1;
  props.maximumReturns = 1;
  props.output.positions = view('replacement-positions', 'float32x3', 1);
  props.inputStatus.complete = view('replacement-complete', 'uint32', 2);

  const nodes = model.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(model.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const classify = sources.get('lidar-noise-model-classify');
  expect(classify).toContain('const SUB_RAY_COUNT = 32u');
  expect(classify).toContain('const MAXIMUM_RETURNS = 8u');
  expect(classify).toContain('vec4<u32>(pulseId, group, 1u, 0u)');
  expect(sources.get('lidar-noise-model-completeness')).toContain(
    'input_complete[input_completeOffset] == 0u'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('declares only the required status and scan work for degenerate shapes', () => {
  for (const pulseCount of [0, 2]) {
    const {graph, props} = makeViews(pulseCount, 1, 0);
    const model = new GPULidarNoiseModel({
      ...props,
      mask: undefined,
      inputStatus: undefined,
      output: {...props.output, status: {...props.output.status, inputIncomplete: undefined}}
    });
    const nodes = model.getCommandNodes(graph);
    const sources = getParsedKernelSources(nodes);
    expect(nodes.length).toBeLessThanOrEqual(model.estimatedCommandNodeCount);
    expect(sources.has('lidar-noise-model-classify')).toBe(pulseCount !== 0);
    expect(sources.has('lidar-noise-model-cardinality')).toBe(true);
    expect(sources.has('lidar-noise-model-completeness')).toBe(true);
    expect(sources.has('lidar-noise-model-scatter-geometry')).toBe(false);
    expect(sources.has('lidar-noise-model-scatter-identity')).toBe(false);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  }
});

it('preflights target graph ownership and packed storage sizes before declaring work', () => {
  const {graph, props} = makeViews();
  const model = new GPULidarNoiseModel(props);
  expect(() => model.getCommandNodes(makeViews().graph)).toThrow(/^lidar-noise-model .*belong/);
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 100});
  expect(() => model.getCommandNodes(graph)).toThrow(
    'lidar-noise-model sampleAttributes chunk 0 needs 144 bytes in one binding (limit 100)'
  );
});

it('bounds the declared scan at the maximum admitted pulse count', () => {
  const {graph, props} = makeViews(GPU_LIDAR_NOISE_MAXIMUM_PULSE_COUNT, 1, 0);
  const model = new GPULidarNoiseModel(props);
  expect(model.getCommandNodes(graph).length).toBeLessThanOrEqual(model.estimatedCommandNodeCount);
});

it('groups resolved edge hits, counts a miss in the footprint and compacts by pulse', () => {
  const input = makeLidarEdgeFixture();
  const result = computeLidarNoiseReference(
    input,
    {
      beamHalfAngleRadians: 0.02,
      rangeResolution: 0.3,
      intensityScale: 10,
      scannerOrigin: [1, -2, 3]
    },
    3
  );
  expect(result.requiredCount).toBe(4);
  expect(
    result.returns.map(({id, sourcePulseRow, returnNumber, range, position}) => ({
      id,
      sourcePulseRow,
      returnNumber,
      range,
      position
    }))
  ).toEqual([
    {id: 0xfffffffe, sourcePulseRow: 0, returnNumber: 1, range: 10.125, position: [11.125, -2, 3]},
    {id: 0xfffffffe, sourcePulseRow: 0, returnNumber: 2, range: 10.5, position: [11.5, -2, 3]},
    {id: 17, sourcePulseRow: 1, returnNumber: 1, range: 30, position: [1, 28, 3]}
  ]);
  expect(result.returns.map(({intensity}) => intensity)).toEqual([
    Math.fround((10 / 5) * (1 / 100 + 0.25 / 10.25 ** 2)),
    Math.fround(10 / (5 * 10.5 ** 2)),
    Math.fround(10 / (6 * 30 ** 2))
  ]);
});

it('models an analytic sphere near return and drops the zero-signal tangent', () => {
  const {returns} = computeLidarNoiseReference(makeLidarSphereFixture(), {});
  expect(returns.map(result => result.position)).toEqual([[2, 0, 0]]);
  expect(returns.map(result => result.intensity)).toEqual([0.25]);
});

it('uses independent draws at two ranges with the specified residual means and deviations', () => {
  const pulsesPerRange = 8192;
  const fixture = makeLidarPlaneFixture(pulsesPerRange);
  const settings = {seed: 0xface1234, rangeSigmaIntercept: 0.02, rangeSigmaSlope: 0.002};
  const result = computeLidarNoiseReference(fixture, settings);
  expect(result.requiredCount).toBe(pulsesPerRange * 2);
  for (const [group, cleanRange] of [25, 125].entries()) {
    const groupReturns = result.returns.slice(group * pulsesPerRange, (group + 1) * pulsesPerRange);
    const {average, standardDeviation} = getResidualStatistics(
      groupReturns.map(echo => echo.range - cleanRange)
    );
    const sigma = 0.02 + 0.002 * cleanRange;
    expect(Math.abs(average)).toBeLessThan(0.04 * sigma);
    expect(Math.abs(standardDeviation - sigma)).toBeLessThan(0.035 * sigma);
  }
  expect(computeLidarNoiseReference(fixture, settings)).toEqual(result);
});

it('matches the incidence and material dropout fractions against binomial tolerances', () => {
  const pulsesPerGroup = 4096;
  const result = computeLidarNoiseReference(makeLidarDropoutFixture(pulsesPerGroup), {
    seed: 12,
    incidenceDropout: 0.8,
    reflectanceDropout: 0.4
  });
  const retained = [0, 0, 0, 0];
  for (const {sourcePulseRow} of result.returns) {
    retained[Math.floor(sourcePulseRow / pulsesPerGroup)]++;
  }
  expect(retained[0]).toBe(pulsesPerGroup);
  for (const [group, survival] of [1, 0.4, 0.7, 0.28].entries()) {
    expect(Math.abs(retained[group] / pulsesPerGroup - survival)).toBeLessThan(0.04);
  }
});

it('rejects an unsupported upstream iteration-limit status before snapshotting', () => {
  const {props, view} = makeViews(2, 1, 2);
  const inputStatus = {
    overflow: props.inputStatus.overflow,
    iterationLimitReached: view('input-iteration-limit', 'uint32', 1)
  };
  expect(() => new GPULidarNoiseModel({...props, inputStatus})).toThrow(
    'lidar-noise-model inputStatus.iterationLimitReached is not a supported status view'
  );
});

it('distinguishes an exact range gap from a gap that rounds down to the resolution', () => {
  const settings = {rangeResolution: 2};
  const above = computeLidarNoiseReference(makeLidarSinglePulse([1 - 2 ** -24, 3]), settings);
  const equal = computeLidarNoiseReference(makeLidarSinglePulse([1, 3]), settings);
  expect(above.returns.map(({range}) => range)).toEqual([1 - 2 ** -24, 3]);
  expect(equal.returns.map(({range}) => range)).toEqual([2]);
});

it('uses paired incidence and reflectance and suppresses zero-signal groups', () => {
  const input = makeLidarPairedDropoutFixture();
  // Pulse 4 draws 0.234. Its disjoint bright and illuminated hits have zero signal.
  // Pulse 0 draws 0.456. Paired survival is (1 + 0.25²) / 2 = 0.53125.
  // Multiplying the separate means yields 0.390625 and would drop it.
  const settings = {incidenceDropout: 1, reflectanceDropout: 1};
  const result = computeLidarNoiseReference(input, settings);
  expect(result.returns.map(({id}) => id)).toEqual([0]);
  const darkOnly = makeLidarSinglePulse([10, 10], 4);
  darkOnly.attributes.set(input.attributes.subarray(0, 6));
  expect(computeLidarNoiseReference(darkOnly, {}).requiredCount).toBe(0);
});

it('matches the datasheet-anchored noise and analytic dropout statistics on repeated sphere hits', () => {
  const pulsesPerGroup = 8192;
  const {input, cohorts} = makeLidarCalibratedSphereFixture(pulsesPerGroup);
  const result = computeLidarNoiseReference(input, OS1_SPHERE_CALIBRATION);
  for (const [group, {range, sigma, survival}] of cohorts.entries()) {
    const residuals = result.returns
      .filter(({sourcePulseRow}) => Math.floor(sourcePulseRow / pulsesPerGroup) === group)
      .map(echo => echo.range - range);
    const {average, standardDeviation} = getResidualStatistics(residuals);
    expect(Math.abs(residuals.length / pulsesPerGroup - survival)).toBeLessThan(0.025);
    expect(Math.abs(average)).toBeLessThan(0.05 * sigma);
    expect(Math.abs(standardDeviation - sigma)).toBeLessThan(0.05 * sigma);
  }
});
