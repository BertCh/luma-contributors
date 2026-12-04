// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {getXFeatWeightLayout} from '@luma-contributors/analysis/raster-analysis';
import type {Device} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type CompiledGPUCommandGraph
} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {submitGraph} from '../../../../examples/deck/spatial-analysis-shared/graph-buffers';
import {addRegistrationFeatureValidity} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/provided-features';
import {getRegistrationResiduals} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/residuals';
import {
  prepareRegistrationInputs,
  type ImageRegistrationProps
} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/registration-inputs';
import {createSyntheticImageRegistration} from '../../../../examples/deck/spatial-analysis-showcase/image-registration/synthetic-pair';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../analysis/src/analysis-core/kernels/wgsl-kernel-nodes';
import {createNullWebGPUDevice} from '../../../analysis/src/testing/gpu-contributor-test-utils';
import {REGISTRATION_ORACLE} from './image-registration-oracle';

it('places source landmarks in the transformed raster and records independently known controls', () => {
  const {first, second, controlPoints} = createSyntheticImageRegistration();
  expect(first.values[24 * first.width + 16]).toBeCloseTo(0.84, 6);
  expect(second.values[29 * second.width + 27]).toBe(first.values[24 * first.width + 16]);
  expect(second.values[18 * second.width + 49]).toBe(first.values[16 * first.width + 40]);
  expect(second.values[0]).toBeCloseTo(0.055, 6);
  expect(controlPoints.map(point => point.second)).toEqual(REGISTRATION_ORACLE.controls);
});

it('reports held-out error and separates geometric outliers from invalid and unmatched features', () => {
  const {input, controlPoints} = createSyntheticImageRegistration();
  const reference = {
    first: {
      ...input.first,
      validity: Uint32Array.from(REGISTRATION_ORACLE.firstValidity),
      scores: undefined,
      status: undefined
    },
    second: {
      ...input.second,
      validity: Uint32Array.from(REGISTRATION_ORACLE.secondValidity),
      scores: undefined,
      status: undefined
    },
    matches: {
      leftRows: Uint32Array.from(REGISTRATION_ORACLE.leftRows),
      rightRows: Uint32Array.from(REGISTRATION_ORACLE.rightRows),
      scores: Float32Array.from(REGISTRATION_ORACLE.scores),
      status: {count: 6, requiredCount: 6, overflow: 0, complete: 1}
    },
    affine: {
      coefficients: Float32Array.from(REGISTRATION_ORACLE.coefficients),
      validity: 1,
      inlierCount: 5,
      status: {iterationCount: 64, converged: 0, iterationLimitReached: 1, approximation: 1}
    },
    inlierRadius: 0.75
  };
  const result = getRegistrationResiduals(reference, controlPoints);
  expect(result.controls).toHaveLength(4);
  expect(result.controls.map(point => point.residual?.recovered)).toEqual(
    REGISTRATION_ORACLE.controls
  );
  expect(result.controls.map(point => point.residual?.distance)).toEqual([0, 0, 0, 0]);
  expect(result.pairs.map(pair => pair.classification)).toEqual(
    REGISTRATION_ORACLE.classifications
  );
  expect(result.pairs.find(pair => pair.leftRow === 5)?.residual?.distance).toBeCloseTo(
    REGISTRATION_ORACLE.outlierResidual,
    12
  );
  expect(
    result.unmatched.map(feature => [feature.image, feature.row, feature.classification])
  ).toEqual(REGISTRATION_ORACLE.unmatched);

  // A fit that agrees with the matches but misses a held-out location still has control error.
  const shifted = {...controlPoints[0], second: [23, 21.5] as const};
  expect(getRegistrationResiduals(reference, [shifted]).controls[0].residual?.distance).toBe(5);
  const invalid = getRegistrationResiduals(
    {...reference, affine: {...reference.affine, validity: 0}},
    controlPoints
  );
  expect(invalid.controls).toHaveLength(4);
  for (const [index, known] of REGISTRATION_ORACLE.controls.entries()) {
    expect(invalid.controls[index].second).toEqual(known);
    expect(invalid.controls[index].residual).toBeUndefined();
  }
  expect(invalid.pairs.every(pair => pair.classification === 'Fit unavailable')).toBe(true);
  const incomplete = getRegistrationResiduals({
    ...reference,
    matches: {...reference.matches, status: {...reference.matches.status, complete: 0}}
  });
  expect(
    incomplete.unmatched.find(feature => feature.image === 'First' && feature.row === 7)
      ?.classification
  ).toBe('Match unavailable');
});

it('labels a boundary disagreement as a host outlier while preserving the GPU inlier count', () => {
  const coefficients = Float32Array.of(0.1, 0, 0, 0, 1, 0);
  const affine = {
    coefficients,
    validity: 1,
    inlierCount: 1,
    status: {iterationCount: 1, iterationLimitReached: 1, converged: 0, approximation: 1}
  };
  const feature = {scores: undefined, status: undefined, validity: Uint32Array.of(1)};
  const {pairs} = getRegistrationResiduals({
    first: {...feature, coordinates: Float32Array.of(10, 0)},
    second: {...feature, coordinates: Float32Array.of(1, 0)},
    matches: {
      leftRows: Uint32Array.of(0),
      rightRows: Uint32Array.of(0),
      scores: Float32Array.of(1),
      status: {count: 1, requiredCount: 1, overflow: 0, complete: 1}
    },
    affine,
    inlierRadius: 0
  });
  expect(Math.fround(coefficients[0] * 10)).toBe(1);
  expect(pairs).toHaveLength(1);
  expect(pairs[0].residual?.distance).toBe(2 ** -26);
  expect(pairs[0].classification).toBe('Host outlier');
  expect(affine.inlierCount).toBe(1);
});

it('validates image dimensions, packed feature views, and the fit budget before upload', () => {
  const props = createSyntheticImageRegistration();
  const cases = [
    [undefined as unknown as ImageRegistrationProps, 'props must be an image registration record'],
    [{...props, maximumIterations: 257}, 'maximumIterations must be an integer in [1, 256]'],
    [{...props, first: {...props.first, width: 31}}, 'first.width must be an integer in [32, 512]'],
    [
      {...props, second: {...props.second, height: 513}},
      'second.height must be an integer in [32, 512]'
    ],
    [
      {...props, first: null as unknown as ImageRegistrationProps['first']},
      'first must be an image record'
    ],
    [
      {...props, first: {...props.first, values: new Float32Array(1)}},
      'first.values must be a Float32Array with 9216 pixels'
    ],
    [
      {...props, input: {...props.input, first: undefined as unknown as typeof props.input.first}},
      'input.first must be a feature record'
    ],
    [
      {
        ...props,
        input: {...props.input, first: {...props.input.first, validity: new Uint32Array(0)}}
      },
      'input.first.validity length must be an integer in [1, 4096]'
    ],
    [
      {
        ...props,
        input: {
          ...props.input,
          first: {...props.input.first, validity: new Float32Array(9) as unknown as Uint32Array}
        }
      },
      'input.first.validity must be a Uint32Array'
    ],
    [
      {
        ...props,
        input: {...props.input, first: {...props.input.first, coordinates: new Float32Array(17)}}
      },
      'input.first.coordinates must be a Float32Array with 18 components'
    ],
    [
      {
        ...props,
        input: {...props.input, second: {...props.input.second, descriptors: new Float32Array(639)}}
      },
      'input.second.descriptors must be a Float32Array with 640 components'
    ],
    [
      {...props, input: undefined as unknown as ImageRegistrationProps['input']},
      'input.kind must be features or weights'
    ],
    [
      {...props, parameters: null as unknown as ImageRegistrationProps['parameters']},
      'parameters must be a parameter record'
    ],
    [
      {...props, parameters: {...props.parameters, detectionThreshold: 2}},
      'detectionThreshold must be a finite number in [0, 1]'
    ],
    [
      {...props, parameters: {...props.parameters, cosineThreshold: -2}},
      'cosineThreshold must be a finite number in [-1, 1]'
    ],
    [
      {...props, parameters: {...props.parameters, inlierRadius: -1}},
      'inlierRadius must be a finite number in [0, 512]'
    ],
    [
      {...props, parameters: {...props.parameters, seed: -1}},
      'seed must be an integer in [0, 4294967295]'
    ]
  ] as const satisfies readonly (readonly [ImageRegistrationProps, string])[];
  for (const [invalid, message] of cases) {
    expect(() => prepareRegistrationInputs(invalid)).toThrow(`image-registration-demo ${message}`);
  }
});

it('checks caller weight shard shapes before building the XFeat graph', () => {
  const props = createSyntheticImageRegistration();
  const layout = getXFeatWeightLayout();
  const input = {
    kind: 'weights',
    layout,
    shards: layout.shardLengths.map(length => new Float32Array(length))
  } as const;
  expect(prepareRegistrationInputs({...props, input}).input).toMatchObject(input);
  expect(() => prepareRegistrationInputs({...props, input: {...input, keypointCount: 0}})).toThrow(
    'image-registration-demo input.keypointCount must be an integer in [1, 4096]'
  );
  expect(() => prepareRegistrationInputs({...props, input: {...input, shards: []}})).toThrow(
    'image-registration-demo input.shards length must equal input.layout.shardLengths length'
  );
  expect(() =>
    prepareRegistrationInputs({
      ...props,
      input: {...input, layout: null as unknown as typeof layout}
    })
  ).toThrow('image-registration-demo input.layout must be a weight layout record');
  expect(() =>
    prepareRegistrationInputs({
      ...props,
      input: {...input, shards: null as unknown as typeof input.shards}
    })
  ).toThrow('image-registration-demo input.shards must be an array');
  expect(() =>
    prepareRegistrationInputs({
      ...props,
      input: {...input, layout: {...layout, shardLengths: {} as typeof layout.shardLengths}}
    })
  ).toThrow('image-registration-demo input.layout.shardLengths must be an array');
  expect(() =>
    prepareRegistrationInputs({
      ...props,
      input: {...input, layout: {...layout, layers: null as unknown as typeof layout.layers}}
    })
  ).toThrow('image-registration-demo input.layout.layers must be a weight layer record');
  expect(() =>
    prepareRegistrationInputs({
      ...props,
      input: {
        ...input,
        layout: {
          ...layout,
          layers: {...layout.layers, 'skip1.1': null} as unknown as typeof layout.layers
        }
      }
    })
  ).toThrow('image-registration-demo input.layout.layers[skip1.1] must be a weight layer record');
  const [first, ...rest] = input.shards;
  expect(() =>
    prepareRegistrationInputs({...props, input: {...input, shards: [first.subarray(1), ...rest]}})
  ).toThrow(
    `image-registration-demo input.shards[0] must be a nonempty Float32Array with ${first.length} components`
  );
});

it('checks the minimum descriptor magnitude in encoded bits before cosine search', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph<void>(device);
    recordWGSLKernelNodes(graph);
    addRegistrationFeatureValidity(
      graph,
      'first',
      createSyntheticImageRegistration().first,
      {
        coordinates: createTransientView(graph, 'coordinates', 'float32', 2),
        descriptors: createTransientView(graph, 'descriptors', 'float32', 64),
        validity: createTransientView(graph, 'supplied-validity', 'uint32', 1)
      },
      createTransientView(graph, 'validity', 'uint32', 1)
    );
    const record = getWGSLKernelNodeRecord(graph, 'image-registration-demo-first-feature-validity');
    expect(record?.body).toContain('(bitcast<u32>(value) & 0x7fffffffu) >= 0x00800000u');
  } finally {
    device.destroy();
  }
});

it('snapshots checked image and feature arrays before the upload can reread their accessors', () => {
  const props = createSyntheticImageRegistration();
  const readCoordinates = vi
    .fn()
    .mockReturnValueOnce(props.input.first.coordinates)
    .mockReturnValue(new Float32Array(2));
  const readPixels = vi
    .fn()
    .mockReturnValueOnce(props.first.values)
    .mockReturnValue(new Float32Array(0));
  const prepared = prepareRegistrationInputs({
    ...props,
    first: {
      ...props.first,
      get values() {
        return readPixels();
      }
    },
    input: {
      ...props.input,
      first: {
        ...props.input.first,
        get coordinates() {
          return readCoordinates();
        }
      }
    }
  });
  expect(prepared.first.values).toBe(props.first.values);
  expect(prepared.input.kind === 'features' && prepared.input.first.coordinates).toBe(
    props.input.first.coordinates
  );
  expect(readCoordinates).toHaveBeenCalledTimes(1);
  expect(readPixels).toHaveBeenCalledTimes(1);
});

it.each(['encode', 'finish'] as const)('destroys the command encoder when %s throws', step => {
  const failure = new Error(`${step} failed`);
  const encode = vi.fn();
  const encoder = {destroy: vi.fn(), finish: vi.fn()};
  (step === 'encode' ? encode : encoder.finish).mockImplementation(() => {
    throw failure;
  });
  const device = {createCommandEncoder: vi.fn(() => encoder), submit: vi.fn()};
  const compiled = {id: 'image-registration-test', encode};
  expect(() =>
    submitGraph(
      device as unknown as Device,
      compiled as unknown as CompiledGPUCommandGraph<undefined>
    )
  ).toThrow(failure);
  expect(encoder.destroy).toHaveBeenCalledTimes(1);
  expect(device.submit).not.toHaveBeenCalled();
});
