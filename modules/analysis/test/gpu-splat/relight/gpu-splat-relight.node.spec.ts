// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUCommandGraph, createTransientView} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUSplatRelight,
  GPU_SPLAT_RELIGHT_MAXIMUM_ROWS,
  GPU_SPLAT_RELIGHT_PARAMETER_LENGTH,
  getGPUSplatRelightParameterValues,
  type GPUSplatRelightProps
} from '../../../src/splat-analysis/relight/index';
import {
  getWGSLKernelNodeRecord,
  recordWGSLKernelNodes
} from '../../../src/analysis-core/kernels/wgsl-kernel-nodes';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {
  shadeMaterialReference,
  shadeRatioReference,
  type MaterialRow
} from './splat-relight-reference';

function makeFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let viewCount = 0;
  function view<Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    format: Format,
    length: number
  ) {
    return createTransientView(graph, `relight-view-${viewCount++}`, format, length);
  }
  function makeProps(rowCount: number) {
    return {
      normals: view('float32x3', rowCount),
      albedo: view('float32x4', rowCount),
      positions: view('float32x3', rowCount),
      parameters: view('float32', GPU_SPLAT_RELIGHT_PARAMETER_LENGTH),
      output: {
        colors: view('float32x4', rowCount),
        validity: view('uint32', rowCount),
        status: {
          invalidCount: view('uint32', 1),
          candidateOverflow: view('uint32', 1),
          inputIncomplete: view('uint32', 1),
          approximation: view('uint32', 1)
        }
      }
    } satisfies GPUSplatRelightProps;
  }
  return {device, graph, view, makeProps};
}

it('refuses wrong material routes, packed shapes, status maps, and writable aliasing', () => {
  const {device, view, makeProps} = makeFixture();
  try {
    const props = makeProps(2);
    const {output} = props;
    const solarExposure = {
      exposures: view('float32', 2),
      validity: view('uint32', 2),
      status: {candidateOverflow: view('uint32', 1)}
    };
    const skyView = {
      skyViewFactors: view('float32', 2),
      validity: view('uint32', 2),
      status: {candidateOverflow: view('uint32', 1)}
    };
    const refusals: [object, RegExp][] = [
      [{normals: undefined}, /normals must be one packed float32x3 view/],
      [{normals: view('float32', 2)}, /normals must be packed.*float32x3/],
      [{albedo: undefined}, /exactly one of albedo and colors/],
      [{colors: props.albedo}, /exactly one of albedo and colors/],
      [
        {albedo: undefined, colors: props.albedo},
        /positions, roughness and metallic require albedo/
      ],
      [{albedo: view('float32x4', 1)}, /albedo must have 2 rows/],
      [
        {albedo: undefined, positions: undefined, colors: view('float32x4', 1)},
        /colors must have 2 rows/
      ],
      [{positions: undefined}, /positions must be one packed float32x3 view/],
      [{positions: view('float32x3', 1)}, /positions must have 2 rows/],
      [{roughness: view('uint32', 2)}, /roughness must be packed.*float32/],
      [{metallic: view('float32', 1)}, /metallic must have 2 rows/],
      [{mask: view('uint32', 1)}, /mask must have 2 rows/],
      [{normalStatus: {}}, /normalStatus\.candidateOverflow must be one packed uint32 view/],
      [{parameters: view('float32', 12)}, /parameters must have 13 rows/],
      [{solarExposure: null}, /solarExposure must be given as an object/],
      [
        {solarExposure: {...solarExposure, exposures: view('float32', 1)}},
        /solarExposure\.exposures must have 2 rows/
      ],
      [
        {solarExposure: {...solarExposure, validity: view('float32', 2)}},
        /solarExposure\.validity must be packed.*uint32/
      ],
      [
        {solarExposure: {...solarExposure, status: undefined}},
        /solarExposure\.status must be given as an object/
      ],
      [
        {solarExposure: {...solarExposure, status: {}}},
        /solarExposure\.status\.candidateOverflow must be one packed uint32 view/
      ],
      [
        {skyView: {...skyView, skyViewFactors: view('float32', 1)}},
        /skyView\.skyViewFactors must have 2 rows/
      ],
      [
        {skyView: {...skyView, status: {...skyView.status, complete: view('uint32', 2)}}},
        /skyView\.status\.complete must have 1 rows/
      ],
      [
        {skyView: {...skyView, status: {...skyView.status, unresolvedCount: view('uint32', 1)}}},
        /skyView\.status\.unresolvedCount has no writer/
      ],
      [{output: undefined}, /output must be given/],
      [{output: {...output, status: undefined}}, /output\.status must be given as an object/],
      [
        {output: {...output, colors: view('float32x3', 2)}},
        /output\.colors must be packed.*float32x4/
      ],
      [{output: {...output, validity: view('uint32', 1)}}, /output\.validity must have 2 rows/],
      [
        {output: {...output, status: {...output.status, approximation: undefined}}},
        /output\.status\.approximation must be one packed uint32 view/
      ],
      [
        {output: {...output, status: {...output.status, inputIncomplete: undefined}}},
        /output\.status\.inputIncomplete must be one packed uint32 view/
      ],
      [
        {output: {...output, status: {...output.status, complete: view('uint32', 1)}}},
        /output\.status\.complete has no writer/
      ],
      [{output: {...output, colors: props.albedo}}, /output\.colors conflicts with albedo/],
      [
        {
          output: {...output, status: {...output.status, approximation: output.status.invalidCount}}
        },
        /output\.status\.invalidCount.*output\.status\.approximation.*logical/i
      ]
    ];
    for (const [override, message] of refusals) {
      expect(() => new GPUSplatRelight({...props, ...override})).toThrow(
        new RegExp(`^gpu-splat-relight .*?${message.source}`, message.flags)
      );
    }
    expect(
      () =>
        new GPUSplatRelight({
          ...props,
          normals: view('float32x3', GPU_SPLAT_RELIGHT_MAXIMUM_ROWS + 1)
        })
    ).toThrow(/^gpu-splat-relight normals\.length.*8388608/);
    expect(
      () =>
        new GPUSplatRelight({
          ...props,
          spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
        })
    ).toThrow(/^gpu-splat-relight does not support longitude-latitude coordinates/);
  } finally {
    device.destroy();
  }
});

it('allows status metadata and rejects inherited or getter-added writable destinations', () => {
  const {device, view, makeProps} = makeFixture();
  try {
    const props = makeProps(1);
    const {output} = props;
    const unwritten = view('uint32', 1);
    const prototype = Object.defineProperty({}, 'failed', {value: unwritten});
    const inheritedStatus = Object.setPrototypeOf({...output.status}, prototype);
    expect(
      () => new GPUSplatRelight({...props, output: {...output, status: inheritedStatus}})
    ).toThrow(/^gpu-splat-relight output\.status\.failed has no writer/);

    const labeled = {...output.status, label: 'preview'};
    Object.defineProperty(labeled, 'provenance', {
      get() {
        throw new Error('Unsupported metadata getter was read');
      }
    });
    expect(
      () => new GPUSplatRelight({...props, output: {...output, status: labeled}})
    ).not.toThrow();

    const mutatingStatus = {
      ...output.status,
      get invalidCount() {
        Object.defineProperty(this, 'failed', {value: unwritten});
        return output.status.invalidCount;
      }
    };
    expect(
      () => new GPUSplatRelight({...props, output: {...output, status: mutatingStatus}})
    ).toThrow(/^gpu-splat-relight output\.status\.failed was added or removed/);
  } finally {
    device.destroy();
  }
});

it('checks logical status overlap across dispatches and aligned overlap within a dispatch', () => {
  const {device, graph, view, makeProps} = makeFixture();
  try {
    const props = makeProps(1);
    const {output} = props;
    const packed = view('uint32', 2);
    const first = graph.createDataView(packed.buffer, {format: 'uint32', length: 1});
    const second = graph.createDataView(packed.buffer, {
      format: 'uint32',
      length: 1,
      byteOffset: 4
    });
    const status = {...output.status, invalidCount: first, candidateOverflow: second};
    expect(() => new GPUSplatRelight({...props, output: {...output, status}})).not.toThrow();
    expect(
      () =>
        new GPUSplatRelight({
          ...props,
          output: {
            ...output,
            status: {...output.status, candidateOverflow: first, inputIncomplete: second}
          }
        })
    ).toThrow(
      /^gpu-splat-relight output\.status\.candidateOverflow.*output\.status\.inputIncomplete.*aligned binding/
    );
  } finally {
    device.destroy();
  }
});

it('checks ownership of an unbound zero-length input on the empty route', () => {
  const {device, graph, view, makeProps} = makeFixture();
  try {
    const props = makeProps(0);
    const normals = graph.createDataView(view('float32x3', 1).buffer, {
      format: 'float32x3',
      length: 0,
      byteOffset: 12
    });
    const empty = new GPUSplatRelight({...props, normals});
    expect(empty.getCommandNodes(graph)).toHaveLength(3);

    const foreignGraph = new GPUCommandGraph(device);
    const foreignNormal = createTransientView(foreignGraph, 'foreign-normal', 'float32x3', 0);
    expect(() =>
      new GPUSplatRelight({...props, normals: foreignNormal}).getCommandNodes(graph)
    ).toThrow(/^gpu-splat-relight views must belong to the target graph/);
  } finally {
    device.destroy();
  }
});

it('packs and validates the current light, eye and assumed original light in distinct slots', () => {
  const packed = getGPUSplatRelightParameterValues({
    sunDirection: [3, 0, 4],
    sunIrradiance: 10,
    skyRadiance: 0.5,
    cameraPosition: [2, 3, 4],
    originalLighting: {sunDirection: [0, -7, 0], sunIrradiance: 2, skyRadiance: 0.125}
  });
  expect(packed).toEqual(new Float32Array([0.6, 0, 0.8, 10, 0.5, 2, 3, 4, 0, -1, 0, 2, 0.125]));
  expect(() => getGPUSplatRelightParameterValues({sunDirection: [0, 0, 0]})).toThrow(
    /^gpu-splat-relight sunDirection must be nonzero/
  );
  expect(() => getGPUSplatRelightParameterValues({sunDirection: [NaN, 0, 1]})).toThrow(
    /^gpu-splat-relight sunDirection must have three finite components/
  );
  expect(() => getGPUSplatRelightParameterValues({sunIrradiance: -1})).toThrow(
    /^gpu-splat-relight sunIrradiance must be a finite number in \[0, 65536\]/
  );
  expect(() =>
    getGPUSplatRelightParameterValues({originalLighting: {skyRadiance: Infinity}})
  ).toThrow(
    /^gpu-splat-relight originalLighting\.skyRadiance must be a finite number in \[0, 65536\]/
  );
  expect(() => getGPUSplatRelightParameterValues({cameraPosition: [1e100, 0, 0]})).toThrow(
    /^gpu-splat-relight cameraPosition must have three finite float32 components/
  );
});

it('matches the normal-incidence closed forms for a dielectric and two metallic roughnesses', () => {
  const row: MaterialRow = {
    color: [0.6, 0.4, 0.2, 0.75],
    normal: [0, 0, 2],
    position: [0, 0, 0],
    roughness: 1
  };
  const settings = {skyRadiance: 0, sunIrradiance: Math.PI};
  const cases = [
    [row, [0.586, 0.394, 0.202, 0.75]],
    [{...row, metallic: 1}, [0.15, 0.1, 0.05, 0.75]],
    [{...row, metallic: 1, roughness: 0.5}, [2.4, 1.6, 0.8, 0.75]]
  ] as const;
  for (const [input, expected] of cases) {
    const actual = shadeMaterialReference(input, settings);
    expect(actual).toBeDefined();
    expected.forEach((value, channel) => expect(actual?.[channel]).toBeCloseTo(value, 12));
  }
});

it('checks the diffuse cosine law, horizon, tilted sky, and an unidentifiable capture', () => {
  const row = {color: [0.8, 0.4, 0.2, 0] as const, normal: [0, 0, 2] as const};
  const originalLighting = {sunIrradiance: Math.PI, skyRadiance: 0};
  const lit = shadeRatioReference(
    {...row, solarTransmittance: 0.25},
    {sunDirection: [Math.sqrt(3), 0, 1], sunIrradiance: Math.PI, skyRadiance: 0, originalLighting}
  );
  expect(lit?.[0]).toBeCloseTo(0.1, 12);
  expect(lit?.[1]).toBeCloseTo(0.05, 12);
  expect(lit?.[2]).toBeCloseTo(0.025, 12);
  expect(lit?.[3]).toBe(0);
  const tiltedNormal = [Math.sqrt(3), 0, 1] as const;
  const tilted = shadeRatioReference(
    {...row, normal: tiltedNormal},
    {
      sunDirection: [1, 0, -1],
      sunIrradiance: 100,
      skyRadiance: 1,
      originalLighting: {...originalLighting, sunDirection: tiltedNormal}
    }
  );
  [0.6, 0.3, 0.15, 0].forEach((value, channel) => expect(tilted?.[channel]).toBeCloseTo(value, 12));
  expect(shadeRatioReference({...row, normal: [0, 0, -1]}, {originalLighting})).toBeUndefined();
});

it('snapshots the largest binding route and declares bounded row dispatches and scalar publication', () => {
  const {device, graph, makeProps, view} = makeFixture();
  try {
    const props = makeProps(17);
    const solarStatus = {
      candidateOverflow: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    };
    const skyStatus = {
      candidateOverflow: view('uint32', 1),
      complete: view('uint32', 1),
      approximation: view('uint32', 1)
    };
    const originalSolarComplete = solarStatus.complete;
    const contributor = new GPUSplatRelight({
      ...props,
      id: 'relight-kernel-audit',
      metallic: view('float32', 17),
      roughness: view('float32', 17),
      mask: view('uint32', 17),
      normalStatus: {
        candidateOverflow: view('uint32', 1),
        complete: view('uint32', 1),
        approximation: view('uint32', 1)
      },
      solarExposure: {
        exposures: view('float32', 17),
        validity: view('uint32', 17),
        status: solarStatus
      },
      skyView: {
        skyViewFactors: view('float32', 17),
        validity: view('uint32', 17),
        status: skyStatus
      }
    });
    solarStatus.complete = view('uint32', 3);
    recordWGSLKernelNodes(graph);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const dispatches = [
      ['prepare', 17, 8],
      ['shade', 17, 8],
      ['status', 1, 8],
      ['approximation', 1, 4]
    ] as const;
    for (const [stage, invocationCount, bindingCount] of dispatches) {
      const kernel = getWGSLKernelNodeRecord(graph, `relight-kernel-audit-${stage}`);
      if (kernel === undefined) throw new Error(`No recorded relight ${stage} kernel`);
      expect(kernel.invocationCount).toBe(invocationCount);
      expect(kernel.bindings).toHaveLength(bindingCount);
      expect(auditWGSLModule(kernel.source, kernel.constants), stage).toEqual([]);
    }
    expect(getWGSLKernelNodeRecord(graph, 'relight-kernel-audit-shade')?.source).toContain(
      'normalWord = normalsOffset + 3u * rowIndex'
    );
    const statusKernel = getWGSLKernelNodeRecord(graph, 'relight-kernel-audit-status');
    expect(statusKernel?.bindings.find(binding => binding.name === 'solarComplete')?.view).toBe(
      originalSolarComplete
    );
  } finally {
    device.destroy();
  }
});
