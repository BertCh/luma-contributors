// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createRequire} from 'node:module';
import {Buffer, Texture} from '@luma.gl/core';
import {GPUCommandGraph, GraphTextureView, createTransientView} from '@luma.gl/graph/gpu-core';
import type {GPURasterTextureBand} from '@luma.gl/graph/gpu-raster';
import {expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {auditKernelCase} from '../../analysis-core/kernel-audit/kernel-audit-runner';
import {DIFFUSION_CONTROL_LENGTH} from '../../../src/raster-analysis/raster-diffusion/raster-diffusion-kernels';
import {makeGPURasterMetadata} from '../../../src/raster-analysis/raster-grid/gpu-raster-grid';
import {
  GPURasterDiffusion,
  getGPURasterDiffusionParameterValues,
  GPU_RASTER_DIFFUSION_PARAMETER_LENGTH,
  type GPURasterDiffusionProps
} from '../../../src/raster-analysis/raster-diffusion/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  getAnalyticDiffusionVariance,
  getGaussianRaster,
  getNeumannCosineRaster,
  getRasterHorizontalVariance,
  getRasterMass,
  stepBackwardEuler,
  stepExplicit
} from './raster-diffusion-oracle';
import {
  RASTER_DIFFUSION_AUDIT_CASES,
  RASTER_DIFFUSION_AUDIT_REJECTIONS
} from './raster-diffusion-kernel-audit';

function setup(width = 3, height = 3, Graph = GPUCommandGraph) {
  const device = createNullWebGPUDevice();
  const graph = new Graph(device);
  let serial = 0;
  const view = <Format extends 'uint32' | 'float32'>(format: Format, length = width * height) =>
    createTransientView(graph, `view-${serial++}`, format, length);
  const state = graph.createDataView(
    graph.importBuffer({
      id: 'persistent-state',
      byteLength: width * height * 4,
      usage: Buffer.STORAGE
    }),
    {format: 'float32', length: width * height}
  );
  const props: GPURasterDiffusionProps = {
    grid: makeGPURasterMetadata({width, height}),
    state: {
      id: 'state',
      format: 'float32',
      storage: {kind: 'buffer', values: state}
    },
    stepCount: 1,
    maximumTimeStep: 0.25,
    maximumDiffusivity: 1,
    parameters: view('float32', GPU_RASTER_DIFFUSION_PARAMETER_LENGTH),
    output: {
      alternate: view('float32'),
      status: {converged: view('uint32', 1)}
    }
  };
  return {device, graph, props, view};
}

function executeDiffusionKernel(
  kernel: {source: string; constants: Readonly<Record<string, number>>},
  memory: Record<string, Float32Array | Uint32Array>
): void {
  const bindings = Object.fromEntries(
    new WgslReflect(kernel.source).storage.map(binding => [binding.binding, memory[binding.name]])
  );
  // The interpreter needs explicit workgroup axes and does not implement phony assignment.
  const source = kernel.source
    .replace(/@workgroup_size\((\d+)\)/g, '@workgroup_size($1, 1, 1)')
    .replace(/^\s*_ = [^;]+;$/gm, '');
  const errors = vi.spyOn(console, 'error').mockImplementation(message => {
    const line = Number(/Line (\d+)/.exec(String(message))?.[1]);
    throw new Error(`${String(message)} ${source.split('\n')[line - 1] ?? ''}`);
  });
  try {
    new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
      'main',
      1,
      {0: bindings},
      {
        constants: kernel.constants
      }
    );
  } finally {
    errors.mockRestore();
  }
}

it('validates stability at construction using cell spacing and the maximum raster diffusivity', () => {
  const {device, props, view} = setup();
  try {
    const diffusivity = {
      ...props.state,
      id: 'conductivity',
      storage: {kind: 'buffer' as const, values: view('float32')}
    };
    expect(() => new GPURasterDiffusion({...props, diffusivity})).not.toThrow();
    expect(() => new GPURasterDiffusion({...props, maximumTimeStep: 0.251, diffusivity})).toThrow(
      /^raster-diffusion maximumTimeStep \* maximumDiffusivity \/ cellSize\^2 must be <= 0\.25/
    );
    expect(() => new GPURasterDiffusion({...props, maximumDiffusivity: 1.01})).toThrow(
      /^raster-diffusion maximumTimeStep \* maximumDiffusivity \/ cellSize\^2 must be <= 0\.25/
    );
    const largerGrid = makeGPURasterMetadata({width: 3, height: 3, cellSize: 2});
    expect(
      () => new GPURasterDiffusion({...props, grid: largerGrid, maximumTimeStep: 1})
    ).not.toThrow();
    expect(
      () => new GPURasterDiffusion({...props, method: 'implicit-jacobi', maximumTimeStep: 3})
    ).not.toThrow();
    expect(
      () => new GPURasterDiffusion({...props, method: 'implicit-jacobi', maximumTimeStep: 70000})
    ).toThrow(
      /^raster-diffusion maximumTimeStep \* maximumDiffusivity \/ cellSize\^2 must be <= 65536/
    );
  } finally {
    device.destroy();
  }
});

it('refuses invalid topology, layouts, aliases and unsupported writable status words with named limits', () => {
  const {device, props, view} = setup();
  try {
    const {grid, state, output} = props;
    const refusals: [Partial<GPURasterDiffusionProps>, RegExp][] = [
      [{grid: undefined}, /^raster-diffusion grid must supply raster metadata/],
      [{grid: {...grid, width: 0}}, /^raster-diffusion grid dimensions must be positive integers/],
      [
        {grid: {...grid, width: 0x40000000, height: 1}},
        /^raster-diffusion grid cell count.*1073741823/
      ],
      [
        {grid: {...grid, affine: [1, 1, 0, 0, -1, 0]}},
        /^raster-diffusion grid.affine.*axis-aligned square/
      ],
      [{grid: {...grid, affine: [1, 0, 0, 0, -2, 0]}}, /^raster-diffusion grid.affine.*square/],
      [
        {grid: {...grid, affine: [1e20, 0, 0, 0, -1e20, 0]}},
        /^raster-diffusion grid.affine cell area must be a finite/
      ],
      [
        {cellSizeMode: 'geographic' as 'uniform'},
        /^raster-diffusion cellSizeMode must be 'uniform'/
      ],
      [
        {method: 'unsupported' as 'explicit'},
        /^raster-diffusion method must be 'explicit' or 'implicit-jacobi'/
      ],
      [
        {boundary: 'periodic' as 'neumann'},
        /^raster-diffusion boundary must be 'neumann' or 'dirichlet'/
      ],
      [{stepCount: 0}, /^raster-diffusion stepCount must be an integer in \[1, 1024\]/],
      [{stepCount: 1025}, /^raster-diffusion stepCount must be an integer in \[1, 1024\]/],
      [
        {maximumIterations: 1},
        /^raster-diffusion maximumIterations must be an integer in \[0, 0\]/
      ],
      [
        {method: 'implicit-jacobi', maximumIterations: 513},
        /^raster-diffusion maximumIterations must be an integer in \[0, 512\]/
      ],
      [
        {method: 'implicit-jacobi', maximumIterations: 512, stepCount: 1024},
        /^raster-diffusion .*command.*32768/i
      ],
      [{maximumTimeStep: 0}, /^raster-diffusion maximumTimeStep must be a finite/],
      [{maximumDiffusivity: -1}, /^raster-diffusion maximumDiffusivity must be a finite/],
      [
        {maximumDiffusivity: 2 ** -140},
        /^raster-diffusion maximumDiffusivity must be zero or a positive normal/
      ],
      [
        {parameters: view('float32', GPU_RASTER_DIFFUSION_PARAMETER_LENGTH - 1)},
        /^raster-diffusion parameters must have 6 rows/
      ],
      [
        {parameters: view('uint32', 5) as unknown as GPURasterDiffusionProps['parameters']},
        /^raster-diffusion parameters must be packed.*float32/
      ],
      [{state: undefined}, /^raster-diffusion state must supply a float32 buffer band/],
      [
        {state: {...state, format: 'uint32' as 'float32'}},
        /^raster-diffusion state must use float32 buffer storage/
      ],
      [
        {state: {...state, noDataValue: -999}},
        /^raster-diffusion state must use identity calibration and NaN/
      ],
      [
        {state: {...state, validity: view('uint32', 8)}},
        /^raster-diffusion state.validity must have 9 rows/
      ],
      [
        {source: {...state, id: 'bad', storage: {kind: 'buffer', values: view('float32', 4)}}},
        /^raster-diffusion source values must cover the raster grid/
      ],
      [
        {diffusivity: {...state, id: 'bad', scale: 1e40}},
        /^raster-diffusion diffusivity.scale must be a finite/
      ],
      [{output: undefined}, /^raster-diffusion output must supply alternate and status/],
      [
        {output: {...output, status: undefined as unknown as typeof output.status}},
        /^raster-diffusion output.status must supply converged/
      ],
      [
        {output: {...output, status: {} as typeof output.status}},
        /^raster-diffusion output.status.converged must supply one packed uint32 row/
      ],
      [
        {output: {...output, alternate: view('float32', 8)}},
        /^raster-diffusion output.alternate must have 9 rows/
      ],
      [
        {output: {...output, alternate: state.storage.values}},
        /^raster-diffusion output.alternate must use a distinct buffer from state.storage.values/
      ],
      [
        {output: {...output, status: {...output.status, complete: output.status.converged}}},
        /^raster-diffusion output.status.complete must use a distinct buffer from output.status.converged/
      ],
      [
        {output: {...output, status: {...output.status, invalidCount: view('uint32', 2)}}},
        /^raster-diffusion output.status.invalidCount must have 1 rows/
      ],
      [
        {
          output: {
            ...output,
            status: {...output.status, overflow: view('uint32', 1)} as typeof output.status
          }
        },
        /^raster-diffusion output.status accepts only/
      ],
      [
        {output: {...output, massBalance: view('float32', 3)}},
        /^raster-diffusion output.massBalance must have 4 rows/
      ],
      [
        {boundary: 'dirichlet', output: {...output, massBalance: view('float32', 4)}},
        /^raster-diffusion output.massBalance and output.status.massConserved require boundary 'neumann'/
      ]
    ];
    for (const [patch, message] of refusals) {
      expect(() => new GPURasterDiffusion({...props, ...patch}), String(message)).toThrow(message);
    }
  } finally {
    device.destroy();
  }
});

it('validates the packed per-encoding numeric settings', () => {
  expect(
    getGPURasterDiffusionParameterValues({
      timeStep: 0.25,
      uniformDiffusivity: 2,
      dirichletValue: -1,
      solverTolerance: 0,
      massTolerance: 0.5
    })
  ).toEqual(Float32Array.of(0.25, 2, -1, 0, 0.5, 0));
  expect(() => getGPURasterDiffusionParameterValues({timeStep: Infinity})).toThrow(
    /^raster-diffusion timeStep must be a finite/
  );
  expect(() => getGPURasterDiffusionParameterValues({timeStep: 1, uniformDiffusivity: -2})).toThrow(
    /^raster-diffusion uniformDiffusivity must be a finite/
  );
  expect(() => getGPURasterDiffusionParameterValues({timeStep: 1, dirichletValue: NaN})).toThrow(
    /^raster-diffusion dirichletValue must be a finite/
  );
  expect(() => getGPURasterDiffusionParameterValues({timeStep: 1, solverTolerance: -1})).toThrow(
    /^raster-diffusion solverTolerance must be a finite/
  );
  expect(() => getGPURasterDiffusionParameterValues({timeStep: 1, massTolerance: 2})).toThrow(
    /^raster-diffusion massTolerance must be a finite/
  );
  const grid = makeGPURasterMetadata({width: 2, height: 1, cellSize: 2});
  const options = {timeStep: 1, grid, cellSize: 4};
  expect(getGPURasterDiffusionParameterValues(options)[5]).toBe(2);
});

it('rejects an inherited unsupported destination without invoking its getter', () => {
  const {device, props, view} = setup();
  try {
    const overflow = vi.fn(() => view('uint32', 1));
    const prototype = Object.defineProperty({}, 'overflow', {get: overflow});
    const status = Object.assign(Object.create(prototype), props.output.status);
    expect(() => new GPURasterDiffusion({...props, output: {...props.output, status}})).toThrow(
      /^raster-diffusion output.status accepts only/
    );
    expect(overflow).not.toHaveBeenCalled();
  } finally {
    device.destroy();
  }
});

it('names malformed nested props and rejects transient persistent state', () => {
  const {device, props, view} = setup();
  try {
    const id = 'temperature';
    const malformedGrid = {...props.grid, affine: undefined} as unknown as typeof props.grid;
    const malformedState = {...props.state, storage: undefined} as unknown as typeof props.state;
    expect(() => new GPURasterDiffusion({...props, id, grid: malformedGrid})).toThrow(
      /^temperature grid.affine must be six finite values/
    );
    expect(() => new GPURasterDiffusion({...props, id, state: malformedState})).toThrow(
      /^temperature state.storage must use float32 buffer storage/
    );
    const transientState = {
      ...props.state,
      storage: {kind: 'buffer' as const, values: view('float32')}
    };
    expect(() => new GPURasterDiffusion({...props, id, state: transientState})).toThrow(
      /^temperature state.storage.values must use an imported nontransient buffer/
    );
    expect(
      () => new GPURasterDiffusion({...props, state: {...props.state, noDataValue: NaN}})
    ).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('preflights optional band dispatch before declaration and permits a same-graph retry', () => {
  const {device, graph, props, view} = setup(524281, 1);
  try {
    const source = {
      ...props.state,
      id: 'source',
      storage: {kind: 'buffer' as const, values: view('float32')}
    };
    const excessiveDispatch = new GPURasterDiffusion({...props, source});
    expect(() => graph.add(excessiveDispatch)).toThrow(
      /^raster-diffusion optional band conversion grid width and height must each be <= 524280/
    );
    // The names below would collide if the rejected conversion had declared either scratch plane.
    createTransientView(graph, 'raster-diffusion-source-elevation-values', 'float32', 1);
    createTransientView(graph, 'raster-diffusion-source-elevation-validity', 'uint32', 1);
    expect(() => graph.add(new GPURasterDiffusion(props))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('names malformed optional band storage and the selected view under a caller-provided ID', () => {
  const {device, props} = setup();
  try {
    const id = 'heat';
    const cases = [
      [{}, 'storage must be a buffer or texture'],
      [{storage: {kind: 'unknown'}}, 'storage must be a buffer or texture'],
      [{storage: {kind: 'buffer'}}, 'storage.values must be one packed view'],
      [{storage: {kind: 'texture'}}, 'storage.view must be a graph texture view'],
      [{storage: {kind: 'texture', view: {texture: {}}}}, 'storage.view must be a graph texture view']
    ] as const;
    for (const name of ['diffusivity', 'source'] as const) {
      for (const [fields, message] of cases) {
        const band = {
          id: name,
          format: 'float32',
          ...fields
        } as unknown as GPURasterDiffusionProps[typeof name];
        expect(() => new GPURasterDiffusion({...props, id, [name]: band})).toThrow(
          `heat ${name}.${message}`
        );
      }
    }
  } finally {
    device.destroy();
  }
});

it.each(['explicit', 'implicit-jacobi'] as const)(
  'declares %s diffusion with textures from the CommonJS graph entry',
  method => {
    const requiredGraph: typeof import('@luma.gl/graph/gpu-core') = createRequire(import.meta.url)(
      '@luma.gl/graph/gpu-core'
    );
    const {device, graph, props} = setup(3, 3, requiredGraph.GPUCommandGraph);
    try {
      const textureBand = (owner: GPUCommandGraph, id: string): GPURasterTextureBand<'float32'> => ({
        id,
        format: 'float32',
        storage: {
          kind: 'texture',
          view: owner.createTextureView(
            owner.createTransientTexture({
              id,
              format: 'r32float',
              width: props.grid.width,
              height: props.grid.height,
              usage: Texture.SAMPLE
            })
          )
        }
      });
      const diffusivity = textureBand(graph, 'diffusivity');
      const source = textureBand(graph, 'source');
      expect(source.storage.view).toBeInstanceOf(requiredGraph.GraphTextureView);
      expect(source.storage.view).not.toBeInstanceOf(GraphTextureView);

      const options = {...props, method, maximumIterations: 0, diffusivity};
      const wrongOwner = new requiredGraph.GPUCommandGraph(device);
      expect(() =>
        graph.add(new GPURasterDiffusion({...options, source: textureBand(wrongOwner, 'source')}))
      ).toThrow(/^raster-diffusion views must belong to the target graph/);
      expect(() => graph.add(new GPURasterDiffusion({...options, source}))).not.toThrow();
    } finally {
      device.destroy();
    }
  }
);

it('preflights update and domain storage binding peaks before a same-ID explicit retry', () => {
  const {device, graph, props, view} = setup();
  try {
    Object.defineProperty(device, 'limits', {
      value: {...device.limits, maxStorageBuffersPerShaderStage: 7}
    });
    const id = 'heat';
    const implicit = new GPURasterDiffusion({...props, id, method: 'implicit-jacobi'});
    expect(() => graph.add(implicit)).toThrow(
      /^heat method 'implicit-jacobi' requires 8 storage bindings per shader stage \(device limit 7\)/
    );
    const diffusivity = {
      ...props.state,
      id: 'diffusivity',
      storage: {kind: 'buffer' as const, values: view('float32')}
    };
    const source = {
      ...props.state,
      id: 'source',
      storage: {kind: 'buffer' as const, values: view('float32')}
    };
    const state = {...props.state, validity: view('uint32')};
    const optionalBands = new GPURasterDiffusion({...props, id, state, diffusivity, source});
    expect(() => graph.add(optionalBands)).toThrow(
      /^heat method 'explicit' requires 8 storage bindings per shader stage \(device limit 7\)/
    );
    expect(() => graph.add(new GPURasterDiffusion({...props, id}))).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('uses the nonzero backward-Euler residual even when its first update cannot change a float32', () => {
  const initial = 2 ** 20;
  const scaledResidual = 1 / 32;
  expect(Math.fround(initial + scaledResidual)).toBe(initial);
  expect(scaledResidual).toBeGreaterThan(1e-6);
  const solution = stepBackwardEuler([initial, initial], {
    width: 2,
    height: 1,
    timeStep: 1,
    diffusivity: 31,
    source: [1, 1]
  });
  expect(solution.map(Math.fround)).toEqual([initial + 1, initial + 1]);

  const {device, graph, props} = setup(2, 1);
  try {
    const contributor = new GPURasterDiffusion({
      ...props,
      method: 'implicit-jacobi',
      maximumIterations: 1,
      maximumTimeStep: 1,
      maximumDiffusivity: 31
    });
    const [kernel] = getParsedKernelSources(contributor.getCommandNodes(graph)).getConfigurations(
      'raster-diffusion-step-0-jacobi-0'
    );
    const candidate = new Float32Array(2).fill(NaN);
    const control = new Uint32Array(DIFFUSION_CONTROL_LENGTH);
    // Evaluate the first residual pass with hand-derived setup buffers. The reflected interpreter
    // does not execute the graph's indirect dispatch sequence, which is covered in the GPU spec.
    const memory: Record<string, Float32Array | Uint32Array> = {
      candidate,
      control,
      state: Float32Array.of(initial, initial),
      estimate: Float32Array.of(initial, initial),
      domain: Uint32Array.of(1, 1),
      forcing: Float32Array.of(1, 1),
      faces: Float32Array.of(0, 31, 0, 0, 31, 0, 0, 0),
      settings: Float32Array.of(1, 31, 0, 1e-6, 0, 31, 1)
    };
    executeDiffusionKernel(kernel, memory);
    expect(candidate[0]).toBe(initial);
    expect(control[0]).toBe(0);
    expect(control[6]).toBe(1);
  } finally {
    device.destroy();
  }
});

it('distinguishes cellwise mass loss from a difference of rounded raster totals', () => {
  const initial = [2 ** 26, 1];
  const source = [3, 5];
  const state = stepExplicit(initial, {width: 2, height: 1, timeStep: 1, diffusivity: 0, source});
  expect(state).toEqual([2 ** 26, 6]);
  const injectedMass = getRasterMass(source);
  expect(
    Math.fround(getRasterMass(state)) - Math.fround(getRasterMass(initial)) - injectedMass
  ).toBe(0);
  expect(getRasterMass(state.map((value, index) => value - initial[index])) - injectedMass).toBe(
    -3
  );
});

it('adds forcing after exact cancellation of the old center at the FTCS limit', () => {
  const initial = [0, 0, 0, 0, 2 ** 54, 0, 0, 0, 0];
  const source = [0, 0, 0, 0, 1, 0, 0, 0, 0];
  expect(
    stepExplicit(initial, {width: 3, height: 3, timeStep: 1, diffusivity: 0.25, source})
  ).toEqual([0, 2 ** 52, 0, 2 ** 52, 1, 2 ** 52, 0, 2 ** 52, 0]);
});

it('executes the generated explicit update with face flux and forcing', () => {
  const {device, graph, props} = setup(2, 1);
  try {
    const [kernel] = getParsedKernelSources(
      new GPURasterDiffusion(props).getCommandNodes(graph)
    ).getConfigurations('raster-diffusion-step-0');
    const candidate = new Float32Array(2).fill(NaN);
    const control = new Uint32Array(DIFFUSION_CONTROL_LENGTH);
    executeDiffusionKernel(kernel, {
      candidate,
      control,
      estimate: Float32Array.of(8, 0),
      domain: Uint32Array.of(1, 1),
      forcing: Float32Array.of(0, 1),
      faces: Float32Array.of(0, 0.25, 0, 0, 0.25, 0, 0, 0),
      settings: Float32Array.of(1, 0.25, 0, 1e-6, 0, 0.25, 1)
    });
    expect(Array.from(candidate)).toEqual([6, 3]);
    expect(control[0]).toBe(0);
  } finally {
    device.destroy();
  }
});

it('keeps the generated FTCS stencil within the input range at the stability limit', () => {
  const {device, graph, props} = setup();
  try {
    const kernels = getParsedKernelSources(new GPURasterDiffusion(props).getCommandNodes(graph));
    const estimate = new Float32Array(9).fill(1);
    estimate[4] = 2 ** 26;
    const candidate = new Float32Array(9).fill(NaN);
    const memory = {
      estimate,
      candidate,
      domain: new Uint32Array(9).fill(1),
      forcing: new Float32Array(9),
      faces: new Float32Array(36),
      control: new Uint32Array(DIFFUSION_CONTROL_LENGTH),
      settings: Float32Array.of(0.25, 1, 0, 0, 0, 1, 1)
    };
    executeDiffusionKernel(kernels.getConfigurations('raster-diffusion-face-weights')[0], memory);
    executeDiffusionKernel(kernels.getConfigurations('raster-diffusion-step-0')[0], memory);
    expect(memory.control[0]).toBe(0);
    expect(Array.from(candidate)).toEqual(
      stepExplicit(Array.from(estimate), {width: 3, height: 3, timeStep: 0.25, diffusivity: 1})
    );
    expect(Math.min(...candidate)).toBe(1);
  } finally {
    device.destroy();
  }
});

it('writes the Jacobi candidate for cells whose residual falls below the global tolerance', () => {
  const {device, graph, props} = setup(2, 1);
  try {
    const contributor = new GPURasterDiffusion({
      ...props,
      method: 'implicit-jacobi',
      maximumIterations: 1
    });
    const [kernel] = getParsedKernelSources(contributor.getCommandNodes(graph)).getConfigurations(
      'raster-diffusion-step-0-jacobi-0'
    );
    const candidate = new Float32Array(2).fill(NaN);
    const control = new Uint32Array(DIFFUSION_CONTROL_LENGTH);
    executeDiffusionKernel(kernel, {
      candidate,
      control,
      state: new Float32Array(2),
      estimate: new Float32Array(2),
      domain: Uint32Array.of(1, 1),
      forcing: Float32Array.of(0.75, 2),
      faces: new Float32Array(8),
      settings: Float32Array.of(1, 0, 0, 1, 0, 0, 1)
    });
    expect(Array.from(candidate)).toEqual([0.75, 2]);
    expect(control[6]).toBe(1);
  } finally {
    device.destroy();
  }
});

it('rejects positive face weights that round to zero', () => {
  const {device, graph, props} = setup(2, 1);
  try {
    const kernels = getParsedKernelSources(new GPURasterDiffusion(props).getCommandNodes(graph));
    const [kernel] = kernels.getConfigurations('raster-diffusion-face-weights');
    const control = new Uint32Array(DIFFUSION_CONTROL_LENGTH);
    executeDiffusionKernel(kernel, {
      control,
      domain: Uint32Array.of(1, 1),
      faces: new Float32Array(8),
      settings: Float32Array.of(2 ** -80, 2 ** -80, 0, 0, 0, 1, 1)
    });
    expect(control[0]).toBe(2);
    const dispatch = Uint32Array.of(1, 1, 1);
    executeDiffusionKernel(kernels.getConfigurations('raster-diffusion-check-face-weights')[0], {
      control,
      dispatch
    });
    expect(dispatch[0]).toBe(0);
    const converged = Uint32Array.of(1);
    executeDiffusionKernel(kernels.getConfigurations('raster-diffusion-status')[0], {
      control,
      converged
    });
    expect(converged[0]).toBe(0);
  } finally {
    device.destroy();
  }
});

it('normalizes a negative-zero mass tolerance in the GPU setup kernel', () => {
  const {device, graph, props} = setup();
  try {
    const [kernel] = getParsedKernelSources(
      new GPURasterDiffusion(props).getCommandNodes(graph)
    ).getConfigurations('raster-diffusion-setup');
    const settings = new Float32Array(7);
    executeDiffusionKernel(kernel, {
      parameters: Float32Array.of(0.25, 1, 0, 0, -0, 0),
      settings,
      control: new Uint32Array(DIFFUSION_CONTROL_LENGTH)
    });
    expect(new Uint32Array(settings.buffer)[4]).toBe(0);
  } finally {
    device.destroy();
  }
});

it('rejects nonzero mass error for either zero tolerance encoding in the mass kernel', () => {
  const {device, graph, props, view} = setup(1, 1);
  try {
    props.output.massBalance = view('float32', 4);
    props.output.status.massConserved = view('uint32', 1);
    const [kernel] = getParsedKernelSources(
      new GPURasterDiffusion(props).getCommandNodes(graph)
    ).getConfigurations('raster-diffusion-mass-balance');
    const control = new Uint32Array(DIFFUSION_CONTROL_LENGTH);
    control[1] = 1;
    const totals = new Uint32Array(16);
    // At unit 2^-66 the before mass is 2^92 and the after mass is larger by 3 * 2^66.
    totals[2] = 2 ** 28;
    totals[5] = totals[2] + 12;
    totals[11] = 12;
    // The interpreter lacks ldexp; this equivalent uses normal powers of two in this fixture.
    const interpretedKernel = {
      ...kernel,
      source: `${kernel.source.replaceAll('ldexp(', 'scaleTestFloat(')}
fn scaleTestFloat(value: f32, exponent: i32) -> f32 { return value * exp2(f32(exponent)); }`
    };
    for (const massTolerance of [0, -0]) {
      const massBalance = new Float32Array(4);
      const massConserved = Uint32Array.of(1);
      executeDiffusionKernel(interpretedKernel, {
        control,
        settings: Float32Array.of(1, 0, 0, 0, massTolerance, 0, 1),
        massScale: Uint32Array.of(153),
        totals,
        massBalance,
        massConserved
      });
      expect(Array.from(massBalance)).toEqual([2 ** 26, 2 ** 26, 0, 3]);
      expect(massConserved[0]).toBe(0);
    }
  } finally {
    device.destroy();
  }
});

it('snapshots nested bindings and parses maximal WGSL within the declared node and binding budgets', () => {
  const {device, graph, props, view} = setup();
  try {
    props.method = 'implicit-jacobi';
    props.stepCount = 2;
    props.maximumIterations = 3;
    props.state.validity = view('uint32');
    props.diffusivity = {
      ...props.state,
      id: 'diffusivity',
      storage: {kind: 'buffer', values: view('float32')}
    };
    props.source = {
      ...props.state,
      id: 'source',
      storage: {kind: 'buffer', values: view('float32')}
    };
    props.output.massBalance = view('float32', 4);
    props.output.status = {
      ...props.output.status,
      complete: view('uint32', 1),
      invalidCount: view('uint32', 1),
      iterationCount: view('uint32', 1),
      iterationLimitReached: view('uint32', 1),
      approximation: view('uint32', 1),
      massConserved: view('uint32', 1)
    };
    const contributor = new GPURasterDiffusion(props);
    props.grid.width = 7;
    props.maximumIterations = 0;
    props.state.storage.values = view('float32', 1);
    props.output.status.converged = view('uint32', 2);

    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    const statusSource = sources.get('raster-diffusion-status');
    expect(statusSource).toContain('invalidCount[invalidCountOffset] =');
    // The reflection parser accepts a shadowed binding, but WebGPU rejects indexing its scalar.
    expect(statusSource).not.toMatch(/\b(?:let|const|var)\s+invalidCount\b/);
    const checks = nodes.filter(node => /^raster-diffusion-step-\d-jacobi-\d$/.test(node.id));
    expect(checks).toHaveLength(8);
    for (const check of checks) {
      expect(check.condition).toMatchObject({source: 'gpu', mode: 'indirect'});
    }
    for (const {source} of sources.configurations) {
      expect(getStorageBindingCount(source)).toBeLessThanOrEqual(8);
    }
  } finally {
    device.destroy();
  }
});

for (const auditCase of RASTER_DIFFUSION_AUDIT_CASES) {
  it(`audits ${auditCase.name}`, () => {
    const rejection = RASTER_DIFFUSION_AUDIT_REJECTIONS.find(
      entry => entry.name === auditCase.name
    );
    const result = auditKernelCase(auditCase, rejection);
    expect(result.findings).toEqual([]);
    expect(result.rejected).toBe(Boolean(rejection));
    if (rejection) expect(result.nodeCount).toBe(0);
    else expect(result.moduleCount).toBeGreaterThan(1024);
  });
}

it('distinguishes a symmetric harmonic face, isolated cells and fixed Dirichlet values by hand', () => {
  expect(
    stepExplicit([8, 0, 3], {width: 3, height: 1, timeStep: 0.125, diffusivity: [2, 1, 0]})
  ).toEqual([Math.fround(20 / 3), Math.fround(4 / 3), 3]);
  expect(
    stepExplicit([8, 99, 0], {
      width: 3,
      height: 1,
      timeStep: 0.25,
      diffusivity: 1,
      validity: [1, 0, 1]
    })
  ).toEqual([8, 99, 0]);
  expect(
    stepExplicit([9, 9, 9, 9, 0, 9, 9, 9, 9], {
      width: 3,
      height: 3,
      timeStep: 0.25,
      diffusivity: 1,
      dirichletValue: 2
    })
  ).toEqual(Array(9).fill(2));
});

it('matches the hand-solved stiff two-cell backward-Euler system', () => {
  const expected = stepBackwardEuler([8, 0], {width: 2, height: 1, timeStep: 2, diffusivity: 1});
  expect(expected[0]).toBeCloseTo(4.8, 12);
  expect(expected[1]).toBeCloseTo(3.2, 12);
  expect(getRasterMass(expected)).toBeCloseTo(8, 12);
});

it('gives the two-cell Neumann cosine mode one fifth of its amplitude per backward-Euler step', () => {
  const options = {
    width: 2,
    height: 1,
    columnMode: 1,
    rowMode: 0,
    mean: 4,
    amplitude: Math.SQRT2,
    timeStep: 2,
    cellSize: 1,
    diffusivity: 1
  };
  const initial = getNeumannCosineRaster({...options, stepCount: 0});
  expect(initial[0]).toBeCloseTo(5, 12);
  expect(initial[1]).toBeCloseTo(3, 12);
  // The difference vector [1, -1] has eigenvalue 2 under the two-cell no-flux Laplacian.
  const exact = getNeumannCosineRaster({...options, stepCount: 2});
  const dense = stepBackwardEuler(stepBackwardEuler(initial, options), options);
  expect(exact[0]).toBeCloseTo(4 + 1 / 25, 12);
  expect(exact[1]).toBeCloseTo(4 - 1 / 25, 12);
  expect(dense[0]).toBeCloseTo(exact[0], 12);
  expect(dense[1]).toBeCloseTo(exact[1], 12);
});

it('solves disconnected backward-Euler blocks with both masked state and zero diffusivity', () => {
  const expected = stepBackwardEuler([14, 0, 99, 5, 6, 0], {
    width: 6,
    height: 1,
    timeStep: 1,
    diffusivity: [3, 1, 999, 0, 2, 2],
    validity: [1, 1, 0, 1, 1, 1]
  });
  // The open pairs preserve their means and divide their differences by 1 + 2 * faceWeight.
  for (const [index, value] of [8.75, 5.25, 99, 5, 3.6, 2.4].entries()) {
    expect(expected[index]).toBeCloseTo(value, 12);
  }
});

it('checks Neumann mass and Gaussian variance growth against the heat equation', () => {
  const width = 49;
  const initialVariance = 9;
  const timeStep = 0.2;
  const stepCount = 20;
  const initial = getGaussianRaster(width, initialVariance);
  const result = stepExplicit(initial, {width, height: width, timeStep, diffusivity: 1}, stepCount);
  expect(getRasterMass(result)).toBeCloseTo(1, 7);
  expect(getRasterHorizontalVariance(result, width)).toBeCloseTo(
    getAnalyticDiffusionVariance(initialVariance, 1, timeStep * stepCount),
    4
  );
});
