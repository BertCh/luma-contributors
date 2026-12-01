// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {
  GPUSplatRayGrid,
  GPUSplatSolarExposure,
  getGPUSplatSolarExposureParameterValues,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS,
  GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH,
  validateSplatRayGridQueryCompatibility,
  type GPUSplatSolarExposureProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule, stripWGSLComments} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getParsedKernelSources
} from '../utils/gpu-contributor-test-utils';

function makeSolar(targetCount = 3, directionCount = 2, sceneRows = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    scene: {
      positions: view('positions', 'float32x3', sceneRows),
      scales: view('scales', 'float32x3', sceneRows),
      rotations: view('rotations', 'float32x4', sceneRows),
      opacities: view('opacities', 'float32', sceneRows)
    },
    rayGrid: {
      dimensions: [2, 2, 2] as [number, number, number],
      rowCount: sceneRows,
      parameters: view('grid-settings', 'float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
      cellOffsets: view('offsets', 'uint32', 9),
      sceneRows: view('pairs', 'uint32', 8),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required-count', 'uint32', 1),
        overflow: view('grid-overflow', 'uint32', 1),
        invalidCount: view('grid-invalid-count', 'uint32', 1)
      }
    },
    targets: view('targets', 'float32x3', targetCount),
    normals: view('normals', 'float32x3', targetCount),
    sunDirections: view('sun-directions', 'float32x4', directionCount),
    directionCount,
    parameters: view('solar-settings', 'float32', GPU_SPLAT_SOLAR_EXPOSURE_PARAMETER_LENGTH),
    maximumRayCells: 12,
    maximumCellSplats: 8,
    output: {
      exposures: view('exposures', 'float32', targetCount),
      unobstructedExposures: view('unobstructed', 'float32', targetCount),
      sunlitWeights: view('sunlit-weights', 'float32', targetCount),
      validity: view('validity', 'uint32', targetCount),
      targetStatus: view('target-status', 'uint32', targetCount),
      status: {
        candidateOverflow: view('candidate-overflow', 'uint32', 1),
        invalidCount: view('invalid-count', 'uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('packs four replay parameters and enforces numerical bounds', () => {
  expect(
    Array.from(
      getGPUSplatSolarExposureParameterValues({
        startOffset: 0.25,
        maximumDistance: 8,
        minimumAlpha: 0.125,
        sunlitThreshold: 0.75
      })
    )
  ).toEqual([0.25, 8, 0.125, 0.75]);
  for (const [name, value] of [
    ['startOffset', -1],
    ['maximumDistance', 0],
    ['minimumAlpha', NaN],
    ['sunlitThreshold', 1.01]
  ] as const) {
    expect(() => getGPUSplatSolarExposureParameterValues({[name]: value})).toThrow(
      new RegExp(`^gpu-splat-solar-exposure ${name} must be`)
    );
  }
  const {props} = makeSolar();
  const maximumFloat32 = Math.fround(3.4028234663852886e38);
  for (const settings of [
    {startOffset: 1, maximumDistance: 2 ** -25},
    {startOffset: maximumFloat32, maximumDistance: maximumFloat32}
  ]) {
    const diagnostic =
      /^gpu-splat-solar-exposure startOffset \+ maximumDistance must be finite and greater than startOffset in float32/;
    expect(() => getGPUSplatSolarExposureParameterValues(settings)).toThrow(diagnostic);
    expect(() => new GPUSplatSolarExposure({...props, parameters: undefined, ...settings})).toThrow(
      diagnostic
    );
  }
});

it('rejects one above each solar and ray walk capacity', () => {
  const {props} = makeSolar();
  for (const [name, limit] of [
    ['maximumRayCells', GPU_SPLAT_MAXIMUM_RAY_CELLS],
    ['maximumCellSplats', GPU_SPLAT_MAXIMUM_CELL_SPLATS]
  ] as const) {
    expect(() => new GPUSplatSolarExposure({...props, [name]: limit})).not.toThrow();
    expect(() => new GPUSplatSolarExposure({...props, [name]: limit + 1})).toThrow(
      `gpu-splat-solar-exposure ${name} must be an integer in [1, ${limit}]`
    );
  }
  const maximumDirections = GPU_SPLAT_SOLAR_EXPOSURE_MAXIMUM_DIRECTIONS;
  expect(() => new GPUSplatSolarExposure(makeSolar(1, maximumDirections).props)).not.toThrow();
  expect(() => new GPUSplatSolarExposure(makeSolar(1, maximumDirections + 1).props)).toThrow(
    `gpu-splat-solar-exposure directionCount must be an integer in [0, ${maximumDirections}]`
  );
  expect(
    () => new GPUSplatSolarExposure(makeSolar(GPU_SPLAT_MAXIMUM_RAY_COUNT + 1, 1).props)
  ).toThrow(
    `gpu-splat-solar-exposure targets.length * directionCount must be an integer in [0, ${GPU_SPLAT_MAXIMUM_RAY_COUNT}]`
  );
});

it('matches the public query preflight on a real one-cell, one-pair ray grid', () => {
  for (const rowCount of [GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1, GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS]) {
    const {graph, props, view} = makeSolar(1, 1, rowCount);
    const mask = new Uint32Array(rowCount);
    mask[0] = 1;
    const buffer = createInputBuffer(graph.device, mask);
    try {
      const handle = graph.importBuffer(
        {id: 'one-kept-row', byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const scene = {
        ...props.scene,
        mask: graph.createDataView(handle, {format: 'uint32', length: rowCount})
      };
      const grid = new GPUSplatRayGrid({
        scene,
        dimensions: [1, 1, 1],
        parameters: props.rayGrid.parameters,
        output: {
          cellOffsets: view('one-cell-offsets', 'uint32', 2),
          sceneRows: view('one-pair', 'uint32', 1),
          status: {
            ...props.rayGrid.status,
            candidateOverflow: view('grid-candidate-loss', 'uint32', 1)
          }
        }
      });
      graph.add(grid);
      const preflight = () => validateSplatRayGridQueryCompatibility(grid.port.rowCount);
      const query = () => new GPUSplatSolarExposure({...props, scene, rayGrid: grid.port});
      if (rowCount > GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS) {
        expect(preflight).toThrow(
          /scene row count for ray queries must be an integer in \[0, 2097152\]/
        );
        expect(query).toThrow(/scene row count must be an integer in \[0, 2097152\]/);
      } else {
        expect(preflight).not.toThrow();
        expect(query).not.toThrow();
      }
    } finally {
      buffer.destroy();
      graph.device.destroy();
    }
  }
});

it('checks formats, row counts and buffer identities before graph declaration', () => {
  const {graph, props, view} = makeSolar();
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        sunDirections: view('wrong-format', 'float32x3', 2)
      } as unknown as GPUSplatSolarExposureProps)
  ).toThrow(/^gpu-splat-solar-exposure sunDirections.*float32x4/);
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        directionCount: 3
      })
  ).toThrow(/^gpu-splat-solar-exposure sunDirections must have 3 rows/);
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        normals: view('short-normals', 'float32x3', 2)
      })
  ).toThrow(/^gpu-splat-solar-exposure normals must have 3 rows/);
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        parameters: view('short-parameters', 'float32', 3)
      })
  ).toThrow(/^gpu-splat-solar-exposure parameters must have 4 rows/);
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        output: {...props.output, validity: view('short-validity', 'uint32', 2)}
      })
  ).toThrow(/^gpu-splat-solar-exposure output.validity must have 3 rows/);

  const shared = graph.createDataView(props.targets.buffer, {format: 'float32', length: 3});
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        output: {...props.output, exposures: shared}
      })
  ).toThrow(
    /^gpu-splat-solar-exposure outputs must not share buffers with inputs.*exposures.*targets/
  );
  expect(
    () =>
      new GPUSplatSolarExposure({
        ...props,
        output: {...props.output, sunlitWeights: props.output.exposures}
      })
  ).toThrow(
    /^gpu-splat-solar-exposure output.sunlitWeights must not share a buffer with output.exposures/
  );
});

it('validates supplied grid loss evidence before selecting status fields', () => {
  const {props, view} = makeSolar();
  for (const name of ['candidateOverflow', 'unresolvedCount', 'complete'] as const) {
    const status = {...props.rayGrid.status, [name]: view(`wide-${name}`, 'uint32', 2)};
    expect(
      () => new GPUSplatSolarExposure({...props, rayGrid: {...props.rayGrid, status}})
    ).toThrow(`gpu-splat-solar-exposure rayGrid.status.${name} must have 1 rows`);
  }

  const prototype = {
    get approximation() {
      return props.rayGrid.status.overflow;
    }
  };
  const status = Object.assign(Object.create(prototype), props.rayGrid.status);
  expect(() => new GPUSplatSolarExposure({...props, rayGrid: {...props.rayGrid, status}})).toThrow(
    'gpu-splat-solar-exposure rayGrid.status.approximation is unsupported'
  );
});

it('uses output.status for scalars and rejects hidden unsupported writable status fields', () => {
  const {props, view} = makeSolar();
  const {output} = props;
  const hidden = view('unwritten-complete', 'uint32', 1);
  const inherited = Object.assign(Object.create({complete: hidden}), output.status);
  const nonenumerable = Object.defineProperty({...output.status}, 'overflow', {value: hidden});
  for (const [name, status] of [
    ['complete', inherited],
    ['overflow', nonenumerable]
  ] as const) {
    expect(() => new GPUSplatSolarExposure({...props, output: {...output, status}})).toThrow(
      `gpu-splat-solar-exposure output.status.${name} is unsupported`
    );
  }
  expect(output.status.candidateOverflow.length).toBe(1);
  expect(output.targetStatus.length).toBe(props.targets.length);
});

it('checks ownership and format for inactive inputs without requiring storage usage', () => {
  const {graph, props} = makeSolar(3, 0);
  const foreign = makeSolar(3, 0);
  try {
    const placeholder = graph.createTransientBuffer({
      id: 'unused-schedule-and-normals',
      byteLength: 36,
      usage: Buffer.COPY_DST
    });
    const sunDirections = graph.createDataView(placeholder, {format: 'float32x4', length: 0});
    const normals = graph.createDataView(placeholder, {format: 'float32x3', length: 3});
    const inputs = {...props, sunDirections, normals, incidence: 'none'} as const;
    expect(() => new GPUSplatSolarExposure(inputs).getCommandNodes(graph)).not.toThrow();
    expect(() =>
      new GPUSplatSolarExposure({
        ...inputs,
        sunDirections: foreign.props.sunDirections
      }).getCommandNodes(graph)
    ).toThrow(/views must belong to the target graph/);
    expect(() =>
      new GPUSplatSolarExposure({...inputs, normals: foreign.props.normals}).getCommandNodes(graph)
    ).toThrow(/views must belong to the target graph/);
    expect(
      () =>
        new GPUSplatSolarExposure({
          ...inputs,
          sunDirections: normals as unknown as typeof sunDirections
        })
    ).toThrow(/sunDirections must be packed.*float32x4/);
  } finally {
    foreign.graph.device.destroy();
    graph.device.destroy();
  }
});

it('uses identical ray and reduction shaders for staged and supplied settings', () => {
  const shaderSources = [
    {
      settings: {startOffset: 0.25, maximumDistance: 2, sunlitThreshold: 0.5},
      useParameterView: false
    },
    {
      settings: {startOffset: 1.5, maximumDistance: 3, sunlitThreshold: 0.8},
      useParameterView: false
    },
    {settings: {}, useParameterView: true}
  ].map(({settings, useParameterView}) => {
    const {graph, props} = makeSolar();
    const contributor = new GPUSplatSolarExposure({
      ...props,
      ...settings,
      parameters: useParameterView ? props.parameters : undefined
    });
    const sources = getParsedKernelSources(contributor.getCommandNodes(graph));
    return ['ray-walk', 'reduce-directions'].map(suffix =>
      sources.get(`gpu-splat-solar-exposure-${suffix}`)
    );
  });
  expect(shaderSources[0][0]).toContain('readParameters(0u)');
  expect(shaderSources[0][1]).toContain('readParameters(3u)');
  expect(shaderSources[1]).toEqual(shaderSources[0]);
  expect(shaderSources[2]).toEqual(shaderSources[0]);
});

it.each([
  {directionCount: 2, useNormals: true},
  {directionCount: 0, useNormals: false}
])('declares each WGSL function once with $directionCount directions', ({
  directionCount,
  useNormals
}) => {
  const {graph, props} = makeSolar(3, directionCount);
  const contributor = new GPUSplatSolarExposure({
    ...props,
    normals: useNormals ? props.normals : undefined,
    parameters: useNormals ? props.parameters : undefined
  });
  const shaders = getGPUCommandNodeKernelSources(contributor.getCommandNodes(graph));
  for (const suffix of ['ray-walk', 'reduce-directions']) {
    const shader = shaders.find(({id}) => id === `gpu-splat-solar-exposure-${suffix}`);
    expect(shader?.source, suffix).toContain('fn getAdditionRoundingError(');
    if (suffix === 'reduce-directions') expect(shader?.source).toContain('fn addSolarTerm(');
  }
  for (const {id, source} of shaders) {
    const names = new Set<string>();
    for (const [, name] of stripWGSLComments(source).matchAll(/\bfn\s+([A-Za-z_]\w*)\s*\(/g)) {
      expect(names.has(name), `${id} redeclares ${name}`).toBe(false);
      names.add(name);
    }
  }
});

it('snapshots the graph shape and emits bounded WGSL for pair rays and ordered sums', () => {
  const {graph, props, view} = makeSolar();
  const contributor = new GPUSplatSolarExposure(props);
  props.directionCount = 37;
  props.maximumCellSplats = 96;
  props.rayGrid.dimensions[0] = 37;
  props.rayGrid.status.invalidCount = view('new-grid-invalid-count', 'uint32', 1);
  props.output.exposures = view('new-exposures', 'float32', 1);
  props.output.status.invalidCount = view('new-invalid-count', 'uint32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('gpu-splat-solar-exposure-ray-walk')).toContain('candidate < 8u');
  expect(sources.get('gpu-splat-solar-exposure-ray-walk')).toContain('vec3i(2, 2, 2)');
  expect(sources.get('gpu-splat-solar-exposure-reduce-directions')).toContain(
    'directionIndex < 2u'
  );
  expect(sources.get('gpu-splat-solar-exposure-reduce-directions')).toContain('readParameters(3u)');
  expect(sources.has('gpu-splat-solar-exposure-publish-invalid-count')).toBe(true);
  for (const {id: identifier, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), identifier).toEqual([]);
  }
});

it('publishes summaries when there are zero targets', () => {
  const {graph, props} = makeSolar(0);
  const contributor = new GPUSplatSolarExposure(props);
  const nodes = contributor.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(sources.has('gpu-splat-solar-exposure-grid-loss')).toBe(true);
  expect(sources.has('gpu-splat-solar-exposure-publish-invalid-count')).toBe(true);
  expect(sources.has('gpu-splat-solar-exposure-ray-walk')).toBe(false);
});

it('publishes target diagnostics for zero directions without binding the schedule or walking the scene', () => {
  const {graph, props} = makeSolar(3, 0);
  const contributor = new GPUSplatSolarExposure(props);
  const nodes = contributor.getCommandNodes(graph);
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get('gpu-splat-solar-exposure-ray-walk');
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  expect(walk).toContain('sampleWeight = 0.0');
  expect(walk).not.toContain('readSunDirections');
  expect(walk).not.toContain('candidate <');
  expect(sources.has('gpu-splat-solar-exposure-reduce-directions')).toBe(true);
  expect(sources.has('gpu-splat-solar-exposure-publish-invalid-count')).toBe(true);
  for (const {id: identifier, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), identifier).toEqual([]);
  }
});
