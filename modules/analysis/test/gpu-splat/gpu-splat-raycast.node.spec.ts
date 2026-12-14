// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {Buffer} from '@luma.gl/core';
import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/api';
import {
  GPUSplatRaycast,
  getGPUSplatRaycastParameterValues,
  GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY,
  GPU_SPLAT_RAYCAST_PARAMETER_LENGTH,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_MAXIMUM_CELL_RESPONSES,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  type GPUSplatRaycastProps
} from '@luma-contributors/analysis/splat-analysis';
import {auditWGSLModule} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {createNullWebGPUDevice, getParsedKernelSources} from '../utils/gpu-contributor-test-utils';

function makeRaycast(rayCount = 3, rowCount = 2, pairCount = 8) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x2' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    scene: {
      positions: view('positions', 'float32x3', rowCount),
      scales: view('scales', 'float32x3', rowCount),
      rotations: view('rotations', 'float32x4', rowCount),
      opacities: view('opacity', 'float32', rowCount),
      mask: view('mask', 'uint32', rowCount)
    },
    rayGrid: {
      dimensions: [2, 2, 2] as [number, number, number],
      rowCount,
      parameters: view('grid-parameters', 'float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
      cellOffsets: view('offsets', 'uint32', 9),
      sceneRows: view('pairs', 'uint32', pairCount),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required', 'uint32', 1),
        overflow: view('grid-overflow', 'uint32', 1),
        candidateOverflow: view('grid-loss', 'uint32', 1),
        complete: view('grid-complete', 'uint32', 1)
      }
    },
    origins: view('origins', 'float32x3', rayCount),
    directions: view('directions', 'float32x3', rayCount),
    parameters: view('parameters', 'float32', GPU_SPLAT_RAYCAST_PARAMETER_LENGTH),
    maximumRayCells: 6,
    maximumCellSplats: 8,
    maximumCellResponses: 4,
    output: {
      transmittances: view('transmittance', 'float32', rayCount),
      opacities: view('opacity-out', 'float32', rayCount),
      hitDistances: view('distances', 'float32', rayCount),
      hitRows: view('rows', 'uint32', rayCount),
      hitNormals: view('normals', 'float32x3', rayCount),
      hitPositions: view('hit-positions', 'float32x3', rayCount),
      densityIntegrals: view('density', 'float32', rayCount),
      rowStatus: view('status', 'uint32', rayCount),
      status: {candidateOverflow: view('ray-overflow', 'uint32', 1)}
    }
  };
  return {graph, view, props};
}

it('constructs at the bounded capacities and refuses one above each', () => {
  const {props} = makeRaycast();
  for (const [name, limit] of [
    ['maximumRayCells', GPU_SPLAT_MAXIMUM_RAY_CELLS],
    ['maximumCellSplats', GPU_SPLAT_MAXIMUM_CELL_SPLATS],
    ['maximumCellResponses', GPU_SPLAT_MAXIMUM_CELL_RESPONSES]
  ] as const) {
    expect(() => new GPUSplatRaycast({...props, [name]: limit})).not.toThrow();
    expect(() => new GPUSplatRaycast({...props, [name]: limit + 1})).toThrow(
      `gpu-splat-raycast ${name} must be an integer in [1, ${limit}]`
    );
  }
  expect(() => new GPUSplatRaycast(makeRaycast(GPU_SPLAT_MAXIMUM_RAY_COUNT + 1).props)).toThrow(
    `gpu-splat-raycast ray count must be an integer in [0, ${GPU_SPLAT_MAXIMUM_RAY_COUNT}]`
  );
  expect(
    () => new GPUSplatRaycast(makeRaycast(3, GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1).props)
  ).toThrow(
    `gpu-splat-raycast scene row count must be an integer in [0, ${GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS}]`
  );
});

it('validates packed formats, lengths, aliasing, ray form and a nonempty output map', () => {
  const {props, view} = makeRaycast();
  expect(
    () =>
      new GPUSplatRaycast({
        ...props,
        directions: view('wrong', 'uint32', 3)
      } as unknown as GPUSplatRaycastProps)
  ).toThrow(/^gpu-splat-raycast directions.*float32x3/);
  expect(() => new GPUSplatRaycast({...props, segments: view('short', 'float32x2', 2)})).toThrow(
    /^gpu-splat-raycast segments must have 3 rows/
  );
  expect(
    () => new GPUSplatRaycast({...props, output: {rowStatus: view('short-out', 'uint32', 2)}})
  ).toThrow(/^gpu-splat-raycast output.rowStatus must have 3 rows/);
  expect(() => new GPUSplatRaycast({...props, output: {hitPositions: props.origins}})).toThrow(
    /^gpu-splat-raycast outputs must not share buffers with inputs/
  );
  expect(
    () =>
      new GPUSplatRaycast({
        ...props,
        output: {
          hitNormals: props.output.hitNormals,
          hitPositions: props.output.hitNormals
        }
      })
  ).toThrow(
    /^gpu-splat-raycast output.hitNormals must not share a buffer with output.hitPositions/
  );
  expect(() => new GPUSplatRaycast({...props, output: {}})).toThrow(
    /^gpu-splat-raycast output must include at least one/
  );
});

it('requires direction information and keeps the two ray forms exclusive', () => {
  const {props, view} = makeRaycast();
  const {directions, ...base} = props;
  const targets = view('targets', 'float32x3', props.origins.length);
  const segments = view('segments', 'float32x2', props.origins.length);
  expect(() => {
    // @ts-expect-error Omitting rayForm selects the form that requires directions.
    new GPUSplatRaycast(base);
  }).toThrow(/^gpu-splat-raycast directions must be given/);
  expect(() => {
    // @ts-expect-error The endpoint form requires targets.
    new GPUSplatRaycast({...base, rayForm: 'segment-endpoints'});
  }).toThrow(/^gpu-splat-raycast targets must be given/);
  expect(() => {
    // @ts-expect-error The endpoint form forbids directions.
    new GPUSplatRaycast({...base, rayForm: 'segment-endpoints', targets, directions});
  }).toThrow(/^gpu-splat-raycast directions and segments are only supported/);
  expect(() => {
    // @ts-expect-error The endpoint form forbids distance segments.
    new GPUSplatRaycast({...base, rayForm: 'segment-endpoints', targets, segments});
  }).toThrow(/^gpu-splat-raycast directions and segments are only supported/);
  expect(() => {
    // @ts-expect-error The default form forbids targets.
    new GPUSplatRaycast({...props, targets});
  }).toThrow(/^gpu-splat-raycast targets is only supported/);
  expect(() => new GPUSplatRaycast({...base, rayForm: 'segment-endpoints', targets})).not.toThrow();
});

it('packs finite settings and rejects out-of-range or reversed values', () => {
  expect(
    Array.from(
      getGPUSplatRaycastParameterValues({
        minimumAlpha: 0.25,
        minimumOpacity: 0.5,
        firstSurfaceOpacity: 0.75,
        tMin: -1,
        tMax: 8
      })
    )
  ).toEqual([0.25, 0.5, 0.75, -1, 8]);
  expect(() => getGPUSplatRaycastParameterValues({minimumOpacity: 1.01})).toThrow(
    /^gpu-splat-raycast minimumOpacity must be in \[0, 1\]/
  );
  expect(() => getGPUSplatRaycastParameterValues({tMin: 3, tMax: 2})).toThrow(
    /^gpu-splat-raycast tMin must be at most tMax/
  );
  expect(() => getGPUSplatRaycastParameterValues({tMax: Infinity})).toThrow(
    /^gpu-splat-raycast tMax must be a finite/
  );
});

it.each([
  'converged',
  'iterationLimitReached',
  'approximation'
])('rejects inherited unsupported grid status %s before snapshotting', name => {
  const {props, view} = makeRaycast();
  const unsupported = view('unsupported-grid-status', 'uint32', 1);
  const status = Object.setPrototypeOf(
    {...props.rayGrid.status},
    Object.defineProperty({}, name, {get: () => unsupported})
  );
  expect(() => new GPUSplatRaycast({...props, rayGrid: {...props.rayGrid, status}})).toThrow(
    `gpu-splat-raycast rayGrid.status.${name} is unsupported`
  );
});

it('keeps an inherited diagnostic in grid input alias checks', () => {
  const {props} = makeRaycast();
  const diagnostic = props.output.status.candidateOverflow;
  const status = Object.setPrototypeOf(
    {...props.rayGrid.status},
    Object.defineProperty({}, 'maskedCount', {get: () => diagnostic})
  );
  expect(() => new GPUSplatRaycast({...props, rayGrid: {...props.rayGrid, status}})).toThrow(
    /outputs must not share buffers with inputs.*rayGrid\.status\.maskedCount/
  );
});

it.each([
  'candidateOverflow',
  'unresolvedCount',
  'complete',
  'invalidCount'
] as const)('rejects a supplied grid %s with the wrong scalar shape', name => {
  const {props, view} = makeRaycast();
  const construct = (statusView: ReturnType<typeof view<'uint32' | 'float32'>>) =>
    new GPUSplatRaycast({
      ...props,
      rayGrid: {
        ...props.rayGrid,
        status: {...props.rayGrid.status, [name]: statusView}
      }
    });
  expect(() => construct(view('float-status', 'float32', 1))).toThrow(
    new RegExp(`^gpu-splat-raycast rayGrid\\.status\\.${name}.*uint32`)
  );
  expect(() => construct(view('long-status', 'uint32', 2))).toThrow(
    `gpu-splat-raycast rayGrid.status.${name} must have 1 rows`
  );
});

it('snapshots nested views and emits valid bounded ordered WGSL and exact estimates', () => {
  const {graph, props, view} = makeRaycast();
  const contributor = new GPUSplatRaycast(props);
  props.maximumRayCells = 4;
  props.maximumCellSplats = 3;
  props.maximumCellResponses = 2;
  props.rayGrid.dimensions[0] = 1;
  props.rayGrid.status.overflow = props.rayGrid.status.count;
  props.scene.positions = view('new-positions', 'float32x3', 0);
  props.output.hitRows = view('wrong-row-count', 'uint32', 0);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  expect(nodes).toHaveLength(6);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get('gpu-splat-raycast-ray-walk')).toContain('array<vec4f, 4>');
  expect(sources.get('gpu-splat-raycast-ray-walk')).toContain('candidate < 8u');
  expect(sources.get('gpu-splat-raycast-ray-walk')).toContain('vec3i(2, 2, 2)');
  expect(sources.get('gpu-splat-raycast-pack-grid')).toContain(
    'gridCompleteIn[gridCompleteInOffset] == 0u'
  );
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('writes a single scalar or vector destination directly in the walk, including padded views', () => {
  for (const name of ['hitPositions', 'hitRows', 'transmittances'] as const) {
    const {graph, props, view} = makeRaycast();
    const backing = view('padded-result', 'uint32', 16);
    const destination = graph.createDataView(backing.buffer, {
      format: props.output[name].format,
      length: 3,
      byteOffset: 4
    });
    const contributor = new GPUSplatRaycast({...props, output: {[name]: destination}});
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(4);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    const walk = nodes.find(node => node.id.endsWith('-ray-walk'));
    expect(
      walk?.resources?.some(resource => 'buffer' in resource && resource.buffer === destination)
    ).toBe(true);
    const sources = getParsedKernelSources(nodes);
    expect(sources.has('gpu-splat-raycast-publish-0')).toBe(false);
    for (const {id, source, constants} of sources.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  }
});

it('rejects output aliases imported through separate wrappers over one native handle', () => {
  const {graph, props} = makeRaycast();
  const descriptor = {byteLength: 12, usage: Buffer.STORAGE};
  const first = graph.device.createBuffer(descriptor);
  const second = graph.device.createBuffer(descriptor);
  const handle = {};
  try {
    Object.defineProperty(first, 'handle', {value: handle});
    Object.defineProperty(second, 'handle', {value: handle});
    const output = (id: string, buffer: Buffer) =>
      graph.createDataView(graph.importBuffer({id, ...descriptor}, buffer), {
        format: 'uint32',
        length: 3
      });
    expect(
      () =>
        new GPUSplatRaycast({
          ...props,
          output: {hitRows: output('first', first), rowStatus: output('second', second)}
        })
    ).toThrow(/must not share a buffer with output/);
  } finally {
    second.destroy();
    first.destroy();
  }
});

it('chooses unordered, no-scene and zero-ray routes with exact node counts', () => {
  const unordered = makeRaycast();
  const contributor = new GPUSplatRaycast({
    ...unordered.props,
    output: {
      transmittances: unordered.props.output.transmittances
    }
  });
  const unorderedNodes = contributor.getCommandNodes(unordered.graph);
  expect(unorderedNodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const source = getParsedKernelSources(unorderedNodes).get('gpu-splat-raycast-ray-walk');
  expect(source).not.toContain('sortedRows');
  expect(source).not.toContain('getRayDensity(');

  const empty = makeRaycast(2, 0, 0);
  const emptyContributor = new GPUSplatRaycast(empty.props);
  const emptyNodes = emptyContributor.getCommandNodes(empty.graph);
  expect(emptyNodes).toHaveLength(emptyContributor.estimatedCommandNodeCount);
  expect(getParsedKernelSources(emptyNodes).has('gpu-splat-raycast-pack-scene')).toBe(false);

  const noRays = makeRaycast(0);
  const noRaysContributor = new GPUSplatRaycast(noRays.props);
  const noRaysNodes = noRaysContributor.getCommandNodes(noRays.graph);
  expect(noRaysNodes).toHaveLength(1);
  expect(noRaysNodes).toHaveLength(noRaysContributor.estimatedCommandNodeCount);
});

it('shares one walk shader for owned and external settings', () => {
  const build = (settings: Pick<GPUSplatRaycastProps, 'parameters' | 'minimumAlpha'>) => {
    const {props, graph} = makeRaycast();
    const cast = new GPUSplatRaycast({...props, ...settings});
    const nodes = cast.getCommandNodes(graph);
    expect(nodes).toHaveLength(cast.estimatedCommandNodeCount);
    return {
      count: nodes.length,
      shader: getParsedKernelSources(nodes).get('gpu-splat-raycast-ray-walk')
    };
  };
  const lower = build({parameters: undefined, minimumAlpha: 0.1});
  const upper = build({parameters: undefined, minimumAlpha: 0.2});
  const external = build({});
  expect(lower.count).toBe(external.count + 1);
  expect(upper.count).toBe(lower.count);
  expect(lower.shader).toContain('let minimumAlpha = readParameters(0u)');
  expect(lower.shader).toBe(upper.shader);
  expect(lower.shader).toBe(external.shader);
  expect(getGPUSplatRaycastParameterValues()[2]).toBe(GPU_SPLAT_DEFAULT_FIRST_SURFACE_OPACITY);
});

it('validates the new scalar status map on the original object', () => {
  const {props, view} = makeRaycast();
  const candidateOverflow = view('aggregate-only', 'uint32', 1);
  const withStatus = (status: NonNullable<GPUSplatRaycastProps['output']['status']>) =>
    new GPUSplatRaycast({...props, output: {status}});
  expect(() => withStatus({candidateOverflow})).not.toThrow();
  const oldShape = {...props, candidateOverflow};
  expect(() => new GPUSplatRaycast(oldShape)).toThrow('use output.status.candidateOverflow');
  const unsupported = Object.setPrototypeOf(
    {candidateOverflow},
    Object.defineProperty({}, 'complete', {
      get: () => {
        throw new Error('accessed unsupported getter');
      }
    })
  );
  expect(() => withStatus(unsupported)).toThrow('output.status.complete is unsupported');
  expect(() =>
    withStatus(Object.defineProperty({candidateOverflow}, 'overflow', {value: undefined}))
  ).toThrow('output.status.overflow is unsupported');
});

it('checks inactive view ownership and format without requiring storage binding range', () => {
  const {graph, props, view} = makeRaycast(0);
  const oversized = view(
    'oversized-inactive-pairs',
    'uint32',
    graph.device.limits.maxStorageBufferBindingSize / 4 + 1
  );
  expect(() =>
    new GPUSplatRaycast({
      ...props,
      rayGrid: {...props.rayGrid, sceneRows: oversized}
    }).getCommandNodes(graph)
  ).not.toThrow();
  const foreign = makeRaycast(0);
  expect(() =>
    new GPUSplatRaycast({
      ...props,
      rayGrid: {...props.rayGrid, sceneRows: foreign.props.rayGrid.sceneRows}
    }).getCommandNodes(graph)
  ).toThrow('views must belong to the target graph');
  expect(
    () =>
      new GPUSplatRaycast({
        ...props,
        rayGrid: {...props.rayGrid, sceneRows: view('wrong-inactive-pairs', 'float32', 1)}
      } as unknown as GPUSplatRaycastProps)
  ).toThrow(/sceneRows.*uint32/);
});
