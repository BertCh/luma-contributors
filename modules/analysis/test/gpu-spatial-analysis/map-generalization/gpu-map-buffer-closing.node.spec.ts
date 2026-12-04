// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it, vi} from 'vitest';
import {
  GPUMapBufferClosing,
  type GPUMapBufferClosingOutput,
  type GPUMapBufferClosingProps
} from '../../../src/gpu-spatial-analysis/map-generalization/gpu-map-buffer-closing';
import {getGPUMapBufferClosingParameterValues} from '../../../src/gpu-spatial-analysis/map-generalization/map-buffer-closing-parameters';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {
  findUndeclaredCalls,
  stripWGSLComments,
  WGSL_RESERVED_WORDS
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  DETACHED_CLOSING_FEATURES,
  MAP_BUFFER_CLOSING_FIXTURES,
  referencePlanarClosing
} from './map-buffer-closing-reference';

function makeProps(maximum = false) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  let nextView = 0;
  const view = <Format extends 'float32' | 'float32x2' | 'uint32'>(
    format: Format,
    length: number
  ) => createTransientView(graph, `closing-view-${nextView++}`, format, length);
  const scalar = () => view('uint32', 1);
  const geometry = (vertices: number, features: number, polygons: number, rings: number) => ({
    kind: 'polygons' as const,
    positions: view('float32x2', vertices),
    featureOffsets: view('uint32', features + 1),
    polygonOffsets: view('uint32', polygons + 1),
    ringOffsets: view('uint32', rings + 1)
  });
  const sourceFeatures = maximum ? 32 : 2;
  const rings = maximum ? 64 : 8;
  const vertices = maximum ? 1024 : 128;
  const intersections = maximum ? 16384 : 256;
  const nodedSegments = maximum ? 16384 : 512;
  const props: GPUMapBufferClosingProps = {
    geometry: geometry(
      maximum ? vertices : 8,
      sourceFeatures,
      maximum ? rings : 2,
      maximum ? rings : 2
    ),
    parameters: view('float32', 1),
    vertexTolerance: 2 ** -16,
    capacity: {
      expansion: {vertices, rings, intersections, nodedSegments},
      contraction: {intersections, nodedSegments}
    },
    output: {
      geometry: geometry(vertices, rings, rings, rings),
      membership: {
        leftRows: view('uint32', rings * sourceFeatures),
        rightRows: view('uint32', rings * sourceFeatures),
        status: {
          count: scalar(),
          requiredCount: scalar(),
          overflow: scalar(),
          candidateOverflow: scalar(),
          unresolvedCount: scalar(),
          complete: scalar()
        }
      },
      status: {
        count: scalar(),
        ringCount: scalar(),
        requiredRingCount: scalar(),
        overflow: scalar(),
        candidateOverflow: scalar(),
        unresolvedCount: scalar(),
        approximation: scalar(),
        complete: scalar()
      }
    }
  };
  return {graph, props, view};
}

it.each(MAP_BUFFER_CLOSING_FIXTURES)('checks the planar oracle on $name', fixture => {
  const reference = referencePlanarClosing(fixture.features, 1);
  expect(reference.area).toBeGreaterThanOrEqual(fixture.area[0]);
  expect(reference.area).toBeLessThanOrEqual(fixture.area[1]);
  for (const {point} of fixture.components) expect(reference.contains(...point)).toBe(true);
  for (const point of fixture.outside) expect(reference.contains(...point)).toBe(false);
});

it('finds closed area at the origin between the three tiny source footprints', () => {
  const reference = referencePlanarClosing(DETACHED_CLOSING_FEATURES, 1);
  expect(reference.contains(0, 0)).toBe(true);
  for (let index = 0; index < 3; index++) {
    const angle = ((2 * index + 1) * Math.PI) / 3;
    expect(reference.contains(0.55 * Math.cos(angle), 0.55 * Math.sin(angle))).toBe(false);
  }
});

it('packs a single positive native radius and refuses nonfinite and out-of-range values', () => {
  expect(getGPUMapBufferClosingParameterValues({radius: 0.5})).toEqual(Float32Array.of(0.5));
  for (const radius of [0, -1, 2 ** -21, 2 ** 25, NaN, Infinity]) {
    expect(() => getGPUMapBufferClosingParameterValues({radius})).toThrow(
      /^map-buffer-closing radius must be/
    );
  }
});

it('names missing ports, stage capacities and status maps', () => {
  const {props} = makeProps();
  const {capacity, output} = props;
  const {membership} = output;
  for (const [patch, message] of [
    [{geometry: undefined!}, 'geometry must be a packed polygon port'],
    [{capacity: undefined!}, 'capacity must supply expansion and contraction'],
    [{capacity: {...capacity, expansion: undefined!}}, 'capacity.expansion must supply overlay'],
    [
      {capacity: {...capacity, contraction: undefined!}},
      'capacity.contraction must supply overlay'
    ],
    [{output: undefined!}, 'output must supply geometry, membership and status'],
    [{output: {...output, geometry: undefined!}}, 'output.geometry must be a packed polygon port'],
    [{output: {...output, status: undefined!}}, 'output.status must supply the supported one-row'],
    [{output: {...output, membership: undefined!}}, 'output.membership must supply two pair views'],
    [
      {output: {...output, membership: {...membership, status: undefined!}}},
      'output.membership.status must supply the supported one-row'
    ]
  ] as const) {
    expect(() => new GPUMapBufferClosing({...props, ...patch})).toThrow(
      `map-buffer-closing ${message}`
    );
  }
});

it('refuses incompatible context, parameter layout, and buffer budgets', () => {
  const {props, view} = makeProps();
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}
      })
  ).toThrow(/^map-buffer-closing spatialContext does not support longitude-latitude/);
  expect(() => new GPUMapBufferClosing({...props, quadSegments: 9})).toThrow(
    /^map-buffer-closing quadSegments must be an integer in \[1, 8\]/
  );
  expect(() => new GPUMapBufferClosing({...props, vertexTolerance: 0})).toThrow(
    /^map-buffer-closing vertexTolerance must be/
  );
  expect(() => new GPUMapBufferClosing({...props, parameters: view('float32', 2)})).toThrow(
    /^map-buffer-closing parameters must have 1 rows/
  );
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        parameters: view('uint32', 1) as unknown as typeof props.parameters
      })
  ).toThrow(/^map-buffer-closing parameters must be packed, uint32-aligned float32/);
  for (const [stage, field, maximum] of [
    ['expansion', 'intersections', 16384],
    ['contraction', 'intersections', 16384],
    ['expansion', 'nodedSegments', 16384],
    ['contraction', 'nodedSegments', 16384],
    ['expansion', 'vertices', 1024],
    ['expansion', 'rings', 64]
  ] as const) {
    for (const size of [0, maximum + 1]) {
      expect(
        () =>
          new GPUMapBufferClosing({
            ...props,
            capacity: {...props.capacity, [stage]: {...props.capacity[stage], [field]: size}}
          })
      ).toThrow(
        `map-buffer-closing capacity.${stage}.${field} must be an integer in [1, ${maximum}]`
      );
    }
  }
});

it('refuses unsupported geometry and malformed output layouts or aliases', () => {
  const {props, view} = makeProps();
  const {geometry, output} = props;
  const {membership, status} = output;
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        geometry: {...geometry, kind: 'lines' as typeof geometry.kind}
      })
  ).toThrow(/^map-buffer-closing geometry.kind must be polygons/);
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        geometry: {...geometry, positions: view('float32x2', 1025)}
      })
  ).toThrow(/^map-buffer-closing geometry.positions.length must be an integer in \[3, 1024\]/);
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        geometry: {...geometry, featureOffsets: view('uint32', 34)}
      })
  ).toThrow(/^map-buffer-closing geometry.featureOffsets.length must be an integer in \[2, 33\]/);
  expect(
    () =>
      new GPUMapBufferClosing({
        ...props,
        geometry: {...geometry, ringOffsets: view('uint32', 66)}
      })
  ).toThrow(/^map-buffer-closing geometry.ringOffsets.length must be an integer in \[2, 65\]/);
  const construct = (patch: Partial<GPUMapBufferClosingOutput>) =>
    new GPUMapBufferClosing({...props, output: {...output, ...patch}});
  expect(() =>
    construct({geometry: {...output.geometry, polygonOffsets: view('uint32', 3)}})
  ).toThrow(/^map-buffer-closing output.geometry.polygonOffsets must have 9 rows/);
  expect(() => construct({membership: {...membership, leftRows: view('uint32', 17)}})).toThrow(
    /^map-buffer-closing output.membership.leftRows.length must be an integer in \[1, 16\]/
  );
  expect(() => construct({membership: {...membership, rightRows: view('uint32', 1)}})).toThrow(
    /^map-buffer-closing output.membership.rightRows must have 16 rows/
  );
  const unsupported = {...status, requiredCount: view('uint32', 1)};
  expect(() => construct({status: unsupported})).toThrow(
    /^map-buffer-closing output.status.requiredCount has no writer/
  );
  for (const [path, scalars] of [
    ['output.status', status],
    ['output.membership.status', membership.status]
  ] as const) {
    for (const field of Object.keys(scalars)) {
      const withStatusMap = (updated: typeof scalars) =>
        path === 'output.status'
          ? construct({status: updated as typeof status})
          : construct({membership: {...membership, status: updated as typeof membership.status}});
      const withStatus = (value: ReturnType<typeof view> | undefined) =>
        withStatusMap({...scalars, [field]: value});
      const omitted = {...scalars};
      Reflect.deleteProperty(omitted, field);
      expect(() => withStatusMap(omitted)).toThrow(
        `map-buffer-closing ${path}.${field} must be one packed view`
      );
      expect(() => withStatus(undefined)).toThrow(
        `map-buffer-closing ${path}.${field} must be one packed view`
      );
      expect(() => withStatus(view('uint32', 2))).toThrow(
        `map-buffer-closing ${path}.${field} must have 1 rows`
      );
      expect(() => withStatus(view('float32', 1))).toThrow(
        `map-buffer-closing ${path}.${field} must be packed, uint32-aligned uint32`
      );
    }
  }
  expect(() => construct({geometry: {...output.geometry, positions: geometry.positions}})).toThrow(
    /^map-buffer-closing outputs must not share buffers with inputs: output.geometry.positions conflicts with geometry.positions/
  );
  expect(() => construct({status: {...status, complete: status.count}})).toThrow(
    /^map-buffer-closing output.status.complete must use a separate buffer from output.status.count/
  );
});

it('preflights both buffer arrangements before allocating any scratch', () => {
  const {graph, props} = makeProps();
  const closing = new GPUMapBufferClosing(props);
  expect(() => closing.getCommandNodes(makeProps().graph)).toThrow(
    /^map-buffer-closing views must belong to the target graph/
  );
  const allocate = vi.spyOn(graph, 'createTransientBuffer');
  Object.assign(graph.device.limits, {maxStorageBufferBindingSize: 128 * 1024});
  try {
    expect(() => closing.getCommandNodes(graph)).toThrow(
      /^map-buffer-closing-contraction hotPixelSegmentTables needs/
    );
    expect(allocate).not.toHaveBeenCalled();
  } finally {
    allocate.mockRestore();
  }
});

it('declares both overlay stages and the source join within the command estimate', () => {
  const {graph, props} = makeProps(true);
  const closing = new GPUMapBufferClosing(props);
  // The declared capacities, parameter interpretation and destination views were captured.
  props.capacity.expansion.vertices = 0;
  props.quadSegments = 0;
  props.output.status.complete = undefined!;
  props.output.membership.status.complete = undefined!;
  const nodes = closing.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(closing.estimatedCommandNodeCount);
  const ids = nodes.map(node => node.id);
  let previous = -1;
  for (const suffix of [
    'parameters',
    'expansion-repair-publish',
    'handoff',
    'contraction-repair-publish',
    'geometry-status',
    'membership-finalize',
    'membership-coverage',
    'membership-status'
  ]) {
    const index = ids.indexOf(`map-buffer-closing-${suffix}`);
    expect(index).toBeGreaterThan(previous);
    previous = index;
  }
  const parsed = getParsedKernelSources(nodes);
  for (const stage of ['expansion', 'contraction']) {
    expect(parsed.get(`map-buffer-closing-${stage}-stroke-collapse`)).toContain(
      'hasEmptyConvexInset(begin, end, origin, extent, distance, isShell)'
    );
  }
  const compaction = parsed.get('map-buffer-closing-contraction-ring-compact-offsets');
  expect(compaction).toMatch(
    /if \(begin != 0u\) \{\s+compactBegin = kept\[keptOffset \+ begin - 1u\];\s+\}/
  );
  const kernels = parsed.configurations.filter(
    kernel => kernel.operation === 'GPUMapBufferClosing'
  );
  expect(kernels).toHaveLength(5);
  expect(kernels[0].source).toContain(
    'contractionParameters[contractionParametersOffset] = -distance;'
  );
  expect(kernels[1].source).toContain('ringOffsets[ringOffsetsOffset + index] = 0u;');
  expect(kernels[1].source).toContain('polygonOffsets[polygonOffsetsOffset + index] = CAPACITY;');
  for (const {id, source} of kernels) {
    const code = stripWGSLComments(source);
    expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    expect(findUndeclaredCalls(code), id).toEqual([]);
    for (const match of code.matchAll(/\b(?:var|let|fn|struct|const)\s+(\w+)/g)) {
      expect(WGSL_RESERVED_WORDS.has(match[1]), `${id} uses reserved word ${match[1]}`).toBe(false);
    }
  }
});
