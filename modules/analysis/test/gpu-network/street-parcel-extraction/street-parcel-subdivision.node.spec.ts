// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUStreetParcelExtraction} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction';
import {
  GPUStreetParcelSubdivision,
  getGPUStreetParcelSubdivisionParameterValues,
  type GPUStreetParcelSubdivisionProps
} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/street-parcel-subdivision/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getParcelNetwork, getParcelOutputs, type FixtureFormat} from './street-parcel-fixture';
import {getSubdivisionOutputs} from './street-parcel-subdivision-fixture';
import {
  clipParcel,
  CORNER_CUT,
  MAIN_SHELL,
  NEW_EDGE,
  OBLIQUE_CUT,
  ringArea,
  TANGENT_CUT
} from './street-parcel-subdivision-reference';

it('derives unequal child areas and inherits provenance only on street segments', () => {
  const [left, right] = clipParcel(MAIN_SHELL, OBLIQUE_CUT);
  // x = 1.5 + 0.5*y, so the height-four left trapezoid has area (1.5 + 3.5) * 2.
  expect(ringArea(left)).toBeCloseTo(10, 12);
  expect(ringArea(right)).toBeCloseTo(14, 12);
  expect(ringArea(left) + ringArea(right)).toBeCloseTo(ringArea(MAIN_SHELL), 12);
  expect(left.map(vertex => vertex.halfEdge)).toEqual([13, 16, 7, NEW_EDGE]);
  expect(right.map(vertex => vertex.halfEdge)).toEqual([7, 10, 13, NEW_EDGE]);
  for (const [point, expected] of [
    [left[0].point, [3.5, 4]],
    [right[0].point, [1.5, 0]]
  ] as const) {
    expect(point[0]).toBeCloseTo(expected[0], 12);
    expect(point[1]).toBeCloseTo(expected[1], 12);
  }
});

it('clips through existing vertices without duplicating them and emits no child on a tangent', () => {
  const children = clipParcel(MAIN_SHELL, CORNER_CUT);
  expect(children.map(child => child.length)).toEqual([3, 3]);
  expect(children.map(ringArea)).toEqual([12, 12]);
  expect(children.map(child => child.at(-1)!.halfEdge)).toEqual([NEW_EDGE, NEW_EDGE]);
  expect(clipParcel(MAIN_SHELL, TANGENT_CUT)).toEqual([]);
  expect(
    clipParcel(MAIN_SHELL, [
      [0, 0],
      [1, -1]
    ])
  ).toEqual([]);
});

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends FixtureFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, `${name}-${nextView++}`, format, length);
  const props: GPUStreetParcelSubdivisionProps = {
    blocks: getParcelOutputs(view),
    parameters: view('line', 'float32x4', 1),
    output: getSubdivisionOutputs(view)
  };
  return {device, graph, view, props};
}

it('validates packed types, related shapes, supported output status and disjoint buffers', () => {
  const {device, view, props} = createFixture();
  const {blocks, output} = props;
  const construct = (changes: Partial<GPUStreetParcelSubdivisionProps>) => () =>
    new GPUStreetParcelSubdivision({...props, ...changes});
  const blockGeometry = (changes: Partial<typeof blocks.geometry>) =>
    construct({blocks: {...blocks, geometry: {...blocks.geometry, ...changes}}});
  const childGeometry = (changes: Partial<typeof output.geometry>) =>
    construct({output: {...output, geometry: {...output.geometry, ...changes}}});

  try {
    expect(construct({blocks: undefined})).toThrow('street-parcel-subdivision blocks is required');
    expect(construct({output: undefined})).toThrow('street-parcel-subdivision output is required');
    for (const port of ['geometry', 'status'] as const) {
      expect(construct({blocks: {...blocks, [port]: undefined as never}})).toThrow(
        `street-parcel-subdivision blocks.${port} is required`
      );
      expect(construct({output: {...output, [port]: undefined as never}})).toThrow(
        `street-parcel-subdivision output.${port} is required`
      );
    }
    expect(blockGeometry({kind: 'lines' as never})).toThrow(
      'street-parcel-subdivision blocks.geometry.kind must be polygons'
    );
    expect(childGeometry({kind: 'lines' as never})).toThrow(
      'street-parcel-subdivision output.geometry.kind must be polygons'
    );
    expect(
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ).toThrow('street-parcel-subdivision does not support longitude-latitude coordinates');
    expect(construct({parameters: view('wrong-format', 'float32', 1) as never})).toThrow(
      'street-parcel-subdivision parameters must be packed'
    );
    expect(construct({parameters: view('wrong-length', 'float32x4', 2)})).toThrow(
      'street-parcel-subdivision parameters must have 1 rows'
    );
    expect(
      construct({blocks: {...blocks, sourceFeatureRows: view('too-many-parents', 'uint32', 8193)}})
    ).toThrow(
      'street-parcel-subdivision blocks.sourceFeatureRows length must be an integer in [1, 8192]'
    );
    expect(blockGeometry({positions: view('too-many-positions', 'float32x2', 8193)})).toThrow(
      'street-parcel-subdivision blocks.geometry.positions length must be an integer in [1, 8192]'
    );
    expect(blockGeometry({ringOffsets: view('no-rings', 'uint32', 1)})).toThrow(
      'street-parcel-subdivision blocks.geometry.ringOffsets length must be an integer in [2, 8193]'
    );
    expect(
      construct({output: {...output, sourceFeatureRows: view('too-many-children', 'uint32', 13)}})
    ).toThrow(
      'street-parcel-subdivision output.sourceFeatureRows length must be an integer in [1, 12]'
    );
    expect(childGeometry({positions: view('too-many-child-vertices', 'float32x2', 65)})).toThrow(
      'street-parcel-subdivision output.geometry.positions length must be an integer in [1, 64]'
    );
    for (const port of ['featureOffsets', 'polygonOffsets'] as const) {
      expect(blockGeometry({[port]: view('short-offsets', 'uint32', 6)})).toThrow(
        `street-parcel-subdivision blocks.geometry.${port} must have 7 rows`
      );
    }
    for (const port of ['featureOffsets', 'polygonOffsets', 'ringOffsets'] as const) {
      expect(childGeometry({[port]: view('short-offsets', 'uint32', 6)})).toThrow(
        `street-parcel-subdivision output.geometry.${port} must have 7 rows`
      );
    }
    expect(
      construct({blocks: {...blocks, boundaryHalfEdges: view('short-source-edges', 'uint32', 39)}})
    ).toThrow('street-parcel-subdivision blocks.boundaryHalfEdges must have 40 rows');
    expect(
      construct({output: {...output, boundaryHalfEdges: view('short-child-edges', 'uint32', 31)}})
    ).toThrow('street-parcel-subdivision output.boundaryHalfEdges must have 32 rows');
    expect(
      construct({output: {...output, subdivisionCodes: view('short-codes', 'uint32', 5)}})
    ).toThrow('street-parcel-subdivision output.subdivisionCodes must have 6 rows');
    for (const key of ['blocks', 'output'] as const) {
      for (const name of Object.keys(props[key].status)) {
        const status = {...props[key].status, [name]: view('non-scalar', 'uint32', 2)};
        expect(construct({[key]: {...props[key], status}})).toThrow(
          `street-parcel-subdivision ${key}.status.${name} must have 1 rows`
        );
      }
    }
    const unsupportedStatus = {
      ...output.status,
      iterationCount: view('unsupported-scalar', 'uint32', 1)
    };
    expect(construct({output: {...output, status: unsupportedStatus}})).toThrow(
      'street-parcel-subdivision output.status.iterationCount has no writer'
    );
    expect(childGeometry({featureOffsets: blocks.geometry.featureOffsets})).toThrow(
      /street-parcel-subdivision .*output.geometry.featureOffsets conflicts with blocks.geometry.featureOffsets/
    );
    expect(childGeometry({polygonOffsets: output.geometry.featureOffsets})).toThrow(
      /street-parcel-subdivision .*output.geometry.(featureOffsets|polygonOffsets)/
    );
  } finally {
    device.destroy();
  }
});

it('refuses line endpoints that coincide after packing and coordinates outside the input range', () => {
  expect(getGPUStreetParcelSubdivisionParameterValues(...OBLIQUE_CUT)).toEqual(
    new Float32Array([1, -1, 4, 5])
  );
  expect(() => getGPUStreetParcelSubdivisionParameterValues([1, 0], [1 + 2 ** -30, 0])).toThrow(
    'street-parcel-subdivision parameters line endpoints must be distinct in float32'
  );
  for (const coordinate of [NaN, Infinity, 1e13, 2 ** -41, 2 ** -160]) {
    expect(() => getGPUStreetParcelSubdivisionParameterValues([coordinate, 0], [0, 1])).toThrow(
      'street-parcel-subdivision parameters line coordinate 0 must be zero or have float32 magnitude'
    );
  }
});

it('refuses partial or extra coordinates passed to the line packer by JavaScript callers', () => {
  for (const malformed of [[1], [1, 2, 3]]) {
    expect(() => getGPUStreetParcelSubdivisionParameterValues(malformed as never, [2, 3])).toThrow(
      'street-parcel-subdivision parameters first line endpoint must have exactly two coordinates'
    );
    expect(() => getGPUStreetParcelSubdivisionParameterValues([2, 3], malformed as never)).toThrow(
      'street-parcel-subdivision parameters second line endpoint must have exactly two coordinates'
    );
  }
});

it('protects the routing CSR when attached to extraction', () => {
  const {device, view, props} = createFixture();
  const network = getParcelNetwork(view);
  try {
    expect(
      () =>
        new GPUStreetParcelExtraction({
          network,
          output: props.blocks,
          subdivision: {
            parameters: props.parameters,
            output: {...props.output, boundaryHalfEdges: network.topology.neighbors}
          }
        })
    ).toThrow(
      /street-parcel-extraction-subdivision .*output.boundaryHalfEdges conflicts with network.topology.neighbors/
    );
  } finally {
    device.destroy();
  }
});

it('rejects a foreign subdivision line and can add the same extraction ID with a corrected line', () => {
  const {device, graph, view, props} = createFixture();
  const foreignGraph = new GPUCommandGraph(device);
  const foreignLine = createTransientView(foreignGraph, 'foreign-line', 'float32x4', 1);
  const network = getParcelNetwork(view);
  const addExtraction = (parameters: typeof props.parameters) =>
    graph.add(
      new GPUStreetParcelExtraction({
        id: 'retry-extraction',
        network,
        output: props.blocks,
        subdivision: {parameters, output: props.output}
      })
    );
  try {
    expect(() => addExtraction(foreignLine)).toThrow(
      'retry-extraction-subdivision views must belong to the target graph'
    );
    expect(() => addExtraction(props.parameters)).not.toThrow();
  } finally {
    device.destroy();
  }
});

it('retains packed view identities and declares bounded, ordered publication stages', () => {
  const {device, graph, view, props} = createFixture();
  try {
    const contributor = new GPUStreetParcelSubdivision(props);
    const originalLine = props.parameters;
    const originalPositions = props.blocks.geometry.positions;
    props.parameters = view('other-line', 'float32x4', 2);
    props.blocks.geometry.positions = view('other-positions', 'float32x2', 1);
    expect(contributor.props.parameters).toBe(originalLine);
    expect(contributor.props.blocks.geometry.positions).toBe(originalPositions);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(new Set(nodes.map(node => node.id)).size).toBe(nodes.length);
    for (const scan of ['scan-children', 'scan-vertices']) {
      expect(nodes.some(node => node.id.startsWith(`street-parcel-subdivision-${scan}`))).toBe(
        true
      );
    }
    const sources = getParsedKernelSources(nodes.filter(node => !node.id.includes('-scan-')));
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    expect(sources.get('street-parcel-subdivision-fit-whole-pairs')).toContain(
      'upperBoundVertexPrefix('
    );
    expect(sources.get('street-parcel-subdivision-write-boundaries')).toContain(
      'last.interior == 0u'
    );
  } finally {
    device.destroy();
  }
});

it('keeps both hierarchical scans within the command allowance at the supported storage limit', () => {
  const {device, graph, view, props} = createFixture();
  try {
    const contributor = new GPUStreetParcelSubdivision({
      ...props,
      blocks: getParcelOutputs(view, {parcels: 8192, rings: 8192, vertices: 8192}),
      output: getSubdivisionOutputs(view, {parents: 8192, children: 16384, vertices: 40960})
    });
    expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
      contributor.estimatedCommandNodeCount
    );
  } finally {
    device.destroy();
  }
});
