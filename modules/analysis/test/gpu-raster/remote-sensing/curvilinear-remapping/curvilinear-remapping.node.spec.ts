// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  getGPURasterCurvilinearConservativeRemappingParameterValues,
  GPURasterCurvilinearConservativeRemapping,
  type GPURasterCurvilinearConservativeRemappingProps
} from '../../../../src/raster-analysis/remote-sensing/curvilinear-remapping/index';
import {
  createNullWebGPUDevice,
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../../utils/gpu-contributor-test-utils';
import {
  CANCELLATION_STRIPS,
  CONCAVE_CELLS,
  CORNER_CONTACT,
  getOverlapOnCPU,
  NARROW_OVERLAP,
  remapCurvilinearOnCPU,
  SLANTED_CELLS,
  SLANTED_VALUES,
  SLIVER_SHIFT,
  THIN_PARALLELOGRAM
} from './curvilinear-remapping-reference';

type Props = GPURasterCurvilinearConservativeRemappingProps;

function makeProps(graph: GPUCommandGraph, width = 2, height = 2): Props {
  const count = width * height;
  return {
    id: 'curvilinear-check',
    source: {width: 3, height: 1, corners: createTransientView(graph, 'corners', 'float32x2', 12)},
    destination: {width, height, origin: [0, 0], spacing: [2, 3]},
    parameters: createTransientView(graph, 'parameters', 'float32', 1),
    values: createTransientView(graph, 'observations', 'float32', 3),
    mask: createTransientView(graph, 'mask', 'uint32', 3),
    maximumCandidates: 2,
    normalization: 'destination-area',
    output: {
      values: createTransientView(graph, 'result', 'float32', count),
      coveredArea: createTransientView(graph, 'area', 'float32', count),
      status: createTransientView(graph, 'status', 'uint32', count)
    }
  };
}

function makePreparedWeights(graph: GPUCommandGraph) {
  return {
    indices: createTransientView(graph, 'indices', 'uint32', 8),
    areas: createTransientView(graph, 'overlaps', 'float32x2', 8),
    status: createTransientView(graph, 'geometry-status', 'uint32x2', 4)
  };
}

const refusals: readonly [RegExp, (props: Props, graph: GPUCommandGraph) => void][] = [
  [/source must be a grid/, props => Object.assign(props, {source: null})],
  [/destination must be a rectilinear grid/, props => Object.assign(props, {destination: null})],
  [
    /spatialContext does not support longitude-latitude coordinates/,
    props => {
      props.spatialContext = {coordinateSpace: 'longitude-latitude', metric: 'great-circle'};
    }
  ],
  [
    /spatialContext planar positions need the native metric/,
    props => {
      props.spatialContext = {coordinateSpace: 'planar', metric: 'none'};
    }
  ],
  [/weightMode must be 'prepare' or 'reuse'/, props => Object.assign(props, {weightMode: 'other'})],
  [/preparedWeights must be a port map/, props => Object.assign(props, {preparedWeights: null})],
  [
    /weightMode 'reuse' requires preparedWeights/,
    props => {
      props.weightMode = 'reuse';
    }
  ],
  [
    /normalization must be 'destination-area', 'covered-area' or 'extensive'/,
    props => Object.assign(props, {normalization: 'other'})
  ],
  [
    /source\.width must be an integer in \[1, 1048576\]/,
    props => {
      props.source.width = 0;
    }
  ],
  [
    /source\.height must be an integer in \[1, 1048576\]/,
    props => {
      props.source.height = 1.5;
    }
  ],
  [
    /source cell count must be an integer in \[1, 1048576\]/,
    props => {
      props.source.width = 1025;
      props.source.height = 1024;
    }
  ],
  [
    /destination\.width must be an integer in \[1, 1048576\]/,
    props => {
      props.destination.width = 2 ** 20 + 1;
    }
  ],
  [
    /destination\.height must be an integer in \[1, 1048576\]/,
    props => {
      props.destination.height = 0;
    }
  ],
  [
    /destination\.origin must be finite/,
    props => {
      props.destination.origin = [NaN, 0];
    }
  ],
  [
    /destination\.spacing must be positive and finite/,
    props => {
      props.destination.spacing = [-1, 1];
    }
  ],
  [
    /destination\.spacing product must be positive, normal and finite in float32/,
    props => {
      props.destination.spacing = [1e-20, 1e-20];
    }
  ],
  [
    /maximumCandidates must be an integer in \[1, 256\]/,
    props => {
      props.maximumCandidates = 257;
    }
  ],
  [
    /maximumNodeVisits must be an integer in \[1, 4096\]/,
    props => {
      props.maximumNodeVisits = 0;
    }
  ],
  [
    /destination cell count times maximumCandidates must be an integer in \[1, 1073741824\]/,
    props => {
      props.destination.width = 2 ** 20;
      props.destination.height = 1025;
    }
  ],
  [
    /source\.corners must be a data graph view of float32x2/,
    props => {
      delete props.source.corners;
    }
  ],
  [
    /source\.corners must have format float32x2/,
    (props, graph) => {
      Object.assign(props.source, {
        corners: createTransientView(graph, 'wrong-format', 'float32', 12)
      });
    }
  ],
  [
    /source\.corners must have 12 rows/,
    (props, graph) => {
      props.source.corners = createTransientView(graph, 'short-corners', 'float32x2', 11);
    }
  ],
  [
    /source\.corners must be packed, uint32-aligned float32x2 GPU data/,
    (props, graph) => {
      const backing = createTransientView(graph, 'strided-corners', 'float32x2', 24);
      props.source.corners = graph.createDataView(backing.buffer, {
        format: 'float32x2',
        length: 12,
        byteStride: 16
      });
    }
  ],
  [
    /values must have at least 3 rows/,
    (props, graph) => {
      props.values = createTransientView(graph, 'short-values', 'float32', 2);
    }
  ],
  [
    /mask must have at least 3 rows/,
    (props, graph) => {
      props.mask = createTransientView(graph, 'short-mask', 'uint32', 2);
    }
  ],
  [
    /parameters must have 1 rows/,
    (props, graph) => {
      props.parameters = createTransientView(graph, 'long-parameters', 'float32', 2);
    }
  ],
  [
    /preparedWeights\.indices must have 8 rows/,
    (props, graph) => {
      props.preparedWeights = {
        ...makePreparedWeights(graph),
        indices: createTransientView(graph, 'short-indices', 'uint32', 7)
      };
    }
  ],
  [
    /preparedWeights\.areas must have 8 rows/,
    (props, graph) => {
      props.preparedWeights = {
        ...makePreparedWeights(graph),
        areas: createTransientView(graph, 'short-overlaps', 'float32x2', 7)
      };
    }
  ],
  [
    /preparedWeights\.status must have 4 rows/,
    (props, graph) => {
      props.preparedWeights = {
        ...makePreparedWeights(graph),
        status: createTransientView(graph, 'short-geometry-status', 'uint32x2', 3)
      };
    }
  ],
  [
    /output\.values must have at least 4 rows/,
    props => {
      props.output.values = props.values;
    }
  ],
  [
    /output\.coveredArea must have at least 4 rows/,
    props => {
      props.output.coveredArea = props.values;
    }
  ],
  [
    /output\.status must have at least 4 rows/,
    (props, graph) => {
      props.output.status = createTransientView(graph, 'short-status', 'uint32', 3);
    }
  ],
  [
    /output\[1\] chunk 0 logical byte ranges must not overlap/,
    props => {
      props.output.coveredArea = props.output.values;
    }
  ]
];

it.each(refusals)('rejects %s during construction', (message, edit) => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    edit(props, graph);
    expect(() => new GPURasterCurvilinearConservativeRemapping(props)).toThrow(
      new RegExp(`^curvilinear-check ${message.source}`)
    );
  } finally {
    device.destroy();
  }
});

it('preflights oversized weight scratch before declaring nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph, 257, 256);
    const contributor = new GPURasterCurvilinearConservativeRemapping({
      ...props,
      maximumCandidates: 256
    });
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^curvilinear-check weight area scratch needs .* bytes in one binding \(limit 134217728\)/
    );
  } finally {
    device.destroy();
  }
});

it('checks the slanted-edge split, no-data semantics and physical area by hand', () => {
  const fixture = {
    cells: SLANTED_CELLS,
    values: SLANTED_VALUES,
    width: 2,
    height: 2,
    destinationArea: 6
  };
  expect(remapCurvilinearOnCPU({...fixture, normalization: 'destination-area'})).toEqual({
    values: [5, 11, NaN, 20],
    coveredArea: [6, 6, 0, 6],
    status: [0, 0, 1, 0]
  });
  const masked = {...fixture, values: [4, 12, NaN], mask: [1, 0, 1]};
  expect(remapCurvilinearOnCPU({...masked, normalization: 'covered-area'})).toEqual({
    values: [4, 4, NaN, NaN],
    coveredArea: [5.25, 0.75, 0, 0],
    status: [0, 0, 1, 1]
  });
  expect(remapCurvilinearOnCPU({...masked, normalization: 'destination-area'}).values).toEqual([
    3.5,
    0.5,
    NaN,
    NaN
  ]);
});

it('redistributes a half-cell concave source total in a 5:1 ratio and excludes boundary contact', () => {
  expect(getOverlapOnCPU(CONCAVE_CELLS[0], 0, 0)).toBeCloseTo(5 / 12, 12);
  expect(getOverlapOnCPU(CONCAVE_CELLS[0], 1, 0)).toBeCloseTo(1 / 12, 12);
  expect(getOverlapOnCPU(CONCAVE_CELLS[1], 1, 0)).toBe(0);
  const result = remapCurvilinearOnCPU({
    cells: CONCAVE_CELLS,
    width: 2,
    height: 1,
    destinationArea: 6,
    values: [12, 100],
    normalization: 'extensive'
  });
  expect(result.values[0]).toBeCloseTo(10, 12);
  expect(result.values[1]).toBeCloseTo(2, 12);
  expect(result.coveredArea[0]).toBeCloseTo(2.5, 12);
  expect(result.coveredArea[1]).toBeCloseTo(0.5, 12);
});

it('checks hand-derived thin area, corner contact and signed cancellation in the CPU oracle', () => {
  expect(getOverlapOnCPU(THIN_PARALLELOGRAM, 0, 0) / 2 ** -28).toBeCloseTo(1, 6);
  expect(getOverlapOnCPU(CORNER_CONTACT, 0, 0)).toBe(0);
  expect(getOverlapOnCPU(NARROW_OVERLAP, 0, 0) / (SLIVER_SHIFT ** 2 / 2)).toBeCloseTo(1, 8);
  expect(
    remapCurvilinearOnCPU({
      cells: CANCELLATION_STRIPS,
      width: 1,
      height: 1,
      destinationArea: 1,
      values: [2 ** 54, 1, -(2 ** 54)],
      normalization: 'extensive'
    })
  ).toEqual({values: [1], coveredArea: [1], status: [0]});
  expect(getGPURasterCurvilinearConservativeRemappingParameterValues({spacing: [2, 3]})).toEqual(
    Float32Array.of(6)
  );
});

it('captures grid and view identities and emits bounded preparation and reuse nodes', () => {
  const device = createNullWebGPUDevice();
  try {
    const graph = new GPUCommandGraph(device);
    const props = makeProps(graph);
    const weights = makePreparedWeights(graph);
    props.preparedWeights = weights;
    props.maximumNodeVisits = 7;
    const contributor = new GPURasterCurvilinearConservativeRemapping(props);
    const originalCorners = props.source.corners;
    const originalAreas = weights.areas;
    const originalStatus = props.output.status;
    const originalParameters = props.parameters;
    const originalDestination = {...props.destination};
    const originalOutput = {...props.output};
    props.source.width = 100;
    delete props.source.corners;
    props.destination.width = 9;
    props.destination.spacing = [8, 9];
    props.maximumNodeVisits = 50;
    weights.areas = createTransientView(graph, 'replacement-areas', 'float32x2', 1);
    props.output.status = createTransientView(graph, 'replacement-status', 'uint32', 1);
    props.parameters = createTransientView(graph, 'replacement-parameters', 'float32', 1);
    expect(contributor.props.source.corners).toBe(originalCorners);
    expect(contributor.props.preparedWeights?.areas).toBe(originalAreas);
    expect(contributor.props.output.status).toBe(originalStatus);
    expect(contributor.props.parameters).toBe(originalParameters);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(nodes.some(node => node.id.startsWith('curvilinear-check-bvh-'))).toBe(true);
    const kernels = getGPUCommandNodeKernelSources(nodes);
    const preparation = kernels.find(kernel => kernel.source.includes('fn getQuadCellWeights'));
    const apply = kernels.find(kernel =>
      kernel.source.includes('let roundingError = getAdditionRoundingError')
    );
    const area = kernels.find(kernel =>
      kernel.source.includes('let areaScale = parameters[parametersOffset]')
    );
    expect(preparation?.source).toContain('visit < 7u');
    expect(preparation?.source).toContain('index / 2u');
    expect(preparation?.source).toContain('array<u32, 3>');
    expect(preparation?.source).toContain('let inwardPointsRight = second.y < first.y;');
    expect(preparation?.source).toContain('let inwardPointsUp = second.x > first.x;');
    expect(preparation?.source).toContain('let side = orientSign(first, second, corner)');
    expect(preparation?.source).toContain('let firstArea = orientExactDeterminant');
    expect(area?.source).toContain('!normalProductIsSafe(support, areaScale)');
    expect(getStorageBindingCount(apply?.source ?? '')).toBe(8);

    const reuse = new GPURasterCurvilinearConservativeRemapping({
      ...props,
      source: {width: 3, height: 1},
      destination: originalDestination,
      output: originalOutput,
      preparedWeights: {...weights, areas: originalAreas},
      weightMode: 'reuse'
    });
    expect(reuse.getCommandNodes(graph).map(node => node.id)).toEqual([
      'curvilinear-check-apply',
      'curvilinear-check-scale-area'
    ]);
  } finally {
    device.destroy();
  }
});
