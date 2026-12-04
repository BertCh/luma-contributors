// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {GPUSegmentRingAssembly} from '../../../src/analysis-core/ring-assembly/index';
import {getRingShellIndexNodes} from '../../../src/analysis-core/ring-assembly/ring-shell-index';
import {
  GPUStreetParcelExtraction,
  type GPUStreetParcelExtractionProps
} from '../../../src/gpu-network/tensor-street-tracing/street-parcel-extraction/gpu-street-parcel-extraction';
import {
  createNullWebGPUDevice,
  getParsedKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {getParcelNetwork, getParcelOutputs, type FixtureFormat} from './street-parcel-fixture';
import {
  EXTREME_TRIANGLE,
  getInsetBlocks,
  NESTED_BLOCKS,
  RECTANGULAR_BLOCKS,
  signedArea,
  summarizeParcels,
  TOUCHING_HOLE_DIRECTIONS,
  TOUCHING_HOLES,
  walkStreetParcels
} from './street-parcel-reference';

it('walks two adjacent blocks and one disconnected rectangle without counting duplicates or cul-de-sacs', () => {
  const parcels = walkStreetParcels(RECTANGULAR_BLOCKS);
  expect(parcels.map(({shell, holes}) => [signedArea(shell), holes.length])).toEqual([
    [4, 0],
    [4, 0],
    [3, 0]
  ]);
  expect(parcels.map(({shell}) => shell.map(segment => segment.halfEdge))).toEqual([
    [0, 12, 8, 10],
    [3, 4, 6, 13],
    [22, 24, 26, 28]
  ]);
});

it('splits a point-touching clockwise walk and keeps both directed hole boundaries', () => {
  const parcels = walkStreetParcels(TOUCHING_HOLES);
  expect(parcels.map(({holes}) => 1 + holes.length)).toEqual([3, 1, 1]);
  expect(
    parcels.map(
      ({shell, holes}) =>
        signedArea(shell) + holes.reduce((area, hole) => area + signedArea(hole), 0)
    )
  ).toEqual([14, 1, 1]);
  expect(summarizeParcels(parcels)[0].holes.map(hole => hole.map(row => row[2]))).toEqual(
    TOUCHING_HOLE_DIRECTIONS
  );
});

it('assigns the same inner hole after rescaling an inset narrower than 0.001', () => {
  for (const size of [8, 1]) {
    const parcels = walkStreetParcels(getInsetBlocks(size));
    const innerArea = ((size * 1023) / 1024) ** 2;
    expect(parcels.map(({shell, holes}) => [signedArea(shell), holes.map(signedArea)])).toEqual([
      [size ** 2, [-innerArea]],
      [innerArea, []]
    ]);
  }
});

it('derives the nonzero extreme determinant in integer coordinates', () => {
  // Rescale all coordinates by 2^80 so the smallest nonzero coordinate is exactly one.
  const [[firstX, firstY], [secondX, secondY], [thirdX, thirdY]] = EXTREME_TRIANGLE.nodes.map(
    point => point.map(coordinate => BigInt(coordinate * 2 ** 80))
  );
  const determinant =
    (secondX - firstX) * (thirdY - firstY) - (secondY - firstY) * (thirdX - firstX);
  expect(determinant).toBe(-((1n << 110n) - 1n));
});

it('treats a nested loop as both a hole and an island parcel with or without a bridge', () => {
  for (const streets of [NESTED_BLOCKS.streets, NESTED_BLOCKS.streets.slice(0, 2)]) {
    const parcels = walkStreetParcels({...NESTED_BLOCKS, streets});
    expect(parcels.map(parcel => [signedArea(parcel.shell), parcel.holes.map(signedArea)])).toEqual(
      [
        [64, [-4]],
        [4, []]
      ]
    );
    expect(parcels[0].holes[0].map(segment => segment.halfEdge)).toEqual([3, 3, 3, 3]);
    expect(parcels[1].shell.map(segment => segment.halfEdge)).toEqual([2, 2, 2, 2]);
  }
});

function createFixture() {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  let nextView = 0;
  const view = <Format extends FixtureFormat>(name: string, format: Format, length: number) =>
    createTransientView(graph, `${name}-${nextView++}`, format, length);
  return {device, graph, view, network: getParcelNetwork(view), output: getParcelOutputs(view)};
}

it('refuses mismatched shapes, contexts, scalar statuses and buffer aliases at construction', () => {
  const {device, view, network, output} = createFixture();
  const construct = (overrides: Partial<GPUStreetParcelExtractionProps>) => () =>
    new GPUStreetParcelExtraction({network, output, ...overrides});
  const changePieces = (geometry: Partial<typeof network.pieces.geometry>) => ({
    network: {
      ...network,
      pieces: {...network.pieces, geometry: {...network.pieces.geometry, ...geometry}}
    }
  });
  const changeGeometry = (geometry: Partial<typeof output.geometry>) => ({
    output: {...output, geometry: {...output.geometry, ...geometry}}
  });

  try {
    expect(construct({network: undefined})).toThrow(
      /^street-parcel-extraction network is required/
    );
    for (const name of ['pieces', 'nodes', 'edges', 'topology', 'status'] as const) {
      expect(construct({network: {...network, [name]: undefined as never}})).toThrow(
        `street-parcel-extraction network.${name} is required`
      );
    }
    expect(
      construct({network: {...network, pieces: {...network.pieces, geometry: undefined as never}}})
    ).toThrow('street-parcel-extraction network.pieces.geometry is required');
    expect(
      construct({network: {...network, pieces: {...network.pieces, status: undefined as never}}})
    ).toThrow('street-parcel-extraction network.pieces.status is required');
    expect(
      construct({network: {...network, nodes: {...network.nodes, status: undefined as never}}})
    ).toThrow('street-parcel-extraction network.nodes.status is required');
    expect(construct({output: undefined})).toThrow(/^street-parcel-extraction output is required/);
    expect(construct({output: {...output, status: undefined as never}})).toThrow(
      /^street-parcel-extraction output.status is required/
    );
    expect(construct({output: {...output, geometry: undefined as never}})).toThrow(
      /^street-parcel-extraction output.geometry is required/
    );
    expect(
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'great-circle'}})
    ).toThrow(/^street-parcel-extraction does not support longitude-latitude coordinates/);
    expect(construct(changeGeometry({kind: 'lines' as never}))).toThrow(
      /^street-parcel-extraction output.geometry.kind must be polygons/
    );
    expect(construct(changePieces({kind: 'polygons' as never}))).toThrow(
      /^street-parcel-extraction network.pieces.geometry.kind must be lines/
    );
    expect(
      construct(changePieces({positions: view('wrong-format', 'uint32', 40) as never}))
    ).toThrow(/^street-parcel-extraction network.pieces.geometry.positions must be packed/);
    expect(construct(changePieces({positions: view('too-many', 'float32x2', 4097)}))).toThrow(
      /^street-parcel-extraction network.pieces.geometry.positions length must be an integer in \[1, 4096\]/
    );
    expect(construct(changePieces({lineOffsets: view('short-offsets', 'uint32', 16)}))).toThrow(
      /^street-parcel-extraction network.pieces.geometry.lineOffsets must have 17 rows/
    );
    expect(
      construct({
        network: {
          ...network,
          edges: {...network.edges, fromNodes: view('too-many-edges', 'uint32', 4097)}
        }
      })
    ).toThrow(
      /^street-parcel-extraction network.edges.fromNodes length must be an integer in \[1, 4096\]/
    );
    expect(
      construct({
        network: {...network, edges: {...network.edges, toNodes: view('short-ends', 'uint32', 15)}}
      })
    ).toThrow(/^street-parcel-extraction network.edges.toNodes must have 16 rows/);
    expect(
      construct({
        network: {
          ...network,
          nodes: {...network.nodes, positions: view('too-many-nodes', 'float32x2', 8193)}
        }
      })
    ).toThrow(
      /^street-parcel-extraction network.nodes.positions length must be an integer in \[1, 8192\]/
    );
    expect(
      construct({output: {...output, sourceFeatureRows: view('too-many-parcels', 'uint32', 81)}})
    ).toThrow(
      /^street-parcel-extraction output.sourceFeatureRows length must be an integer in \[1, 80\]/
    );
    expect(
      construct(changeGeometry({featureOffsets: view('short-features', 'uint32', 6)}))
    ).toThrow(/^street-parcel-extraction output.geometry.featureOffsets must have 7 rows/);
    expect(
      construct(changeGeometry({polygonOffsets: view('short-polygons', 'uint32', 6)}))
    ).toThrow(/^street-parcel-extraction output.geometry.polygonOffsets must have 7 rows/);
    expect(construct(changeGeometry({ringOffsets: view('no-ring', 'uint32', 1)}))).toThrow(
      /^street-parcel-extraction output.geometry.ringOffsets length must be an integer in \[2, 81\]/
    );
    expect(
      construct(changeGeometry({positions: view('too-many-vertices', 'float32x2', 81)}))
    ).toThrow(
      /^street-parcel-extraction output.geometry.positions length must be an integer in \[1, 80\]/
    );
    expect(
      construct({output: {...output, boundaryHalfEdges: view('short-provenance', 'uint32', 39)}})
    ).toThrow(/^street-parcel-extraction output.boundaryHalfEdges must have 40 rows/);
    for (const name of Object.keys(output.status)) {
      expect(
        construct({
          output: {...output, status: {...output.status, [name]: view('not-scalar', 'uint32', 2)}}
        })
      ).toThrow(`street-parcel-extraction output.status.${name} must have 1 rows`);
    }
    expect(
      construct({
        network: {
          ...network,
          status: {...network.status, uncertainCount: view('not-scalar', 'uint32', 2)}
        }
      })
    ).toThrow('street-parcel-extraction network.status.uncertainCount must have 1 rows');
    expect(
      construct({
        network: {
          ...network,
          nodes: {
            ...network.nodes,
            status: {...network.nodes.status, requiredCount: view('not-scalar', 'uint32', 2)}
          }
        }
      })
    ).toThrow('street-parcel-extraction network.nodes.status.requiredCount must have 1 rows');
    expect(
      construct({
        network: {
          ...network,
          pieces: {
            ...network.pieces,
            status: {...network.pieces.status, complete: view('not-scalar', 'uint32', 2)}
          }
        }
      })
    ).toThrow('street-parcel-extraction network.pieces.status.complete must have 1 rows');
    const unsupportedStatus = {...output.status, iterationCount: view('unwritten', 'uint32', 1)};
    expect(construct({output: {...output, status: unsupportedStatus}})).toThrow(
      /^street-parcel-extraction output.status.iterationCount has no writer/
    );
    expect(construct(changeGeometry({positions: network.pieces.geometry.positions}))).toThrow(
      /street-parcel-extraction .*output.geometry.positions conflicts with network.pieces.geometry.positions/
    );
    expect(
      construct({
        output: {
          ...output,
          geometry: {...output.geometry, positions: view('32-vertices', 'float32x2', 32)},
          boundaryHalfEdges: network.topology.neighbors
        }
      })
    ).toThrow(
      /street-parcel-extraction .*output.boundaryHalfEdges conflicts with network.topology.neighbors/
    );
    expect(construct(changeGeometry({polygonOffsets: output.geometry.featureOffsets}))).toThrow(
      /street-parcel-extraction .*output.geometry.(featureOffsets|polygonOffsets)/
    );
  } finally {
    device.destroy();
  }
});

it('captures nested views and declares the shared half-edge walk and bounded publication kernels', () => {
  const {device, graph, view, network, output} = createFixture();
  try {
    const contributor = new GPUStreetParcelExtraction({network, output});
    const originalPositions = network.pieces.geometry.positions;
    const originalSourceCertificate = network.pieces.status.complete;
    const originalComplete = output.status.complete;
    network.pieces.geometry.positions = view('replacement-positions', 'float32x2', 1);
    output.status.complete = view('replacement-status', 'uint32', 1);
    network.pieces.status.complete = view('replacement-source-status', 'uint32', 1);
    expect(contributor.props.network.pieces.geometry.positions).toBe(originalPositions);
    expect(contributor.props.network.pieces.status.complete).toBe(originalSourceCertificate);
    expect(contributor.props.output.status.complete).toBe(originalComplete);
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
    expect(new Set(nodes.map(node => node.id)).size).toBe(nodes.length);
    expect(nodes.some(node => node.id.startsWith('street-parcel-extraction-prune-'))).toBe(true);
    expect(nodes.some(node => node.id === 'street-parcel-extraction-walk-match')).toBe(true);
    expect(nodes.some(node => node.id === 'street-parcel-extraction-simple-split-walks')).toBe(
      true
    );
    expect(nodes.some(node => node.id === 'street-parcel-extraction-simple-assign-holes')).toBe(
      true
    );
    const adapterNodes = nodes.filter(
      node =>
        ![
          'prune',
          'walk',
          'boundaries',
          'ring-sort',
          'vertex-scan',
          'shell-scan',
          'simple-sort-vertices',
          'simple-vertex-ranks',
          'simple-shell-index'
        ].some(stage => node.id.startsWith(`street-parcel-extraction-${stage}-`))
    );
    const sources = getParsedKernelSources(adapterNodes);
    for (const {id, source} of sources.configurations) {
      expect(getStorageBindingCount(source), id).toBeLessThanOrEqual(8);
    }
    expect(sources.get('street-parcel-extraction-street-half-edges')).toContain(
      'upperBoundPieceOffsets('
    );
    expect(sources.get('street-parcel-extraction-fit-whole-parcels')).toContain(
      'lowerBoundSortedKeys('
    );
    expect(sources.get('street-parcel-extraction-publish-boundary')).toContain(
      'upperBoundVertexScan('
    );
  } finally {
    device.destroy();
  }
});

it('uses the same indexed shell traversal in ring assembly and parcel extraction', () => {
  const {device, graph, view, network, output} = createFixture();
  try {
    // Two half-edges per stored position and room for a closing vertex per walk.
    const ringCapacity = 4 * network.pieces.geometry.positions.length;
    const index = getRingShellIndexNodes(graph, {
      id: 'shared-traversal-fixture',
      operation: 'GPUSegmentRingAssembly',
      bounds: view('index-bounds', 'float32', 4 * ringCapacity),
      areas: view('index-areas', 'float32', ringCapacity),
      isHole: view('index-is-hole', 'uint32', ringCapacity),
      count: view('index-ring-count', 'uint32', 1)
    });
    const assemblyNodes = new GPUSegmentRingAssembly({
      id: 'shared-traversal-assembly',
      endpoints: view('assembly-endpoints', 'float32x4', 8),
      output: {
        ringOffsets: view('assembly-offsets', 'uint32', ringCapacity + 1),
        positions: view('assembly-positions', 'float32x2', 16),
        ringShells: view('assembly-shells', 'uint32', ringCapacity),
        status: {
          count: view('assembly-count', 'uint32', 1),
          overflow: view('assembly-overflow', 'uint32', 1)
        }
      }
    }).getCommandNodes(graph);
    const parcelNodes = new GPUStreetParcelExtraction({network, output}).getCommandNodes(graph);
    const assemblyKernel = 'shared-traversal-assembly-ring-shells';
    const parcelKernel = 'street-parcel-extraction-simple-assign-holes';
    const sources = getParsedKernelSources([
      ...assemblyNodes.filter(node => node.id === assemblyKernel),
      ...parcelNodes.filter(node => node.id === parcelKernel)
    ]);
    const traversal = index.candidateTraversalWGSL.trim();
    expect(sources.get(assemblyKernel)).toContain(traversal);
    expect(sources.get(parcelKernel)).toContain(traversal);
    expect(sources.get(assemblyKernel)).toContain('findShell(node, holeBounds)');
    expect(sources.get(parcelKernel)).toContain('findShell(cursor, holeBounds)');
  } finally {
    device.destroy();
  }
});
