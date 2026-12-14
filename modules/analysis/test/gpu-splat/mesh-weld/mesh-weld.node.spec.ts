// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {GPUMeshExpansion} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-expansion';
import {
  GPUMeshWeld,
  type GPUMeshWeldProps
} from '../../../src/splat-analysis/mesh-weld/gpu-mesh-weld';
import {getGPUMeshWeldParameterValues} from '../../../src/splat-analysis/mesh-weld/mesh-weld-parameters';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {makeSpatialFixture} from '../../spatial-test-utils';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  EXPANSION_STATUS_FIELDS,
  getStatusViews,
  INDEXED_STATUS_FIELDS,
  makeExpansionOutput,
  makePackedCompactStatusPair,
  makeStatusStorage,
  makeWeldOutput,
  MESH_FRAME,
  WELD_STATUS_FIELDS
} from './mesh-weld-fixture';
import {
  EXACT_QUOTIENT_SOUP,
  expandMeshOnCPU,
  weldMeshOnCPU,
  WELD_SOUP
} from './mesh-weld-reference';
import {TRIMESH_WELD_FIXTURE} from './trimesh-weld-fixture';

it('matches the normalized position-only trimesh 4.6.13 fixture', () => {
  const {inputTriangleCount, vertexSourceRows, triangles} = TRIMESH_WELD_FIXTURE;
  const actual = weldMeshOnCPU(WELD_SOUP, inputTriangleCount, 1, 12, 6);
  expect(actual.vertexSourceRows).toEqual(vertexSourceRows);
  expect(actual.triangles).toEqual(triangles);
});

it('filters the whole unkeyable face and skips faces that need omitted vertices', () => {
  const result = weldMeshOnCPU(WELD_SOUP, 5, 1, 12, 6);
  expect(result.vertexSourceRows).toEqual(TRIMESH_WELD_FIXTURE.vertexSourceRows);
  expect(result.triangles).toEqual(TRIMESH_WELD_FIXTURE.triangles);
  expect(result.triangleSourceRows).toEqual([0, 1, 2, 3]);
  expect(result.requiredVertexCount).toBe(7);
  expect(result.requiredCount).toBe(4);
  expect(result.invalidCount).toBe(1);
  expect(result.overflow).toBe(0);
  expect(Object.is(result.positions[7], -0)).toBe(true);
  expect(result.positions.every(Number.isFinite)).toBe(true);

  const clipped = weldMeshOnCPU(WELD_SOUP, 5, 1, 5, 4);
  expect(clipped.triangles).toEqual([0, 2, 4, 2, 2, 3]);
  expect(clipped.triangleSourceRows).toEqual([0, 2]);
  expect(clipped.requiredCount).toBe(4);
  expect(clipped.requiredVertexCount).toBe(7);
  expect(clipped.overflow).toBe(1);
  expect(weldMeshOnCPU(WELD_SOUP, 0, 1, 0, 0)).toEqual({
    positions: [],
    triangles: [],
    vertexSourceRows: [],
    triangleSourceRows: [],
    requiredVertexCount: 0,
    requiredCount: 0,
    invalidCount: 0,
    overflow: 0
  });
});

it('rounds the exact float32-input quotient before assigning a weld key', () => {
  const spacing = Math.fround(0.1);
  expect(0.75 / spacing).toBeLessThan(7.5);
  expect(Math.fround(0.75 / spacing)).toBe(7.5);
  const result = weldMeshOnCPU(EXACT_QUOTIENT_SOUP, 1, spacing, 3, 1);
  expect(result.vertexSourceRows).toEqual([0, 2]);
  expect(result.triangles).toEqual([0, 0, 1]);
});

it('gathers indexed positions in winding order and rejects triangles that touch inactive vertices', () => {
  const positions = Float32Array.of(2, 0, 1, 0, 1, 0, -2, 0, 0, 9, 9, 9);
  const triangles = Uint32Array.of(2, 0, 1, 0, 3, 1, 1, 1, 0, 0, 1, 2);
  const result = expandMeshOnCPU(positions, triangles, 3, 3, 2);
  expect(result).toEqual({
    positions: [-2, 0, 0, 2, 0, 1, 0, 1, 0, 0, 1, 0, 0, 1, 0, 2, 0, 1],
    triangleSourceRows: [0, 2],
    requiredCount: 2,
    invalidCount: 1,
    overflow: 0
  });
  expect(expandMeshOnCPU(positions, triangles, 3, 3, 1).overflow).toBe(1);
  expect(expandMeshOnCPU(positions, triangles, 0, 0, 0).requiredCount).toBe(0);
  expect(expandMeshOnCPU(positions.subarray(0, 9), triangles.subarray(0, 3), 4, 2, 2)).toEqual({
    positions: [-2, 0, 0, 2, 0, 1, 0, 1, 0],
    triangleSourceRows: [0],
    requiredCount: 1,
    invalidCount: 0,
    overflow: 0
  });
  expect(expandMeshOnCPU(positions.subarray(0, 9), triangles.subarray(3, 6), 4, 2, 2)).toEqual({
    positions: [],
    triangleSourceRows: [],
    requiredCount: 0,
    invalidCount: 1,
    overflow: 0
  });
});

function makeWeldProps(fixture: ReturnType<typeof makeSpatialFixture>, inputTriangles = 6) {
  const inputStatus = makeStatusStorage(fixture, [
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow',
    'precisionCullCount',
    'unresolvedCount',
    'complete',
    'approximation'
  ] as const);
  const destination = makeWeldOutput(fixture, 12, 6);
  const props: GPUMeshWeldProps = {
    id: 'weld-validation',
    input: {
      positions: createTransientView(fixture.graph, 'soup', 'float32x3', inputTriangles * 3),
      status: getStatusViews(inputStatus)
    },
    frame: MESH_FRAME,
    weldTolerance: 1,
    output: destination.output
  };
  return {props, destination};
}

it('validates weld tolerance, packed geometry, status and aliasing at construction', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props, destination} = makeWeldProps(fixture);
    const {input, output} = props;
    expect(Array.from(getGPUMeshWeldParameterValues(0.3))).toEqual([Math.fround(0.3)]);
    for (const weldTolerance of [0, -1, Infinity, NaN, 2 ** -127, 2 ** 128]) {
      expect(() => new GPUMeshWeld({...props, weldTolerance})).toThrow(
        /^weld-validation weldTolerance must be a finite number in/
      );
    }
    expect(() => new GPUMeshWeld({...props, weldTolerance: undefined})).toThrow(
      /^weld-validation weldTolerance must be supplied as a positive normal float32/
    );
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          parameters: createTransientView(fixture.graph, 'bad-parameters', 'float32', 2)
        })
    ).toThrow(/^weld-validation parameters must have 1 rows/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          parameters: input.status.count as unknown as GraphDataView<'float32'>
        })
    ).toThrow(/^weld-validation parameters must be packed, uint32-aligned float32/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          input: {...input, positions: input.status.count as unknown as GraphDataView<'float32x3'>}
        })
    ).toThrow(/^weld-validation input\.positions must be packed, uint32-aligned float32x3/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          input: {
            ...input,
            positions: createTransientView(fixture.graph, 'fractional-soup', 'float32x3', 4)
          }
        })
    ).toThrow(
      /^weld-validation input\.positions\.length \/ 3 \(triangle capacity\) must be an integer/
    );
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          frame: {
            ...MESH_FRAME,
            spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}
          }
        })
    ).toThrow(/^weld-validation .*longitude-latitude/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          frame: {...MESH_FRAME, units: ['native', 'meters', 'native']}
        })
    ).toThrow(/^weld-validation frame\.units must share one linear scale/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          input: {...input, status: {...input.status, complete: output.vertexSourceRows}}
        })
    ).toThrow(/^weld-validation input\.status\.complete must have 1 rows/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          input: {...input, status: {...input.status, count: undefined!}}
        })
    ).toThrow(/^weld-validation input\.status\.count must give one packed uint32 row/);
    for (const name of WELD_STATUS_FIELDS) {
      expect(
        () =>
          new GPUMeshWeld({
            ...props,
            output: {...output, status: {...output.status, [name]: undefined}}
          })
      ).toThrow(`weld-validation output.status.${name} must give one packed uint32 row`);
    }
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {
            ...output,
            status: {...output.status, iterationCount: undefined} as typeof output.status
          }
        })
    ).toThrow(/^weld-validation output\.status\.iterationCount is unsupported/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {...output, triangles: output.positions as unknown as GraphDataView<'uint32x3'>}
        })
    ).toThrow(/^weld-validation triangles must be packed, uint32-aligned uint32x3/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {...output, vertexSourceRows: output.status.count}
        })
    ).toThrow(/^weld-validation vertexSourceRows must have 12 rows/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {...output, triangleSourceRows: output.status.count}
        })
    ).toThrow(/^weld-validation triangleSourceRows must have 6 rows/);
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          input: {...input, positions: destination.positions.view}
        })
    ).toThrow(
      /^weld-validation outputs must not share buffers with inputs: output\.positions conflicts with input\.positions/
    );
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {...output, status: {...output.status, complete: output.status.count}}
        })
    ).toThrow(
      /^weld-validation .*output\.status\.(?:complete|count).*output\.status\.(?:complete|count)/
    );
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('validates expansion shape and named status, snapshots views, and checks graph ownership', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props} = makeWeldProps(fixture);
    const weld = new GPUMeshWeld(props);
    const {output} = makeExpansionOutput(fixture, 4);
    const expansionProps = {id: 'expansion-validation', input: weld.mesh, output};
    expect(
      () =>
        new GPUMeshExpansion({
          ...expansionProps,
          output: {
            ...output,
            positions: createTransientView(fixture.graph, 'bad-soup-capacity', 'float32x3', 5)
          }
        })
    ).toThrow(
      /^expansion-validation output\.positions\.length \/ 3 \(triangle capacity\) must be an integer/
    );
    expect(
      () =>
        new GPUMeshExpansion({
          ...expansionProps,
          output: {...output, triangleSourceRows: weld.mesh.status.count}
        })
    ).toThrow(/^expansion-validation output\.triangleSourceRows must have 4 rows/);
    for (const name of EXPANSION_STATUS_FIELDS) {
      expect(
        () =>
          new GPUMeshExpansion({
            ...expansionProps,
            output: {...output, status: {...output.status, [name]: undefined}}
          })
      ).toThrow(`expansion-validation output.status.${name} must give one packed uint32 row`);
    }
    expect(
      () =>
        new GPUMeshExpansion({
          ...expansionProps,
          output: {
            ...output,
            status: {...output.status, approximation: undefined} as typeof output.status
          }
        })
    ).toThrow(/^expansion-validation output\.status\.approximation is unsupported/);
    expect(
      () =>
        new GPUMeshExpansion({
          ...expansionProps,
          output: {...output, positions: weld.mesh.positions}
        })
    ).toThrow(/^expansion-validation outputs must not share buffers with inputs/);
    const mutableInput = {...weld.mesh, status: {...weld.mesh.status}};
    const expansion = new GPUMeshExpansion({...expansionProps, input: mutableInput});
    const foreign = new GPUCommandGraph(device);
    expect(() => expansion.getCommandNodes(foreign)).toThrow(
      /^expansion-validation views must belong to the target graph/
    );
    mutableInput.positions = createTransientView(foreign, 'foreign-positions', 'float32x3', 12);
    mutableInput.status.count = createTransientView(foreign, 'foreign-count', 'uint32', 1);
    const nodes = expansion.getCommandNodes(fixture.graph);
    expect(nodes.length).toBeLessThanOrEqual(expansion.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get('expansion-validation-mark-faces')).toContain('inputInfoOffset + 2u');
    for (const {id, source, constants} of kernels.configurations) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('rejects status accessors that replace an already captured count destination', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props} = makeWeldProps(fixture);
    const mesh = new GPUMeshWeld(props).mesh;
    const {output} = makeExpansionOutput(fixture, 4);
    const redirectCount = <
      Status extends {count: GraphDataView<'uint32'>; overflow: GraphDataView<'uint32'>}
    >(
      status: Status
    ) => {
      const destinations = {...status};
      Object.defineProperty(destinations, 'overflow', {
        enumerable: true,
        get() {
          destinations.count = status.overflow;
          return status.overflow;
        }
      });
      return destinations;
    };
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {...props.output, status: redirectCount(props.output.status)}
        })
    ).toThrow(/^weld-validation output\.status\.count changed while output\.status was being read/);
    expect(
      () =>
        new GPUMeshExpansion({
          input: mesh,
          output: {...output, status: redirectCount(output.status)}
        })
    ).toThrow(
      /^gpu-mesh-expansion output\.status\.count changed while output\.status was being read/
    );
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('bounds the declared node count on the radix route and keeps the integer quantizer in WGSL', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props} = makeWeldProps(fixture, 87);
    const weld = new GPUMeshWeld(props);
    const nodes = weld.getCommandNodes(fixture.graph);
    expect(nodes.some(node => node.id.includes('radix'))).toBe(true);
    expect(nodes.length).toBeLessThanOrEqual(weld.estimatedCommandNodeCount);
    const kernels = getParsedKernelSources(nodes);
    expect(kernels.get('weld-validation-keys')).toContain('twiceRemainder == spacingMantissa');
    expect(kernels.get('weld-validation-scatter-vertices')).toContain('sourceCorner');
    for (const {id, source, constants} of kernels.configurations.filter(
      kernel => !kernel.id.startsWith('weld-validation-internal-')
    )) {
      expect(auditWGSLModule(source, constants), id).toEqual([]);
    }
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('requires graph ownership even for geometry and companions with no dispatch binding', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  const foreign = new GPUCommandGraph(device);
  try {
    const {props} = makeWeldProps(fixture, 0);
    const foreignPositions = createTransientView(foreign, 'foreign-positions', 'float32x3', 12);
    const foreignTriangles = createTransientView(foreign, 'foreign-triangles', 'uint32x3', 0);
    const foreignSourceRows = createTransientView(foreign, 'foreign-source-rows', 'uint32', 12);
    const foreignTriangleRows = createTransientView(foreign, 'foreign-face-rows', 'uint32', 0);
    const foreignStatus = createTransientView(foreign, 'foreign-status', 'uint32', 1);
    const weld = new GPUMeshWeld({
      ...props,
      output: {...props.output, positions: foreignPositions}
    });
    expect(() => weld.getCommandNodes(fixture.graph)).toThrow(
      /^weld-validation views must belong to the target graph/
    );
    const status = getStatusViews(makeStatusStorage(fixture, INDEXED_STATUS_FIELDS));
    const smoothing = getStatusViews(
      makeStatusStorage(fixture, ['iterationCount', 'converged', 'iterationLimitReached'] as const)
    );
    const mesh = {
      frame: MESH_FRAME,
      positions: props.output.positions,
      triangles: createTransientView(fixture.graph, 'empty-triangles', 'uint32x3', 0),
      status
    };
    const {output} = makeExpansionOutput(fixture, 4);
    const variants = [
      {...mesh, positions: foreignPositions},
      {...mesh, triangles: foreignTriangles},
      {...mesh, normals: foreignPositions},
      {...mesh, vertexSourceRows: foreignSourceRows},
      {...mesh, triangleSourceRows: foreignTriangleRows},
      {...mesh, status: {...status, ...smoothing, iterationCount: foreignStatus}},
      {...mesh, status: {...status, ...smoothing, converged: foreignStatus}}
    ];
    for (const input of variants) {
      expect(() => new GPUMeshExpansion({input, output}).getCommandNodes(fixture.graph)).toThrow(
        /^gpu-mesh-expansion views must belong to the target graph/
      );
    }
    expect(() =>
      new GPUMeshExpansion({
        input: mesh,
        output: {...output, positions: foreignPositions}
      }).getCommandNodes(fixture.graph)
    ).toThrow(/^gpu-mesh-expansion views must belong to the target graph/);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('preflights the weld key pass and expansion smoothing before any scratch declaration', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    Object.assign(device.limits, {maxStorageBuffersPerShaderStage: 7});
    const {props} = makeWeldProps(fixture);
    // Only the nonempty key pass reaches eight storage bindings on this input.
    const input = {
      positions: props.input.positions,
      status: {
        count: props.input.status.count,
        requiredCount: props.input.status.requiredCount,
        overflow: props.input.status.overflow
      }
    };
    expect(() => new GPUMeshWeld({...props, input}).getCommandNodes(fixture.graph)).toThrow(
      /^weld-validation storage bindings per kernel must be at most 7/
    );
    const emptySoup = createTransientView(fixture.graph, 'empty-soup', 'float32x3', 0);
    const correctedWeld = new GPUMeshWeld({...props, input: {...input, positions: emptySoup}});
    expect(correctedWeld.getCommandNodes(fixture.graph)).toHaveLength(4);

    const {output} = makeExpansionOutput(fixture, 4);
    const geometry = correctedWeld.mesh;
    const smoothing = getStatusViews(
      makeStatusStorage(fixture, ['iterationCount', 'converged', 'iterationLimitReached'] as const)
    );
    const withSmoothing = {...geometry, status: {...geometry.status, ...smoothing}};
    expect(() =>
      new GPUMeshExpansion({input: withSmoothing, output}).getCommandNodes(fixture.graph)
    ).toThrow(/^gpu-mesh-expansion storage bindings per kernel must be at most 7/);
    const correctedExpansion = new GPUMeshExpansion({input: geometry, output});
    expect(correctedExpansion.getCommandNodes(fixture.graph).length).toBeGreaterThan(0);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('checks both dispatch domains before reserving scratch IDs', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props} = makeWeldProps(fixture, 87);
    const weld = new GPUMeshWeld(props);
    const {output} = makeExpansionOutput(fixture, 4);
    const input = {
      frame: weld.mesh.frame,
      positions: weld.mesh.positions,
      triangles: createTransientView(fixture.graph, 'dispatch-triangles', 'uint32x3', 257),
      status: weld.mesh.status
    };
    const expansion = new GPUMeshExpansion({input, output});
    Object.assign(device.limits, {maxComputeWorkgroupsPerDimension: 1});
    expect(() => weld.getCommandNodes(fixture.graph)).toThrow(
      /^weld-validation requires 2 workgroups/
    );
    expect(() => expansion.getCommandNodes(fixture.graph)).toThrow(
      /^gpu-mesh-expansion requires 2 workgroups/
    );
    Object.assign(device.limits, {maxComputeWorkgroupsPerDimension: 2});
    expect(weld.getCommandNodes(fixture.graph).length).toBeGreaterThan(0);
    expect(expansion.getCommandNodes(fixture.graph).length).toBeGreaterThan(0);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});

it('rejects aligned overlap within each status dispatch while accepting packed words across dispatches', () => {
  const device = createNullWebGPUDevice();
  const fixture = makeSpatialFixture(device);
  try {
    const {props} = makeWeldProps(fixture);
    const {output} = makeExpansionOutput(fixture, 4);
    const {count, overflow} = getStatusViews(makePackedCompactStatusPair(fixture));
    const weld = new GPUMeshWeld({
      ...props,
      output: {...props.output, status: {...props.output.status, count, overflow}}
    });
    const expandedStatus = getStatusViews(makePackedCompactStatusPair(fixture));
    for (const [first, second] of [
      ['count', 'requiredCount'],
      ['overflow', 'complete']
    ] as const) {
      expect(
        () =>
          new GPUMeshWeld({
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, [first]: count, [second]: overflow}
            }
          })
      ).toThrow(/^weld-validation .*aligned binding/);
      expect(
        () =>
          new GPUMeshExpansion({
            input: weld.mesh,
            output: {
              ...output,
              status: {
                ...output.status,
                [first]: expandedStatus.count,
                [second]: expandedStatus.overflow
              }
            }
          })
      ).toThrow(/^gpu-mesh-expansion .*aligned binding/);
    }
    expect(
      () =>
        new GPUMeshWeld({
          ...props,
          output: {
            ...props.output,
            status: {
              ...props.output.status,
              vertexCount: count,
              requiredVertexCount: overflow
            }
          }
        })
    ).toThrow(/^weld-validation .*aligned binding/);
    expect(weld.getCommandNodes(fixture.graph).length).toBeGreaterThan(0);
    const expansion = new GPUMeshExpansion({
      input: weld.mesh,
      output: {...output, status: {...output.status, ...expandedStatus}}
    });
    expect(expansion.getCommandNodes(fixture.graph).length).toBeGreaterThan(0);
  } finally {
    fixture.destroy();
    device.destroy();
  }
});
