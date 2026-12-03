// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {describe, expect, it} from 'vitest';
import {
  getGPUSplatWalkableSurfaceLatticeParameterValues,
  getGPUSplatWalkableSurfaceParameterValues,
  GPUSplatWalkableSurface,
  type GPUSplatWalkableSurfaceCapsules,
  type GPUSplatWalkableSurfaceCollisionOutput,
  type GPUSplatWalkableSurfaceProps
} from '../../../src/splat-analysis/walkable-surface/index';
import {auditWGSLModule} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  CONTACT_BAND_CAPSULES,
  CONTACT_BAND_SPLATS,
  NAVIGATION_CAPSULES,
  NAVIGATION_RASTER,
  NAVIGATION_SETTINGS,
  NAVIGATION_SPLATS,
  referenceCapsuleCollisions,
  referenceWalkableRaster,
  type ReferenceRaster
} from './splat-walkable-surface-oracle';

function getFixture(sceneCount = 2, capsuleCount = 3, raster: ReferenceRaster = NAVIGATION_RASTER) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    rows: number
  ) => createTransientView(graph, name, format, rows);
  const word = (name: string) => view(name, 'uint32', 1);
  const capsules: GPUSplatWalkableSurfaceCapsules = {
    search: 'exhaustive',
    positions: view('capsule-positions', 'float32x3', capsuleCount),
    radii: view('capsule-radii', 'float32', capsuleCount),
    halfLengths: view('capsule-half-lengths', 'float32', capsuleCount)
  };
  const collisions: GPUSplatWalkableSurfaceCollisionOutput = {
    collides: view('collides', 'uint32', capsuleCount),
    validity: view('collision-validity', 'uint32', capsuleCount),
    status: {
      invalidCount: word('capsule-invalid-count'),
      unresolvedCount: word('capsule-unresolved-count'),
      complete: word('capsule-complete')
    }
  };
  const cellCount = raster.grid.width * raster.grid.height;
  const props: GPUSplatWalkableSurfaceProps = {
    ...raster,
    grid: {...raster.grid},
    scene: {
      positions: view('positions', 'float32x3', sceneCount),
      scales: view('scales', 'float32x3', sceneCount),
      rotations: view('rotations', 'float32x4', sceneCount),
      opacities: view('opacities', 'float32', sceneCount),
      mask: view('mask', 'uint32', sceneCount)
    },
    capsules,
    output: {
      occupancy: view('occupancy', 'uint32', cellCount * raster.layerCount),
      elevation: view('elevation', 'float32', cellCount),
      slowness: view('slowness', 'float32', cellCount),
      validity: view('validity', 'uint32', cellCount),
      regionLabels: view('region-labels', 'uint32', cellCount),
      status: {
        invalidCount: word('invalid-count'),
        unresolvedCount: word('unresolved-count'),
        candidateOverflow: word('candidate-overflow'),
        approximation: word('approximation'),
        iterationCount: word('iteration-count'),
        converged: word('converged'),
        iterationLimitReached: word('iteration-limit-reached'),
        complete: word('complete')
      },
      collisions
    }
  };
  return {device, graph, view, props, capsules, collisions};
}

describe('GPUSplatWalkableSurface construction', () => {
  it('enforces raster shape, metric, layer and command bounds', () => {
    const {props, device} = getFixture();
    try {
      const cases: [Partial<GPUSplatWalkableSurfaceProps>, RegExp][] = [
        [{grid: undefined}, /grid must contain dimensions and an affine/],
        [
          {grid: {...props.grid, affine: [] as unknown as typeof props.grid.affine}},
          /grid.affine must have six coefficients/
        ],
        [{grid: {...props.grid, width: 0}}, /grid dimensions must be positive integers/],
        [{grid: {...props.grid, width: 4097}}, /grid.width.*4096/],
        [{grid: {...props.grid, height: 4097}}, /grid.height.*4096/],
        [
          {grid: {...props.grid, width: 1024, height: 1025}, layerCount: 4},
          /grid\.width \* grid\.height \* layerCount must be at most 4194304$/
        ],
        [{grid: {...props.grid, affine: [1, 0.1, 0, 0, -1, 2]}}, /grid.affine.*axis-aligned/],
        [{grid: {...props.grid, affine: [0, 0, 0, 0, -1, 2]}}, /abs\(grid.affine\[0\]\).*finite/],
        [{grid: {...props.grid, affine: [1, 0, 0, 0, 0, 2]}}, /abs\(grid.affine\[4\]\).*finite/],
        [{grid: {...props.grid, affine: [1, 0, -65537, 0, 1, 0]}}, /grid.affine\[2\].*finite/],
        [{grid: {...props.grid, affine: [1, 0, 0, 0, 1, -65537]}}, /grid.affine\[5\].*finite/],
        [
          {grid: {...props.grid, affine: [1, 0, 65535, 0, 1, 0]}},
          /grid final column center.*finite/
        ],
        [{grid: {...props.grid, affine: [1, 0, 0, 0, 1, 65535]}}, /grid final row center.*finite/],
        [
          {grid: {...props.grid, pixelInterpretation: 'unknown' as 'point'}},
          /grid.pixelInterpretation must be/
        ],
        [{layerCount: 65}, /layerCount.*64/],
        [{layerHeight: 0}, /layerHeight.*finite/],
        [{minimumElevation: Infinity}, /minimumElevation.*finite/],
        [{minimumElevation: 65536}, /minimumElevation \+ layerCount \* layerHeight/],
        [{maximumReachCells: 9}, /maximumReachCells.*8/],
        [{maximumIterations: 0}, /maximumIterations.*1024/],
        [
          {spatialContext: {coordinateSpace: 'planar', metric: 'native'}},
          /spatialContext.units must be meters/
        ]
      ];
      for (const [changed, expected] of cases) {
        expect(() => new GPUSplatWalkableSurface({...props, ...changed})).toThrow(
          new RegExp(`^gpu-splat-walkable-surface ${expected.source}`)
        );
      }
    } finally {
      device.destroy();
    }
  });

  it('validates the frame packer and its layout', () => {
    const settings = {...NAVIGATION_SETTINGS, maximumSlopeDegrees: 60};
    expect(Array.from(getGPUSplatWalkableSurfaceParameterValues(settings))).toEqual([
      1,
      0.25,
      0.5,
      0.25,
      Math.fround(0.9),
      2,
      0,
      1.25
    ]);
    expect(
      Array.from(
        getGPUSplatWalkableSurfaceLatticeParameterValues(
          NAVIGATION_RASTER.grid,
          -2,
          0.5,
          NAVIGATION_RASTER.layerCount
        )
      )
    ).toEqual([0, 2, 1, -1, 0.5, -2, 0.5]);
    for (const [overrides, name] of [
      [{sigmaLevel: 0}, 'sigmaLevel'],
      [{minimumOpacity: 1.01}, 'minimumOpacity'],
      [{minimumOpacity: 2 ** -149}, 'minimumOpacity'],
      [{maximumSlopeDegrees: 90}, 'maximumSlopeDegrees'],
      [{maximumStepHeight: -1}, 'maximumStepHeight'],
      [{minimumHeadroom: 0}, 'minimumHeadroom'],
      [{flatSlowness: NaN}, 'flatSlowness'],
      [{minimumFloorElevation: -Infinity}, 'minimumFloorElevation'],
      [{maximumFloorElevation: 65537}, 'maximumFloorElevation'],
      [{minimumFloorElevation: 2}, 'maximumFloorElevation']
    ] as const) {
      expect(() => getGPUSplatWalkableSurfaceParameterValues({...settings, ...overrides})).toThrow(
        new RegExp(`^gpu-splat-walkable-surface ${name} must be`)
      );
    }
  });

  it('rejects mismatched, overlapping and unsupported destinations and capsule inputs', () => {
    const {props, capsules, collisions, view, device} = getFixture();
    try {
      expect(
        () => new GPUSplatWalkableSurface({...props, parameters: view('short', 'float32', 7)})
      ).toThrow(/^gpu-splat-walkable-surface parameters must have 8 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            latticeParameters: view('short-lattice', 'float32', 6)
          })
      ).toThrow(/^gpu-splat-walkable-surface latticeParameters must have 7 rows/);
      const wrongFormat = view('wrong-format', 'uint32', 8) as unknown as typeof props.parameters;
      expect(() => new GPUSplatWalkableSurface({...props, parameters: wrongFormat})).toThrow(
        /^gpu-splat-walkable-surface parameters must be packed, uint32-aligned float32 GPU data/
      );
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            scene: {...props.scene, scales: view('short-scales', 'float32x3', 1)}
          })
      ).toThrow(/^gpu-splat-walkable-surface scene.scales must have 2 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {
              ...props.output,
              status: {...props.output.status, complete: props.output.validity}
            }
          })
      ).toThrow(/^gpu-splat-walkable-surface output.status.complete must have 1 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, occupancy: props.output.validity}
          })
      ).toThrow(/^gpu-splat-walkable-surface output.occupancy must have 128 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, regionLabels: props.output.validity}
          })
      ).toThrow(
        /^gpu-splat-walkable-surface .*output.regionLabels.*overlap|^gpu-splat-walkable-surface .*overlap.*output.regionLabels/
      );
      const output = {
        ...props.output,
        status: {...props.output.status, uncertainCount: props.output.status.complete}
      };
      expect(() => new GPUSplatWalkableSurface({...props, output})).toThrow(
        /^gpu-splat-walkable-surface output.status.uncertainCount.*(unsupported|supported)/
      );
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, collisions: undefined}
          })
      ).toThrow(
        /^gpu-splat-walkable-surface capsules and output.collisions must be supplied together/
      );
      const invalidSearch = 'indexed' as typeof capsules.search;
      expect(
        () =>
          new GPUSplatWalkableSurface({...props, capsules: {...capsules, search: invalidSearch}})
      ).toThrow(/^gpu-splat-walkable-surface capsules.search must be 'exhaustive'/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            capsules: {...capsules, radii: view('long-radius', 'float32', 4)}
          })
      ).toThrow(/^gpu-splat-walkable-surface capsules.radii must have 3 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            capsules: {...capsules, halfLengths: view('short-length', 'float32', 2)}
          })
      ).toThrow(/^gpu-splat-walkable-surface capsules.halfLengths must have 3 rows/);
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, collisions: {...collisions, collides: props.output.validity}}
          })
      ).toThrow(/^gpu-splat-walkable-surface output.collisions.collides must have 3 rows/);
    } finally {
      device.destroy();
    }
  });

  it('refuses aliases with unconsumed scene attribute buffers', () => {
    const raster = {...NAVIGATION_RASTER, grid: {...NAVIGATION_RASTER.grid, width: 1, height: 1}};
    const {props, device, graph, view} = getFixture(1, 0, raster);
    try {
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            scene: {...props.scene, semanticIds: props.output.regionLabels}
          })
      ).toThrow(
        /^gpu-splat-walkable-surface .*output.regionLabels conflicts with scene.semanticIds/
      );
      const colors = view('colors', 'float32x4', 1);
      const labelInColors = graph.createDataView(colors.buffer, {
        format: 'uint32',
        length: 1,
        byteOffset: 4
      });
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            scene: {...props.scene, colors},
            output: {...props.output, regionLabels: labelInColors}
          })
      ).toThrow(/^gpu-splat-walkable-surface .*output.regionLabels conflicts with scene.colors/);
    } finally {
      device.destroy();
    }
  });

  it('refuses delegated binding and metadata errors before registering scratch', () => {
    const {props, device, graph, view} = getFixture();
    try {
      const words = view('shared-iteration-status', 'uint32', 65);
      const scalar = (byteOffset: number) =>
        graph.createDataView(words.buffer, {
          format: 'uint32',
          length: 1,
          byteOffset
        });
      for (const field of ['iterationCount', 'iterationLimitReached'] as const) {
        const output = {
          ...props.output,
          status: {...props.output.status, converged: scalar(0), [field]: scalar(256)}
        };
        expect(() => graph.add(new GPUSplatWalkableSurface({...props, output}))).toThrow(
          new RegExp(
            `^gpu-splat-walkable-surface output.status.${field} must not share a buffer with read-only output.status.converged`
          )
        );
      }
      expect(() =>
        graph.add(
          new GPUSplatWalkableSurface({
            ...props,
            grid: {...props.grid, level: -1}
          })
        )
      ).toThrow(/^gpu-splat-walkable-surface grid overview level must be a non-negative integer/);
      expect(() =>
        graph.add(
          new GPUSplatWalkableSurface({
            ...props,
            grid: {...props.grid, levelZeroOrigin: [0, Infinity]}
          })
        )
      ).toThrow(
        /^gpu-splat-walkable-surface grid levelZeroOrigin must contain two finite coordinates/
      );
      expect(() => graph.add(new GPUSplatWalkableSurface(props))).not.toThrow();
    } finally {
      device.destroy();
    }
  });

  it('rejects inherited status accessors without reading them', () => {
    const {props, collisions, device} = getFixture();
    try {
      let reads = 0;
      const inherited = {
        get overflow() {
          reads++;
          return props.output.status.complete;
        }
      };
      const status: typeof props.output.status = Object.assign(
        Object.create(inherited),
        props.output.status
      );
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, status}
          })
      ).toThrow(/^gpu-splat-walkable-surface output.status.overflow is unsupported/);
      const collisionStatus: typeof collisions.status = Object.assign(
        Object.create(inherited),
        collisions.status
      );
      expect(
        () =>
          new GPUSplatWalkableSurface({
            ...props,
            output: {...props.output, collisions: {...collisions, status: collisionStatus}}
          })
      ).toThrow(/^gpu-splat-walkable-surface output.collisions.status.overflow is unsupported/);
      expect(reads).toBe(0);
    } finally {
      device.destroy();
    }
  });

  it('enforces scene, capsule and pair bounds independently of device limits', () => {
    const cases = [
      [1_048_577, 1, /^gpu-splat-walkable-surface scene row count.*1048576/],
      [1, 65_537, /^gpu-splat-walkable-surface capsules row count.*65536/],
      [1025, 256, /^gpu-splat-walkable-surface scene row count \* capsules row count.*262144/]
    ] as const;
    for (const [sceneCount, capsuleCount, message] of cases) {
      const {props, device} = getFixture(sceneCount, capsuleCount);
      try {
        expect(() => new GPUSplatWalkableSurface(props)).toThrow(message);
      } finally {
        device.destroy();
      }
    }
  });

  it('snapshots shapes and ports, keeps a conservative node estimate and emits bounded WGSL', () => {
    const {props, capsules, device, graph} = getFixture();
    try {
      props.maximumIterations = 4;
      props.maximumReachCells = 2;
      const producer = new GPUSplatWalkableSurface(props);
      const originalOccupancy = props.output.occupancy;
      const originalRadius = capsules.radii;
      props.maximumIterations = 99;
      props.layerCount = 64;
      props.grid.width = 17;
      props.output.occupancy = props.output.regionLabels;
      capsules.radii = capsules.halfLengths;
      const nodes = producer.getCommandNodes(graph);
      expect(nodes.length).toBeLessThanOrEqual(producer.estimatedCommandNodeCount);
      const kernels = getParsedKernelSources(nodes).configurations;
      const findKernel = (suffix: string) => kernels.find(kernel => kernel.id.endsWith(suffix));
      const scatter = findKernel('-slice-ellipsoids');
      expect(scatter?.constants).toMatchObject({WIDTH: 8, HEIGHT: 2, LAYERS: 8, MAXIMUM_REACH: 2});
      expect(scatter?.source).toMatch(/atomicMax\(&voxels\[/);
      expect(findKernel('-test-capsule-pairs')?.source).toMatch(
        /lowerBound - CONTACT_ROUNDING_PAD/
      );
      expect(nodes.find(node => node.id.endsWith('-publish-occupancy'))?.resources).toContainEqual({
        buffer: originalOccupancy,
        usage: 'storage-read-write'
      });
      expect(nodes.find(node => node.id.endsWith('-test-capsule-pairs'))?.resources).toContainEqual(
        {buffer: originalRadius, usage: 'storage-read'}
      );
      const auditedSuffixes = [
        '-validate-lattice',
        '-prepare-scene',
        '-slice-ellipsoids',
        '-choose-floors',
        '-publish-slowness',
        '-validate-capsules',
        '-test-capsule-pairs'
      ];
      const auditedIds = auditedSuffixes.map(suffix => `${producer.id}${suffix}`);
      expect(kernels.map(kernel => kernel.id)).toEqual(expect.arrayContaining(auditedIds));
      for (const kernel of kernels.filter(entry => auditedIds.includes(entry.id))) {
        expect(auditWGSLModule(kernel.source, kernel.constants), kernel.id).toEqual([]);
      }
    } finally {
      device.destroy();
    }
  });
});

describe('walkable-surface oracle', () => {
  it('slices thin support, follows the signed affine and distinguishes clearance, step, and slope', () => {
    const result = referenceWalkableRaster(
      NAVIGATION_SPLATS,
      NAVIGATION_RASTER,
      NAVIGATION_SETTINGS
    );
    expect(result.validity).toEqual([1, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
    expect(result.regionLabels[1]).toBe(0);
    expect(result.regionLabels[6]).toBe(6);
    expect(result.regionLabels[8]).toBe(0);
    expect(result.elevation[0]).toBe(0.5625);
    expect(result.slowness[0]).toBe(2);
    expect(result.elevation[8]).toBeCloseTo(0.4767, 3);
    // The top of the first floor is above the layer-1 boundary and below its center.
    expect(result.occupancy[16]).toBe(1);
    expect(result.occupancy[32]).toBe(0);
    expect(result.occupancy[5]).toBe(0);
    const relaxed = referenceWalkableRaster(NAVIGATION_SPLATS, NAVIGATION_RASTER, {
      ...NAVIGATION_SETTINGS,
      minimumHeadroom: 0.1,
      maximumStepHeight: 0.65
    });
    expect(relaxed.regionLabels[2]).toBe(0);
  });

  it('selects the lowest eligible deck, and treats missing headroom above the grid as blocked', () => {
    const raster = {
      grid: {
        width: 1,
        height: 1,
        pixelInterpretation: 'point' as const,
        affine: [1, 0, 0, 0, 1, 0] as const
      },
      minimumElevation: 0,
      layerHeight: 0.5,
      layerCount: 6
    };
    const splats = [
      {center: [0, 0, 0.25] as const, scale: [0.2, 0.2, 0.125] as const},
      {center: [0, 0, 1.75] as const, scale: [0.2, 0.2, 0.125] as const}
    ];
    const settings = {...NAVIGATION_SETTINGS, maximumFloorElevation: 3};
    expect(referenceWalkableRaster(splats, raster, settings).elevation[0]).toBe(0.375);
    const upperSettings = {...settings, minimumFloorElevation: 1};
    expect(referenceWalkableRaster(splats, raster, upperSettings).elevation[0]).toBe(1.875);
    expect(
      referenceWalkableRaster(splats, {...raster, layerCount: 5}, upperSettings).validity
    ).toEqual([0]);
  });

  it('distinguishes capsule side, endcap, diagonal miss, tangency and rotated splats', () => {
    expect(
      referenceCapsuleCollisions(NAVIGATION_SPLATS, NAVIGATION_CAPSULES, NAVIGATION_SETTINGS)
    ).toEqual({collides: [1, 1, 0, 0, 1, 1, 0, 0], validity: [1, 1, 1, 1, 1, 1, 1, 0]});
  });

  it('includes the documented contact tolerance and an undecided sphere', () => {
    expect(
      referenceCapsuleCollisions(CONTACT_BAND_SPLATS, CONTACT_BAND_CAPSULES, NAVIGATION_SETTINGS)
    ).toEqual({collides: [1, 1, 0], validity: [1, 0, 1]});
  });
});
