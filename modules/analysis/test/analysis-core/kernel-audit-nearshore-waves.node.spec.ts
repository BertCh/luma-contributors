// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {expect, it} from 'vitest';
import {
  GPUNearshoreWaves,
  GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH,
  type GPUNearshoreWavesProps
} from '../../src/raster-analysis/index';
import {getGPUCommandNodeKernelSources} from '../../src/testing/gpu-contributor-test-utils';
import {createKernelAuditContext} from './kernel-audit/kernel-audit-context';
import {
  createNearshoreAuditProps,
  NEARSHORE_WAVES_AUDIT_CASES
} from './kernel-audit/cases-nearshore-waves';
import {registerKernelAudit} from './kernel-audit/register-kernel-audit';

registerKernelAudit('nearshore-waves', NEARSHORE_WAVES_AUDIT_CASES);

it('compiles the step order and indirect conditions with scalar-packed incident components', () => {
  const context = createKernelAuditContext('nearshore-graph-order');
  const contributor = new GPUNearshoreWaves(createNearshoreAuditProps(context, false));
  try {
    const nodes = contributor.getCommandNodes(context.graph);
    for (const node of nodes) {
      // The scheduler sees real resources and dependencies. The backend compute pipeline is
      // exercised separately by the shader audit and by the WebGPU tests.
      if (node.type !== 'compute') throw new Error('Expected a compute node');
      context.graph.add({...node, compile: () => ({encode: () => undefined})});
    }
    const compiled = context.graph.compile();
    try {
      const scheduled = compiled.preflight.nodes;
      const scheduledIds = scheduled.map(node => node.id);
      expect(new Set(scheduledIds)).toEqual(new Set(nodes.map(node => node.id)));
      const position = (stage: string) => scheduledIds.indexOf(`${contributor.id}-${stage}`);
      for (const [first, second] of [
        ['begin', 'reset'],
        ['reset', 'prepare'],
        ['prepare', 'arm'],
        ['components', 'arm'],
        ['arm', 'stage-1-faces'],
        ['stage-1-faces', 'stage-1-drain'],
        ['stage-1-drain', 'stage-1-rates'],
        ['stage-1-rates', 'stage-1-source'],
        ['stage-1-source', 'stage-1-lines-0'],
        ['stage-1-lines-0', 'stage-1-line-reduction-0-0'],
        ['stage-1-blend', 'stage-2-faces'],
        ['stage-2-blend', 'stage-3-faces'],
        ['stage-3-blend', 'trial-faces'],
        ['trial-rates', 'accept'],
        ['accept', 'complete'],
        ['complete', 'commit'],
        ['commit', 'publish'],
        ['publish', 'statistics-accumulate'],
        ['statistics-accumulate', 'statistics-publish'],
        ['publish', 'gauges'],
        ['complete', 'status']
      ]) {
        expect(position(first), `${first} must run before ${second}`).toBeLessThan(
          position(second)
        );
      }
      expect(scheduled.filter(node => node.condition?.source === 'gpu')).toHaveLength(
        contributor.estimatedCommandNodeCount - 7
      );
    } finally {
      compiled.destroy();
    }
  } finally {
    contributor.destroy();
    context.device.destroy();
  }
});

it('names invalid construction fields before capturing and converting props', () => {
  const context = createKernelAuditContext('nearshore-prop-errors');
  const props = createNearshoreAuditProps(context, false);
  try {
    const invalid = [
      [{output: undefined}, 'output must be a record'],
      [
        {elevation: {...props.elevation, storage: undefined}},
        'elevation.storage must provide a buffer band'
      ],
      [{solidSides: 'west'}, 'solidSides must be an array'],
      [{maximumDepth: '2'}, 'maximumDepth must be a finite number']
    ] as const;
    for (const [replacement, message] of invalid) {
      expect(
        // Invalid on purpose: each replacement breaks the declared prop type.
        () => new GPUNearshoreWaves({...props, ...replacement} as unknown as GPUNearshoreWavesProps)
      ).toThrow(`nearshore-waves ${message}`);
    }
  } finally {
    context.device.destroy();
  }
});

it('requires the extended view only for graphs reading per-frame Manning roughness', () => {
  const context = createKernelAuditContext('nearshore-manning-parameter');
  const props = createNearshoreAuditProps(context, false);
  try {
    expect(() => new GPUNearshoreWaves({...props, useManningParameter: true})).toThrow(
      'parameters must have at least 12 rows'
    );
    const parameters = context.view('float32', GPU_NEARSHORE_WAVES_MANNING_PARAMETER_LENGTH);
    const ordinary = context.construct(GPUNearshoreWaves, {...props, parameters});
    const extended = context.construct(GPUNearshoreWaves, {
      ...props,
      id: 'nearshore-manning-extended',
      parameters,
      useManningParameter: true
    });
    const blend = (contributor: GPUNearshoreWaves) =>
      getGPUCommandNodeKernelSources(contributor.getCommandNodes(context.graph)).find(
        kernel => kernel.id === `${contributor.id}-stage-1-blend`
      )?.source ?? '';
    try {
      const ordinaryBlend = blend(ordinary);
      expect(ordinaryBlend).toContain('fn manningRoughness()');
      expect(ordinaryBlend).not.toContain('settings[settingsOffset + 11u]');
      expect(blend(extended)).toContain('settings[settingsOffset + 11u]');
    } finally {
      extended.destroy();
      ordinary.destroy();
    }
  } finally {
    context.device.destroy();
  }
});

it('accepts the inclusive breaking cessation floor and rejects its next float32 neighbor', () => {
  const context = createKernelAuditContext('nearshore-breaking-cessation');
  const props = createNearshoreAuditProps(context, false);
  try {
    const contributor = new GPUNearshoreWaves({
      ...props,
      breakingCessationRatio: 0.01
    });
    contributor.destroy();
    const below = Math.fround(0.01) - 2 ** -30;
    expect(() => new GPUNearshoreWaves({...props, breakingCessationRatio: below})).toThrow(
      `nearshore-waves breakingCessationRatio must be a finite number in [${Math.fround(0.01)}, 1]`
    );
  } finally {
    context.device.destroy();
  }
});

it('reports named grid, option and packed-port limits at construction', () => {
  const context = createKernelAuditContext('nearshore-validation');
  const props = createNearshoreAuditProps(context, false);
  const {grid, output, elevation} = props;
  const gauges = output.gauges!;
  const statistics = output.statistics!;
  const checks: ReadonlyArray<readonly [object, string]> = [
    [{grid: undefined}, 'grid must provide an affine'],
    [{grid: {...grid, width: 0}}, 'grid dimensions must be positive integers'],
    [{grid: {...grid, width: 1}}, 'grid.width must be an integer in [2, 1024]'],
    [{grid: {...grid, height: 1025}}, 'grid.height must be an integer in [2, 1024]'],
    [
      {grid: {...grid, affine: [1, 0, Infinity, 0, -1, 0]}},
      'grid affine must be six finite values'
    ],
    [
      {grid: {...grid, affine: [0, 0, 0, 0, -1, 0]}},
      'grid.affine pixel-axis lengths must be positive and finite'
    ],
    [{grid: {...grid, affine: [1, 1, 0, 0, -1, 0]}}, 'grid.affine must have orthogonal pixel axes'],
    [
      {grid: {...grid, affine: [0, 1, 0, 1, 0, 0]}},
      'grid must be axis aligned with columns advancing east'
    ],
    [{grid: {...grid, affine: [1, 0, 0, 0, 2, 0]}}, 'grid cells must be square'],
    [
      {grid: {...grid, affine: [1e-5, 0, 0, 0, -1e-5, 0]}},
      'grid cell size must be a finite number in ['
    ],
    [{maximumDepth: 33}, `maximumDepth must be a finite number in [${Math.fround(0.0001)}, 32]`],
    [{maximumComponentCount: 0}, 'maximumComponentCount must be an integer in [1, 1024]'],
    [{solidSides: ['up']}, 'solidSides must contain grid sides'],
    [{spongeWidth: 5}, 'spongeWidth must be an integer in [0, 4]'],
    [{waveMakerSide: 'west'}, 'waveMakerSide must be an open grid side with positive spongeWidth'],
    [
      {lateralWaveMakerSide: 'last-row'},
      'lateralWaveMakerSide must be an open grid side adjacent to waveMakerSide'
    ],
    [{maximumFroude: 101}, 'maximumFroude must be a finite number in [1, 100]'],
    [{breakingViscosity: 11}, 'breakingViscosity must be a finite number in [0, 10]'],
    [{breakingDiffusionLimit: 0.26}, 'breakingDiffusionLimit must be a finite number in [0, 0.25]'],
    [{useManningParameter: 1}, 'useManningParameter must be a boolean'],
    [
      {elevation: {...elevation, scale: 2}},
      'elevation must be a packed float32 buffer band with identity calibration'
    ],
    [
      {elevation: {...elevation, validity: context.view('uint32', 63)}},
      'elevation.validity must have at least 64 rows'
    ],
    [
      {
        elevation: {
          ...elevation,
          storage: {kind: 'buffer', values: context.view('uint32', 64)}
        }
      },
      'elevation.storage.values must be packed, uint32-aligned float32 GPU data; received uint32'
    ],
    [{parameters: context.view('float32', 10)}, 'parameters must have at least 11 rows'],
    [{components: undefined}, 'components must be a packed float32x4 view of length at least 3'],
    [{components: context.view('float32', 11)}, 'components must have at least 12 rows'],
    [{components: context.view('float32x4', 2)}, 'components must have at least 3 rows'],
    [{initialState: context.view('float32x4', 63)}, 'initialState must have at least 64 rows'],
    [{output: {...output, status: undefined}}, 'output.status.unstable must be provided'],
    [
      {
        output: {
          ...output,
          status: {...output.status, overflow: output.status.unstable}
        }
      },
      'output.status.overflow is unsupported (allowed: unstable)'
    ],
    [
      {output: {...output, status: {}}},
      'output.status.unstable must be a packed uint32 view of length at least 1'
    ],
    [
      {
        output: {...output, status: {unstable: context.view('uint32', 2)}}
      },
      'output.status.unstable.length must be an integer in [1, 1]'
    ],
    [
      {output: {...output, surfaceElevation: undefined}},
      'output.surfaceElevation must be a packed float32 view of length at least 64'
    ],
    [
      {output: {...output, wet: context.view('uint32', 63)}},
      'output.wet must have at least 64 rows'
    ],
    [
      {output: {...output, velocity: context.view('float32x2', 63)}},
      'output.velocity must have at least 64 rows'
    ],
    [
      {output: {...output, breaking: context.view('float32', 63)}},
      'output.breaking must have at least 64 rows'
    ],
    [
      {output: {...output, gauges: {...gauges, cells: undefined}}},
      'output.gauges.cells must be a packed uint32 view of length at least 1'
    ],
    [
      {
        output: {
          ...output,
          gauges: {...gauges, cells: context.view('uint32', 1025)}
        }
      },
      'output.gauges.cells.length must be an integer in [1, 1024]'
    ],
    [
      {output: {...output, gauges: {...gauges, sampleCapacity: 0}}},
      'output.gauges.sampleCapacity must be an integer in [1, 65536]'
    ],
    [
      {
        output: {
          ...output,
          gauges: {...gauges, surfaceElevation: context.view('float32', 26)}
        }
      },
      'output.gauges.surfaceElevation must have at least 27 rows'
    ],
    [
      {
        output: {
          ...output,
          gauges: {...gauges, time: context.view('float32', 8)}
        }
      },
      'output.gauges.time must have at least 9 rows'
    ],
    [
      {
        output: {
          ...output,
          gauges: {...gauges, cursor: context.view('uint32x2', 2)}
        }
      },
      'output.gauges.cursor.length must be an integer in [1, 1]'
    ],
    ...Object.entries(statistics).map(
      ([name, view]) =>
        [
          {
            output: {
              ...output,
              statistics: {
                ...statistics,
                [name]: context.view(view.format, 63)
              }
            }
          },
          `output.statistics.${name} must have at least 64 rows`
        ] as const
    )
  ];
  try {
    expect(() => new GPUNearshoreWaves(null as unknown as GPUNearshoreWavesProps)).toThrow(
      'nearshore-waves props must be a record'
    );
    for (const [override, message] of checks) {
      expect(() => new GPUNearshoreWaves({...props, ...override}), message).toThrow(
        `nearshore-waves ${message}`
      );
    }
    expect(
      () =>
        new GPUNearshoreWaves({
          ...props,
          output: {...output, breaking: output.surfaceElevation}
        })
    ).toThrow(
      /nearshore-waves .*output.surfaceElevation.*output.breaking.*overlap|nearshore-waves .*output.breaking.*output.surfaceElevation.*overlap/
    );
    expect(
      () =>
        new GPUNearshoreWaves({
          ...props,
          output: {
            ...output,
            surfaceElevation:
              elevation.storage.kind === 'buffer'
                ? (elevation.storage.values as GPUNearshoreWavesProps['output']['surfaceElevation'])
                : output.surfaceElevation
          }
        })
    ).toThrow(
      'nearshore-waves outputs must not share buffers with inputs: output.surfaceElevation conflicts with elevation.storage.values'
    );
  } finally {
    context.device.destroy();
  }
});

it('checks resident graph ownership, declaration count and gauge binding size', () => {
  const context = createKernelAuditContext('nearshore-declaration-limits');
  const foreign = createKernelAuditContext('nearshore-foreign-graph');
  const contributor = new GPUNearshoreWaves(createNearshoreAuditProps(context, false));
  try {
    expect(() => contributor.getCommandNodes(foreign.graph)).toThrow(
      'nearshore-waves views must belong to the target graph'
    );
    expect(contributor.getCommandNodes(context.graph)).toHaveLength(
      contributor.estimatedCommandNodeCount
    );
    expect(() => contributor.getCommandNodes(context.graph)).toThrow(
      'nearshore-waves a resident solver must be declared once before destroy'
    );

    const props = createNearshoreAuditProps(context);
    const gauges = props.output.gauges!;
    const sampleCapacity = gauges.sampleCapacity + 1;
    const surfaceElevation = context.view('float32', gauges.cells.length * sampleCapacity);
    const oversized = new GPUNearshoreWaves({
      ...props,
      output: {
        ...props.output,
        gauges: {
          ...gauges,
          surfaceElevation,
          sampleCapacity,
          time: context.view('float32', sampleCapacity)
        }
      }
    });
    try {
      expect(() => oversized.getCommandNodes(context.graph)).toThrow(
        'nearshore-waves output.gauges.surfaceElevation needs 134221824 bytes in one binding (limit 134217728)'
      );
    } finally {
      oversized.destroy();
    }
  } finally {
    contributor.destroy();
    foreign.device.destroy();
    context.device.destroy();
  }
});
