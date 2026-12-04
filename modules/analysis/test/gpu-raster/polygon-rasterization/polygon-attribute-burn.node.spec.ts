// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {expect, it} from 'vitest';
import {
  GPUPolygonAttributeBurn,
  type GPUPolygonAttributeBurnProps
} from '../../../src/raster-analysis/polygon-attribute-burn/index';
import {GPUPolygonRasterization} from '../../../src/raster-analysis/polygon-rasterization/index';
import {createNullWebGPUDevice} from '../../utils/gpu-contributor-test-utils';
import {BURN_GRID, burnPolygonAttributesOnCPU} from './polygon-attribute-burn-oracle';

function fixture() {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const makeUint = (name: string, length: number) =>
    createTransientView(graph, name, 'uint32', length);
  const makeFloat = (name: string, length: number) =>
    createTransientView(graph, name, 'float32', length);
  const output = {
    values: makeFloat('burn-values', 28),
    validity: makeUint('burn-validity', 28),
    status: {
      complete: makeUint('burn-complete', 1),
      candidateOverflow: makeUint('burn-candidate-overflow', 1)
    }
  };
  const source = {
    overlapPolicy: 'lowest-feature-row' as const,
    rasterization: {zones: makeUint('zones', 28), status: {overflow: makeUint('overflow', 1)}}
  };
  const maximum = {
    overlapPolicy: 'maximum' as const,
    crossingCapacity: 64,
    parameters: makeFloat('parameters', 4),
    polygons: {
      positions: createTransientView(graph, 'positions', 'float32x2', 12),
      featureOffsets: makeUint('feature-offsets', 4),
      polygonOffsets: makeUint('polygon-offsets', 4),
      ringOffsets: makeUint('ring-offsets', 4)
    }
  };
  const props = {
    id: 'burn',
    grid: {...BURN_GRID},
    attributes: makeFloat('attributes', 3),
    mask: makeUint('mask', 3),
    source,
    output
  };
  return {graph, makeUint, makeFloat, props, maximum};
}

it('hand-derived burns distinguish a high overlap, hole, zero, background and an edge owner', () => {
  const first = burnPolygonAttributesOnCPU('lowest-feature-row');
  const maximum = burnPolygonAttributesOnCPU('maximum');
  expect(first).toEqual({
    values: [
      -5, -5, -5, -5, -5, 0, 0, -5, 0, 12, -5, -5, 0, 0, -5, 0, 12, -5, -5, 0, 0, -5, -5, -5, -5,
      -5, 0, -5
    ],
    validity: [1, 1, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 0, 1]
  });
  expect(maximum).toEqual({
    values: [
      -5, -5, 12, 12, 12, 0, 0, -5, 0, 12, 12, 12, 0, 0, -5, 0, 12, 12, 12, 0, 0, -5, -5, -5, -5,
      -5, 0, -5
    ],
    validity: first.validity
  });
});

it('validates the grid, attributes, mask and dense zone shapes before declaring nodes', () => {
  const {props, makeUint, makeFloat} = fixture();
  expect(() => new GPUPolygonAttributeBurn({...props, grid: {...props.grid, width: 0}})).toThrow(
    /burn grid dimensions must be positive integers/
  );
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        grid: {...props.grid, affine: [1, 0, NaN, 0, -1, 24]}
      })
  ).toThrow(/burn grid affine must be six finite values/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {overlapPolicy: 'last'} as unknown as GPUPolygonAttributeBurnProps['source']
      })
  ).toThrow(/burn source\.overlapPolicy must be lowest-feature-row or maximum/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        attributes: makeUint('wrong-attributes', 3) as unknown as typeof props.attributes
      })
  ).toThrow(/burn attributes must be packed, uint32-aligned float32 GPU data/);
  expect(() => new GPUPolygonAttributeBurn({...props, mask: makeUint('short-mask', 2)})).toThrow(
    /burn mask must have 3 rows/
  );
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {
          ...props.source,
          rasterization: {...props.source.rasterization, zones: makeUint('short-zones', 27)}
        }
      })
  ).toThrow(/burn source\.rasterization\.zones must have 28 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {
          ...props.source,
          rasterization: {
            ...props.source.rasterization,
            status: {overflow: makeUint('two-flags', 2)}
          }
        }
      })
  ).toThrow(/burn source\.rasterization\.status\.overflow must have 1 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {
          ...props.source,
          rasterization: {
            ...props.source.rasterization,
            status: {
              ...props.source.rasterization.status,
              complete: makeUint('two-certificates', 2)
            }
          }
        }
      })
  ).toThrow(/burn source\.rasterization\.status\.complete must have 1 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        mask: makeFloat('wrong-mask', 3) as unknown as typeof props.mask
      })
  ).toThrow(/burn mask must be packed, uint32-aligned uint32 GPU data/);
});

it('rejects metadata the published raster would reject on either route', () => {
  const {props, maximum} = fixture();
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        grid: {...props.grid, affine: [1, 0, 0, 0, 0, 0]}
      })
  ).toThrow(/burn grid affine must be invertible/);
  for (const source of [props.source, maximum]) {
    expect(
      () =>
        new GPUPolygonAttributeBurn({
          ...props,
          source,
          grid: {...props.grid, level: -1}
        })
    ).toThrow(/burn grid overview level must be a non-negative integer/);
  }
});

it('validates the maximum route geometry and crossing budget', () => {
  const {props, maximum, makeUint, makeFloat} = fixture();
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {...maximum, crossingCapacity: 1}
      })
  ).toThrow(/burn source\.crossingCapacity must be an integer in \[2, 2147483648\]/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: maximum,
        grid: {...props.grid, affine: [1, 0.25, 10, 0, -1, 24]}
      })
  ).toThrow(/burn grid\.affine must be axis-aligned with positive x step and nonzero y step/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {...maximum, parameters: makeFloat('short-parameters', 3)}
      })
  ).toThrow(/burn source\.parameters must have at least 4 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {
          ...maximum,
          polygons: {...maximum.polygons, featureOffsets: makeUint('short-feature-offsets', 3)}
        }
      })
  ).toThrow(/burn source\.polygons\.featureOffsets must have 4 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {
          ...maximum,
          polygons: {...maximum.polygons, polygonOffsets: makeUint('no-polygons', 1)}
        }
      })
  ).toThrow(
    /burn source\.polygons\.polygonOffsets must contain at least two rows when rings exist/
  );
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        source: {...maximum, polygons: {...maximum.polygons, ringOffsets: makeUint('no-rings', 1)}}
      })
  ).toThrow(
    /burn source\.polygons\.ringOffsets must contain at least two rows when vertices exist/
  );
});

it('limits raster-local axes before a wide cell-center threshold can round to its neighbor', () => {
  const {props, maximum, makeUint, makeFloat} = fixture();
  const axisLimit = 2 ** 23;
  const leftCrossing = axisLimit + 1;
  const rightCrossing = leftCrossing + 1;
  // The exact rectangle covers column 8,388,609 alone. Float32 can start it one column too early.
  expect([leftCrossing, rightCrossing].map(crossing => Math.ceil(crossing - 0.5))).toEqual([
    8388609, 8388610
  ]);
  expect(
    [leftCrossing, rightCrossing].map(crossing => Math.ceil(Math.fround(crossing - 0.5)))
  ).toEqual([8388608, 8388610]);

  for (const axis of ['width', 'height'] as const) {
    for (const axisLength of [axisLimit, 8388612]) {
      const grid = {...BURN_GRID, width: 1, height: 1, [axis]: axisLength};
      const rasterizerProps = {
        id: 'wide-rasterizer',
        ...maximum.polygons,
        grid,
        parameters: maximum.parameters,
        crossingCapacity: maximum.crossingCapacity,
        output: {
          zones: makeUint(`${axis}-${axisLength}-zones`, axisLength),
          status: props.source.rasterization.status
        }
      };
      const buildLocalRasterizer = () =>
        new GPUPolygonRasterization({
          ...rasterizerProps,
          intersectionCoordinates: 'raster-local'
        });
      const buildMaximum = () =>
        new GPUPolygonAttributeBurn({
          ...props,
          grid,
          source: maximum,
          output: {
            ...props.output,
            values: makeFloat(`${axis}-${axisLength}-values`, axisLength),
            validity: makeUint(`${axis}-${axisLength}-validity`, axisLength)
          }
        });
      if (axisLength === axisLimit) {
        expect(buildLocalRasterizer).not.toThrow();
        expect(buildMaximum).not.toThrow();
      } else {
        expect(buildLocalRasterizer).toThrow(
          `wide-rasterizer grid.${axis} must be at most 8388608`
        );
        expect(buildMaximum).toThrow(`burn grid.${axis} must be at most 8388608`);
      }
      // Existing world-coordinate callers keep their original construction contract.
      expect(() => new GPUPolygonRasterization(rasterizerProps)).not.toThrow();
    }
  }
});

it('declares publication for an empty geometry without lowering to the crossing rasterizer', () => {
  const {props, maximum, makeUint, makeFloat, graph} = fixture();
  const burn = new GPUPolygonAttributeBurn({
    ...props,
    attributes: makeFloat('empty-attributes', 0),
    mask: undefined,
    source: {
      ...maximum,
      polygons: {
        positions: createTransientView(graph, 'empty-positions', 'float32x2', 0),
        featureOffsets: makeUint('empty-features', 1),
        polygonOffsets: makeUint('empty-polygons', 1),
        ringOffsets: makeUint('empty-rings', 1)
      }
    }
  });
  expect(burn.getCommandNodes(graph).map(node => node.id)).toEqual([
    'burn-internal-reset-geometry-status',
    'burn-internal-check-geometry',
    'burn-internal-publish-status',
    'burn-internal-publish-band'
  ]);
});

it('requires sized, distinct output storage and rejects unsupported writable status fields', () => {
  const {props, makeFloat, makeUint} = fixture();
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        output: {...props.output, values: makeFloat('short-values', 27)}
      })
  ).toThrow(/burn output\.values must have 28 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        output: {...props.output, validity: makeUint('short-validity', 27)}
      })
  ).toThrow(/burn output\.validity must have 28 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        output: {...props.output, validity: props.source.rasterization.zones}
      })
  ).toThrow(
    /burn outputs must not share buffers with inputs: output\.validity conflicts with source\.rasterization\.zones/
  );
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            complete: makeUint('complete-too-long', 2)
          }
        }
      })
  ).toThrow(/burn output\.status\.complete must have 1 rows/);
  expect(
    () =>
      new GPUPolygonAttributeBurn({
        ...props,
        output: {
          ...props.output,
          status: {
            ...props.output.status,
            candidateOverflow: props.output.status.complete
          }
        }
      })
  ).toThrow(/burn.*aligned binding/);
  const status = {...props.output.status, overflow: makeUint('unsupported-overflow', 1)};
  expect(() => new GPUPolygonAttributeBurn({...props, output: {...props.output, status}})).toThrow(
    /burn.*output\.status\.overflow/
  );
});

it('borrows the caller views and snapshots shapes and the source policy', () => {
  const {props, makeUint, graph} = fixture();
  const originalValidity = props.output.validity;
  const originalZones = props.source.rasterization.zones;
  const burn = new GPUPolygonAttributeBurn(props);
  props.grid.width = 1;
  props.output.validity = makeUint('replacement-validity', 1);
  props.source.rasterization.zones = makeUint('replacement-zones', 1);
  const nodes = burn.getCommandNodes(graph);
  expect(burn.grid).toEqual(BURN_GRID);
  expect(burn.band.validity).toBe(originalValidity);
  expect(burn.band.storage.values).toBe(props.output.values);
  expect(nodes.map(node => node.id)).toEqual([
    'burn-internal-reset-zone-status',
    'burn-internal-check-zone-rows',
    'burn-internal-gather-attributes',
    'burn-internal-publish-status',
    'burn-internal-publish-band'
  ]);
  expect(nodes).toHaveLength(burn.estimatedCommandNodeCount);
  const gather = nodes.find(node => node.id === 'burn-internal-gather-attributes');
  const gatherIndices = gather?.resources?.find(
    use => 'buffer' in use && use.buffer === originalZones
  );
  expect(gatherIndices?.usage).toBe('storage-read');
  const publication = nodes[nodes.length - 1];
  expect(publication.type === 'compute' && publication.kernel?.source).toContain('featureRow < 3u');
  expect(() => burn.getCommandNodes(new GPUCommandGraph(createNullWebGPUDevice()))).toThrow(
    /burn views must belong to the target graph/
  );
});

it('declares a stable priority sort, two offset scans and the existing rasterizer in order', () => {
  const {graph, props, maximum} = fixture();
  const burn = new GPUPolygonAttributeBurn({...props, source: maximum});
  const nodes = burn.getCommandNodes(graph);
  const ids = nodes.map(node => node.id);
  expect(nodes.length).toBeLessThanOrEqual(burn.estimatedCommandNodeCount);
  expect(ids.some(id => id.startsWith('burn-internal-sort-priority-'))).toBe(true);
  expect(ids.some(id => id.startsWith('burn-internal-scan-ring-counts-'))).toBe(true);
  expect(ids.some(id => id.startsWith('burn-internal-scan-vertex-counts-'))).toBe(true);
  for (const [before, after] of [
    ['burn-internal-size-ranked-polygons', 'burn-internal-place-rings'],
    ['burn-internal-place-vertices', 'burn-internal-rasterize-fill'],
    ['burn-internal-rasterize-fill', 'burn-internal-gather-zone-feature-rows']
  ]) {
    expect(ids).toContain(before);
    expect(ids).toContain(after);
    expect(ids.indexOf(after)).toBeGreaterThan(ids.indexOf(before));
  }
});

it('gates crossing-slot writes on the saturated total before a wrapped offset can be used', () => {
  const {graph, props, maximum} = fixture();
  const rasterizer = new GPUPolygonRasterization({
    id: 'wrapped-crossings',
    ...maximum.polygons,
    grid: props.grid,
    parameters: maximum.parameters,
    crossingCapacity: 2,
    output: props.source.rasterization
  });
  // The first edge after these rectangles and the first edge overall both have slot 0.
  const rectangleCrossings = 2 * 65536;
  const wrappedOffset = (32768 * rectangleCrossings) >>> 0;
  const saturatedTotal = Math.min(32769 * rectangleCrossings, 0xffffffff);
  expect(wrappedOffset).toBe(0);
  expect(saturatedTotal).toBe(0xffffffff);

  const nodes = rasterizer.getCommandNodes(graph);
  const carry = nodes.find(node => node.id === 'wrapped-crossings-carry');
  const emitter = nodes.find(node => node.id === 'wrapped-crossings-emit');
  if (carry?.type !== 'compute' || emitter?.type !== 'compute' || !emitter.kernel) {
    throw new Error('expected the carry and emitter kernels');
  }
  expect(nodes.indexOf(carry)).toBeLessThan(nodes.indexOf(emitter));
  const totalUse = (node: typeof emitter) =>
    node.resources?.find(
      use =>
        'buffer' in use &&
        'buffer' in use.buffer &&
        use.buffer.buffer.id === 'wrapped-crossings-total'
    );
  expect(totalUse(carry)?.usage).toBe('storage-read-write');
  expect(totalUse(emitter)?.usage).toBe('storage-read');
  expect(emitter.kernel.bindings).toHaveLength(8);
  expect(emitter.kernel.source).toMatch(
    /if \(total\[totalOffset\] > CAPACITY\) \{\s*return;\s*\}[\s\S]*let base = edgeOffsets\[/
  );
});
