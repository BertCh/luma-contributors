// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import {afterEach, describe, expect, it, vi} from 'vitest';
import {WgslExec, WgslParser, WgslReflect} from 'wgsl_reflect';
import {
  GPURasterMosaic,
  type GPURasterMosaicOutput,
  type GPURasterMosaicProps
} from '../../../src/raster-analysis/raster-mosaic/gpu-raster-mosaic';
import {
  getGPURasterMosaicParameterValues,
  GPU_RASTER_MOSAIC_FIT_STATUS,
  GPU_RASTER_MOSAIC_NO_SOURCE,
  GPU_RASTER_MOSAIC_PARAMETER_LENGTH
} from '../../../src/raster-analysis/raster-mosaic/raster-mosaic-parameters';
import {
  findReservedIdentifiers,
  stripWGSLComments
} from '../../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createCPUGraphMemory,
  executeCommandNodesOnCPU
} from '../../gpu-spatial-analysis/segment-intersection/wgsl-graph-executor';
import {
  getGPUCommandNodeKernelSources,
  getStorageBindingCount
} from '../../utils/gpu-contributor-test-utils';
import {createRasterContributorFixture} from '../raster-grid/raster-contributor-test-fixture';
import {
  adjacentMedianFixture,
  cancellingFeatherFixture,
  computeMosaicOracle,
  anchoredFitFixture,
  encodedNoDataFixture,
  equalFeatherFixture,
  exactDateFixture,
  largeFitFixture,
  overflowFitFixture,
  overflowReplayFixture,
  createBalanceFixture,
  featherFixture,
  noisyFitFixture,
  selectionFixture,
  underflowFitFixture
} from './raster-mosaic-oracle';

const cleanups: (() => void)[] = [];
afterEach(() => {
  for (const cleanup of cleanups.splice(0)) cleanup();
});

function fixture(width = 5, height = 1) {
  const context = createRasterContributorFixture(width, height);
  cleanups.push(() => context.graph.device.destroy());
  const {grid, view} = context;
  const sourceBand = {
    id: 'values',
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: view('float32')}
  };
  const props = {
    grid,
    sources: [{bands: [sourceBand]}, {bands: [sourceBand]}],
    rule: {kind: 'first-valid' as const},
    parameters: view('float32', GPU_RASTER_MOSAIC_PARAMETER_LENGTH),
    output: {
      values: [view('float32')],
      validity: view('uint32'),
      sourceIndex: view('uint32')
    }
  };
  const balance = {
    coefficients: view('float32', 4),
    overlapCounts: view('uint32', 2),
    status: view('uint32', 2),
    residual: view('float32', 2)
  };
  return {...context, props, sourceBand, balance};
}

describe('GPURasterMosaic construction', () => {
  it('rejects an oversized source array without reading any entries', () => {
    const {props} = fixture();
    const sources = new Array<GPURasterMosaicProps['sources'][number]>(100_000_000);
    const readSource = vi.fn(() => {
      throw new Error('oversized source array was read');
    });
    Object.defineProperty(sources, 0, {get: readSource});
    expect(() => new GPURasterMosaic({...props, sources})).toThrow(
      /^raster-mosaic sources.length must be an integer in \[1, 16\]/
    );
    expect(readSource).not.toHaveBeenCalled();
  });

  it('refuses out-of-range grid, source, band, reference and footprint shapes', () => {
    const {props, balance} = fixture();
    expect(() => new GPURasterMosaic({...props, grid: {...props.grid, width: 0}})).toThrow(
      /^raster-mosaic grid dimensions must be positive integers/
    );
    expect(
      () => new GPURasterMosaic({...props, grid: {...props.grid, width: 2 ** 24 + 1}})
    ).toThrow(/^raster-mosaic grid cellCount must be an integer in \[1, 16777216\]/);
    expect(() => new GPURasterMosaic({...props, sources: []})).toThrow(
      /^raster-mosaic sources.length must be an integer in \[1, 16\]/
    );
    expect(
      () => new GPURasterMosaic({...props, sources: Array(17).fill(props.sources[0])})
    ).toThrow(/^raster-mosaic sources.length must be an integer in \[1, 16\]/);
    expect(() => new GPURasterMosaic({...props, output: {...props.output, values: []}})).toThrow(
      /^raster-mosaic output.values.length must be an integer in \[1, 16\]/
    );
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          grid: {...props.grid, width: 2 ** 24},
          sources: Array(16).fill(props.sources[0]),
          output: {...props.output, values: Array(16).fill(props.output.values[0])}
        })
    ).toThrow(
      /^raster-mosaic packed cellCount times source count times band count must be at most 4294967295/
    );
    expect(() => new GPURasterMosaic({...props, sources: [{bands: []}]})).toThrow(
      /^raster-mosaic sources.0.bands must contain 1 bands to match output.values/
    );
    expect(() => new GPURasterMosaic({...props, balance: true})).toThrow(
      /^raster-mosaic output.balance must be supplied exactly when balance is enabled/
    );
    expect(() => new GPURasterMosaic({...props, output: {...props.output, balance}})).toThrow(
      /^raster-mosaic output.balance must be supplied exactly when balance is enabled/
    );
  });

  it('validates rule, quality, and relative acquisition date requirements', () => {
    const {props, sourceBand, view} = fixture();
    const temporalContext = {
      encoding: 'float32-relative',
      epoch: 0n,
      unit: 'second',
      axis: {kind: 'irregular'}
    } as const;
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          rule: {kind: 'unknown'} as unknown as GPURasterMosaicProps['rule']
        })
    ).toThrow(
      /^raster-mosaic rule.kind must be first-valid, highest-quality, closest-date or median/
    );
    expect(() => new GPURasterMosaic({...props, rule: {kind: 'highest-quality'}})).toThrow(
      /^raster-mosaic sources.0.quality must be supplied for the highest-quality rule/
    );
    expect(
      () => new GPURasterMosaic({...props, sources: [{bands: [sourceBand], quality: sourceBand}]})
    ).not.toThrow();
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          rule: {kind: 'closest-date', dates: view('float32', 2)} as GPURasterMosaicProps['rule']
        })
    ).toThrow(/^raster-mosaic rule.temporalContext must declare a relative float32 date axis/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          rule: {kind: 'closest-date', dates: view('float32', 1), temporalContext}
        })
    ).toThrow(/^raster-mosaic rule.dates must have 2 rows/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          rule: {
            kind: 'closest-date',
            dates: view('float32', 2),
            temporalContext: {...temporalContext, encoding: 'int64-words'}
          }
        })
    ).toThrow(
      /^raster-mosaic rule.temporalContext does not support int64-words times; it reads float32-relative/
    );
  });

  it('validates dense lengths, output formats, aliasing and fit status destinations', () => {
    const {props, view, sourceBand, balance} = fixture();
    expect(() => new GPURasterMosaic({...props, parameters: view('float32', 2)})).toThrow(
      /^raster-mosaic parameters must hold at least 68 entries/
    );
    expect(
      () =>
        new GPURasterMosaic({...props, sources: [{bands: [sourceBand], mask: view('uint32', 4)}]})
    ).toThrow(/^raster-mosaic sources.0.mask must hold at least 5 entries/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          sources: [
            {bands: [{...sourceBand, storage: {...sourceBand.storage, values: view('float32', 6)}}]}
          ]
        })
    ).toThrow(/^raster-mosaic sources.0.bands.0.storage.values must have 5 rows/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          sources: [{bands: [{...sourceBand, validity: view('uint32', 4)}]}]
        })
    ).toThrow(/^raster-mosaic sources.0.bands.0.validity must have 5 rows/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          sources: [{bands: [{...sourceBand, scale: Number.MAX_VALUE}]}]
        })
    ).toThrow(/^raster-mosaic sources.0.bands.0.scale must be finite when encoded as float32/);
    expect(
      () => new GPURasterMosaic({...props, output: {...props.output, validity: view('uint32', 4)}})
    ).toThrow(/^raster-mosaic output.validity must hold at least 5 entries/);
    expect(
      () =>
        new GPURasterMosaic({...props, output: {...props.output, sourceIndex: view('uint32', 4)}})
    ).toThrow(/^raster-mosaic output.sourceIndex must hold at least 5 entries/);
    expect(
      () => new GPURasterMosaic({...props, output: {...props.output, values: [view('float32', 4)]}})
    ).toThrow(/^raster-mosaic output.values.0 must hold at least 5 entries/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          output: {...props.output, values: [view('uint32') as unknown as GraphDataView<'float32'>]}
        })
    ).toThrow(/^raster-mosaic .*output.values.0.*float32/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          output: {...props.output, values: [sourceBand.storage.values]}
        })
    ).toThrow(/^raster-mosaic .*overlap/);
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          balance: true,
          output: {...props.output, balance: {...balance, coefficients: view('float32', 2)}}
        })
    ).toThrow(/^raster-mosaic output.balance.coefficients must have 4 rows/);
    const unsupported = {...balance, complete: view('uint32', 1)};
    expect(
      () =>
        new GPURasterMosaic({
          ...props,
          balance: true,
          output: {...props.output, balance: unsupported}
        })
    ).toThrow(/^raster-mosaic output.balance.complete has no writer/);
  });

  it('packs per-frame settings and refuses invalid encoded settings', () => {
    const grid = {width: 5, height: 1};
    expect(getGPURasterMosaicParameterValues(grid, 2).slice(0, 12)).toEqual(
      Float32Array.of(0, 0, 2, 0, 0, 0, 5, 1, 0, 0, 5, 1)
    );
    expect(
      getGPURasterMosaicParameterValues(grid, 2, {
        featherWidth: 2.5,
        targetDate: -40,
        minimumOverlapCount: 3,
        referenceSourceIndex: 1,
        pixelBounds: [undefined, [1, 0, 4, 1]]
      }).slice(0, 12)
    ).toEqual(Float32Array.of(2.5, -40, 3, 1, 0, 0, 5, 1, 1, 0, 4, 1));
    expect(() =>
      getGPURasterMosaicParameterValues(grid, 2, {featherWidth: Number.MIN_VALUE})
    ).toThrow(/^raster-mosaic featherWidth must be a nonnegative finite float32 width/);
    expect(() =>
      getGPURasterMosaicParameterValues(grid, 2, {targetDate: Number.MAX_VALUE})
    ).toThrow(/^raster-mosaic targetDate must be finite when encoded as float32/);
    expect(() => getGPURasterMosaicParameterValues(grid, 2, {minimumOverlapCount: 1})).toThrow(
      /^raster-mosaic minimumOverlapCount must be an integer in \[2, 16777216\]/
    );
    expect(() => getGPURasterMosaicParameterValues(grid, 2, {}, new Float32Array(2))).toThrow(
      /^raster-mosaic destination must hold at least 68 float32 values/
    );
    expect(() => getGPURasterMosaicParameterValues(grid, 2, {referenceSourceIndex: 2})).toThrow(
      /^raster-mosaic referenceSourceIndex must be an integer in \[0, 1\]/
    );
    expect(() => getGPURasterMosaicParameterValues(grid, 2, {pixelBounds: [[0, 0, 6, 1]]})).toThrow(
      /^raster-mosaic pixelBounds.0 must be a nonempty integer rectangle within \[0, 0, 5, 1\]/
    );
    expect(() =>
      getGPURasterMosaicParameterValues(grid, 1, {pixelBounds: [undefined, undefined]})
    ).toThrow(/^raster-mosaic pixelBounds.length must be an integer in \[0, 1\]/);
  });

  it('checks scratch binding capacity before allocating any scratch', () => {
    const {graph, props} = fixture(16, 8);
    const contributor = new GPURasterMosaic(props);
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBufferBindingSize: 512}
    });
    const allocation = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-mosaic .*packed mosaic values.*512/
    );
    expect(allocation).not.toHaveBeenCalled();
  });

  it('rejects foreign graph views before declaring transient scratch', () => {
    const {graph, props} = fixture();
    const {view} = fixture();
    const contributor = new GPURasterMosaic({
      ...props,
      parameters: view('float32', GPU_RASTER_MOSAIC_PARAMETER_LENGTH)
    });
    const allocation = vi.spyOn(graph, 'createTransientBuffer');
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      /^raster-mosaic .*belong to the target graph/
    );
    expect(allocation).not.toHaveBeenCalled();
  });

  it('captures source bands and output ports while retaining their original view identities', () => {
    const {graph, props, sourceBand, view} = fixture();
    const output: GPURasterMosaicOutput = {...props.output, values: props.output.values.slice()};
    const sources = [{bands: [sourceBand]}];
    const contributor = new GPURasterMosaic({...props, sources, output});
    sources[0].bands.length = 0;
    (output.values as GraphDataView<'float32'>[])[0] = view('float32');
    output.sourceIndex = view('uint32');
    const nodes = contributor.getCommandNodes(graph);
    const sourcesByNode = getGPUCommandNodeKernelSources(nodes);
    const initialize = sourcesByNode.find(kernel => kernel.source.includes('let horizontal'));
    expect(initialize?.source).toContain('let right = parameters[bounds + 2u]');
    const writeBand = nodes.find(node => node.id.endsWith('-write-band-0'));
    expect(
      writeBand?.resources?.some(
        resource => 'buffer' in resource && resource.buffer === props.output.values[0]
      )
    ).toBe(true);
  });

  it('snapshots the source list before ID and rule kind getters can append more sources', () => {
    const {graph, props, sourceBand} = fixture();
    const sources = Array.from({length: 16}, () => ({bands: [sourceBand]}));
    const rule = {
      get kind() {
        sources.push({bands: [sourceBand]});
        return 'first-valid' as const;
      }
    };
    const mosaic = new GPURasterMosaic({
      ...props,
      sources,
      rule,
      get id() {
        sources.push({bands: [sourceBand]});
        return 'mosaic-snapshot';
      }
    });
    expect(sources).toHaveLength(18);
    const nodes = mosaic.getCommandNodes(graph);
    expect(nodes.filter(node => node.id.endsWith('-initialize'))).toHaveLength(16);
  });

  it('checks the calibrated-band conversion grid before declaring transients and permits retry', () => {
    const {graph, props, sourceBand} = fixture(524281, 1);
    const mosaic = new GPURasterMosaic({...props, sources: [{bands: [{...sourceBand, scale: 1}]}]});
    const allocation = vi.spyOn(graph, 'createTransientBuffer');
    const compute = vi.spyOn(graph, 'addComputePass');
    expect(() => mosaic.getCommandNodes(graph)).toThrow(
      /^raster-mosaic grid.width conversion workgroups must be at most 65535/
    );
    expect(allocation).not.toHaveBeenCalled();
    expect(compute).not.toHaveBeenCalled();
    const canonical = new GPURasterMosaic({...props, sources: [{bands: [sourceBand]}]});
    expect(canonical.getCommandNodes(graph)).toHaveLength(canonical.estimatedCommandNodeCount);
  });

  it('executes the generated integer date comparator against same-side, opposite-side and tie cases', () => {
    const {graph, props, view} = fixture(1, 1);
    const mosaic = new GPURasterMosaic({
      ...props,
      rule: {
        kind: 'closest-date',
        dates: view('float32', 2),
        temporalContext: {
          encoding: 'float32-relative',
          epoch: 0n,
          unit: 'second',
          axis: {kind: 'irregular'}
        }
      }
    });
    const nodes = mosaic.getCommandNodes(graph);
    const kernel = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith('-select'))
    )[0];
    const cases = [
      {dates: [0, 1], targetDate: 0.5, expected: 0},
      {dates: [0, 1], targetDate: 33554432, expected: 1},
      {dates: [-1, 2 ** 26], targetDate: 2 ** 25, expected: 1},
      {dates: [2 ** 127, -(2 ** 127)], targetDate: -(2 ** -149), expected: 1}
    ];
    // The interpreter does not implement phony assignments, which only retain bindings.
    const source = kernel.source.replace(/^\s*_\s*=.*;$/gm, '');
    for (const {dates, targetDate, expected} of cases) {
      const winner = Uint32Array.of(99);
      const bindings = {
        0: Uint32Array.of(1, 1),
        1: new Uint32Array(Float32Array.from(dates).buffer),
        2: new Uint32Array(Float32Array.of(0, targetDate).buffer),
        3: winner,
        4: Uint32Array.of(0),
        5: Uint32Array.of(0)
      };
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        kernel.entryPoint,
        [1, 1, 1],
        {0: bindings},
        {constants: kernel.constants}
      );
      expect(winner[0], `dates [${dates}] around ${targetDate}`).toBe(expected);
    }
  });

  it('executes the correction shader on a finite result and a true range failure', () => {
    const {graph, props, balance} = fixture(1, 1);
    const mosaic = new GPURasterMosaic({
      ...props,
      balance: true,
      output: {...props.output, balance}
    });
    const nodes = mosaic.getCommandNodes(graph);
    const kernel = getGPUCommandNodeKernelSources(
      nodes.filter(node => node.id.endsWith('-apply-balance'))
    )[0];
    const source = kernel.source.replace(/^\s*_\s*=.*;$/gm, '');
    const magnitude = 2 ** 127;
    for (const {offset, valid} of [
      {offset: -magnitude, valid: 1},
      {offset: 0, valid: 0}
    ]) {
      const values = Float32Array.of(magnitude, 42);
      const eligibility = Uint32Array.of(1, 1);
      const bindings = {0: values, 1: eligibility, 2: Float32Array.of(2, offset, 1, 0)};
      new WgslExec(new WgslParser().parse(source)).dispatchWorkgroups(
        kernel.entryPoint,
        [1, 1, 1],
        {0: bindings},
        {constants: kernel.constants}
      );
      expect(Array.from(eligibility)).toEqual([valid, 1]);
      if (valid) expect(values[0]).toBe(magnitude);
    }
  });

  it('executes feathering with cancelling source values in both orders', () => {
    const {graph, props, sourceBand, view} = fixture(1, 1);
    const sourceViews = cancellingFeatherFixture.sources.map(() => view('float32'));
    const mosaic = new GPURasterMosaic({
      ...props,
      sources: sourceViews.map(values => ({
        bands: [{...sourceBand, storage: {...sourceBand.storage, values}}]
      }))
    });
    const nodes = mosaic.getCommandNodes(graph);
    const memory = createCPUGraphMemory();
    memory.write(
      props.parameters,
      getGPURasterMosaicParameterValues(
        props.grid,
        sourceViews.length,
        cancellingFeatherFixture.settings
      )
    );
    const values = cancellingFeatherFixture.sources.map(scene => scene.bands[0].values[0]);
    for (const orderedValues of [values, [values[0], values[2], values[1]]]) {
      sourceViews.forEach((sourceView, sourceIndex) =>
        memory.write(sourceView, [orderedValues[sourceIndex]])
      );
      executeCommandNodesOnCPU(nodes, memory);
      expect(memory.readFloat32(props.output.values[0])[0]).toBe(Math.fround(1 / 3));
    }
  });

  it('publishes a refused balance and identity coefficients when a fitted gain rounds to zero', () => {
    const {graph, props, balance} = fixture(2, 1);
    const mosaic = new GPURasterMosaic({
      ...props,
      balance: true,
      output: {...props.output, balance}
    });
    const [solver] = mosaic
      .getCommandNodes(graph)
      .filter(node => node.id.endsWith('-solve-balance'));
    const [momentsUse, anchorsUse] = solver.resources ?? [];
    const moments = momentsUse && 'buffer' in momentsUse && momentsUse.buffer;
    const anchors = anchorsUse && 'buffer' in anchorsUse && anchorsUse.buffer;
    if (!(moments instanceof GraphDataView) || !(anchors instanceof GraphDataView)) {
      throw new Error('Expected balance solver record views');
    }
    const memory = createCPUGraphMemory();
    memory.write(
      props.parameters,
      getGPURasterMosaicParameterValues(
        props.grid,
        props.sources.length,
        underflowFitFixture.settings
      )
    );
    // Seed the reduced records from the two overlap pairs. The CPU executor cannot run barriers.
    const momentWords = new Uint32Array(Float32Array.of(0, 0.25, 0.25, 0.125, 0.125).buffer);
    const anchorWords = new Uint32Array(Float32Array.of(0, 0, 0, 2 ** 120, 2 ** -40).buffer);
    momentWords[0] = 2;
    anchorWords[0] = 2;
    memory.write(moments, momentWords);
    memory.write(anchors, Uint32Array.of(...anchorWords, 2, 0, 0, 0, 0));
    executeCommandNodesOnCPU([solver], memory);
    expect(Array.from(memory.readUint32(balance.overlapCounts))).toEqual([2, 2]);
    expect(Array.from(memory.readUint32(balance.status))).toEqual([
      GPU_RASTER_MOSAIC_FIT_STATUS.numericalFailure,
      GPU_RASTER_MOSAIC_FIT_STATUS.success
    ]);
    expect(Array.from(memory.readFloat32(balance.coefficients))).toEqual([1, 0, 1, 0]);
  });

  it.each([
    'first-valid',
    'highest-quality',
    'closest-date',
    'median'
  ] as const)('declares bounded packed kernels and a two-level fit for %s', kind => {
    const {graph, props, balance, band, view} = fixture(13, 11);
    const rule =
      kind === 'closest-date'
        ? {
            kind,
            dates: view('float32', 2),
            temporalContext: {
              encoding: 'float32-relative',
              epoch: 0n,
              unit: 'second',
              axis: {kind: 'irregular'}
            } as const
          }
        : {kind};
    const contributor = new GPURasterMosaic({
      ...props,
      rule,
      sources: props.sources.map(source => ({
        bands: [band],
        edgeDistance: source.bands[0],
        quality: kind === 'highest-quality' ? source.bands[0] : undefined
      })),
      output: {...props.output, balance},
      balance: true
    });
    const nodes = contributor.getCommandNodes(graph);
    expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
    expect(nodes.filter(node => node.id.includes('-balance-anchor-level-'))).toHaveLength(2);
    expect(nodes.filter(node => node.id.includes('-balance-moments-level-'))).toHaveLength(2);
    expect(nodes.filter(node => node.id.includes('-balance-residual-level-'))).toHaveLength(2);
    for (const kernel of getGPUCommandNodeKernelSources(nodes)) {
      const source = stripWGSLComments(kernel.source);
      expect(findReservedIdentifiers(source), kernel.id).toEqual([]);
      expect(getStorageBindingCount(source), kernel.id).toBeLessThanOrEqual(8);
      expect(() => new WgslReflect(source), kernel.id).not.toThrow();
    }
  });
});

describe('mosaic CPU oracle', () => {
  it('keeps observation masks and quality and date ties distinct', () => {
    const first = computeMosaicOracle({...selectionFixture, rule: 'first-valid'});
    expect(first.sourceIndex).toEqual([0, 1, 0, 1, GPU_RASTER_MOSAIC_NO_SOURCE]);
    const quality = computeMosaicOracle(selectionFixture);
    expect(quality.sourceIndex).toEqual([0, 2, 2, 1, GPU_RASTER_MOSAIC_NO_SOURCE]);
    expect(quality.validity).toEqual([1, 1, 1, 1, 0]);
    expect(quality.values).toEqual([
      [10, 26, 32, 44, NaN],
      [90, 8, 7, 4, NaN]
    ]);
    const date = computeMosaicOracle({...selectionFixture, rule: 'closest-date'});
    expect(date.sourceIndex).toEqual(first.sourceIndex);
    expect(
      computeMosaicOracle({...selectionFixture, rule: 'closest-date', settings: {targetDate: 19}})
        .sourceIndex
    ).toEqual([2, 2, 2, 2, GPU_RASTER_MOSAIC_NO_SOURCE]);
  });

  it('takes a componentwise median, averages the even middle pair, and reports representative provenance', () => {
    const result = computeMosaicOracle({...selectionFixture, rule: 'median'});
    expect(result.sourceIndex).toEqual([2, 1, 0, 1, GPU_RASTER_MOSAIC_NO_SOURCE]);
    expect(result.values).toEqual([
      [12, 25, 31, 45, NaN],
      [9, 5, 38.5, 5, NaN]
    ]);
  });

  it('rounds an adjacent-float median to the even float32 output word', () => {
    expect(computeMosaicOracle(adjacentMedianFixture).values).toEqual([[16777216]]);
  });

  it('weights rectangular and supplied edge distances and ignores a cloud-masked alternate', () => {
    const result = computeMosaicOracle(featherFixture);
    expect(result.values[0].slice(14, 21)).toEqual([10, 10, 30, 25, Math.fround(270 / 7), 40, 45]);
    expect(result.sourceIndex.slice(14, 21)).toEqual([0, 0, 0, 0, 1, 1, 1]);
  });

  it('recovers all gain/offset pairs and counts each valid direct overlap', () => {
    const result = computeMosaicOracle(createBalanceFixture());
    const expected = [
      [2, 6],
      [4, -8],
      [1, 0],
      [1, 0],
      [0.5, -5],
      [-2, 3]
    ];
    expect(result.fits?.map(fit => fit.status)).toEqual([0, 0, 0, 0, 0, 0]);
    expect(result.fits?.map(fit => fit.count)).toEqual([98, 98, 114, 114, 76, 76]);
    for (const [fitIndex, [gain, offset]] of expected.entries()) {
      expect(result.fits?.[fitIndex].gain).toBeCloseTo(gain, 12);
      expect(result.fits?.[fitIndex].offset).toBeCloseTo(offset, 12);
      expect(result.fits?.[fitIndex].residual).toBeCloseTo(0, 12);
    }
    expect(result.validity[0]).toBe(0);
    expect(result.sourceIndex[35]).toBe(2);
    expect(result.values[0][35]).toBe(-8);
  });

  it('reports RMS for a noisy line, singular constant predictors, and insufficient overlap', () => {
    const {fits} = computeMosaicOracle(noisyFitFixture);
    expect(fits?.[0].gain).toBeCloseTo(2.8, 6);
    expect(fits?.[0].offset).toBeCloseTo(1.6, 6);
    expect(fits?.[0].residual).toBeCloseTo(Math.sqrt(0.7), 6);
    expect(fits?.[2]).toEqual({
      gain: 1,
      offset: 0,
      residual: NaN,
      count: 4,
      status: GPU_RASTER_MOSAIC_FIT_STATUS.singular
    });
    const refused = computeMosaicOracle({
      ...noisyFitFixture,
      settings: {...noisyFitFixture.settings, minimumOverlapCount: 5}
    });
    expect(refused.fits?.map(fit => fit.status)).toEqual([1, 0, 1]);
    expect(refused.values[0]).toEqual([-1, 0, 1, 2]);
  });
  it('keeps equal feather weights independent of the crisp winner', () => {
    const result = computeMosaicOracle(equalFeatherFixture);
    expect(result.values).toEqual([[20, 20]]);
    expect(result.sourceIndex).toEqual([0, 1]);
  });

  it('distinguishes exact dates even when the distances round together', () => {
    expect(computeMosaicOracle(exactDateFixture).sourceIndex).toEqual([0]);
    expect(
      computeMosaicOracle({...exactDateFixture, settings: {targetDate: 33554432}}).sourceIndex
    ).toEqual([1]);
    expect(
      computeMosaicOracle({
        ...exactDateFixture,
        dates: [-(2 ** 127), 2 ** 127],
        settings: {targetDate: 1}
      }).sourceIndex
    ).toEqual([1]);
  });

  it('separates exact large fits from coefficient overflow and unsafe extrapolation', () => {
    const anchored = computeMosaicOracle(anchoredFitFixture);
    expect(anchored.fits?.[0]).toEqual({
      gain: 1,
      offset: -16777216,
      count: 2,
      residual: 0,
      status: 0
    });
    expect(anchored.values).toEqual([[0, 2]]);
    const large = computeMosaicOracle(largeFitFixture);
    expect(large.fits?.[0]).toEqual({gain: 1, offset: 0, count: 2, residual: 0, status: 0});
    const overflow = computeMosaicOracle(overflowFitFixture);
    expect(overflow.fits?.[0].status).toBe(GPU_RASTER_MOSAIC_FIT_STATUS.numericalFailure);
    const corrected = computeMosaicOracle({
      ...overflowReplayFixture,
      settings: {...overflowReplayFixture.settings, minimumOverlapCount: 2}
    });
    expect(corrected.fits?.[0].status).toBe(GPU_RASTER_MOSAIC_FIT_STATUS.success);
    expect(corrected.values).toEqual([[2, 4, NaN]]);
    expect(corrected.validity).toEqual([1, 1, 0]);
  });

  it('refuses a nonzero fit gain that rounds to zero', () => {
    const {fits, values} = computeMosaicOracle(underflowFitFixture);
    expect(fits?.[0]).toEqual({
      gain: 1,
      offset: 0,
      count: 2,
      residual: NaN,
      status: GPU_RASTER_MOSAIC_FIT_STATUS.numericalFailure
    });
    expect(values).toEqual([[0, 2 ** 120]]);
  });

  it('compares raw samples to nodata encoded in the declared storage format', () => {
    const result = computeMosaicOracle(encodedNoDataFixture);
    expect(result.values).toEqual([[13, 1, 18]]);
    expect(result.sourceIndex).toEqual([1, 0, 2]);
  });
});
