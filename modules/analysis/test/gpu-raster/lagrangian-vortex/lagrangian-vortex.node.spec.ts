// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {describe, expect, it, vi} from 'vitest';
import {WgslExec, WgslParser} from 'wgsl_reflect';
import {
  getGPULagrangianVortexBoundariesParameterValues,
  GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH,
  GPULagrangianVortexBoundaries,
  type GPULagrangianVortexBoundariesProps
} from '../../../src/raster-analysis/lagrangian-vortex/index';
import {
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../../utils/gpu-contributor-test-utils';
import {
  centeredGrid,
  computeVortexReference,
  makeDecimalNoData,
  makeDoubleGyre,
  makeLargeUniformCurl,
  makeLambOseen,
  makeMissingSnapshot,
  makeReversingPatch,
  makeRotationPatch,
  makeTimeVaryingShear,
  makeTranslatingShear,
  REGULAR_SECONDS
} from './lagrangian-vortex-reference';

const ID = 'lagrangian-vortex-boundaries';
const WEBSITE_RUN =
  '../../../../../website/src/gpu/runs/entries/raster-embeddings-flow/lagrangian-vortex-boundaries';

it('draws visible centre dots and removes them when the live threshold rises', async () => {
  type SceneInputs = {
    cellPositions: Float32Array;
    snapshots: {u: Float32Array; v: Float32Array}[];
  };
  type WordBuffer = {buffer: {readAsync(): Promise<Uint8Array>}};
  type Scene = {
    parameters: {id: string; default: number; max: number}[];
    createInputs(context: {world: {width: number; height: number}}): SceneInputs;
    afterRun(state: {
      inputs: SceneInputs;
      outputs: {centreIds: WordBuffer; centreCount: WordBuffer};
      upload(id: string, format: string, positions: Float32Array): Float32Array;
    }): Promise<Float32Array | null>;
    draw(state: {outputs: {lavd: object}; extra: Float32Array | null}): {layer: string}[];
  };
  vi.doMock('../../../../../website/src/gpu/runs/define-run', () => ({
    defineOperationRun: (specification: unknown) => specification
  }));
  vi.doMock('@luma-contributors/analysis/analysis-core', () => ({
    GPUParameterBuffer: class {}
  }));
  vi.doMock(
    '@luma-contributors/analysis/raster-analysis',
    () => import('../../../src/raster-analysis/lagrangian-vortex/index')
  );
  try {
    const {default: scene} = (await import(WEBSITE_RUN)) as {default: Scene};
    const threshold = scene.parameters.find(
      parameter => parameter.id === 'minimumLagrangianDeviation'
    );
    const duration = scene.parameters.find(parameter => parameter.id === 'duration');
    expect(threshold).toBeDefined();
    expect(duration).toBeDefined();
    const inputs = scene.createInputs({world: {width: 2, height: 1}});
    const fixture = makeDoubleGyre();
    const slices = inputs.snapshots.map(({u, v}) => ({u: {values: u}, v: {values: v}}));
    const readback = (words: number[]): WordBuffer => ({
      buffer: {readAsync: async () => new Uint8Array(Uint32Array.from(words).buffer)}
    });
    const getLayers = async (minimumLagrangianDeviation: number) => {
      const {centres} = computeVortexReference({
        ...fixture,
        slices,
        settings: {...fixture.settings, duration: duration!.default, minimumLagrangianDeviation}
      });
      const extra = await scene.afterRun({
        inputs,
        outputs: {centreIds: readback(centres), centreCount: readback([centres.length])},
        upload: (_id, _format, positions) => positions
      });
      return scene.draw({outputs: {lavd: {}}, extra});
    };
    expect(await getLayers(threshold!.default)).toContainEqual(
      expect.objectContaining({layer: 'dots', radius: 4})
    );
    expect((await getLayers(threshold!.max)).map(layer => layer.layer)).toEqual(['raster']);
  } finally {
    vi.doUnmock('../../../../../website/src/gpu/runs/define-run');
    vi.doUnmock('@luma-contributors/analysis/analysis-core');
    vi.doUnmock('@luma-contributors/analysis/raster-analysis');
  }
});

function makeProps(width = 5, height = 5, sliceCount = 3, capacity = 2) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const cellCount = width * height;
  const floatView = (id: string, length: number) =>
    createTransientView(graph, id, 'float32', length);
  const wordView = (id: string, length = 1) => createTransientView(graph, id, 'uint32', length);
  const velocity = (id: string) => ({
    id,
    format: 'float32' as const,
    storage: {kind: 'buffer' as const, values: floatView(id, cellCount)}
  });
  const slices = Array.from({length: sliceCount}, (_, index) => ({
    u: velocity(`u-${index}`),
    v: {...velocity(`v-${index}`), validity: wordView(`v-mask-${index}`, cellCount)}
  }));
  const props = {
    grid: centeredGrid(width, height),
    temporalContext: REGULAR_SECONDS,
    maximumIterations: 16,
    parameters: floatView('parameters', GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH),
    slices,
    output: {
      lavd: floatView('lavd', cellCount),
      ivd: floatView('ivd', cellCount),
      validity: wordView('validity', cellCount),
      ivdValidity: wordView('ivd-validity', cellCount),
      meanVorticity: floatView('mean', sliceCount),
      status: {
        iterationCount: wordView('iterations'),
        converged: wordView('converged'),
        iterationLimitReached: wordView('iteration-limit-reached'),
        approximation: wordView('approximation')
      },
      centres: {
        ids: wordView('centres', capacity),
        status: {
          count: wordView('centre-count'),
          requiredCount: wordView('centre-required-count'),
          overflow: wordView('centre-overflow')
        }
      }
    }
  } satisfies GPULagrangianVortexBoundariesProps;
  return {graph, props, floatView, wordView};
}

describe('GPULagrangianVortexBoundaries', () => {
  it('validates shape, spatial and temporal model, and integration budget', () => {
    const {props} = makeProps();
    const construct = (overrides: Partial<GPULagrangianVortexBoundariesProps>) => () =>
      new GPULagrangianVortexBoundaries({...props, ...overrides});
    expect(construct({slices: []})).toThrow(`${ID} slices.length must be an integer in [2, 256]`);
    expect(construct({slices: Array(257).fill(props.slices[0])})).toThrow(
      `${ID} slices.length must be an integer in [2, 256]`
    );
    expect(construct({grid: {...props.grid, width: 1}})).toThrow(
      `${ID} grid.width must be an integer in [2, 65535]`
    );
    expect(construct({grid: {...props.grid, height: 65536}})).toThrow(
      `${ID} grid.height must be an integer in [2, 65535]`
    );
    expect(construct({grid: {...props.grid, width: 4096, height: 1024}})).toThrow(
      `${ID} grid cell count times slices.length must be an integer in [1, 8388608]`
    );
    expect(construct({grid: {...props.grid, affine: [1, 2, 0, 2, 4, 0]}})).toThrow(
      `${ID} grid.affine must be invertible`
    );
    expect(construct({grid: {...props.grid, affine: [1, 0, NaN, 0, 1, 0]}})).toThrow(
      `${ID} grid.affine must contain six finite values`
    );
    expect(construct({grid: {...props.grid, affine: [1e-55, 0, 0, 0, 1, 0]}})).toThrow(
      `${ID} grid.affine inverse must have four finite float32 coefficients`
    );
    expect(
      construct({spatialContext: {coordinateSpace: 'longitude-latitude', metric: 'none'}})
    ).toThrow(new RegExp(`^${ID} spatialContext .+planar`));
    expect(construct({cellSizeMode: 'geographic'})).toThrow(`${ID} cellSizeMode must be uniform`);
    expect(construct({temporalContext: {...REGULAR_SECONDS, axis: {kind: 'irregular'}}})).toThrow(
      `${ID} temporalContext does not support a irregular temporal axis`
    );
    expect(construct({temporalContext: {...REGULAR_SECONDS, encoding: 'double-single'}})).toThrow(
      `${ID} temporalContext does not support double-single times; it reads float32-relative`
    );
    expect(
      construct({temporalContext: {...REGULAR_SECONDS, axis: {kind: 'regular', step: 1n}}})
    ).toThrow(`${ID} temporalContext.axis.step must be a positive finite number of ticks`);
    expect(construct({maximumIterations: 8193})).toThrow(
      `${ID} maximumIterations must be an integer in [0, 8192]`
    );
    expect(construct({maximumIterations: -1})).toThrow(
      `${ID} maximumIterations must be an integer in [0, 8192]`
    );
    expect(construct({maximumIterations: 0})).not.toThrow();
  });

  it('refuses a singular packed inverse and explicitly angular grid or frame metadata', () => {
    const {props} = makeProps();
    const delta = 2 ** -23;
    const singular = {
      ...props.grid,
      affine: [1.5, 1.5 + delta, 0, 1.5, 1.5 + 2 * delta, 0] as const
    };
    const pack = (grid: typeof props.grid) => () =>
      getGPULagrangianVortexBoundariesParameterValues(
        {startTime: 0, duration: 0.5, timeStep: 0.125},
        grid,
        REGULAR_SECONDS,
        3
      );
    expect(() => new GPULagrangianVortexBoundaries({...props, grid: singular})).toThrow(
      `${ID} grid.affine inverse must remain nonsingular`
    );
    expect(pack(singular)).toThrow(`${ID} grid.affine inverse must remain nonsingular`);
    for (const coordinateReferenceSystem of [
      {authority: 'EPSG:4326'},
      {authority: 'EPSG:4269'},
      {projectionJson: {type: 'GeographicCRS'}},
      {wellKnownText: 'GEOGCRS["Angular",CS[ellipsoidal,2],ANGLEUNIT["degree",0.0174532925199433]]'}
    ]) {
      const grid = {...props.grid, coordinateReferenceSystem};
      expect(() => new GPULagrangianVortexBoundaries({...props, grid})).toThrow(
        `${ID} grid.coordinateReferenceSystem must identify planar linear coordinates`
      );
      expect(pack(grid)).toThrow(
        `${ID} grid.coordinateReferenceSystem must identify planar linear coordinates`
      );
    }
    const spatialContext = {
      coordinateSpace: 'planar',
      metric: 'none',
      frame: {id: 'angular', kind: 'crs', crs: 'OGC:CRS84'}
    } as const;
    expect(() => new GPULagrangianVortexBoundaries({...props, spatialContext})).toThrow(
      `${ID} spatialContext.frame must identify planar linear coordinates`
    );
  });

  it('validates packed band views, masks, calibration and parameters', () => {
    const {props, floatView, wordView} = makeProps();
    const [first, ...rest] = props.slices;
    const construct = (u: Partial<(typeof first)['u'] & {scale: number}>) => () =>
      new GPULagrangianVortexBoundaries({
        ...props,
        slices: [{...first, u: {...first.u, ...u}}, ...rest]
      });
    expect(construct({format: 'uint32' as 'float32'})).toThrow(
      `${ID} slices[0].u must be a buffer-backed float32 raster band`
    );
    expect(construct({id: ''})).toThrow(
      `${ID} slices[0].u.id must be a nonempty raster band identifier`
    );
    expect(construct({scale: Infinity})).toThrow(`${ID} slices[0].u.scale must be a finite number`);
    expect(construct({storage: {kind: 'buffer', values: floatView('short', 24)}})).toThrow(
      `${ID} slices[0].u.storage.values must have 25 rows`
    );
    expect(
      construct({
        storage: {
          kind: 'buffer',
          values: wordView('wrong-format', 25) as unknown as GraphDataView<'float32'>
        }
      })
    ).toThrow(`${ID} slices[0].u.storage.values must be packed, uint32-aligned float32 GPU data`);
    expect(
      () =>
        new GPULagrangianVortexBoundaries({
          ...props,
          slices: [{...first, v: {...first.v, validity: wordView('short-mask', 24)}}, ...rest]
        })
    ).toThrow(`${ID} slices[0].v.validity must have 25 rows`);
    expect(
      () =>
        new GPULagrangianVortexBoundaries({...props, parameters: floatView('short-settings', 8)})
    ).toThrow(`${ID} parameters must have 23 rows`);
    expect(
      () =>
        new GPULagrangianVortexBoundaries({
          ...props,
          parameters: wordView(
            'integer-settings',
            GPU_LAGRANGIAN_VORTEX_PARAMETER_LENGTH
          ) as unknown as GraphDataView<'float32'>
        })
    ).toThrow(`${ID} parameters must be packed, uint32-aligned float32 GPU data`);
  });

  it('validates the exact result layouts, status vocabulary and storage ownership', () => {
    const {props, floatView, wordView} = makeProps();
    const {output} = props;
    const construct = (overrides: Partial<GPULagrangianVortexBoundariesProps['output']>) => () =>
      new GPULagrangianVortexBoundaries({...props, output: {...output, ...overrides}});
    expect(construct({meanVorticity: floatView('short-mean', 2)})).toThrow(
      `${ID} output.meanVorticity must have 3 rows`
    );
    expect(
      construct({status: {...output.status, iterationLimitReached: wordView('long-status', 2)}})
    ).toThrow(`${ID} output.status.iterationLimitReached must have 1 rows`);
    const extraStatus = {...output.status, complete: wordView('unsupported-status')};
    expect(construct({status: extraStatus})).toThrow(`${ID} output.status.complete must be one of`);
    expect(construct({lavd: props.slices[0].u.storage.values})).toThrow(
      `${ID} outputs must not share buffers with inputs: output.lavd conflicts with slices[0].u.storage.values`
    );
    expect(construct({ivd: output.lavd})).toThrow(new RegExp(`^${ID} .+overlap`));
    expect(
      construct({centres: {...output.centres, ids: wordView('too-many-centres', 26)}})
    ).toThrow(`${ID} output.centres.ids capacity must be an integer in [0, 25]`);
    expect(
      construct({
        centres: {
          ...output.centres,
          status: {...output.centres.status, count: wordView('long-count', 2)}
        }
      })
    ).toThrow(`${ID} output.centres.status.count must contain one uint32 row`);
    const extraCentreStatus = {
      ...output.centres.status,
      candidateOverflow: wordView('unsupported-overflow')
    };
    expect(construct({centres: {...output.centres, status: extraCentreStatus}})).toThrow(
      `${ID} output.centres.status.candidateOverflow must be one of`
    );
  });

  it('validates graph ownership and device storage before declaring scratch', () => {
    const {graph, props} = makeProps();
    const foreignGraph = new GPUCommandGraph(createNullWebGPUDevice());
    const operation = new GPULagrangianVortexBoundaries(props);
    expect(() => operation.getCommandNodes(foreignGraph)).toThrow(new RegExp(`^${ID} .+graph`));
    Object.defineProperty(graph.device, 'limits', {
      value: {...graph.device.limits, maxStorageBufferBindingSize: 1024}
    });
    expect(() => operation.getCommandNodes(graph)).toThrow(
      `${ID} velocity and vorticity scratch needs 1200 bytes in one binding (limit 1024)`
    );
  });

  it('snapshots nested construction metadata and declares an integer accumulator per slice', () => {
    const {graph, props} = makeProps(5, 5, 3, 0);
    const operation = new GPULagrangianVortexBoundaries(props);
    props.grid.width = 7;
    props.slices[0].u.storage.values = props.slices[1].u.storage.values;
    props.slices.pop();
    props.maximumIterations = 17;
    const nodes = operation.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(operation.estimatedCommandNodeCount);
    const sources = getParsedKernelSources(nodes);
    expect(sources.get(`${ID}-integrate`)).toContain('const WIDTH: u32 = 5u;');
    expect(sources.get(`${ID}-integrate`)).toContain('const LAST_SNAPSHOT: u32 = 2u;');
    expect(sources.get(`${ID}-integrate`)).toContain('const MAXIMUM_ITERATIONS: u32 = 16u;');
    expect(sources.get(`${ID}-integrate`)).toContain('getVorticityDeviation(vorticity, mean)');
    // The float-only subtraction can be reassociated on the GPU even when its operands are halved.
    expect(sources.get(`${ID}-slice-0-curl`)).toContain('bitcast<f32>(largerBits - 0x00800000u)');
    for (let snapshot = 0; snapshot < 3; snapshot++) {
      expect(sources.constantsById.get(`${ID}-slice-${snapshot}-curl`)).toMatchObject({
        SLICE_INDEX: snapshot
      });
      expect(sources.constantsById.get(`${ID}-slice-${snapshot}-mean`)).toMatchObject({
        SLICE_INDEX: snapshot
      });
      expect(sources.constantsById.get(`${ID}-slice-${snapshot}-accumulate`)).toMatchObject({
        SLICE_INDEX: snapshot
      });
      expect(sources.get(`${ID}-slice-${snapshot}-accumulate`)).toContain('array<atomic<i32>>');
    }
    expect(sources.has(`${ID}-centre-count`)).toBe(true);
    expect(sources.has(`${ID}-centre-scatter`)).toBe(false);
  });

  it('keeps each reused slice scratch alive through its mean and orders all means before integration', () => {
    const {graph, props} = makeProps();
    const operation = new GPULagrangianVortexBoundaries(props);
    const nodes = operation.getCommandNodes(graph);
    for (const node of nodes) {
      graph.add({...node, compile: () => ({encode: () => {}})});
    }
    const compiled = graph.compile();
    try {
      const order = compiled.preflight.nodes.map(node => node.id);
      const positionOf = (suffix: string) => {
        const position = order.indexOf(`${ID}-${suffix}`);
        expect(position, suffix).toBeGreaterThanOrEqual(0);
        return position;
      };
      for (let slice = 0; slice < 3; slice++) {
        const curl = positionOf(`slice-${slice}-curl`);
        const clear = positionOf(`slice-${slice}-clear-statistics`);
        const accumulate = positionOf(`slice-${slice}-accumulate`);
        const mean = positionOf(`slice-${slice}-mean`);
        expect(positionOf('validate-plan')).toBeLessThan(curl);
        expect(Math.max(curl, clear)).toBeLessThan(accumulate);
        expect(accumulate).toBeLessThan(mean);
        expect(mean).toBeLessThan(positionOf('integrate'));
        if (slice < 2) {
          expect(accumulate).toBeLessThan(positionOf(`slice-${slice + 1}-curl`));
          expect(mean).toBeLessThan(positionOf(`slice-${slice + 1}-clear-statistics`));
        }
      }
      expect(positionOf('integrate')).toBeLessThan(positionOf('completed-intervals-finalize'));
      expect(positionOf('completed-intervals-finalize')).toBeLessThan(positionOf('status'));
      expect(positionOf('status')).toBeLessThan(positionOf('centre-flags'));
      expect(positionOf('centre-flags')).toBeLessThan(positionOf('centre-scatter'));
    } finally {
      compiled.destroy();
    }
  });

  it('publishes the signed integer mean with cancellation and round-to-even at float32 limits', () => {
    const {graph, props} = makeProps();
    const sources = getParsedKernelSources(
      new GPULagrangianVortexBoundaries(props).getCommandNodes(graph)
    );
    const nodeId = `${ID}-slice-0-mean`;
    const source = sources.get(nodeId);
    expect(source).toBeDefined();
    // The interpreter does not implement the generated phony binding references.
    const shader = new WgslExec(new WgslParser().parse(source!.replace(/^ *_ = .*;\n/gm, '')));
    const statistics = new Int32Array(39);
    const output = new Float32Array(1);
    const publish = (count: number) => {
      statistics[38] = count;
      shader.dispatchWorkgroups(
        'main',
        [1, 1, 1],
        {0: {0: statistics, 1: output}},
        {
          constants: sources.constantsById.get(nodeId)
        }
      );
      statistics.fill(0);
      return output[0];
    };
    // The terms in bins 22 and 23 cancel only when the carry is propagated.
    statistics[18] = 128;
    statistics[22] = 256;
    statistics[23] = -1;
    expect(publish(8)).toBe(0.5);
    statistics[18] = -32;
    expect(publish(3)).toBe(Math.fround(-1 / 3));
    statistics[0] = 3;
    expect(publish(2)).toBe(2 * 2 ** -149);
    const maximumCellCount = 2 ** 22;
    statistics.set(
      [224, 255, 255, 31].map(byte => byte * maximumCellCount),
      31
    );
    expect(publish(maximumCellCount)).toBe(Math.fround(3.4028234663852886e38));
    expect(publish(0)).toBeNaN();
  });

  it('bounds the graph declaration near the stacked storage cap', () => {
    const {graph, props} = makeProps(2048, 2048, 2, 1);
    const operation = new GPULagrangianVortexBoundaries(props);
    const nodes = operation.getCommandNodes(graph);
    expect(nodes.length).toBeLessThanOrEqual(operation.estimatedCommandNodeCount);
  });

  it('inverts the declared shear before rounding the inverse to float32', () => {
    const {props} = makeProps(2, 2, 2);
    const delta = 3 * 2 ** -25;
    const grid = {...props.grid, affine: [1, 1, 0, 1, 1 + delta, 0] as const};
    const values = getGPULagrangianVortexBoundariesParameterValues(
      {startTime: 0, duration: 0, timeStep: 1},
      grid,
      REGULAR_SECONDS,
      2
    );
    expect([...values.slice(0, 4)]).toEqual(
      [(1 + delta) / delta, -1 / delta, -1 / delta, 1 / delta].map(Math.fround)
    );
    expect(() => new GPULagrangianVortexBoundaries({...props, grid})).not.toThrow();
  });

  it('packs a sheared inverse affine and checks the sampled time window', () => {
    const fixture = makeTimeVaryingShear();
    const pack = (overrides: Partial<typeof fixture.settings>) =>
      getGPULagrangianVortexBoundariesParameterValues(
        {...fixture.settings, ...overrides},
        fixture.grid,
        fixture.temporalContext,
        fixture.slices.length
      );
    const values = getGPULagrangianVortexBoundariesParameterValues(
      fixture.settings,
      centeredGrid(5, 9, [2, 1, 0, -1]),
      fixture.temporalContext,
      3
    );
    expect([...values.slice(0, 8)].map(value => value + 0)).toEqual([0.5, 0.5, 0, -1, 0, 1, 24, 1]);
    expect([...values.slice(8, 13)]).toEqual([0.25, 1, 1 / 16, 1 / 16, 12]);
    expect([...values.slice(18, 23)]).toEqual([0, 0.75, 1 / 16, 1 / 16, 12]);
    const decimal = pack({startTime: 0, duration: 0.15, timeStep: 0.01});
    expect(decimal[6]).toBe(15);
    expect(decimal[12]).toBe(15);
    expect(() => pack({startTime: -1})).toThrow(`${ID} startTime must be finite and nonnegative`);
    expect(() => pack({duration: 2})).toThrow(
      `${ID} startTime + duration must lie in the sampled time range`
    );
    expect(() => pack({duration: -1})).toThrow(
      `${ID} duration must be a finite number in [0, Infinity]`
    );
    expect(() => pack({duration: 1e-16})).toThrow(`${ID} positive duration must remain positive`);
    expect(() => pack({timeStep: 0})).toThrow(`${ID} timeStep must be positive in float32`);
    expect(() => pack({minimumLagrangianDeviation: -1})).toThrow(
      `${ID} minimumLagrangianDeviation must be a finite number in [0, Infinity]`
    );
  });
});

describe('LAVD analytical reference', () => {
  it('matches rigid rotation in the core and still water outside the compact patch', () => {
    const result = computeVortexReference(makeRotationPatch());
    result.meanVorticity.forEach(value => expect(value).toBeCloseTo(0, 12));
    expect(result.ivd[312]).toBeCloseTo(0.5, 12);
    expect(result.lavd[313]).toBeCloseTo(0.5, 12);
    expect(result.lavd[0]).toBeCloseTo(0, 12);
  });

  it('uses the signed spatial mean of each slice before taking the temporal absolute deviation', () => {
    const fixture = makeTimeVaryingShear();
    const result = computeVortexReference(fixture);
    expect(result.meanVorticity).toEqual([0.25, -0.5, 0.75]);
    expect(result.ivd[23]).toBe(0.125);
    expect(result.lavd[23]).toBeCloseTo(0.15625, 12);
    expect(result.lavd[22]).toBe(0);
    const partial = computeVortexReference({...fixture, maximumIterations: 4});
    expect(partial.lavd[23]).toBeCloseTo(0.015625, 12);
    expect(partial.status).toEqual({
      iterationCount: 4,
      converged: 0,
      iterationLimitReached: 1,
      approximation: 1
    });
    const emptyBudget = computeVortexReference({...fixture, maximumIterations: 0});
    expect(emptyBudget.lavd[23]).toBe(0);
    expect(emptyBudget.ivd[23]).toBe(0.125);
    expect(emptyBudget.status.iterationLimitReached).toBe(1);
  });

  it('integrates along the moving trajectory and keeps IVD when the seed exits', () => {
    const result = computeVortexReference(makeTranslatingShear());
    expect(result.ivd[25]).toBe(0.25);
    expect(result.lavd[25]).toBeCloseTo(0.3125, 12);
    expect(result.ivdValidity[27]).toBe(1);
    expect(result.validity[27]).toBe(0);
    expect(result.lavd[27]).toBeNaN();
  });

  it('finds the Lamb–Oseen centre and strong LAVD in both lobes of the unsteady double gyre', () => {
    const lamb = computeVortexReference(makeLambOseen());
    // At the stationary centre, the centred finite difference equals (1 - exp(-h²)) / h².
    const spacingSquared = 0.25 ** 2;
    const coreCurl = -Math.expm1(-spacingSquared) / spacingSquared;
    expect(lamb.lavd[312] + lamb.meanVorticity[0]).toBeCloseTo(coreCurl, 6);
    expect(lamb.centres).toEqual([312]);
    const gyre = computeVortexReference(makeDoubleGyre());
    const left = gyre.lavd[420];
    const right = gyre.lavd[440];
    const middle = gyre.lavd[430];
    expect(left).toBeGreaterThan(middle + 1);
    expect(right).toBeGreaterThan(middle + 1);
    expect(Math.abs(left - right)).toBeGreaterThan(0.05);
    expect(gyre.centres).toHaveLength(2);
  });

  it('keeps the initial IVD and refuses LAVD when a coarse step encounters an empty slice', () => {
    const fixture = makeMissingSnapshot();
    const result = computeVortexReference(fixture);
    expect(result.ivdValidity[12]).toBe(1);
    expect(result.validity[12]).toBe(0);
    expect(result.meanVorticity[1]).toBeNaN();
    expect(result.status).toEqual({
      iterationCount: 0,
      converged: 0,
      iterationLimitReached: 0,
      approximation: 1
    });
    const still = fixture.slices[0];
    const completeSnapshots = {...fixture, slices: Array.from({length: 5}, () => still)};
    const capped = computeVortexReference(completeSnapshots);
    expect(capped.lavd[12]).toBe(0);
    expect(capped.status).toMatchObject({
      iterationCount: 1,
      converged: 0,
      iterationLimitReached: 1
    });
    const complete = computeVortexReference({...completeSnapshots, maximumIterations: 4});
    expect(complete.status).toMatchObject({
      iterationCount: 4,
      converged: 1,
      iterationLimitReached: 0
    });
  });

  it('recovers the quarter-turn integral of a linear sign reversal under midpoint refinement', () => {
    const fixture = makeReversingPatch();
    const coarse = computeVortexReference(fixture);
    const fine = computeVortexReference({
      ...fixture,
      settings: {...fixture.settings, timeStep: 0.5}
    });
    expect(coarse.ivd[312]).toBeCloseTo(0.5, 12);
    expect(coarse.lavd[312]).toBeCloseTo(0, 12);
    expect(fine.lavd[312]).toBeCloseTo(0.25, 12);
  });

  it('keeps the huge uniform mean and excludes calibrated decimal no-data in the raw domain', () => {
    const uniform = computeVortexReference(makeLargeUniformCurl());
    expect(uniform.meanVorticity).toEqual([2 ** 127, 2 ** 127]);
    expect(uniform.ivd).toEqual(Array(6).fill(0));
    const missing = computeVortexReference(makeDecimalNoData());
    expect(missing.ivdValidity[14]).toBe(0);
    expect(missing.ivdValidity[13]).toBe(0);
    expect(missing.meanVorticity[0]).toBeCloseTo(-2.75 / 21, 12);
  });
});
