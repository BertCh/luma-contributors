// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {createTransientView, GPUCommandGraph} from '@luma.gl/graph/gpu-core';
import {Buffer} from '@luma.gl/core';
import {expect, it} from 'vitest';
import {
  getGPUSplatSkyViewFactorParameterValues,
  getSplatSkyDirectionOnCPU,
  GPUSplatRayGrid,
  GPUSplatSkyViewFactor,
  GPU_SPLAT_MAXIMUM_CELL_SPLATS,
  GPU_SPLAT_MAXIMUM_RAY_CELLS,
  GPU_SPLAT_MAXIMUM_RAY_COUNT,
  GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS,
  GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH,
  GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH,
  GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT,
  GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT,
  validateSplatRayGridQueryCompatibility,
  type GPUSplatSkyViewFactorProps
} from '@luma-contributors/analysis/splat-analysis';
import {ADDITION_ROUNDING_ERROR_WGSL} from '../../src/analysis-core/kernels/addition-rounding-error-wgsl';
import {
  getSplatDirectionTransmittanceNodes,
  prepareSplatDirectionTransmittance
} from '../../src/splat-analysis/operations/splat-direction-transmittance-nodes';
import {auditWGSLModule, stripWGSLComments} from '../analysis-core/kernel-audit/kernel-audit-wgsl';
import {
  createInputBuffer,
  createNullWebGPUDevice,
  getParsedKernelSources
} from '../utils/gpu-contributor-test-utils';

const IDENTIFIER = 'gpu-splat-sky-view-factor';

function makeShape(targetCount = 3, sceneRows = 2, sectorCount = 4) {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const view = <Format extends 'float32' | 'float32x3' | 'float32x4' | 'uint32'>(
    name: string,
    format: Format,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    scene: {
      positions: view('positions', 'float32x3', sceneRows),
      scales: view('scales', 'float32x3', sceneRows),
      rotations: view('rotations', 'float32x4', sceneRows),
      opacities: view('opacity', 'float32', sceneRows)
    },
    rayGrid: {
      dimensions: [2, 2, 2] as [number, number, number],
      rowCount: sceneRows,
      parameters: view('grid-parameters', 'float32', GPU_SPLAT_RAY_GRID_PARAMETER_LENGTH),
      cellOffsets: view('offsets', 'uint32', 9),
      sceneRows: view('pairs', 'uint32', 12),
      status: {
        count: view('count', 'uint32', 1),
        requiredCount: view('required-count', 'uint32', 1),
        overflow: view('grid-overflow', 'uint32', 1)
      }
    },
    targets: view('targets', 'float32x3', targetCount),
    normals: view('normals', 'float32x3', targetCount),
    parameters: view('parameters', 'float32', GPU_SPLAT_SKY_VIEW_FACTOR_PARAMETER_LENGTH),
    directionCount: 16,
    weighting: 'cosine' as GPUSplatSkyViewFactorProps['weighting'],
    sectorCount,
    maximumRayCells: 16,
    maximumCellSplats: 8,
    output: {
      skyViewFactors: view('sky-view', 'float32', targetCount),
      openness: view('openness', 'float32', targetCount * sectorCount),
      validity: view('validity', 'uint32', targetCount),
      targetStatus: view('target-status', 'uint32', targetCount),
      status: {
        candidateOverflow: view('loss', 'uint32', 1),
        invalidCount: view('invalid', 'uint32', 1)
      }
    }
  };
  return {graph, props, view};
}

it('validates the named direction, sector, pair and ray-walk capacities', () => {
  const {props} = makeShape();
  for (const [name, maximum] of [
    ['directionCount', GPU_SPLAT_SKY_VIEW_MAXIMUM_DIRECTION_COUNT],
    ['maximumRayCells', GPU_SPLAT_MAXIMUM_RAY_CELLS],
    ['maximumCellSplats', GPU_SPLAT_MAXIMUM_CELL_SPLATS]
  ] as const) {
    expect(() => new GPUSplatSkyViewFactor({...props, [name]: maximum})).not.toThrow();
    expect(() => new GPUSplatSkyViewFactor({...props, [name]: maximum + 1})).toThrow(
      `${IDENTIFIER} ${name} must be an integer in [1, ${maximum}]`
    );
  }
  const maximumSectors = GPU_SPLAT_SKY_VIEW_MAXIMUM_SECTOR_COUNT;
  expect(() => new GPUSplatSkyViewFactor(makeShape(3, 2, maximumSectors).props)).not.toThrow();
  expect(() => new GPUSplatSkyViewFactor(makeShape(3, 2, maximumSectors + 1).props)).toThrow(
    `${IDENTIFIER} sectorCount must be an integer in [1, ${maximumSectors}]`
  );
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...makeShape(GPU_SPLAT_MAXIMUM_RAY_COUNT + 1, 2, 1).props,
        directionCount: 1
      })
  ).toThrow(
    `${IDENTIFIER} targets.length * directionCount must be an integer in [0, ${GPU_SPLAT_MAXIMUM_RAY_COUNT}]`
  );
  expect(
    () => new GPUSplatSkyViewFactor(makeShape(3, GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1).props)
  ).toThrow(
    `${IDENTIFIER} scene row count must be an integer in [0, ${GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS}]`
  );
});

it('rejects an oversized scene from a real one-pair ray grid and accepts the public limit', () => {
  for (const rowCount of [GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS + 1, GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS]) {
    const {graph, props, view} = makeShape(1, rowCount, 1);
    try {
      const mask = new Uint32Array(rowCount);
      mask[0] = 1;
      const buffer = createInputBuffer(graph.device, mask);
      const handle = graph.importBuffer(
        {id: 'one-kept-row', byteLength: buffer.byteLength, usage: buffer.usage},
        buffer
      );
      const scene = {
        ...props.scene,
        mask: graph.createDataView(handle, {format: 'uint32', length: rowCount})
      };
      const grid = new GPUSplatRayGrid({
        scene,
        dimensions: [1, 1, 1],
        parameters: props.rayGrid.parameters,
        output: {
          cellOffsets: view('single-cell-offsets', 'uint32', 2),
          sceneRows: view('one-pair', 'uint32', 1),
          status: {
            ...props.rayGrid.status,
            candidateOverflow: view('grid-candidate-loss', 'uint32', 1)
          }
        }
      });
      graph.add(grid);
      const preflight = () => validateSplatRayGridQueryCompatibility(grid.port.rowCount);
      const query = () =>
        new GPUSplatSkyViewFactor({...props, scene, rayGrid: grid.port, directionCount: 1});
      if (rowCount > GPU_SPLAT_MAXIMUM_RAY_SCENE_ROWS) {
        expect(preflight).toThrow(
          /scene row count for ray queries must be an integer in \[0, 2097152\]/
        );
        expect(query).toThrow(/scene row count must be an integer in \[0, 2097152\]/);
      } else {
        expect(preflight).not.toThrow();
        expect(query).not.toThrow();
      }
    } finally {
      graph.device.destroy();
    }
  }
});

it('rejects collapsed or overflowing encoded intervals for packed and staged settings', () => {
  const {props} = makeShape(1, 0, 1);
  const maximumFloat32 = Math.fround(3.4028234663852886e38);
  const invalidIntervals = [
    {startOffset: 1, maximumDistance: 2 ** -25},
    {startOffset: maximumFloat32, maximumDistance: maximumFloat32}
  ];
  for (const settings of invalidIntervals) {
    const diagnostic =
      /^gpu-splat-sky-view-factor startOffset \+ maximumDistance must be finite and greater than startOffset in float32/;
    expect(() => getGPUSplatSkyViewFactorParameterValues(settings)).toThrow(diagnostic);
    expect(() => new GPUSplatSkyViewFactor({...props, parameters: undefined, ...settings})).toThrow(
      diagnostic
    );
  }
  expect(
    getGPUSplatSkyViewFactorParameterValues({startOffset: 1, maximumDistance: 2 ** -23})[1]
  ).toBe(2 ** -23);
});

it('refuses malformed packed views, output aliasing and unsupported options', () => {
  const {props, view} = makeShape();
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        targets: view('wrong', 'uint32', 3)
      } as unknown as GPUSplatSkyViewFactorProps)
  ).toThrow(/^gpu-splat-sky-view-factor targets.*float32x3/);
  expect(
    () => new GPUSplatSkyViewFactor({...props, normals: view('short', 'float32x3', 2)})
  ).toThrow(/^gpu-splat-sky-view-factor normals must have 3 rows/);
  expect(
    () => new GPUSplatSkyViewFactor({...props, parameters: view('short-parameters', 'float32', 2)})
  ).toThrow(/^gpu-splat-sky-view-factor parameters must have 3 rows/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        output: {...props.output, openness: view('short-rose', 'float32', 11)}
      })
  ).toThrow(/^gpu-splat-sky-view-factor output.openness must have 12 rows/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        output: {...props.output, skyViewFactors: props.parameters}
      })
  ).toThrow(/^gpu-splat-sky-view-factor outputs must not share buffers with inputs/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        output: {...props.output, validity: props.output.targetStatus}
      })
  ).toThrow(
    /^gpu-splat-sky-view-factor output.targetStatus must not share a buffer with output.validity/
  );
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        sectorCount: 4,
        output: {...props.output, openness: undefined}
      })
  ).toThrow(/^gpu-splat-sky-view-factor sectorCount requires output.openness/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        weighting: 'bad'
      } as unknown as GPUSplatSkyViewFactorProps)
  ).toThrow(/^gpu-splat-sky-view-factor weighting must be/);
});

it('rejects inherited certificates and validates the optional approximation scalar', () => {
  const {props, view} = makeShape();
  const status = {
    __proto__: {
      get complete() {
        throw new Error('review regression: unsupported getters must not be read');
      }
    },
    ...props.output.status
  };
  expect(() => new GPUSplatSkyViewFactor({...props, output: {...props.output, status}})).toThrow(
    /^gpu-splat-sky-view-factor output.status.complete is unsupported/
  );
  const nonEnumerable = {...props.output.status};
  Object.defineProperty(nonEnumerable, 'overflow', {value: undefined});
  expect(
    () => new GPUSplatSkyViewFactor({...props, output: {...props.output, status: nonEnumerable}})
  ).toThrow(/^gpu-splat-sky-view-factor output.status.overflow is unsupported/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, approximation: view('long-approximation', 'uint32', 2)}
        }
      })
  ).toThrow(/^gpu-splat-sky-view-factor output.status.approximation must have 1 rows?/);
  expect(
    () =>
      new GPUSplatSkyViewFactor({
        ...props,
        output: {
          ...props.output,
          status: {...props.output.status, approximation: props.output.status.candidateOverflow}
        }
      })
  ).toThrow(/^gpu-splat-sky-view-factor output.approximation must not share a buffer/);
});

it('uses identical shader sources for different staged settings and the live parameter view', () => {
  const first = makeShape();
  const second = makeShape();
  const live = makeShape();
  const firstProducer = new GPUSplatSkyViewFactor({
    ...first.props,
    parameters: undefined,
    startOffset: 0.25,
    maximumDistance: 10,
    minimumAlpha: 0
  });
  const secondProducer = new GPUSplatSkyViewFactor({
    ...second.props,
    parameters: undefined,
    startOffset: 0.5,
    maximumDistance: 40,
    minimumAlpha: 0.1
  });
  const liveProducer = new GPUSplatSkyViewFactor(live.props);
  const firstNodes = firstProducer.getCommandNodes(first.graph);
  const secondNodes = secondProducer.getCommandNodes(second.graph);
  const liveNodes = liveProducer.getCommandNodes(live.graph);
  expect(firstNodes.map(node => node.id)).toContain(`${IDENTIFIER}-direction-parameters-upload`);
  expect(firstNodes).toHaveLength(liveNodes.length + 1);
  expect(firstNodes.length).toBeLessThanOrEqual(firstProducer.estimatedCommandNodeCount);
  const firstSources = getParsedKernelSources(firstNodes);
  const secondSources = getParsedKernelSources(secondNodes);
  const liveSources = getParsedKernelSources(liveNodes);
  for (const name of ['ray-walk', 'reduce-directions']) {
    const id = `${IDENTIFIER}-${name}`;
    expect(firstSources.get(id), id).toBeDefined();
    expect(firstSources.get(id), id).toBe(secondSources.get(id));
    expect(firstSources.get(id), id).toBe(liveSources.get(id));
  }
  expect(firstSources.get(`${IDENTIFIER}-ray-walk`)).toContain(
    'let startOffset = readParameters(0u)'
  );
});

it.each([
  'sky view',
  'shared direction transmittance'
] as const)('declares each WGSL function once per kernel for %s', route => {
  const {graph, props, view} = makeShape();
  const {scene, rayGrid, targets, normals, directionCount, parameters, output} = props;
  const nodes =
    route === 'sky view'
      ? new GPUSplatSkyViewFactor(props).getCommandNodes(graph)
      : getSplatDirectionTransmittanceNodes(
          graph,
          prepareSplatDirectionTransmittance({
            id: 'direction-audit',
            operation: 'DirectionAudit',
            scene,
            rayGrid,
            targets,
            normals,
            directionCount,
            parameters,
            directionInputs: {directions: view('supplied-directions', 'float32x4', directionCount)},
            // Exercise the same composition as a product with a rounding helper in both stages.
            directionDeclarations: `${ADDITION_ROUNDING_ERROR_WGSL}
fn readSampleWeight(sample: vec4f) -> f32 { return sample.w; }`,
            reductionDeclarations: ADDITION_ROUNDING_ERROR_WGSL,
            generateDirection: `
let sample = readDirections(directionIndex);
direction = sample.xyz;
sampleWeight = readSampleWeight(sample);`,
            initialize: 'var total = 0.0;',
            accumulate: 'total += sampleWeight * incidence * transmission;',
            finish: 'factor[factorOffset + index] = select(missingValue, total, targetValid);',
            outputs: {factor: {view: output.skyViewFactors}},
            validity: output.validity,
            targetStatus: output.targetStatus,
            ...output.status
          })
        );
  const {configurations} = getParsedKernelSources(nodes);
  const walk = configurations.find(kernel => kernel.id.endsWith('-ray-walk'));
  expect(walk?.source).toContain('fn getAdditionRoundingError(');
  if (route === 'shared direction transmittance') {
    expect(walk?.source).toContain('fn readSampleWeight(');
    expect(
      configurations.find(kernel => kernel.id.endsWith('-reduce-directions'))?.source
    ).toContain('fn getAdditionRoundingError(');
  }
  for (const {id, source} of configurations) {
    const names = new Set<string>();
    for (const [, name] of stripWGSLComments(source).matchAll(/\bfn\s+([A-Za-z_]\w*)\s*\(/g)) {
      expect(names.has(name), `${id} redeclares ${name}`).toBe(false);
      names.add(name);
    }
  }
});

it('snapshots compile-time choices and emits parsed unordered kernels within its node estimate', () => {
  const {graph, props, view} = makeShape();
  const contributor = new GPUSplatSkyViewFactor(props);
  props.directionCount = 5;
  props.weighting = 'uniform';
  props.sectorCount = 1;
  props.maximumCellSplats = 1;
  props.rayGrid.dimensions[0] = 1;
  props.rayGrid.status.overflow = props.rayGrid.status.count;
  props.output.openness = view('wrong-rose', 'float32', 1);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  const walk = sources.get(`${IDENTIFIER}-ray-walk`);
  expect(walk).toContain('index % 16u');
  expect(walk).toContain('candidate < 8u');
  expect(walk).toContain('vec3i(2, 2, 2)');
  expect(walk).toContain('let unitNormal = getSplatUnitVector(normal);');
  expect(walk).toContain('writeDirectionSamples(index, vec4f(segmentTransmittance,');
  expect(walk).not.toContain('sortedRows');
  const reduce = sources.get(`${IDENTIFIER}-reduce-directions`);
  expect(reduce).toContain('directionIndex < 16u');
  expect(reduce).toContain('sectorIndex < 4u');
  expect(reduce).toContain('let unitTargetNormal = getSplatUnitVector(targetNormal);');
  expect(reduce).toContain('projectedTransmission / projectedWeights');
  for (const {id, source, constants} of sources.configurations) {
    expect(auditWGSLModule(source, constants), id).toEqual([]);
  }
});

it('validates the original readable grid status before capturing its views', () => {
  const {props, view} = makeShape();
  const unsupported = {
    __proto__: {
      get approximation() {
        return props.rayGrid.status.overflow;
      }
    },
    ...props.rayGrid.status
  };
  const constructWithStatus = (status: GPUSplatSkyViewFactorProps['rayGrid']['status']) =>
    new GPUSplatSkyViewFactor({...props, rayGrid: {...props.rayGrid, status}});
  expect(() => constructWithStatus(unsupported)).toThrow(
    /rayGrid.status.approximation is unsupported/
  );
  expect(() =>
    constructWithStatus({...props.rayGrid.status, unresolvedCount: view('long-count', 'uint32', 2)})
  ).toThrow(/rayGrid.status.unresolvedCount must have 1 rows?/);
});

it('writes both batch diagnostics for a zero-target graph', () => {
  const {graph, props} = makeShape(0, 0);
  const contributor = new GPUSplatSkyViewFactor(props);
  const nodes = contributor.getCommandNodes(graph);
  expect(nodes).toHaveLength(2);
  expect(nodes).toHaveLength(contributor.estimatedCommandNodeCount);
  const sources = getParsedKernelSources(nodes);
  expect(sources.get(`${IDENTIFIER}-grid-loss`)).toContain('rayOverflow[rayOverflowOffset]');
  expect(sources.get(`${IDENTIFIER}-publish-invalid-count`)).toContain(
    'invalidCount[invalidCountOffset] = 0u'
  );
});

it('checks inactive view format and ownership without requiring storage usage', () => {
  const {graph, props} = makeShape(0, 0);
  const foreign = makeShape(0, 0);
  try {
    const placeholder = graph.createTransientBuffer({
      id: 'unbound-factor',
      byteLength: 4,
      usage: Buffer.COPY_DST
    });
    const skyViewFactors = graph.createDataView(placeholder, {format: 'float32', length: 0});
    const wrongFormat = graph.createDataView(placeholder, {format: 'uint32', length: 0});
    expect(
      () =>
        new GPUSplatSkyViewFactor({
          ...props,
          output: {...props.output, skyViewFactors: wrongFormat as unknown as typeof skyViewFactors}
        })
    ).toThrow(/output.skyViewFactors must be packed.*float32/);
    const wrongOwner = new GPUSplatSkyViewFactor({
      ...props,
      output: {...props.output, skyViewFactors: foreign.props.output.skyViewFactors}
    });
    expect(() => wrongOwner.getCommandNodes(graph)).toThrow(
      /views must belong to the target graph/
    );
    const local = new GPUSplatSkyViewFactor({...props, output: {...props.output, skyViewFactors}});
    expect(local.getCommandNodes(graph)).toHaveLength(2);
  } finally {
    foreign.graph.device.destroy();
    graph.device.destroy();
  }
});

it('preflights the pair binding before declaring scratch or nodes', () => {
  const {graph, props} = makeShape();
  const contributor = new GPUSplatSkyViewFactor({...props, directionCount: 64});
  const limits = graph.device.limits;
  const originalBindingSize = limits.maxStorageBufferBindingSize;
  Object.assign(limits, {maxStorageBufferBindingSize: 1024});
  try {
    expect(() => contributor.getCommandNodes(graph)).toThrow(
      'gpu-splat-sky-view-factor target-direction sample scratch needs 3072 bytes in one binding (limit 1024)'
    );
  } finally {
    Object.assign(limits, {maxStorageBufferBindingSize: originalBindingSize});
  }
  expect(contributor.getCommandNodes(graph).length).toBeLessThanOrEqual(
    contributor.estimatedCommandNodeCount
  );
});

it('packs per-frame floats and produces unit, midpoint-stratified sky directions', () => {
  expect([
    ...getGPUSplatSkyViewFactorParameterValues({
      startOffset: 0.25,
      maximumDistance: 32,
      minimumAlpha: 0.5
    })
  ]).toEqual([0.25, 32, 0.5]);
  expect(() => getGPUSplatSkyViewFactorParameterValues({startOffset: -1})).toThrow(
    /^gpu-splat-sky-view-factor startOffset/
  );
  expect(() => getGPUSplatSkyViewFactorParameterValues({maximumDistance: Infinity})).toThrow(
    /^gpu-splat-sky-view-factor maximumDistance/
  );
  expect(() => getGPUSplatSkyViewFactorParameterValues({minimumAlpha: NaN})).toThrow(
    /^gpu-splat-sky-view-factor minimumAlpha/
  );
  expect(() => getSplatSkyDirectionOnCPU(9, 9)).toThrow(
    /^gpu-splat-sky-view-factor directionIndex/
  );
  const directionCount = 47;
  let sumHeight = 0;
  for (let index = 0; index < directionCount; index++) {
    const direction = getSplatSkyDirectionOnCPU(directionCount, index);
    expect(Math.abs(Math.hypot(...direction) - 1), `direction ${index}: ${direction}`).toBeLessThan(
      1e-15
    );
    expect(direction[2]).toBe((index + 0.5) / directionCount);
    sumHeight += direction[2];
  }
  // The midpoint rule's exact total is N/2. The serial host sum rounds in float64.
  expect(sumHeight).toBeCloseTo(directionCount / 2, 13);
  expect(getSplatSkyDirectionOnCPU(2, 0)).toEqual([Math.sqrt(1 - 0.25 ** 2), 0, 0.25]);
});
