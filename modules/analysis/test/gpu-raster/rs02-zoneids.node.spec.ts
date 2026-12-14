// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {runInNewContext} from 'node:vm';
import {Buffer} from '@luma.gl/core';
import {
  createTransientView,
  GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {expect, it} from 'vitest';
import {encodeRasterFractionalZoneIds} from '../../src/raster-analysis/fractional-categorical-statistics/index';
import {
  GPURasterFractionalCategoricalStatistics,
  type GPURasterFractionalCategoricalStatisticsProps
} from '../../src/raster-analysis/gpu-raster-fractional-categorical-statistics';
import {
  createNullWebGPUDevice,
  createVectorView,
  getGPUCommandNodeKernelSources,
  getGPUCommandNodePipelineKeys
} from '../utils/gpu-contributor-test-utils';
import {createScalabilityProps} from './raster-fractional-scalability/raster-fractional-scalability-fixture';
import {
  ACTIVE_COUNT,
  MISSING_ZONE_ID,
  referenceFractionalZoneStatistics,
  ZONE_DICTIONARY,
  ZONE_IDS
} from './rs02-zoneids-reference';

function createProps(tupleCapacity = 11) {
  const device = createNullWebGPUDevice();
  const graph = new GPUCommandGraph(device);
  const {categorical} = createScalabilityProps(graph, 4, tupleCapacity);
  const view = <Format extends 'uint32' | 'float32'>(
    format: Format,
    name: string,
    length: number
  ) => createTransientView(graph, name, format, length);
  const props = {
    ...categorical,
    id: 'rs02-zoneids',
    tupleTileSize: 3,
    zoneDictionary: view('uint32', 'dictionary', 4),
    output: {
      ...categorical.output,
      sourceZoneIds: view('uint32', 'source-zone-ids', 4),
      denseZoneRows: view('uint32', 'dense-zone-rows', 4),
      status: {invalidCount: view('uint32', 'invalid-count', 1)}
    }
  };
  return {device, graph, props, view};
}

it('checks the linear oracle against hand-computed class support, area, and tie winners', () => {
  const actual = referenceFractionalZoneStatistics(
    ZONE_DICTIONARY,
    ZONE_IDS,
    ACTIVE_COUNT,
    [1, 1, 1, 1]
  );
  expect(actual.sourceZoneIds).toEqual([7, 4000000000, 4000000001, 4294967294]);
  expect(actual.denseZoneRows).toEqual([0, 1, 2, 3]);
  expect(actual.coverageSums).toEqual([0.75, 0.25, 0.5, 0.5, 0.25, 0.25, 0.5, 0.5]);
  expect(actual.classAreas).toEqual([1.5, 0.5, 1, 1, 0.5, 0.5, 1, 1]);
  expect(actual.proportions).toEqual([0.75, 0.25, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5]);
  expect(actual.coveredArea).toEqual([2, 2, 2, 4]);
  expect(actual.validArea).toEqual([2, 2, 1, 2]);
  expect(actual.missingArea).toEqual([0, 0, 1, 2]);
  expect(actual.majority).toEqual([0, 1, 1, 1]);
  expect(actual.minority).toEqual([1, 0, 0, 0]);
  expect(actual.validity).toEqual([1, 1, 1, 1]);
  expect(actual.invalidCount).toEqual([0]);
  const missing = referenceFractionalZoneStatistics(ZONE_DICTIONARY, [8], 1, [1, 1, 1, 1]);
  expect(missing.invalidCount).toEqual([1]);
  expect(missing.denseZoneRows).toEqual([0, 1, 2, 3]);
  expect(missing.coveredArea).toEqual([NaN, NaN, NaN, NaN]);
});

it('preserves the caller string mapping and reserves the missing-key word', () => {
  const dictionary = new Map([
    ['東', 4000000001],
    ['__proto__', 0],
    ['', 4000000000]
  ]);
  const encoded = encodeRasterFractionalZoneIds(
    ['東', '', '__proto__', 'unknown', '東'],
    dictionary
  );
  expect([...encoded.zoneIds]).toEqual([4000000001, 4000000000, 0, MISSING_ZONE_ID, 4000000001]);
  expect([...encoded.zoneDictionary]).toEqual([0, 4000000000, 4000000001]);
  expect(() => encodeRasterFractionalZoneIds([], new Map())).toThrow(
    /^encodeRasterFractionalZoneIds zoneDictionary.size must be an integer in \[1, 4294967295\]/
  );
  for (const badValue of [-1, 3.5, MISSING_ZONE_ID, 4294967296, NaN]) {
    expect(() => encodeRasterFractionalZoneIds([], new Map([['zone', badValue]]))).toThrow(
      /^encodeRasterFractionalZoneIds zoneDictionary\["zone"\] must be an integer in \[0, 4294967294\]/
    );
  }
  expect(() =>
    encodeRasterFractionalZoneIds(
      [],
      new Map([
        ['a', 1],
        ['b', 1]
      ])
    )
  ).toThrow(/^encodeRasterFractionalZoneIds zoneDictionary values must be unique/);
});

it('rejects malformed dictionary and mapping ports at construction', () => {
  const {graph, props, view} = createProps();
  const build = (changed: Partial<GPURasterFractionalCategoricalStatisticsProps>) =>
    new GPURasterFractionalCategoricalStatistics({...props, ...changed});
  const {output} = props;
  expect(() => build({zoneDictionary: undefined})).toThrow(
    /^rs02-zoneids zoneDictionary is required/
  );
  expect(() => build({zoneDictionary: view('uint32', 'short-dictionary', 3)})).toThrow(
    /^rs02-zoneids zoneDictionary must have 4 rows/
  );
  expect(() => build({zoneDictionary: view('uint32', 'long-dictionary', 5)})).toThrow(
    /^rs02-zoneids zoneDictionary must have 4 rows/
  );
  const wrongFormat = view('float32', 'wrong-dictionary', 4) as unknown as GraphDataView<'uint32'>;
  expect(() => build({zoneDictionary: wrongFormat})).toThrow(
    /^rs02-zoneids zoneDictionary must have format uint32/
  );
  const stridedStorage = view('uint32', 'strided-storage', 8);
  const strided = graph.createDataView(stridedStorage.buffer, {
    format: 'uint32',
    length: 4,
    byteStride: 8
  });
  expect(() => build({zoneDictionary: strided})).toThrow(/^rs02-zoneids zoneDictionary\b.*packed/);
  for (const name of ['sourceZoneIds', 'denseZoneRows'] as const) {
    expect(() => build({output: {...output, [name]: undefined}})).toThrow(
      new RegExp(`^rs02-zoneids output\\.${name} must be a data graph view of uint32`)
    );
    expect(() => build({output: {...output, [name]: view('uint32', `short-${name}`, 3)}})).toThrow(
      new RegExp(`^rs02-zoneids output\\.${name} must hold at least 4 entries`)
    );
  }
  expect(() => build({output: {...output, status: undefined}})).toThrow(
    /^rs02-zoneids output\.status\.invalidCount must be a data graph view of uint32/
  );
  const twoStatusWords = view('uint32', 'two-status-words', 2);
  expect(() => build({output: {...output, status: {invalidCount: twoStatusWords}}})).toThrow(
    /^rs02-zoneids output\.status\.invalidCount must have 1 rows/
  );
  const unsupportedStatus = {...output.status, complete: view('uint32', 'complete', 1)};
  expect(() => build({output: {...output, status: unsupportedStatus}})).toThrow(
    /^rs02-zoneids output\.status\.complete has no writer; supported fields: invalidCount/
  );
  expect(() => build({output: {...output, sourceZoneIds: props.zoneDictionary}})).toThrow(
    /^rs02-zoneids .*logical byte ranges must not overlap/
  );
});

it('captures cross-realm statuses and refuses a destination installed by a status getter', () => {
  const {props, view} = createProps();
  const {invalidCount} = props.output.status;
  const status = runInNewContext('({invalidCount})', {invalidCount}) as typeof props.output.status;
  const contributor = new GPURasterFractionalCategoricalStatistics({
    ...props,
    output: {...props.output, status}
  });
  expect(contributor.props.output.status?.invalidCount).toBe(invalidCount);
  expect(Object.isFrozen(contributor.props.output.status)).toBe(true);

  const complete = view('uint32', 'late-destination', 1);
  const mutatingStatus = {
    get invalidCount() {
      Object.defineProperty(this, 'complete', {value: complete, enumerable: true});
      return invalidCount;
    }
  };
  expect(
    () =>
      new GPURasterFractionalCategoricalStatistics({
        ...props,
        output: {...props.output, status: mutatingStatus}
      })
  ).toThrow(/^rs02-zoneids output\.status\.complete was added or removed/);
});

it('keeps dense output ports frozen with no optional status member', () => {
  const graph = new GPUCommandGraph(createNullWebGPUDevice());
  const {categorical} = createScalabilityProps(graph, 4);
  const contributor = new GPURasterFractionalCategoricalStatistics(categorical);
  const output = contributor.props.output;
  const replacement = createTransientView(graph, 'replacement-areas', 'float32', 8);
  expect(Object.isFrozen(output)).toBe(true);
  expect(Object.hasOwn(output, 'status')).toBe(false);
  expect(Reflect.set(output, 'classAreas', replacement)).toBe(false);
  expect(output.classAreas).toBe(categorical.output.classAreas);
});

it('requires a single uint32 row for each supplied coverage status', () => {
  const {props, view} = createProps();
  const {coverage} = props;
  for (const name of [
    'count',
    'requiredCount',
    'overflow',
    'candidateOverflow',
    'complete'
  ] as const) {
    expect(
      () =>
        new GPURasterFractionalCategoricalStatistics({
          ...props,
          coverage: {...coverage, status: {...coverage.status, [name]: view('uint32', name, 2)}}
        })
    ).toThrow(new RegExp(`^rs02-zoneids coverage\\.status\\.${name} must have 1 rows`));
  }
});

it('reports unusable dictionary bindings as infeasible without reading a rejected port', () => {
  const {device, graph, props, view} = createProps();
  const uploadOnly = graph.createTransientBuffer({
    id: 'upload-only-dictionary',
    byteLength: 16,
    usage: Buffer.COPY_DST
  });
  const noStorage = graph.createDataView(uploadOnly, {format: 'uint32', length: 4});
  const chunked = createVectorView('chunked-dictionary', 'uint32', [
    view('uint32', 'dictionary-first-chunk', 2),
    view('uint32', 'dictionary-second-chunk', 2)
  ]) as unknown as GraphDataView<'uint32'>;
  for (const [dictionary, refusal] of [
    [noStorage, /^rs02-zoneids zoneDictionary buffer usage must include Buffer.STORAGE/],
    [chunked, /^rs02-zoneids zoneDictionary must be a data graph view/]
  ] as const) {
    const changed = {...props, zoneDictionary: dictionary};
    expect(() => new GPURasterFractionalCategoricalStatistics(changed)).toThrow(refusal);
    const plan = GPURasterFractionalCategoricalStatistics.getExecutionPlan(changed, device.limits);
    expect(plan.feasible).toBe(false);
    const failures = plan.constraints.filter(constraint => !constraint.satisfied);
    expect(failures.map(constraint => constraint.quantity)).toEqual([
      expect.stringMatching(refusal)
    ]);
  }
});

it('keeps dictionary shader sources and pipeline counts constant across unaligned tuple tiles', () => {
  const shapeCounts = [8, 17].map(tupleCapacity => {
    const {graph, props} = createProps(tupleCapacity);
    const contributor = new GPURasterFractionalCategoricalStatistics(props);
    const nodes = contributor.getCommandNodes(graph);
    const sources = getGPUCommandNodeKernelSources(nodes);
    const pack = sources.find(source => source.id.endsWith('-zone-search-segment'))?.source;
    expect(pack).toContain('let tupleBase = failure[failureOffset + 1u];');
    return {
      modules: new Set(sources.map(source => source.source)).size,
      pipelines: getGPUCommandNodePipelineKeys(nodes).size
    };
  });
  expect(shapeCounts[1]).toEqual(shapeCounts[0]);
});

it('preflights the dictionary binding and node budget and snapshots the lookup ports', () => {
  const {device, graph, props, view} = createProps();
  const oversized = view('uint32', 'large-dictionary-allocation', 100);
  const sliced = graph.createDataView(oversized.buffer, {format: 'uint32', length: 4});
  const plan = GPURasterFractionalCategoricalStatistics.getExecutionPlan(
    {...props, zoneDictionary: sliced},
    {...device.limits, maxBufferSize: 256}
  );
  const failedConstraints = plan.constraints.filter(constraint => !constraint.satisfied);
  expect(failedConstraints.map(constraint => constraint.quantity)).toContain(
    'large-dictionary-allocation buffer bytes'
  );

  const contributor = new GPURasterFractionalCategoricalStatistics(props);
  const dictionary = props.zoneDictionary;
  const invalidCount = props.output.status.invalidCount;
  props.zoneDictionary = sliced;
  props.output.status.invalidCount = view('uint32', 'replacement-status', 1);
  expect(contributor.props.zoneDictionary).toBe(dictionary);
  expect(contributor.props.output.status?.invalidCount).toBe(invalidCount);
  const nodes = contributor.getCommandNodes(graph);
  expect(contributor.estimatedCommandNodeCount).toBe(11 + 4 * 260);
  expect(nodes.length).toBeLessThanOrEqual(contributor.estimatedCommandNodeCount);
  for (const suffix of ['-dictionary-validate', '-dictionary-publish']) {
    expect(nodes.filter(node => node.id.endsWith(suffix))).toHaveLength(1);
  }
  expect(nodes.filter(node => node.id.endsWith('-zone-search-query'))).toHaveLength(4);
  const sources = getGPUCommandNodeKernelSources(nodes);
  const searchSource = sources.find(source => source.id.endsWith('-zone-search-query'))?.source;
  expect(searchSource).toContain('const QUERIES_PER_TILE: u32 = 1u;');
  const mapSource = sources.find(source => source.id.endsWith('-dictionary-map'))?.source;
  expect(mapSource).toContain('candidate < 4u');
  expect(mapSource).toContain(
    'dictionary[dictionaryOffset + candidate] == sourceZones[sourceZonesOffset + index]'
  );

  const atBudget = new GPURasterFractionalCategoricalStatistics({
    ...createProps(125).props,
    tupleTileSize: 1
  });
  expect(atBudget.estimatedCommandNodeCount).toBe(32511);
  const budgetProps = createProps(126).props;
  expect(
    () => new GPURasterFractionalCategoricalStatistics({...budgetProps, tupleTileSize: 1})
  ).toThrow(/^rs02-zoneids command node count .*32768/);
});
