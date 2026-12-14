// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {GPUKeyLookup} from '@luma-contributors/analysis/dataframe-analysis';
import {createTransientView} from '@luma.gl/graph/api';
import {GPUReduction, GPUSort} from '@luma.gl/graph/gpu-primitives';
import type {MapFeature} from '../../../map/features';
import type {MapLayer} from '../../session';
import type {ToolImplementation, ToolRun} from '../types';
import {getAttributeJoinSummary, getPrefix, getTarget} from '../vector-common';
import {
  addPropertyFields,
  bindRowBuffer,
  checkResultCells,
  checkRowCapacity,
  describeGPU,
  getFeature,
  packRowIds,
  requireRowDevice,
  runRowGraph
} from './gv-7-graph';
import {checkStatusWord, readUint32Buffer} from './pack';

const NO_MATCH = 0xffffffff;
const contributors = ['GPUKeyLookup', 'GPUSort', 'GPUReduction'] as const;

export function packJoinKeys(input: Pick<ToolRun, 'layer' | 'rows' | 'values'>, target: MapLayer) {
  const {layer, rows, values} = input;
  const ignoreCase = Boolean(values['ignoreCase']);
  const dictionary = new Map<string, number>();
  function encode({properties}: MapFeature, field: string) {
    if (!Object.hasOwn(properties, field)) return NO_MATCH;
    const value = properties[field];
    if (value == null || (typeof value === 'number' && !Number.isFinite(value))) return NO_MATCH;
    if (typeof value === 'object') throw new Error('Join keys must be text, numbers or booleans.');
    const text = String(value).trim();
    if (!text) return NO_MATCH;
    const key = ignoreCase ? text.toLowerCase() : text;
    const existing = dictionary.get(key);
    if (existing !== undefined) return existing;
    const code = dictionary.size;
    dictionary.set(key, code);
    return code;
  }
  const foreign = String(values['foreign']);
  const right = target.count
    ? Uint32Array.from(target.features, feature => encode(feature, foreign))
    : Uint32Array.of(NO_MATCH);
  const field = String(values['field']);
  const left = rows.length
    ? Uint32Array.from(rows, row => encode(getFeature(layer, row), field))
    : Uint32Array.of(NO_MATCH);
  return {left, right};
}

type JoinMatches = {
  first: Uint32Array;
  counts?: Uint32Array;
  sortedRows?: Uint32Array;
};

export function assembleJoin(
  {layer, rows, values, outputLimits}: Pick<ToolRun, 'layer' | 'rows' | 'values' | 'outputLimits'>,
  target: MapLayer,
  {first, counts, sortedRows}: JoinMatches
) {
  const unmatchedOnly = values['mode'] === 'unmatched';
  const inner = values['mode'] === 'inner';
  let outputCount = 0;
  let retainedSourceRows = 0;
  let matched = 0;
  for (let position = 0; position < rows.length; position++) {
    const hasMatch = first[position] !== NO_MATCH;
    matched += Number(hasMatch);
    if (hasMatch ? unmatchedOnly : inner) continue;
    retainedSourceRows++;
    outputCount += hasMatch ? (counts?.[position] ?? 1) : 1;
  }
  if (!outputCount)
    throw new Error('No features in the result. Check the keys or choose a different join.');
  if (
    !unmatchedOnly &&
    (outputCount > 100_000 || outputCount * (layer.keys.length + target.keys.length) > 5_000_000)
  )
    throw new Error(
      'The join exceeds 100,000 features or five million cells. Filter the input or choose a single match.'
    );
  const lookupColumns = unmatchedOnly ? 0 : target.keys.length;
  checkResultCells('Join by attribute', outputCount, layer.keys.length + lookupColumns, {
    outputLimits,
    countEmittedColumns() {
      const fields = new Set<string>();
      for (const [position, row] of rows.entries()) {
        const hasMatch = first[position] !== NO_MATCH;
        if (hasMatch ? !unmatchedOnly : !inner) addPropertyFields(fields, getFeature(layer, row));
      }
      return fields.size + lookupColumns;
    }
  });

  const prefix = getPrefix(layer.keys, 'joined');
  const empty = unmatchedOnly
    ? {}
    : Object.fromEntries(target.keys.map(key => [prefix + key, null]));
  const features: MapFeature[] = [];
  for (const [position, row] of rows.entries()) {
    const feature = getFeature(layer, row);
    const firstMatch = first[position];
    if (unmatchedOnly) {
      if (firstMatch === NO_MATCH) features.push(feature);
    } else if (firstMatch === NO_MATCH) {
      if (!inner) features.push({...feature, properties: {...feature.properties, ...empty}});
    } else {
      const matchCount = counts?.[position] ?? 1;
      for (let match = firstMatch; match < firstMatch + matchCount; match++) {
        const targetRow = sortedRows ? sortedRows[match] : match;
        const properties = {...feature.properties, ...empty};
        for (const [key, value] of Object.entries(getFeature(target, targetRow).properties))
          properties[prefix + key] = value;
        features.push({...feature, properties});
      }
    }
  }
  const source = `${layer.name}.${values['field']} × ${target.name}.${values['foreign']} · ${matched} of ${rows.length} source rows matched`;
  const usedContributors = ['GPUKeyLookup'];
  if (sortedRows) usedContributors.push('GPUSort');
  if (values['duplicates'] === 'reject') usedContributors.push('GPUReduction');
  return {
    name: 'Join · ' + target.name,
    source: describeGPU(source, usedContributors),
    features,
    summary: getAttributeJoinSummary(
      layer,
      unmatchedOnly ? undefined : target,
      prefix,
      outputCount === retainedSourceRows && new Set(rows).size === rows.length
    ),
    style: layer.style
  };
}

const joinAttributes: ToolImplementation = {
  contributors,
  async run(input) {
    const {rows, values, signal} = input;
    const device = requireRowDevice(input);
    const target = getTarget(input, values);
    const keepAll = values['duplicates'] === 'all' && values['mode'] !== 'unmatched';
    const rejectDuplicates = values['duplicates'] === 'reject';
    const largest = Math.max(1, rows.length, target.count);
    // The all-matches path reads sorted spans, so no Cartesian pair buffer is allocated.
    checkRowCapacity(
      device,
      'Join by attribute',
      largest,
      (largest + 1) * 4,
      Math.max(1, rows.length) * 16 + Math.max(1, target.count) * 224
    );
    const {left, right} = packJoinKeys(input, target);

    return runRowGraph(
      input,
      device,
      'join-attributes',
      context => {
        const leftKeys = bindRowBuffer(context, 'left-keys', 'uint32', left);
        const rightKeys = bindRowBuffer(context, 'right-keys', 'uint32', right);
        const first = bindRowBuffer(context, 'first-match', 'uint32', left.length);
        const counts = keepAll
          ? bindRowBuffer(context, 'match-counts', 'uint32', left.length)
          : undefined;
        const complete = bindRowBuffer(context, 'complete', 'uint32', 1);
        const overflow = bindRowBuffer(context, 'lookup-overflow', 'uint32', 1);
        const sortedRows = keepAll
          ? bindRowBuffer(context, 'sorted-rows', 'uint32', right.length)
          : undefined;
        let lookupKeys = rightKeys.view;
        if (sortedRows) {
          const sourceRows = bindRowBuffer(
            context,
            'right-rows',
            'uint32',
            packRowIds(right.length)
          );
          const sortedKeys = bindRowBuffer(context, 'sorted-keys', 'uint32', right.length);
          context.graph.add(
            new GPUSort({
              keys: rightKeys.view,
              values: sourceRows.view,
              outputKeys: sortedKeys.view,
              outputValues: sortedRows.view
            })
          );
          lookupKeys = sortedKeys.view;
        }
        context.graph.add(
          new GPUKeyLookup({
            id: 'attribute-matches',
            leftKeys: leftKeys.view,
            rightKeys: lookupKeys,
            output: {
              rightRows: first.view,
              matchCounts: counts?.view,
              status: {complete: complete.view, candidateOverflow: overflow.view}
            }
          })
        );
        const maximumMatches = rejectDuplicates
          ? bindRowBuffer(context, 'maximum-lookup-key-count', 'uint32', 1)
          : undefined;
        if (maximumMatches) {
          const matchCounts = createTransientView(
            context.graph,
            'lookup-key-counts',
            'uint32',
            right.length
          );
          context.graph.add(
            new GPUKeyLookup({
              id: 'duplicate-check',
              leftKeys: rightKeys.view,
              rightKeys: rightKeys.view,
              output: {matchCounts}
            })
          );
          context.graph.add(
            new GPUReduction({
              id: 'maximum-lookup-key-count',
              input: matchCounts,
              output: maximumMatches.view,
              operation: 'max'
            })
          );
        }
        return {first, counts, sortedRows, maximumMatches, complete, overflow};
      },
      async ({first, counts, sortedRows, maximumMatches, complete, overflow}) => {
        checkStatusWord(
          await readUint32Buffer(overflow.buffer, signal, 1),
          'GPUKeyLookup overflow'
        );
        const [certified] = await readUint32Buffer(complete.buffer, signal, 1);
        if (certified !== 1) throw new Error('GPUKeyLookup returned incomplete matches.');
        if (maximumMatches && (await readUint32Buffer(maximumMatches.buffer, signal, 1))[0] > 1)
          throw new Error(
            'The lookup key is not unique. Choose the first match or keep all matches.'
          );
        return assembleJoin(input, target, {
          first: await readUint32Buffer(first.buffer, signal, rows.length),
          counts: counts && (await readUint32Buffer(counts.buffer, signal, rows.length)),
          sortedRows:
            sortedRows && (await readUint32Buffer(sortedRows.buffer, signal, right.length))
        });
      }
    );
  }
};

export default joinAttributes;
