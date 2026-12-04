// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  getGPUAnalysisDataKindsForWebsiteDataType,
  getGPUAnalysisOperatorCatalog,
  GPU_ANALYSIS_WEBSITE_HELPER_KINDS,
  type GPUAnalysisOperator,
  type GPUSpatialAnalysisDataKind
} from '../../../../modules/analysis/src/gpu-spatial-analysis/ontology/index';
import type {CatalogEntry} from '../schema';
import {DATA_TYPES, type DataTypeId} from '../taxonomy';
import {CATALOG_PORT_MODES} from './port-modes';

export type CatalogMatrixEntry = Readonly<
  Pick<CatalogEntry, 'id' | 'title' | 'symbol' | 'importPath'>
> & {
  /** The directional facets in the authored entry, before the browse projection expands them. */
  readonly authoredDataTypes: Readonly<Record<'input' | 'output', readonly DataTypeId[]>>;
};

export type CatalogMatrixOperator = Pick<
  GPUAnalysisOperator,
  'package' | 'exportName' | 'inputs' | 'outputs' | 'role'
>;

export type CatalogConversionWitness = Readonly<
  Pick<CatalogMatrixEntry, 'id' | 'title' | 'symbol' | 'importPath'> & {
    inputKinds: readonly GPUSpatialAnalysisDataKind[];
    outputKinds: readonly GPUSpatialAnalysisDataKind[];
  }
>;

export type CatalogConversionCell = Readonly<{
  to: DataTypeId;
  witnesses: readonly CatalogConversionWitness[];
}>;

export type CatalogConversionIssue = Readonly<
  Pick<CatalogMatrixEntry, 'id' | 'symbol' | 'importPath'> &
    (
      | {
          reason:
            | 'unmatched-operator'
            | 'ambiguous-operator'
            | 'missing-authored-data-types'
            | 'unresolved-port-pairs';
        }
      | {reason: 'unknown-port-kinds'; side: 'input' | 'output'}
      | {reason: 'unmatched-data-type'; side: 'input' | 'output'; dataType: DataTypeId}
    )
>;

export type CatalogConversionMatrix = Readonly<{
  dataTypes: typeof DATA_TYPES;
  rows: readonly Readonly<{from: DataTypeId; cells: readonly CatalogConversionCell[]}>[];
  issues: readonly CatalogConversionIssue[];
}>;

type MatchedDataType = {
  dataType: DataTypeId;
  kinds: GPUSpatialAnalysisDataKind[];
};

type MatchedPorts = Readonly<{
  inputs: readonly MatchedDataType[];
  outputs: readonly MatchedDataType[];
}>;

function matchDataTypes(
  declared: readonly DataTypeId[],
  portKinds: readonly GPUSpatialAnalysisDataKind[]
): MatchedDataType[] {
  return [...new Set(declared)].map(dataType => ({
    dataType,
    kinds: DATA_TYPES.some(({id}) => id === dataType)
      ? getGPUAnalysisDataKindsForWebsiteDataType(dataType).filter(kind => portKinds.includes(kind))
      : []
  }));
}

function selectMatchedKinds(
  matches: readonly MatchedDataType[],
  kinds: readonly GPUSpatialAnalysisDataKind[]
): MatchedDataType[] {
  return matches.flatMap(match => {
    const selected = match.kinds.filter(kind => kinds.includes(kind));
    return selected.length ? [{dataType: match.dataType, kinds: selected}] : [];
  });
}

function getDefaultPublicPorts({inputs, outputs}: MatchedPorts): MatchedPorts {
  const hasTypedProduct = outputs.some(({dataType}) => dataType !== 'table');
  const hasPairProduct = outputs.some(({kinds}) => kinds.includes('pairs'));
  const hasTypedInput = inputs.some(({dataType}) => dataType !== 'table');
  return {
    // Aligned attributes of typed data do not establish a standalone table pathway.
    inputs:
      hasTypedInput && (hasTypedProduct || hasPairProduct)
        ? inputs.filter(({dataType}) => dataType !== 'table')
        : inputs,
    // Use the matched public outputs here. An unmatched facet cannot demote a table result.
    outputs: hasTypedProduct
      ? outputs.flatMap(output =>
          output.dataType !== 'table' ? [output] : selectMatchedKinds([output], ['pairs'])
        )
      : outputs
  };
}

function hasDistinctTypes(matches: readonly MatchedDataType[]): boolean {
  const descriptions = matches.map(({kinds}) => kinds.join(','));
  // Raster and terrain may describe the same port kind. Those labels alone do not add a mode.
  return new Set(descriptions).size > 1;
}

function getPairEvidence(
  input: MatchedDataType,
  output: MatchedDataType,
  {inputs, outputs}: MatchedPorts
): Pick<CatalogConversionWitness, 'inputKinds' | 'outputKinds'> | undefined {
  // If one kind backs two labels (for example surface as raster and terrain), a shared
  // kind supports a cross-label arrow only when the authored directions disambiguate it.
  const supportsPair = (
    inputKind: GPUSpatialAnalysisDataKind,
    outputKind: GPUSpatialAnalysisDataKind
  ) =>
    inputKind !== outputKind ||
    input.dataType === output.dataType ||
    (!inputs.some(
      ({dataType, kinds}) => dataType === output.dataType && kinds.includes(inputKind)
    ) &&
      !outputs.some(
        ({dataType, kinds}) => dataType === input.dataType && kinds.includes(outputKind)
      ));
  const inputKinds = input.kinds.filter(inputKind =>
    output.kinds.some(outputKind => supportsPair(inputKind, outputKind))
  );
  const outputKinds = output.kinds.filter(outputKind =>
    input.kinds.some(inputKind => supportsPair(inputKind, outputKind))
  );
  return inputKinds.length ? {inputKinds, outputKinds} : undefined;
}

/** Build the directed matrix from website entries and their qualified analysis port descriptors. */
export function buildCatalogConversionMatrix(
  entries: readonly CatalogMatrixEntry[],
  operators: readonly CatalogMatrixOperator[] = getGPUAnalysisOperatorCatalog()
): CatalogConversionMatrix {
  const byIdentity = new Map<string, CatalogMatrixOperator | null>();
  for (const operator of operators) {
    const identity = `${operator.package}:${operator.exportName}`;
    byIdentity.set(identity, byIdentity.has(identity) ? null : operator);
  }

  const byPair = new Map<string, Map<string, CatalogConversionWitness>>();
  const issues: CatalogConversionIssue[] = [];
  for (const {id, title, symbol, importPath, authoredDataTypes} of entries) {
    const identity = {id, symbol, importPath};
    const qualifiedName = `${importPath}:${symbol}`;
    const operator = byIdentity.get(qualifiedName);
    if (!operator) {
      if (operator === undefined && Object.hasOwn(GPU_ANALYSIS_WEBSITE_HELPER_KINDS, symbol)) {
        continue;
      }
      issues.push({
        ...identity,
        reason: operator === null ? 'ambiguous-operator' : 'unmatched-operator'
      });
      continue;
    }
    if (operator.role === 'helper') continue;
    if (!authoredDataTypes) {
      issues.push({...identity, reason: 'missing-authored-data-types'});
      continue;
    }
    const matchSide = (
      side: 'input' | 'output',
      portKinds: readonly GPUSpatialAnalysisDataKind[]
    ): MatchedDataType[] => {
      if (authoredDataTypes[side].length && !portKinds.length) {
        issues.push({...identity, side, reason: 'unknown-port-kinds'});
        return [];
      }
      return matchDataTypes(authoredDataTypes[side], portKinds).filter(({dataType, kinds}) => {
        if (kinds.length) return true;
        issues.push({...identity, side, dataType, reason: 'unmatched-data-type'});
        return false;
      });
    };
    const inputs = matchSide('input', operator.inputs);
    const outputs = matchSide('output', operator.outputs);
    const declaredModes = CATALOG_PORT_MODES.get(qualifiedName);
    const fallback = getDefaultPublicPorts({inputs, outputs});
    // An alternate table product can be the reason a second input appears. Consider all matched
    // roles before letting the generic table filter settle which pair shares a route.
    if (
      !declaredModes &&
      hasDistinctTypes(inputs) &&
      hasDistinctTypes(outputs) &&
      (hasDistinctTypes(fallback.inputs) || hasDistinctTypes(fallback.outputs))
    ) {
      issues.push({...identity, reason: 'unresolved-port-pairs'});
      continue;
    }
    const modes = declaredModes?.map(mode => ({
      inputs: selectMatchedKinds(inputs, mode.inputs),
      outputs: selectMatchedKinds(outputs, mode.outputs)
    })) ?? [fallback];
    for (const mode of modes) {
      for (const input of mode.inputs) {
        for (const output of mode.outputs) {
          const evidence = getPairEvidence(input, output, mode);
          if (!evidence) continue;
          const pair = `${input.dataType}:${output.dataType}`;
          const witnesses = byPair.get(pair) ?? new Map<string, CatalogConversionWitness>();
          const previous = witnesses.get(id);
          witnesses.set(id, {
            ...identity,
            title,
            inputKinds: [...new Set([...(previous?.inputKinds ?? []), ...evidence.inputKinds])],
            outputKinds: [...new Set([...(previous?.outputKinds ?? []), ...evidence.outputKinds])]
          });
          byPair.set(pair, witnesses);
        }
      }
    }
  }

  return {
    dataTypes: DATA_TYPES,
    rows: DATA_TYPES.map(({id: from}) => ({
      from,
      cells: DATA_TYPES.map(({id: to}) => ({
        to,
        witnesses: [...(byPair.get(`${from}:${to}`)?.values() ?? [])].sort((left, right) =>
          left.id < right.id ? -1 : left.id > right.id ? 1 : 0
        )
      }))
    })),
    issues
  };
}

/** Find the catalog entries for one ordered pair of website data types. */
export function getCatalogConversions(
  matrix: CatalogConversionMatrix,
  from: DataTypeId,
  to: DataTypeId
): readonly CatalogConversionWitness[] {
  return (
    matrix.rows.find(row => row.from === from)?.cells.find(cell => cell.to === to)?.witnesses ?? []
  );
}
