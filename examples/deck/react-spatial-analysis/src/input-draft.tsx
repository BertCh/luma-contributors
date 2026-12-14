// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  ContributorInputs,
  type ContributorContract,
  type ContributorDraft
} from '@luma-contributors/react/workbench';
import type {GPUAnalysisOperator, GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import inventory from '../../../../website/src/catalog/generated/inventory.json?raw';

type InventoryContract = ContributorContract & {propsType: string | null};

type ContractEntry = InventoryContract & {
  symbol: string;
  kind: 'class' | 'function' | 'recipe';
  importPath: string;
  summary: string;
  overloads?: InventoryContract[];
};

const {symbols}: {symbols: ContractEntry[]} = JSON.parse(inventory);
const contracts = new Map(symbols.map(entry => [entry.importPath + ':' + entry.symbol, entry]));

export function getContracts(operator: GPUAnalysisOperatorIdentity) {
  const entry = contracts.get(operator.package + ':' + operator.exportName);
  if (!entry) return undefined;
  const signatures = entry.overloads?.length ? entry.overloads : [entry];
  // The class extractor can omit required positional arguments altogether.
  if (
    entry.kind === 'class' &&
    signatures.some(signature => signature.propsType && signature.props.length === 0)
  ) {
    return undefined;
  }
  return signatures;
}

export default function InputDraft({
  operator,
  draft,
  onChange
}: {
  operator: GPUAnalysisOperator;
  draft: ContributorDraft | null;
  onChange: (draft: ContributorDraft) => void;
}) {
  const entry = contracts.get(operator.package + ':' + operator.exportName);
  const signatures = getContracts(operator);
  if (!entry || !signatures) return <p>Input metadata unavailable for this export.</p>;
  return (
    <>
      {!operator.summary && <p>{entry.summary}</p>}
      <ContributorInputs
        operator={operator}
        draft={draft}
        onChange={onChange}
        contracts={signatures}
      />
    </>
  );
}
