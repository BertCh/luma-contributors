// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis/catalog';
import {
  ContributorInputs,
  type ContributorContract,
  type ContributorDraft,
  type ContributorField
} from '../workbench/contributor-inputs';
import {
  checkContributorContract,
  fieldKind,
  getContributorInputAlternatives,
  getContributorSignature
} from '../workbench/draft';
import type {Stage} from './plan';

type Contracts = readonly ContributorContract[] | undefined;
export type ContractLoader = (
  identity: GPUAnalysisOperatorIdentity
) => Contracts | Promise<Contracts>;
type Result = {contracts: Contracts} | {failed: true};

/** Only fetch visited signatures. A new loader invalidates previously cached results. */
export function useStageContracts(identity?: GPUAnalysisOperatorIdentity, load?: ContractLoader) {
  const [cache, setCache] = React.useState(() => ({
    load,
    results: new Map<GPUAnalysisOperatorIdentity, Result>()
  }));
  const results = cache.load === load ? cache.results : undefined;
  const result = identity && results?.get(identity);
  React.useEffect(() => {
    if (!load || !identity || result) return;
    let active = true;
    function save(value: Result) {
      if (active && identity) setCache({load, results: new Map(results).set(identity, value)});
    }
    Promise.resolve()
      .then(() => load(identity))
      .then(
        contracts => save({contracts}),
        () => save({failed: true})
      );
    return () => {
      active = false;
    };
  }, [load, identity, result, results]);
  const getContracts = React.useCallback(
    (operator: GPUAnalysisOperatorIdentity) => {
      const item = results?.get(operator);
      return item && 'contracts' in item ? item.contracts : undefined;
    },
    [results]
  );
  return {
    getContracts,
    failed: Boolean(result && 'failed' in result),
    loading: Boolean(load && !result),
    retry() {
      const next = new Map(results);
      if (identity) next.delete(identity);
      setCache({load, results: next});
    }
  };
}

type InputKind = 'binding' | 'number' | 'string';
type FieldEdit = {value: ContributorDraft['values'][string]} | {binding: string};

const inputLabels = {binding: 'Resource binding', number: 'Number', string: 'Text'};

function StageField({
  field,
  draft,
  bindingList,
  update
}: {
  field: ContributorField;
  draft: ContributorDraft;
  bindingList?: string;
  update?: (edit?: FieldEdit) => void;
}) {
  const inputId = React.useId();
  const {name, type, optional} = field;
  const alternatives = getContributorInputAlternatives(type);
  const choices = Array.from(
    new Set([
      ...alternatives.choices,
      ...(alternatives.types.includes('boolean') ? [true, false] : [])
    ])
  );
  const kinds: InputKind[] = alternatives.types.filter(type => type !== 'boolean');
  if (alternatives.allowsBinding) {
    kinds.push('binding');
  }
  const value = Object.hasOwn(draft.values, name) ? draft.values[name] : undefined;
  const binding = Object.hasOwn(draft.bindings, name) ? draft.bindings[name] : undefined;
  const choice = value === undefined ? -1 : choices.indexOf(value);
  const storedKind = binding !== undefined ? 'binding' : typeof value;
  const [picked, setPicked] = React.useState<InputKind>();
  const [edit, setEdit] = React.useState<{text: string; stored: string; kind: InputKind}>();
  const kind =
    choice >= 0
      ? undefined
      : (kinds.find(kind => kind === storedKind) ??
        kinds.find(kind => kind === picked) ??
        (!choices.length && kinds.length === 1 ? kinds[0] : undefined));
  const stored =
    (kind === 'binding' ? binding : kind === storedKind ? String(value) : undefined) ?? '';
  const text = edit && edit.kind === kind && edit.stored === stored ? edit.text : stored;
  const hasSelect = choices.length > 0 || kinds.length > 1;
  const incompatible =
    (binding !== undefined && !kinds.includes('binding')) ||
    (value !== undefined && choice < 0 && !kinds.some(kind => kind === storedKind));
  return (
    <div className="draft-field">
      <div>
        <label htmlFor={inputId}>
          {name}
          {!optional && <span> *</span>}
        </label>
        <code>{type.replace(/ \| undefined$/, '')}</code>
      </div>
      {incompatible && (
        <small>
          {binding !== undefined
            ? `Saved binding “${binding}”`
            : `Saved value ${JSON.stringify(value)}`}{' '}
          needs a new selection.
        </small>
      )}
      {hasSelect && (
        <select
          id={inputId}
          disabled={!update}
          required={!optional}
          value={choice >= 0 ? String(choice) : (kind ?? '')}
          onChange={event => {
            if (!update) return;
            const selection = event.target.value;
            const nextKind = kinds.find(kind => kind === selection);
            setPicked(nextKind);
            setEdit(undefined);
            update(selection && !nextKind ? {value: choices[Number(selection)]} : undefined);
          }}
        >
          <option value="">{optional ? 'Not set' : 'Choose a value'}</option>
          {choices.map((choice, index) => (
            <option key={JSON.stringify(choice)} value={index}>
              {JSON.stringify(choice)}
            </option>
          ))}
          {kinds.map(kind => (
            <option key={kind} value={kind}>
              {inputLabels[kind]}
            </option>
          ))}
        </select>
      )}
      {kind && (
        <input
          id={hasSelect ? undefined : inputId}
          aria-label={hasSelect ? `${name} ${inputLabels[kind]}` : undefined}
          type={kind === 'number' ? 'number' : 'text'}
          step={kind === 'number' ? 'any' : undefined}
          list={kind === 'binding' ? bindingList : undefined}
          readOnly={!update}
          required={!optional}
          placeholder={kind === 'binding' ? 'Binding name' : inputLabels[kind]}
          value={text}
          onChange={event => {
            if (!update) return;
            const text = event.target.value;
            const numeric = Number(text);
            const next: FieldEdit | undefined =
              !text.trim() || (kind === 'number' && !Number.isFinite(numeric))
                ? undefined
                : kind === 'binding'
                  ? {binding: text.trim()}
                  : {value: kind === 'number' ? numeric : text};
            const stored =
              next === undefined ? '' : 'binding' in next ? next.binding : String(next.value);
            setPicked(kind);
            setEdit({text, stored, kind});
            update(next);
          }}
        />
      )}
      {field.jsdoc && <small>{field.jsdoc}</small>}
    </div>
  );
}

/** Keep effective signatures and field-level repairs editable without replacing a saved draft. */
function StageDraftEditor({
  row,
  contracts,
  signature,
  bindingNames,
  update
}: {
  row: Stage;
  contracts: readonly ContributorContract[];
  signature: ReturnType<typeof getContributorSignature>;
  bindingNames?: readonly string[];
  update?: (draft: ContributorDraft) => void;
}) {
  const operator = row.entry.identity;
  const overload = row.draft?.overload ?? 0;
  const draft = row.draft ?? {operator, overload, values: {}, bindings: {}, missing: []};
  const contract = signature?.contract;
  const required = contract?.props.filter(field => !field.optional) ?? [];
  const optional = contract?.props.filter(field => field.optional) ?? [];
  const contractNames = new Set(contract?.props.map(field => field.name));
  const unused = contract
    ? [...Object.entries(draft.values), ...Object.entries(draft.bindings)].filter(
        ([name]) => !contractNames.has(name)
      )
    : [];
  const draftMissing = contract ? checkContributorContract(draft, contract).missing : draft.missing;
  const json = JSON.stringify({...draft, missing: draftMissing}, null, 2);
  const bindingList = React.useId();
  const [resetCount, setResetCount] = React.useState(0);
  function save(next: ContributorDraft) {
    if (!update) return;
    const resolved = getContributorSignature(operator, contracts, next)?.contract;
    update({...next, missing: resolved ? checkContributorContract(next, resolved).missing : []});
  }
  function reset(overload: number) {
    if (!update) return;
    setResetCount(count => count + 1);
    save({operator, overload, values: {}, bindings: {}, missing: []});
  }
  function changeInput(name: string, edit?: FieldEdit) {
    const values = Object.fromEntries(
      Object.entries(draft.values).filter(([field]) => field !== name)
    );
    const bindings = Object.fromEntries(
      Object.entries(draft.bindings).filter(([field]) => field !== name)
    );
    save({
      ...draft,
      values: edit && 'value' in edit ? {...values, [name]: edit.value} : values,
      bindings: edit && 'binding' in edit ? {...bindings, [name]: edit.binding} : bindings
    });
  }
  function edit(field: ContributorField) {
    const mode =
      field.name === 'mode' &&
      signature?.signature !== contract &&
      signature?.signature.props.find(input => input.name === field.name);
    return (
      <StageField
        field={mode ? {...field, type: mode.type} : field}
        draft={draft}
        key={`${overload}:${resetCount}:${field.name}`}
        bindingList={bindingNames?.length ? bindingList : undefined}
        update={update ? edit => changeInput(field.name, edit) : undefined}
      />
    );
  }
  return (
    <div className="luma-input-draft">
      {Boolean(bindingNames?.length) && (
        <datalist id={bindingList}>
          {bindingNames?.map(name => (
            <option key={name} value={name} />
          ))}
        </datalist>
      )}
      {contracts.length > 1 && (
        <label>
          Signature
          <select
            disabled={!update}
            value={overload}
            onChange={event => reset(Number(event.target.value))}
          >
            {contracts.map((contract, index) => (
              <option key={index} value={index}>
                {index + 1} ·{' '}
                {contract.mode?.values.join(' / ') ??
                  contract.props.map(field => field.name).join(', ')}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="draft-actions">
        {signature && !signature.unchecked.length && (
          <strong aria-live="polite">
            {required.length - draftMissing.length} of {required.length} required inputs set
          </strong>
        )}
        <button
          type="button"
          disabled={
            !update || (!Object.keys(draft.values).length && !Object.keys(draft.bindings).length)
          }
          onClick={() => reset(overload)}
        >
          Reset draft
        </button>
      </div>
      {unused.length > 0 && (
        <section aria-label="Inputs from another signature">
          <h4>Inputs from another signature</h4>
          {unused.map(([name, value]) => (
            <div className="draft-field" key={name}>
              <div>
                <strong>{name}</strong> <code>{JSON.stringify(value)}</code>
              </div>
              <button type="button" disabled={!update} onClick={() => changeInput(name)}>
                Remove {name}
              </button>
            </div>
          ))}
        </section>
      )}
      {required.map(edit)}
      {optional.length > 0 && (
        <details>
          <summary>Optional inputs · {optional.length}</summary>
          {optional.map(edit)}
        </details>
      )}
      {Boolean(contract?.outputs.length) && (
        <details>
          <summary>Output fields · {contract?.outputs.length}</summary>
          {contract?.outputs.map(field => (
            <div className="draft-field" key={field.name}>
              <strong>{field.name}</strong>
              <code>{field.type}</code>
              <small>{field.jsdoc}</small>
            </div>
          ))}
        </details>
      )}
      <details>
        <summary>View draft JSON</summary>
        <pre>{json}</pre>
      </details>
      <a
        href={'data:application/json;charset=utf-8,' + encodeURIComponent(json)}
        download={operator.exportName + '.json'}
      >
        Download draft
      </a>
    </div>
  );
}

export function StageInputs({
  row,
  source,
  bindingNames,
  update
}: {
  row: Stage;
  source: ReturnType<typeof useStageContracts>;
  bindingNames?: readonly string[];
  update?: (draft: ContributorDraft) => void;
}) {
  const identity = row.entry.identity;
  const contracts = source.getContracts(identity);
  const hasInputs = contracts?.some(contract => contract.props.length);
  const signature = contracts && getContributorSignature(identity, contracts, row.draft);
  const selected = contracts?.[row.draft?.overload ?? 0];
  const needsExactEditor =
    selected &&
    (!signature ||
      signature.contract !== selected ||
      signature.unchecked.length ||
      signature.contract.props.some(field => {
        if (fieldKind(field.type) !== 'binding') return false;
        const alternatives = getContributorInputAlternatives(field.type);
        return alternatives.choices.length || alternatives.types.length;
      }));
  return (
    <>
      <h3>Input draft</h3>
      {source.failed ? (
        <p role="alert">
          Could not load input contracts.{' '}
          <button type="button" onClick={source.retry}>
            Retry
          </button>
        </p>
      ) : source.loading ? (
        <p role="status">Loading inputs…</p>
      ) : !contracts || !hasInputs ? (
        <p>No input contract available. Supply one to edit these inputs.</p>
      ) : needsExactEditor ? (
        <StageDraftEditor
          row={row}
          contracts={contracts}
          signature={signature}
          bindingNames={bindingNames}
          update={update}
        />
      ) : (
        <ContributorInputs
          operator={identity}
          contracts={contracts}
          draft={row.draft ?? null}
          bindingNames={bindingNames}
          onChange={update}
        />
      )}
      {row.draft && !hasInputs && <pre>{JSON.stringify(row.draft, null, 2)}</pre>}
    </>
  );
}
