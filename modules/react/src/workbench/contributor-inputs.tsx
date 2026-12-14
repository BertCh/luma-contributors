// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis/catalog';
import {
  checkContributorDraft,
  getContributorInputAlternatives,
  getContributorSignature,
  makeContributorDraft,
  makeEditableContributorDraft,
  type ContributorContract,
  type ContributorDraft,
  type ContributorField,
  type ContributorInputEdit
} from './draft';
import './contributor-inputs.css';

export {
  makeContributorDraft,
  type ContributorField,
  type ContributorContract,
  type ContributorDraft,
  type ContributorInputEdit
};
export type ContributorInputsProps = {
  operator: GPUAnalysisOperatorIdentity;
  contracts: readonly ContributorContract[];
  /** Supply a saved draft with onChange to control edits, or by itself to display it read-only. */
  draft?: ContributorDraft | null;
  bindingNames?: readonly string[];
  onChange?: (draft: ContributorDraft) => void;
};

function FieldEditor({
  field,
  edit,
  bindingList,
  readOnly,
  update
}: {
  field: ContributorField;
  edit?: ContributorInputEdit;
  bindingList?: string;
  readOnly: boolean;
  update: (edit?: ContributorInputEdit) => void;
}) {
  const alternatives = getContributorInputAlternatives(field.type);
  const choices = [
    ...new Set([
      ...alternatives.choices,
      ...(alternatives.types.includes('boolean') ? [true, false] : [])
    ])
  ];
  const kinds: ('number' | 'string' | 'binding')[] = [
    ...new Set(alternatives.types.filter(type => type !== 'boolean'))
  ];
  if (alternatives.allowsBinding) kinds.push('binding');
  const selectedChoice = edit && 'value' in edit ? choices.indexOf(edit.value) : -1;
  const storedKind = edit ? ('kind' in edit ? edit.kind : typeof edit.value) : undefined;
  const kind =
    selectedChoice < 0
      ? (kinds.find(kind => kind === storedKind) ??
        (!choices.length && kinds.length === 1 ? kinds[0] : undefined))
      : undefined;
  const text = edit && kind === storedKind ? ('text' in edit ? edit.text : String(edit.value)) : '';
  const hasSelect = choices.length > 0 || kinds.length > 1;
  const labels = {number: 'Number', string: 'Text', binding: 'Resource binding'};
  const inputId = React.useId();
  function optionValue(choice: ContributorDraft['values'][string]) {
    const text = String(choice);
    return !text ||
      text.startsWith('literal:') ||
      kinds.some(kind => kind === text) ||
      choices.some(other => other !== choice && String(other) === text)
      ? `literal:${JSON.stringify(choice)}`
      : text;
  }
  return (
    <div className="draft-field">
      <div>
        <label htmlFor={inputId}>
          {field.name}
          {!field.optional && <span> *</span>}
        </label>
        <code>{field.type.replace(/ \| undefined$/, '')}</code>
      </div>
      <div>
        {hasSelect && (
          <select
            id={inputId}
            disabled={readOnly}
            required={!field.optional}
            value={selectedChoice >= 0 ? optionValue(choices[selectedChoice]) : (kind ?? '')}
            onChange={event => {
              const selection = event.target.value;
              const kind = kinds.find(kind => kind === selection);
              const value = choices.find(choice => optionValue(choice) === selection);
              update(kind ? {kind, text: ''} : value === undefined ? undefined : {value});
            }}
          >
            <option value="">{field.optional ? 'Not set' : 'Choose a value'}</option>
            {choices.map(item => (
              <option key={JSON.stringify(item)} value={optionValue(item)}>
                {typeof item === 'string' &&
                (!item || choices.some(other => other !== item && String(other) === item))
                  ? JSON.stringify(item)
                  : String(item)}
              </option>
            ))}
            {kinds.map(kind => (
              <option key={kind} value={kind}>
                {labels[kind]}
              </option>
            ))}
          </select>
        )}
        {kind && (
          <input
            id={hasSelect ? undefined : inputId}
            aria-label={hasSelect ? `${field.name} ${labels[kind]}` : undefined}
            readOnly={readOnly}
            required={!field.optional}
            type={kind === 'number' ? 'number' : 'text'}
            list={kind === 'binding' ? bindingList : undefined}
            step={kind === 'number' ? 'any' : undefined}
            value={text}
            onChange={event => update({kind, text: event.target.value})}
            placeholder={kind === 'binding' ? 'Binding name' : labels[kind]}
          />
        )}
      </div>
      {alternatives.unchecked && <small>The inventory does not fully describe this field.</small>}
      {field.jsdoc && <small>{field.jsdoc}</small>}
    </div>
  );
}

function DraftEditor({
  operator,
  contracts,
  draft: saved,
  bindingNames,
  onChange
}: ContributorInputsProps) {
  const bindingList = React.useId();
  const readOnly = saved !== undefined && !onChange;
  // Preserve in-progress text (including trailing spaces in a binding) across controlled edits.
  const [previous, setLocal] = React.useState<{
    draft: ContributorDraft;
    edits: Record<string, ContributorInputEdit>;
  }>();
  const local =
    saved === undefined || JSON.stringify(previous?.draft) === JSON.stringify(saved)
      ? previous
      : undefined;
  const retained = saved ?? local?.draft;
  const overload = retained?.overload ?? 0;
  const selected = contracts[overload];
  function commit(overload: number, edits: Record<string, ContributorInputEdit>) {
    if (readOnly || !contracts[overload]) return;
    const next = makeEditableContributorDraft(operator, contracts, overload, edits);
    setLocal({draft: next, edits});
    onChange?.(next);
  }
  if (!contracts.length && !retained) return <p>No input contract provided.</p>;
  const errors = retained ? checkContributorDraft(retained, contracts).errors : [];
  if (
    saved &&
    (saved.operator.package !== operator.package ||
      saved.operator.exportName !== operator.exportName)
  ) {
    errors.push('The draft belongs to another contributor.');
  }
  if (!selected || errors.length) {
    return (
      <div className="luma-input-draft">
        <p role="alert">{errors.join(' ')}</p>
        <pre>{JSON.stringify(retained, null, 2)}</pre>
        <button type="button" disabled={readOnly || !contracts[0]} onClick={() => commit(0, {})}>
          Replace with a blank draft
        </button>
      </div>
    );
  }
  const edits =
    saved && !local
      ? Object.fromEntries([
          ...Object.entries(saved.values).map(([name, value]) => [name, {value}] as const),
          ...Object.entries(saved.bindings).map(
            ([name, text]) => [name, {kind: 'binding', text}] as const
          )
        ])
      : (local?.edits ?? {});
  const draft = makeEditableContributorDraft(operator, contracts, overload, edits);
  const signature = getContributorSignature(operator, contracts, draft);
  const contract = signature?.contract ?? selected;
  const unchecked = signature?.unchecked ?? ['No declared inputs are available.'];
  const json = JSON.stringify(draft, null, 2);
  const required = contract.props.filter(field => !field.optional);
  const optional = contract.props.filter(field => field.optional);
  function edit(field: ContributorField) {
    const mode = field.name === 'mode' && selected.props.find(input => input.name === 'mode');
    return (
      <FieldEditor
        key={field.name}
        field={mode ? {...field, type: mode.type} : field}
        bindingList={bindingNames?.length ? bindingList : undefined}
        readOnly={readOnly}
        edit={Object.hasOwn(edits, field.name) ? edits[field.name] : undefined}
        update={edit => {
          if (edit) {
            commit(overload, {...edits, [field.name]: edit});
            return;
          }
          const next = {...edits};
          delete next[field.name];
          commit(overload, next);
        }}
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
      <p>
        Draft settings for your own data. Name the resources your application will supply. This
        draft does not run the contributor or change the example.
      </p>
      {contracts.length > 1 && (
        <label>
          Signature
          <select
            disabled={readOnly}
            value={overload}
            onChange={event => commit(Number(event.target.value), {})}
          >
            {contracts.map((item, index) => (
              <option key={index} value={index}>
                {index + 1} ·{' '}
                {item.mode?.values.join(' / ') ?? item.props.map(field => field.name).join(', ')}
              </option>
            ))}
          </select>
        </label>
      )}
      <div className="draft-actions">
        {unchecked.length ? (
          <span role="status">Input signature not checked. {unchecked.join(' ')}</span>
        ) : (
          <strong aria-live="polite">
            {required.length - draft.missing.length} of {required.length} required inputs set
          </strong>
        )}
        <button
          type="button"
          disabled={readOnly || !Object.keys(edits).length}
          onClick={() => commit(overload, {})}
        >
          Reset draft
        </button>
      </div>
      {required.map(edit)}
      {optional.length > 0 && (
        <details>
          <summary>Optional inputs · {optional.length}</summary>
          {optional.map(edit)}
        </details>
      )}
      {contract.outputs.length > 0 && (
        <details>
          <summary>Output fields · {contract.outputs.length}</summary>
          {contract.outputs.map(field => (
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

export function ContributorInputs(props: ContributorInputsProps) {
  return <DraftEditor key={props.operator.package + ':' + props.operator.exportName} {...props} />;
}
