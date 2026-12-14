// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors
/// <reference types="vite/client" />

'use client';

import * as React from 'react';
import {
  getGPUAnalysisDataKindRecord,
  getGPUAnalysisNextOperators,
  getGPUAnalysisPortSuccessors,
  resolveGPUAnalysisOperatorKinds,
  type GPUAnalysisOperator,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisPortSuccessor,
  type GPUSpatialAnalysisDataKind
} from '@luma-contributors/analysis/catalog';
import './contributor-flow.css';

export type ContributorFlowProps = {
  operator: GPUAnalysisOperator;
  onNavigate: (identity: GPUAnalysisOperatorIdentity) => void;
};

const PAGE_SIZE = 5;

function identityKey(identity: GPUAnalysisOperatorIdentity) {
  return `${identity.package}:${identity.exportName}`;
}

function ContributorLink({
  identity,
  onNavigate
}: {
  identity: GPUAnalysisOperatorIdentity;
  onNavigate: ContributorFlowProps['onNavigate'];
}) {
  return (
    <button
      className="flow-link"
      type="button"
      title={identityKey(identity)}
      onClick={() => onNavigate(identity)}
    >
      <span>
        <strong>{identity.exportName}</strong>
        {identity.package.replace('@luma-contributors/analysis/', '')}
      </span>
      <span aria-hidden="true">→</span>
    </button>
  );
}

function PortCandidate({
  candidate,
  onNavigate
}: {
  candidate: GPUAnalysisPortSuccessor;
  onNavigate: ContributorFlowProps['onNavigate'];
}) {
  const {producerPort, consumerPort, consumer, requiredCompanions, unresolvedConditions} =
    candidate;
  return (
    <details className="flow-port">
      <summary>
        {producerPort.name} → {consumer.exportName}.{consumerPort.name}
      </summary>
      <div>
        {producerPort.quantity} → {consumerPort.quantity}
      </div>
      {requiredCompanions.length > 0 && (
        <>
          <strong>Other inputs</strong>
          <ul>
            {requiredCompanions.map(input => (
              <li key={input.name}>
                {input.name} — {input.quantity}
                {input.producerPortName && ` from ${input.producerPortName}`}
                {input.appliesWhen && ` when ${input.appliesWhen}`}
              </li>
            ))}
          </ul>
        </>
      )}
      {unresolvedConditions.length > 0 && (
        <>
          <strong>Conditions to check</strong>
          <ul>
            {unresolvedConditions.map(condition => (
              <li key={condition}>{condition}</li>
            ))}
          </ul>
        </>
      )}
      <ContributorLink identity={consumer} onNavigate={onNavigate} />
    </details>
  );
}

function TypeMatches({
  operator,
  output,
  onNavigate
}: ContributorFlowProps & {output: GPUSpatialAnalysisDataKind}) {
  const [search, setSearch] = React.useState('');
  const [start, setStart] = React.useState(0);
  const matches = React.useMemo(
    () =>
      getGPUAnalysisNextOperators(output).filter(
        identity => identityKey(identity) !== identityKey(operator)
      ),
    [operator, output]
  );
  const query = search.trim().toLowerCase();
  const results = matches.filter(identity => identityKey(identity).toLowerCase().includes(query));
  const end = Math.min(start + PAGE_SIZE, results.length);
  return (
    <div className="flow-matches">
      <div className="flow-toolbar">
        <strong>Type matches</strong>
        <span role="status">
          {results.length > 0 && `${start + 1}–${end} of `}
          {results.length}
        </span>
        {results.length > PAGE_SIZE && (
          <>
            <button
              type="button"
              aria-label="Previous matches"
              disabled={!start}
              onClick={() => setStart(start - PAGE_SIZE)}
            >
              ‹
            </button>
            <button
              type="button"
              aria-label="Next matches"
              disabled={end === results.length}
              onClick={() => setStart(end)}
            >
              ›
            </button>
          </>
        )}
      </div>
      <div>
        These inputs match the selected output by type. Check port compatibility separately.
      </div>
      {matches.length > PAGE_SIZE && (
        <input
          type="search"
          aria-label="Filter downstream contributors"
          placeholder="Filter by contributor or package"
          value={search}
          onChange={event => {
            setSearch(event.target.value);
            setStart(0);
          }}
        />
      )}
      {results.slice(start, end).map(identity => (
        <ContributorLink key={identityKey(identity)} identity={identity} onNavigate={onNavigate} />
      ))}
      {!results.length && (
        <div>
          {query
            ? 'No contributors match this filter.'
            : 'No other contributors list this input type.'}
        </div>
      )}
    </div>
  );
}

function OperatorFlow({operator, onNavigate}: ContributorFlowProps) {
  const {inputs, outputs, inputsSource, outputsSource} = resolveGPUAnalysisOperatorKinds(operator);
  const [selected, setSelected] = React.useState(outputs[0]);
  const output = outputs.includes(selected) ? selected : outputs[0];
  const record = output && getGPUAnalysisDataKindRecord(output);
  const groupName = React.useId();
  const ports = getGPUAnalysisPortSuccessors(operator);
  return (
    <section className="luma-contributor-flow" aria-label="Contributor data flow">
      <div className="flow-columns">
        <div>
          <strong>Inputs</strong>
          {inputs.map(kind => {
            const {label, description} = getGPUAnalysisDataKindRecord(kind);
            return (
              <details key={kind}>
                <summary>{label}</summary>
                <div>{description}</div>
              </details>
            );
          })}
          {!inputs.length && (inputsSource === 'unknown' ? 'Unknown' : 'No input types')}
        </div>
        <span aria-hidden="true">→</span>
        <div role="group" aria-label="Outputs">
          <strong>Outputs</strong>
          {outputs.map(kind => (
            <label key={kind}>
              <input
                type="radio"
                name={groupName}
                value={kind}
                checked={kind === output}
                onChange={() => setSelected(kind)}
              />
              {getGPUAnalysisDataKindRecord(kind).label}
            </label>
          ))}
          {!outputs.length && (outputsSource === 'unknown' ? 'Unknown' : 'No output types')}
        </div>
      </div>
      {record && (
        <div className="flow-description" aria-live="polite">
          <strong>{record.label}</strong>
          {record.description}
        </div>
      )}
      {/* Port audits describe the producer as a whole, independently of the selected kind. */}
      {ports.status === 'audited' && (
        <div className="flow-ports">
          <strong>Audited port candidates · {ports.candidates.length}</strong>
          {!ports.candidates.length && <div>No downstream ports found in this audit.</div>}
          {ports.candidates.map(candidate => (
            <PortCandidate
              key={`${candidate.producerPort.name}:${identityKey(candidate.consumer)}:${candidate.consumerPort.name}`}
              candidate={candidate}
              onNavigate={onNavigate}
            />
          ))}
        </div>
      )}
      {output && (
        <TypeMatches key={output} operator={operator} output={output} onNavigate={onNavigate} />
      )}
    </section>
  );
}

/** Browse catalog relationships without loading or executing a contributor. */
export function ContributorFlow(props: ContributorFlowProps) {
  return <OperatorFlow key={identityKey(props.operator)} {...props} />;
}
