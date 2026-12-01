// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisPortSuccessor} from '../../catalog/analysis-metadata';
import type {CatalogNextStep} from '../../catalog';
import {EntryCard} from './entry-card';
import {EntryGrid} from './entry-grid';

function NextStepPorts({
  consumerTitle,
  matches
}: {
  consumerTitle: string;
  matches: readonly GPUAnalysisPortSuccessor[];
}) {
  return (
    <ul className="next-step-ports" aria-label={`Port connections to ${consumerTitle}`} role="list">
      {matches.map(({producerPort, consumerPort, requiredCompanions, unresolvedConditions}) => (
        <li key={`${producerPort.name}:${consumerPort.name}`}>
          <p>
            Output <code>{producerPort.name}</code> ({producerPort.quantity}){' '}
            <span aria-hidden="true">→</span>
            <span className="visually-hidden">to</span> input <code>{consumerPort.name}</code> (
            {consumerPort.quantity})
          </p>
          {requiredCompanions.length > 0 ? (
            <>
              <p>
                <strong>Required companion inputs</strong>
              </p>
              <ul>
                {requiredCompanions.map(({name, quantity, appliesWhen, producerPortName}) => (
                  <li key={name}>
                    <code>{name}</code> ({quantity})
                    {appliesWhen ? (
                      <>
                        {' '}
                        when <code>{appliesWhen}</code>
                      </>
                    ) : null}
                    {producerPortName ? (
                      <>
                        {' '}
                        from producer output <code>{producerPortName}</code>
                      </>
                    ) : null}
                  </li>
                ))}
              </ul>
            </>
          ) : null}
          {unresolvedConditions.length > 0 ? (
            <>
              <p>
                <strong>Unresolved conditions</strong>
              </p>
              <ul>
                {unresolvedConditions.map(condition => (
                  <li key={condition}>{condition}</li>
                ))}
              </ul>
            </>
          ) : null}
        </li>
      ))}
    </ul>
  );
}

export function NextStepGrid({steps}: {steps: CatalogNextStep[]}) {
  if (!steps.some(step => step.portMatches?.length)) {
    return <EntryGrid entries={steps} />;
  }

  return (
    <div className="entry-grid">
      {steps.map(step =>
        step.portMatches?.length ? (
          <div key={step.id}>
            <EntryCard entry={step} />
            <NextStepPorts consumerTitle={step.title} matches={step.portMatches} />
          </div>
        ) : (
          <EntryCard key={step.id} entry={step} />
        )
      )}
    </div>
  );
}
