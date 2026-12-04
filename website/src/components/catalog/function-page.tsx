// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {Link} from '@tanstack/react-router';
import {Fragment, useEffect, useRef, useState} from 'react';
import {getGPUAnalysisCautionText} from '../../../../modules/analysis/src/gpu-spatial-analysis/ontology/index';
import {getFacet, getNextSteps, getPreviousSteps, resolveRelated} from '../../catalog/index';
import {getCatalogOperationFormRows} from '../../catalog/analysis-metadata';
import type {CatalogEntry} from '../../catalog/schema';
import {LensGraphPanel} from '../meta/lens-graph-panel';
import {Chip} from '../ui/chip';
import './catalog.css';
import {CodeBlock} from '../ui/code-block';
import {OutputTable, ParamTable} from '../ui/param-table';
import {Section} from '../ui/section';
import {DataFlow} from './data-flow';
import {EntryGrid} from './entry-grid';
import {getDemoData} from '../../gpu/data/provenance';
import {getRunLegend} from '../../gpu/runs/registry';
import {EntryPreview, hasOwnPicture} from './entry-preview';
import {NextStepGrid} from './next-step-grid';

/** Preview kinds drawn from the function's own parameters, not a generic stand-in. */
const BESPOKE_PREVIEW_KINDS: ReadonlySet<string> = new Set(['affine-transform', 'cell-cover']);

function FewShotMapCorrectionCompanion() {
  const target = useRef<HTMLDivElement>(null);
  const [active, setActive] = useState(false);
  const [message, setMessage] = useState('');

  useEffect(() => {
    const element = target.current;
    if (!active || !element) return;
    const controller = new AbortController();
    const {signal} = controller;
    let dispose: (() => Promise<void>) | undefined;
    void import(
      '../../gpu/runs/entries/raster-embeddings-flow/raster-embedding-few-shot-classifier'
    )
      .then(({mountFewShotCorrectionDemo}) => mountFewShotCorrectionDemo(element, signal))
      .then(stop => {
        if (signal.aborted) return stop();
        dispose = stop;
        setMessage('');
      })
      .catch((error: unknown) => {
        if (signal.aborted) return;
        const detail = error instanceof Error ? error.message : String(error);
        setMessage(`Could not open the WebGPU map editor. ${detail}`);
        setActive(false);
      });
    return () => {
      controller.abort();
      void dispose?.().catch(() => undefined);
    };
  }, [active]);

  return (
    <Section title="Few-shot map correction">
      <p>Inspect six synthetic cells and change their labels in a WebGPU session.</p>
      <button
        type="button"
        onClick={() => {
          setMessage(active ? '' : 'Opening the map editor…');
          setActive(!active);
        }}
      >
        {active ? 'Close map editor' : 'Open map editor'}
      </button>
      <p role="status" hidden={!message}>
        {message}
      </p>
      <div ref={target} />
    </Section>
  );
}

/** Inline `code` spans in entry prose. */
function renderInlineCode(text: string) {
  return text
    .split(/(`[^`]+`)/g)
    .map((part, index) =>
      part.startsWith('`') && part.endsWith('`') ? (
        <code key={index}>{part.slice(1, -1)}</code>
      ) : (
        part
      )
    );
}

function FacetChips({kind, ids}: {kind: 'use' | 'domain'; ids: string[]}) {
  return (
    <>
      {ids.map(id => (
        <Link
          key={id}
          to={kind === 'use' ? '/explore/use/$id' : '/explore/domain/$id'}
          params={{id}}
          className="chip-link"
        >
          <Chip>{getFacet(kind, id)?.label ?? id}</Chip>
        </Link>
      ))}
    </>
  );
}

export function FunctionPage({
  entry,
  exampleHtml
}: {
  entry: CatalogEntry;
  exampleHtml: string | null;
}) {
  // Each entry appears once: next steps win over before, and both win over related.
  const nextSteps = getNextSteps(entry, 3);
  const nextIds = new Set(nextSteps.map(step => step.id));
  const previousSteps = getPreviousSteps(entry, 3).filter(step => !nextIds.has(step.id));
  const shownIds = new Set([...nextIds, ...previousSteps.map(step => step.id)]);
  const related = resolveRelated(entry).filter(step => !shownIds.has(step.id));
  const primaryDataType =
    entry.dataTypes.input.find(id => id !== 'table') ?? entry.dataTypes.input[0];
  const importLine = `import {${entry.symbol}} from '${entry.importPath}';`;
  const hasImport = entry.example.includes(entry.importPath);
  const operationFormRows = getCatalogOperationFormRows(entry);
  // Generic scenes per preview kind are stand-ins; demos, runs and bespoke previews run the function.
  const illustrativeNote =
    hasOwnPicture(entry) || BESPOKE_PREVIEW_KINDS.has(entry.preview.kind)
      ? null
      : "Illustrative scene, not this function's output.";

  const legend = getRunLegend(entry.id);
  const {sources, scenario, caption: sceneCaption} = getDemoData(entry.id);
  const caption = sceneCaption ?? entry.preview.caption;

  return (
    <main className="page function-page">
      <nav className="eyebrow" aria-label="Breadcrumb">
        <Link to="/explore">Explore</Link>
        <span className="crumb-separator">/</span>
        {primaryDataType ? (
          <>
            <Link to="/explore/data/$id" params={{id: primaryDataType}}>
              {getFacet('data', primaryDataType)?.label ?? primaryDataType}
            </Link>
            <span className="crumb-separator">/</span>
          </>
        ) : null}
        <Link to="/explore/use/$id" params={{id: entry.useCases[0]}}>
          {getFacet('use', entry.useCases[0])?.label ?? entry.useCases[0]}
        </Link>
      </nav>

      <header className="function-title">
        <h1>{entry.title}</h1>
        <p className="lead">{entry.summary}</p>
      </header>

      <div className="function-visual">
        <EntryPreview entry={entry} aspectRatio={16 / 9} controls interactive />
        {legend ? (
          <ul className="function-legend" aria-label="Key">
            {legend.map(item => (
              <li key={item.label}>
                <span className="function-legend-swatch" style={{background: item.color}} />
                {item.label}
              </li>
            ))}
          </ul>
        ) : null}
        {caption || illustrativeNote ? (
          <p className="function-caption">
            {caption}
            {caption && illustrativeNote ? ' ' : null}
            {illustrativeNote ? <span className="function-hint">{illustrativeNote}</span> : null}
          </p>
        ) : null}
        {scenario || sources.length > 0 ? (
          <div className="function-caption demo-data">
            {scenario ? <p>{scenario}</p> : null}
            {sources.length > 0 ? (
              <details>
                <summary>Data · {sources.map(source => source.label).join(' · ')}</summary>
                <ul>
                  {sources.map(source => (
                    <li key={source.id}>
                      {source.credit} ·{' '}
                      {source.termsUrl ? (
                        <a href={source.termsUrl}>{source.terms}</a>
                      ) : (
                        source.terms
                      )}
                      {' · '}
                      <a href={source.url}>{source.label}</a>
                    </li>
                  ))}
                </ul>
              </details>
            ) : null}
          </div>
        ) : null}
      </div>

      {entry.id === 'raster-embedding-few-shot-classifier' ? (
        <FewShotMapCorrectionCompanion />
      ) : null}

      <header className="function-header">
        <div className="function-meta">
          <DataFlow input={entry.dataTypes.input} output={entry.dataTypes.output} />
          <div className="function-facets">
            {entry.questions?.map(question => (
              <Link key={question} to="/explore" search={{question}} className="chip-link">
                <Chip>{getFacet('question', question)?.label ?? question}</Chip>
              </Link>
            ))}
            <span className="function-facets-group">
              <span className="function-facets-label">Use</span>
              <FacetChips kind="use" ids={entry.useCases} />
            </span>
            <span className="function-facets-group">
              <span className="function-facets-label">Domain</span>
              <FacetChips kind="domain" ids={entry.domains} />
            </span>
            {entry.maturity !== 'stable' ? <Chip>{entry.maturity}</Chip> : null}
          </div>
        </div>
      </header>

      {entry.interpretation ? (
        <Section title="Reading the result">
          <p>{renderInlineCode(entry.interpretation.summary)}</p>
          {entry.interpretation.cautions.length > 0 ? (
            <ul>
              {entry.interpretation.cautions.map(caution => (
                <li key={typeof caution === 'string' ? caution : caution.text}>
                  {typeof caution === 'string'
                    ? getGPUAnalysisCautionText(caution).text
                    : caution.text}
                </li>
              ))}
            </ul>
          ) : null}
        </Section>
      ) : (
        <p className="function-explanation">{renderInlineCode(entry.explanation)}</p>
      )}

      {entry.params.length > 0 ? (
        <Section title="Parameters">
          <ParamTable params={entry.params} moreRequired={entry.moreRequired} />
        </Section>
      ) : null}

      {entry.outputs.length > 0 ? (
        <Section title="Returns">
          <OutputTable outputs={entry.outputs} />
        </Section>
      ) : null}

      <Section title="Example">
        {hasImport ? null : <CodeBlock code={importLine} language="typescript" />}
        <CodeBlock code={entry.example} language="typescript" html={exampleHtml ?? undefined} />
      </Section>

      {operationFormRows.length > 0 ? (
        <Section title="Operation forms">
          {operationFormRows.map(({description, code}) => (
            <Fragment key={description}>
              <p>{description}</p>
              <CodeBlock code={code} language="typescript" />
            </Fragment>
          ))}
        </Section>
      ) : null}

      {previousSteps.length > 0 ? (
        <Section title="Before">
          <EntryGrid entries={previousSteps} />
        </Section>
      ) : null}
      {nextSteps.length > 0 ? (
        <Section title="Next">
          <NextStepGrid steps={nextSteps} />
        </Section>
      ) : null}
      {related.length > 0 ? (
        <Section title="Related">
          <EntryGrid entries={related} />
        </Section>
      ) : null}

      {entry.lensScenario ? (
        <Section title="Recorded run">
          <LensGraphPanel scenario={entry.lensScenario} />
          <p>
            <Link to="/how-it-works/$topic" params={{topic: 'lenses'}}>
              How lenses record a run
            </Link>
          </p>
        </Section>
      ) : null}

      {entry.reference ? (
        <p className="function-reference">
          <Link to="/docs/$" params={{_splat: entry.reference}}>
            Full reference
          </Link>
        </p>
      ) : null}
    </main>
  );
}
