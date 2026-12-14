// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {Analysis} from '@luma-contributors/react/core';
import {fields} from './explorer-data';
import {PanelBoundary} from './panel-boundary';

const examples = {
  explorer: {label: 'Chicago explorer', component: React.lazy(() => import('./explorer'))},
  clusters: {label: 'Spatial clusters', component: React.lazy(() => import('./clusters'))},
  joins: {label: 'Point-in-polygon join', component: React.lazy(() => import('./joins'))},
  routes: {label: 'Walking range', component: React.lazy(() => import('./routes'))},
  surfaces: {label: 'Terrain surfaces', component: React.lazy(() => import('./surfaces'))}
};

export default function GPUExamples({onClose}: {onClose: () => void}) {
  const [example, setExample] = React.useState<keyof typeof examples>('explorer');
  const [column, setColumn] = React.useState(fields[0].key);
  const [selected, setSelected] = React.useState<number | null>(null);
  const [attempt, setAttempt] = React.useState(0);
  const {component: Example, label} = examples[example];
  return (
    <>
      <nav className="gpu-example-nav" aria-label="GPU examples">
        {(Object.keys(examples) as (keyof typeof examples)[]).map(name => (
          <button
            key={name}
            type="button"
            aria-pressed={example === name}
            onClick={() => setExample(name)}
          >
            {examples[name].label}
          </button>
        ))}
      </nav>
      <section className="gpu-example-view" aria-label={label}>
        <PanelBoundary key={example + ':' + attempt} name={label} onClose={onClose}>
          <React.Suspense fallback={<p role="status">Loading {label}…</p>}>
            <Analysis>
              <Example
                column={column}
                setColumn={setColumn}
                selected={selected}
                setSelected={setSelected}
                onExploreNeighbors={() => setExample('clusters')}
                onRetry={() => setAttempt(previous => previous + 1)}
              />
            </Analysis>
          </React.Suspense>
        </PanelBoundary>
      </section>
    </>
  );
}
