// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import type {GPUAnalysisOperator, GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import {
  ContributorWorkbench,
  type ContributorFrame,
  type ContributorDraft,
  type ContributorWorkbenchProps,
  type ContributorPresentation
} from '@luma-contributors/react/workbench';
import {GpuCanvas} from '../../../../website/src/gpu/gpu-canvas';
import {getDemoData} from '../../../../website/src/gpu/data/provenance';
import {getLiveRun, type LiveRun} from './live-runs';
import {getCatalogSceneStartup} from './catalog-startup';
import {PanelBoundary} from './panel-boundary';

import {processingTools} from '@luma-contributors/react/workspace';
import {queryGPUAnalysisOperators} from '@luma-contributors/analysis/catalog';

const names = new Map<string, number>();
for (const item of queryGPUAnalysisOperators({includeHelpers: true}))
  names.set(item.exportName, (names.get(item.exportName) ?? 0) + 1);
const InputDraft = React.lazy(() => import('./input-draft'));

const Drafts = React.createContext<{
  onMapTool: (id: string) => void;
  drafts: ReadonlyMap<string, ContributorDraft>;
  update: (draft: ContributorDraft) => void;
} | null>(null);

function operatorKey(operator: GPUAnalysisOperatorIdentity) {
  return `${operator.package}:${operator.exportName}`;
}

function Setup({operator, hasRun}: {operator: GPUAnalysisOperator; hasRun: boolean}) {
  const [open, setOpen] = React.useState(!hasRun);
  const {drafts, update, onMapTool} = React.useContext(Drafts)!;
  const related =
    names.get(operator.exportName) === 1
      ? processingTools.filter(tool => tool.contributors?.includes(operator.exportName))
      : [];
  return (
    <>
      {related.length > 0 && (
        <div className="atlas-links">
          <b>Related tools for your map</b>
          {related.map(tool => (
            <button type="button" key={tool.id} onClick={() => onMapTool(tool.id)}>
              {tool.name} ↗
            </button>
          ))}
        </div>
      )}
      <details
        className="catalog-setup"
        open={open}
        onToggle={event => setOpen(event.currentTarget.open)}
      >
        <summary>Configure inputs</summary>
        {open && (
          <PanelBoundary name="input editor" onClose={() => setOpen(false)}>
            <React.Suspense fallback={<p>Reading input types…</p>}>
              <InputDraft
                operator={operator}
                draft={drafts.get(operatorKey(operator)) ?? null}
                onChange={update}
              />
            </React.Suspense>
          </PanelBoundary>
        )}
      </details>
    </>
  );
}

const spatial = '@luma-contributors/analysis/gpu-spatial-analysis';
const FEATURED: GPUAnalysisOperatorIdentity[] = [
  {package: spatial, exportName: 'GPUKernelDensity'},
  {package: '@luma-contributors/analysis/gpu-terrain', exportName: 'GPUTerrainFlow'},
  {package: '@luma-contributors/analysis/gpu-network', exportName: 'GPUNetworkIsochrones'},
  {package: spatial, exportName: 'GPULocalMoran'},
  {package: spatial, exportName: 'GPUDelaunayTessellation'},
  {package: '@luma-contributors/analysis/raster-analysis', exportName: 'GPURasterOpticalFlow'},
  {package: '@luma-contributors/analysis/pointcloud-analysis', exportName: 'GPUPointCloudFeatures'},
  {package: '@luma-contributors/analysis/splat-analysis', exportName: 'GPUSplatDensity'},
  {package: spatial, exportName: 'GPUKriging'},
  {package: spatial, exportName: 'GPUDBSCAN'}
];

const posters = new Set(
  Object.keys(import.meta.glob('../../../../website/public/runs/*-light.webp')).map(path =>
    path.split('/').at(-1)
  )
);

function Attribution({id}: {id: string}) {
  const {sources, caption, scenario} = getDemoData(id);
  return (
    <>
      {caption && <p>{caption}</p>}
      {scenario && <small>{scenario}</small>}
      {sources.length > 0 && (
        <details>
          <summary>Data sources · {sources.length}</summary>
          {sources.map(source => (
            <p key={source.id}>
              <a href={source.url} target="_blank" rel="noreferrer">
                {source.label}
              </a>{' '}
              · {source.credit} · {source.terms}
            </p>
          ))}
        </details>
      )}
    </>
  );
}

function LiveCatalogScene({
  run,
  enabled,
  initialValues,
  thumbnail,
  renderFrame
}: {
  run: LiveRun;
  enabled: boolean;
  initialValues?: Readonly<Record<string, number>>;
  thumbnail?: string;
  renderFrame: (frame: ContributorFrame) => React.ReactNode;
}) {
  const {scene, parameters, recallsValues} = React.useMemo(
    () => getCatalogSceneStartup(run.scene, run.parameters, initialValues),
    [run, initialValues]
  );
  return (
    <GpuCanvas
      enabled={enabled}
      scene={scene}
      parameters={parameters}
      seed={run.seed}
      label={run.title}
      aspectRatio={16 / 9}
      theme="light"
      interactive
      renderFrame={frame =>
        renderFrame({...frame, initialValuesApplied: frame.ready && recallsValues})
      }
      fallback={thumbnail ? <img src={thumbnail} alt="" /> : null}
    />
  );
}

function getPresentation(operator: GPUAnalysisOperator): ContributorPresentation | undefined {
  const run = getLiveRun(operator);
  const inputs = <Setup operator={operator} hasRun={Boolean(run)} />;
  if (!run) return {title: operator.exportName, inputs};
  const filename = run.id + '-light.webp';
  const thumbnail = posters.has(filename)
    ? import.meta.env.BASE_URL + 'runs/' + filename
    : undefined;
  return {
    title: run.title,
    scene: {id: run.id, seed: run.seed},
    inputs,
    thumbnail,
    summary: run.summary,
    description: run.explanation.replaceAll('`', ''),
    parameters: run.parameters,
    legend: run.legend,
    caption: <Attribution id={run.id} />,
    renderLive: (renderFrame, enabled, initialValues) => (
      <LiveCatalogScene
        enabled={enabled}
        run={run}
        initialValues={initialValues}
        renderFrame={renderFrame}
        thumbnail={thumbnail}
      />
    )
  };
}

export default function Catalog({
  onAddStage,
  onMapTool,
  drafts,
  onDraftChange,
  ...props
}: Omit<ContributorWorkbenchProps, 'onAddStage'> & {
  onMapTool: (id: string) => void;
  drafts: ReadonlyMap<string, ContributorDraft>;
  onDraftChange: (draft: ContributorDraft) => void;
  onAddStage: (operator: GPUAnalysisOperatorIdentity, draft?: ContributorDraft) => void;
}) {
  return (
    <Drafts.Provider value={{drafts, update: onDraftChange, onMapTool}}>
      <ContributorWorkbench
        {...props}
        onAddStage={operator => onAddStage(operator, drafts.get(operatorKey(operator)))}
        className="analysis-workspace"
        featured={FEATURED}
        getPresentation={getPresentation}
      />
    </Drafts.Provider>
  );
}
