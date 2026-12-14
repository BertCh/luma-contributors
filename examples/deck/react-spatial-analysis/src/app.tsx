// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import * as React from 'react';
import {createRoot} from 'react-dom/client';
import type {GPUAnalysisOperatorIdentity} from '@luma-contributors/analysis';
import type {PipelinePlan, PipelinePlanStage} from '@luma-contributors/react/planner';
import type {ContributorBookmark, ContributorDraft} from '@luma-contributors/react/workbench';
import {PointSurface} from './point-surface';
import {Icon} from './icons';
import './style.css';
import './gpu-examples.css';
import {PanelBoundary} from './panel-boundary';
import {appendPipelineStage, type PlanState} from './plan-append';

import {
  getInputKind,
  processingTools,
  useMapWorkspace,
  type LabLaunch
} from '@luma-contributors/react/workspace';
import GIS, {INITIAL_LAYERS} from './gis';
import {SpatialStatistics, PatternSummary} from './spatial-tools';

const GPUExamples = React.lazy(() => import('./gpu-examples'));
const GPU_EXAMPLES_ROUTE = '#gpu-examples';

const Catalog = React.lazy(() => import('./catalog'));
const loadPlanner = () => import('@luma-contributors/react/planner');
const Planner = React.lazy(async () => ({
  default: (await loadPlanner()).PipelinePlanner
}));

async function loadContracts(identity: GPUAnalysisOperatorIdentity) {
  return (await import('./input-draft')).getContracts(identity);
}
async function loadOperator(identity: GPUAnalysisOperatorIdentity) {
  const {loadAnalysisOperator} = await import('@luma-contributors/react/operators');
  const {kind, name} = await loadAnalysisOperator(identity);
  return {kind, name};
}
type Panel = 'catalog' | 'planner';

async function loadExamples() {
  const {getLiveRuns} = await import('./live-runs');
  return (identity: GPUAnalysisOperatorIdentity) => getLiveRuns(identity).length > 0;
}

function Application() {
  const workspace = useMapWorkspace(INITIAL_LAYERS);
  const {projectGeneration} = workspace;
  const generation = React.useRef(projectGeneration);
  const [labRequest, setLabRequest] = React.useState<LabLaunch | undefined>(() => {
    const toolId = new URLSearchParams(location.search).get('tool');
    return processingTools.some(tool => tool.id === toolId) ? {toolId: toolId!} : undefined;
  });
  const [panel, setPanel] = React.useState<Panel | null>(null);
  const [identity, setIdentity] = React.useState<GPUAnalysisOperatorIdentity>();
  const [planning, setPlanning] = React.useState(false);
  const [bookmarks, setBookmarks] = React.useState<readonly ContributorBookmark[]>([]);
  const [{plan, error: planError}, setPlanState] = React.useState<PlanState>({
    plan: {version: 1, stages: []}
  });
  const [drafts, setDrafts] = React.useState(() => new Map<string, ContributorDraft>());
  const [showGPUExamples, setShowGPUExamples] = React.useState(
    () => location.hash === GPU_EXAMPLES_ROUTE
  );
  const container = React.useRef<HTMLDialogElement>(null);
  const exampleDialog = React.useRef<HTMLDialogElement>(null);
  React.useEffect(() => {
    const navigate = () => setShowGPUExamples(location.hash === GPU_EXAMPLES_ROUTE);
    window.addEventListener('hashchange', navigate);
    return () => window.removeEventListener('hashchange', navigate);
  }, []);
  React.useLayoutEffect(() => {
    if (showGPUExamples && !exampleDialog.current?.open) exampleDialog.current?.showModal();
    if (!showGPUExamples && exampleDialog.current?.open) exampleDialog.current.close();
  }, [showGPUExamples]);

  React.useLayoutEffect(() => {
    if (generation.current === projectGeneration) return;
    generation.current = projectGeneration;
    setPlanState({plan: {version: 1, stages: []}});
    setDrafts(new Map());
    setIdentity(undefined);
    setPlanning(false);
    setLabRequest(undefined);
    setPanel(null);
    container.current?.close();
  }, [projectGeneration]);

  function closeExamples() {
    if (location.hash === GPU_EXAMPLES_ROUTE) location.hash = '';
  }
  function closeTools() {
    container.current?.close();
  }
  function open(next: Panel) {
    if (next === 'planner') setPlanning(true);
    setPanel(next);
    if (!container.current?.open) container.current?.showModal();
  }
  function inspect(operator: GPUAnalysisOperatorIdentity) {
    setIdentity(operator);
    open('catalog');
  }
  async function addStage(stage: PipelinePlanStage) {
    const currentProject = projectGeneration;
    open('planner');
    try {
      const {parsePipelinePlan} = await loadPlanner();
      if (generation.current !== currentProject) return;
      setPlanState(previous =>
        generation.current === currentProject
          ? appendPipelineStage(previous, stage, parsePipelinePlan)
          : previous
      );
    } catch (problem) {
      if (generation.current !== currentProject) return;
      setPlanState(previous => ({
        plan: previous.plan,
        error: problem instanceof Error ? problem.message : String(problem)
      }));
    }
  }
  function changePlan(next: PipelinePlan) {
    setPlanState({plan: next});
  }
  const brand = (
    <div className="brand">
      <svg width="33" height="34" viewBox="0 0 34 34" aria-hidden="true">
        <path fill="#756af8" d="M1 23 17 15 33 23 17 32Z" />
        <path fill="#a8a4ff" d="M1 16 17 8 33 16 17 25Z" />
        <path fill="#70ddcf" d="M1 9 17 1 33 9 17 18Z" />
      </svg>
      <h1>
        luma <span>Atlas</span>
      </h1>
    </div>
  );
  const actions = (
    <>
      <button
        type="button"
        className="atlas-api"
        aria-label="Contributors"
        title="Contributors"
        onClick={() => open('catalog')}
      >
        <Icon name="catalog" />
        <span>Catalog</span>
      </button>
      <button
        type="button"
        className="atlas-api"
        aria-label="Pipeline"
        title="Developer pipeline"
        onClick={() => open('planner')}
      >
        <Icon name="planner" />
        <span>Pipeline</span>
      </button>
      <button
        type="button"
        className="atlas-api"
        aria-label="GPU examples"
        title="GPU examples"
        onClick={() => {
          location.hash = GPU_EXAMPLES_ROUTE;
        }}
      >
        <Icon name="layers" />
        <span>GPU examples</span>
      </button>
    </>
  );
  return (
    <>
      <GIS
        workspace={workspace}
        onInspect={inspect}
        labRequest={labRequest}
        catalogBridge={{
          onInspect: inspect,
          onPlan: operator => void addStage({operator}),
          loadExamples
        }}
        brand={brand}
        actions={actions}
        renderResults={workspace => <PatternSummary workspace={workspace} />}
        renderAnalysis={(layer, rows, add) => {
          const kind = getInputKind(layer, rows);
          return kind === 'polygon' && layer.columns.length > 0 ? (
            <SpatialStatistics key={layer.id} layer={layer} rows={rows} add={add} />
          ) : kind === 'point' && layer.columns.length > 0 ? (
            <PointSurface key={layer.id} layer={layer} rows={rows} add={add} />
          ) : null;
        }}
      />
      <dialog
        className="analysis-dialog"
        aria-label="Workspace tools"
        ref={container}
        onClose={event => {
          if (event.target === event.currentTarget) setPanel(null);
        }}
      >
        <div className="analysis-dialog-bar">
          <button type="button" onClick={() => container.current?.close()}>
            <Icon name="arrow" />
            Back to map
          </button>
          <button type="button" aria-pressed={panel === 'catalog'} onClick={() => open('catalog')}>
            Contributors
          </button>
          <button type="button" aria-pressed={panel === 'planner'} onClick={() => open('planner')}>
            Pipeline
          </button>
          <button
            type="button"
            onClick={() => {
              container.current?.close();
              setLabRequest({tab: 'Model builder'});
            }}
          >
            Model builder
          </button>
        </div>
        {panel === 'planner' && planError && (
          <div className="panel-error" role="alert">
            {planError}
          </div>
        )}
        {panel === 'catalog' && (
          <PanelBoundary name="catalog" onClose={closeTools}>
            <React.Suspense fallback={<p role="status">Loading catalog…</p>}>
              <Catalog
                key={projectGeneration}
                onMapTool={toolId => {
                  closeTools();
                  setLabRequest({toolId});
                }}
                bookmarks={bookmarks}
                onBookmarksChange={setBookmarks}
                initialSelection={identity}
                onSelect={setIdentity}
                drafts={drafts}
                onDraftChange={draft => {
                  const key = draft.operator.package + ':' + draft.operator.exportName;
                  setDrafts(previous => new Map(previous).set(key, draft));
                }}
                onAddStage={(operator, draft) => void addStage({operator, draft})}
                loadOperator={loadOperator}
              />
            </React.Suspense>
          </PanelBoundary>
        )}
        {planning && (
          <React.Activity key={projectGeneration} mode={panel === 'planner' ? 'visible' : 'hidden'}>
            <PanelBoundary name="pipeline planner" onClose={closeTools}>
              <React.Suspense fallback={<p role="status">Loading pipeline planner…</p>}>
                <Planner
                  plan={plan}
                  onPlanChange={changePlan}
                  onInspect={inspect}
                  loadContracts={loadContracts}
                />
              </React.Suspense>
            </PanelBoundary>
          </React.Activity>
        )}
      </dialog>
      <dialog
        className="analysis-dialog gpu-examples-dialog"
        aria-label="GPU examples"
        ref={exampleDialog}
        onClose={() => {
          if (!exampleDialog.current?.open) closeExamples();
        }}
      >
        <div className="analysis-dialog-bar">
          <button type="button" onClick={closeExamples}>
            Back to workspace
          </button>
        </div>
        {showGPUExamples && (
          <PanelBoundary name="GPU examples" onClose={closeExamples}>
            <React.Suspense fallback={<p role="status">Loading GPU examples…</p>}>
              <GPUExamples onClose={closeExamples} />
            </React.Suspense>
          </PanelBoundary>
        )}
      </dialog>
    </>
  );
}

createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Application />
  </React.StrictMode>
);
