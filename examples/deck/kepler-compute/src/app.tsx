// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  listPointCloudCatalogSources,
  getPointCloudCatalogCoordinates
} from './analysis-catalog-pointcloud';
import {ComputeRuntime, type ExplorerSummary} from './compute-runtime';
import React, {useState, useEffect, useLayoutEffect} from 'react';
import {ArrowStreamPanel} from './arrow-stream-panel';
import {STREAM_ORIGIN_METADATA_KEY} from './remote-stream-source';
import {appState} from './app-state';
import {
  removeDataset,
  wrapTo,
  addNotification,
  updateMap,
  setSelectedFeature,
  setPolygonFilterLayer,
  layerVisConfigChange,
  setSuitabilityConfig,
  setJoinConfig,
  toggleModal,
  toggleSidePanel
} from '@kepler.gl/actions';
import {type SourceCandidate, SourceWorkspacePanel} from './source-workspace-panel';
import {DATASET_ID} from './sample-data';
import {SampleMapsPanel} from './sample-maps-panel';
import {SampleAttribution, SampleDatasetAttributions} from './sample-map-attribution';
import {listSampleMapAttributions} from './sample-map-provenance';
import {loadSampleMap, sampleMapStatus} from './sample-map-host';
import {bindLocalCloudHost} from './local-cloud-provider';
import {createLocalCloudHost} from './local-cloud-host';
import KeplerGlSchema from '@kepler.gl/schemas';
import {createNotification} from '@kepler.gl/utils';
import {NativeWorkflows, NATIVE_WORKFLOW_MESSAGES} from './native-workflows';
import {MemoryManagerPanel} from './memory-manager-panel';
import {NativeAutoPreparePanel} from './native-auto-prepare-panel';
import {ResidentDrawingPanel, type ResidentDrawingPanelProps} from './resident-drawing-panel';
import {
  toDrawnFeatures,
  toDrawnFeature,
  toNativeFeature,
  toSelectedNativeFeature
} from './main-native-feature';
import {extractSelectedRows} from './resident-drawing-actions';
import {RasterToolsPanel} from './raster-tools-panel';
import {BitmapToolsPanel} from './bitmap-tools-panel';
import {
  SuitabilityPolicyPanel,
  listSuitabilityPolicyRecords
} from './analysis4-suitability-policy-panel';
import {JoinPolicyPanel, listJoinPolicyRecords} from './analysis4-join-policy-panel';
import {TimeContractPanel} from './time-contract-panel';
import {makeTimeContractPanelProps} from './time-contract-host';
import {SpatialJoinCrsPanel, listSpatialJoinCrsRecords} from './analysis4-spatial-join-crs-panel';
import {MemoryBudgetPanel} from './memory-budget-panel';
import {categoryCoverageRegistry} from './binding3-filter-runtime';
import {RemoteRefetchSection} from './remote-refetch-host';
import {AnalysisPanel} from './analysis-panel';
import {AnalysisResultReportView} from './analysis-result-report-view';
import {AnalysisCatalogPanel} from './analysis-catalog-panel';
import {AnalysisSuggestionsPanel} from './analysis-suggestions-panel';
import type {AnalysisSuggestionLaunch} from './analysis-suggestion-model';
import {makeCatalogResidentDatasets} from './analysis-catalog-resident-input';
import {analysisDatasetContext} from './analysis-dataset-context';
import {AnalysisProfileDeclarations} from './analysis-profile-declarations';
import {NativeSqlExplorer} from './native-sql-explorer';
import {makeNativeSqlGpuExecutor, getResidentSqlGpuRuntime} from './resident-sql-gpu-runtime';
import {SandboxPanel} from './sandbox-panel';
import {AssistantPanel} from './assistant-panel';
import {SandboxCapabilities} from './sandbox-capabilities-panel';
import {webgpuAdapter} from '@luma.gl/core/webgpu';
import {getHostRequiredLimits} from './device-limits';
import {
  attachPublishedDataset,
  isResidentDataset,
  publishSource,
  removePublishedDataset
} from './publication';
import {store, assistantHost} from './app-store';
import {
  residentDatasetIds,
  statusListeners,
  memoryManager,
  notify,
  layerDiagnostics,
  styleDiagnostics,
  plotDiagnostics,
  reportError,
  residentEviction,
  LOCAL_CLOUD_PROVIDERS
} from './app-services';
import {applyNativeConfig, reimportSource, getActiveRuntime} from './native-config';
import {restoreBundle, formatAutomaticRecoveryStatus, formatEvictionStatus} from './recovery';
import {nativeAutoPrepare} from './native-hosts';
import {rasterLiveHost} from './main-raster-live';
import {makeWorkbenchNativeAnalysisDatasets} from './workflow/workbench-analysis-profile';
import {KeplerGl, mapStyles} from './map-container';
import {WorkbenchMount, getWorkbenchStore, useWorkbenchDockInset} from './workflow/workbench-app';
import {withWorkbenchAssistant} from './workflow/workbench-assistant-host';

/** The app's assistant host plus the workflow tools (list, describe, propose a draft). */
const workbenchAssistantHost = withWorkbenchAssistant(assistantHost, getWorkbenchStore);

function ResidentStreamSection({owner}: {owner: ComputeRuntime}): React.JSX.Element {
  return (
    <ArrowStreamPanel
      session={owner.session}
      remoteSources={Array.from(owner.publications.values(), published => ({
        label: published.label,
        url: (
          published.dataset.source?.metadata?.[STREAM_ORIGIN_METADATA_KEY] as
            | {url: string}
            | undefined
        )?.url
      })).filter((source): source is {label: string; url: string} => Boolean(source.url))}
      getCompletionFence={() => {
        if (owner.device.isLost || owner.session.deviceLost) return Promise.resolve();
        const fence = owner.device.createFence();
        return Promise.race([fence.signaled, owner.device.lost]).finally(() => fence.destroy());
      }}
      onPublishCompleted={async (dataset, label, coordinates) => {
        if (
          appState.runtime !== owner ||
          owner.session.registry.getDataset(dataset.id) !== dataset ||
          dataset.population?.kind !== 'stream' ||
          dataset.population.state !== 'complete'
        )
          throw new Error('Only the current completed stream can be published.');
        try {
          await attachPublishedDataset(owner, dataset, label, coordinates);
        } catch (error) {
          if (appState.runtime === owner) store.dispatch(removeDataset(dataset.id));
          residentDatasetIds.delete(dataset.id);
          await owner.removePublication(dataset.id);
          throw error;
        }
      }}
    />
  );
}

export function App(): React.JSX.Element {
  const [size, setSize] = useState({width: innerWidth, height: innerHeight});
  // The open workbench dock sits below Kepler, so Kepler's bottom widget stays visible above it.
  const workbenchDockInset = useWorkbenchDockInset();
  const [summary, setSummary] = useState<ExplorerSummary | null>(null);
  const [stateRevision, setStateRevision] = useState(0);
  const [sandboxRuntime, setSandboxRuntime] = useState<ComputeRuntime | null>(appState.runtime);
  const [sourceCandidate, setSourceCandidate] = useState<SourceCandidate | null>(null);
  const [analysisLaunch, setAnalysisLaunch] = useState<AnalysisSuggestionLaunch>();
  const [selectedAnalysisDatasetId, setSelectedAnalysisDatasetId] = useState(DATASET_ID);
  useEffect(() => {
    const datasets = store.getState().keplerGl['compute']?.visState?.datasets ?? {};
    if (!datasets[selectedAnalysisDatasetId]) {
      const firstPublication = [...(appState.runtime?.publications.keys() ?? [])][0];
      if (firstPublication) setSelectedAnalysisDatasetId(firstPublication);
    }
  }, [stateRevision, selectedAnalysisDatasetId]);
  useEffect(() => {
    if (sourceCandidate && !sourceCandidate.isCurrent()) setSourceCandidate(null);
  }, [sourceCandidate, stateRevision]);
  // Kepler's native Save/Load map dialogs use the local cloud provider through the portable bundle path.
  useEffect(() => {
    if (!sandboxRuntime) return undefined;
    bindLocalCloudHost(
      createLocalCloudHost(
        {
          runtime: sandboxRuntime,
          getNativeConfig: () =>
            KeplerGlSchema.getConfigToSave(store.getState().keplerGl['compute']),
          applyNativeConfig,
          reimportSource,
          restoreBundle
        },
        message =>
          void store.dispatch(
            wrapTo(
              'compute',
              addNotification(createNotification({message, type: 'warning', topic: 'global'}))
            )
          )
      )
    );
    return () => bindLocalCloudHost(null);
  }, [sandboxRuntime]);

  useEffect(() => {
    const onResize = () => setSize({width: innerWidth, height: innerHeight});
    const onStatus = () => {
      if (appState.runtime) setSandboxRuntime(appState.runtime);
      if (
        !appState.runtime ||
        appState.runtime.session.deviceLost ||
        appState.deviceRecovery.status.phase !== 'ready'
      ) {
        setSummary(null);
        setSourceCandidate(null);
      }
      setStateRevision(value => value + 1);
    };
    window.addEventListener('resize', onResize);
    statusListeners.add(onStatus);
    return () => {
      window.removeEventListener('resize', onResize);
      statusListeners.delete(onStatus);
    };
  }, []);
  useEffect(
    () =>
      appState.runtime?.subscribe(value => {
        appState.latestSummary = value;
        setSummary(value);
      }),
    [appState.runtime]
  );
  useEffect(() => store.subscribe(() => setStateRevision(value => value + 1)), []);

  const residentAnalysisDatasets =
    appState.runtime && !appState.runtime.session.deviceLost
      ? makeCatalogResidentDatasets(appState.runtime, () => appState.runtime)
      : [];
  const nativeDatasets = store.getState().keplerGl['compute']?.visState?.datasets ?? {};
  const residentIds = new Set(residentAnalysisDatasets.map(dataset => dataset.id));
  const analysisDatasets = [
    ...residentAnalysisDatasets,
    ...makeWorkbenchNativeAnalysisDatasets(
      Object.values(nativeDatasets).filter(
        dataset => !residentIds.has(dataset.id) && !isResidentDataset(dataset.id)
      ),
      dataset => store.getState().keplerGl['compute']?.visState?.datasets[dataset.id] === dataset
    )
  ];
  // Publish metadata before paint, after rendering has committed and subscribers may update safely.
  useLayoutEffect(() => {
    analysisDatasetContext.synchronize(analysisDatasets);
  }, [analysisDatasets]);
  const recovery = appState.deviceRecovery.status;
  return (
    <NativeWorkflows.Provider
      value={{
        unavailable: recovery.phase !== 'ready',
        samples: (
          <SampleMapsPanel
            loadingId={sampleMapStatus.loadingId}
            error={sampleMapStatus.error}
            onLoad={loadSampleMap}
          />
        ),
        memory: <MemoryManagerPanel source={memoryManager.source} variant="compact" />,
        memoryManager: <MemoryManagerPanel source={memoryManager.source} variant="full" />,
        status: (
          <div data-testid="native-compute-status" data-revision={stateRevision}>
            {sampleMapStatus.notice ? (
              <p role="status" data-testid="sample-map-notice">
                {sampleMapStatus.notice}
              </p>
            ) : null}
            {sampleMapStatus.error ? (
              <p
                role="alert"
                data-testid="sample-map-error"
                data-code={sampleMapStatus.remoteServiceFailure?.code}
              >
                Sample map could not load: {sampleMapStatus.error}
              </p>
            ) : null}
            {sampleMapStatus.loaded ? (
              <details
                open={sampleMapStatus.limitations.length > 0}
                data-testid="loaded-sample-map"
                data-sample-id={sampleMapStatus.loaded.id}
              >
                <summary>Sample map: {sampleMapStatus.loaded.label}</summary>
                {/* The dataset attribution below already carries this sample's text. */}
                {listSampleMapAttributions(
                  Object.values(store.getState().keplerGl['compute']?.visState?.datasets ?? {})
                ).some(provenance => provenance.sample.id === sampleMapStatus.loaded?.id) ? null : (
                  <SampleAttribution sample={sampleMapStatus.loaded} />
                )}
                {sampleMapStatus.limitations.map(limitation => (
                  <p
                    key={limitation.layerId}
                    role="status"
                    data-testid="sample-map-limitation"
                    data-code={limitation.code}
                  >
                    Partial support ({limitation.code}): {limitation.reason}
                  </p>
                ))}
              </details>
            ) : null}
            <SampleDatasetAttributions
              datasets={Object.values(
                store.getState().keplerGl['compute']?.visState?.datasets ?? {}
              )}
            />
            <NativeAutoPreparePanel controller={nativeAutoPrepare} />
            <ResidentDrawingPanel
              features={toDrawnFeatures(
                store.getState().keplerGl['compute']?.visState?.editor?.features
              )}
              selectedFeature={toDrawnFeature(
                store.getState().keplerGl['compute']?.visState?.editor?.selectedFeature
              )}
              filters={store.getState().keplerGl['compute']?.visState?.filters ?? []}
              layers={(store.getState().keplerGl['compute']?.visState?.layers ?? []).map(layer => ({
                id: layer.id,
                type: layer.type ?? '',
                dataId: layer.config.dataId ?? '',
                label: layer.config.label
              }))}
              zoom={store.getState().keplerGl['compute']?.mapState?.zoom ?? 0}
              annotations={
                (store.getState().keplerGl['compute']?.visState?.annotations ??
                  []) as unknown as NonNullable<ResidentDrawingPanelProps['annotations']>
              }
              viewportSize={{
                width: store.getState().keplerGl['compute']?.mapState?.width ?? 800,
                height: store.getState().keplerGl['compute']?.mapState?.height ?? 600
              }}
              onFocusReplayStep={step => {
                store.dispatch(
                  wrapTo(
                    'compute',
                    updateMap(
                      {
                        longitude: step.longitude,
                        latitude: step.latitude,
                        zoom: step.zoom
                      },
                      0
                    )
                  )
                );
                const feature = store
                  .getState()
                  .keplerGl['compute']?.visState?.editor?.features.find(
                    candidate => String(candidate.id) === step.id
                  );
                if (step.kind === 'feature' && feature)
                  store.dispatch(wrapTo('compute', setSelectedFeature(toNativeFeature(feature))));
              }}
              readPointerCoordinate={() => {
                const coordinate =
                  store.getState().keplerGl['compute']?.visState?.mousePos?.coordinate;
                return coordinate ? [coordinate[0], coordinate[1]] : null;
              }}
              onSelectFeature={feature =>
                store.dispatch(
                  wrapTo('compute', setSelectedFeature(toSelectedNativeFeature(feature)))
                )
              }
              onCreateLayer={({table, label, geometryColumn}) => {
                const activeRuntime = appState.runtime;
                setSourceCandidate({
                  table: table as SourceCandidate['table'],
                  label,
                  isCurrent: () => appState.runtime === activeRuntime,
                  suggestedGeometryColumn: geometryColumn
                });
              }}
              onUseAsFilter={(feature, layerIds) => {
                // The native updater turns the sketch into one polygon filter and toggles each layer.
                const layers = store.getState().keplerGl['compute']?.visState?.layers ?? [];
                for (const layerId of layerIds) {
                  const layer = layers.find(candidate => candidate.id === layerId);
                  const current =
                    store
                      .getState()
                      .keplerGl['compute']?.visState?.editor?.features.find(
                        candidate => candidate.id === feature.id
                      ) ?? feature;
                  if (layer)
                    store.dispatch(
                      wrapTo('compute', setPolygonFilterLayer(layer, toNativeFeature(current)))
                    );
                }
              }}
              onExtractRows={async datasetId => {
                const activeRuntime = appState.runtime;
                if (!activeRuntime) throw new Error('No active workspace.');
                const explorer =
                  datasetId === DATASET_ID
                    ? activeRuntime.explorer
                    : activeRuntime.publications.get(datasetId)?.consumer.explorer;
                if (!explorer) throw new Error('The dataset is not resident.');
                const state = await extractSelectedRows(activeRuntime.session, explorer, {
                  maximumRows: 1_000_000,
                  maximumOutputBytes: 256 * 1024 * 1024
                });
                if (state.status === 'ready')
                  setSourceCandidate({
                    table: state.value.table,
                    label: `Extracted rows (${state.value.selectedCount})`,
                    isCurrent: () => appState.runtime === activeRuntime && explorer.isCurrent
                  });
                return state;
              }}
            />
            <RasterToolsPanel host={rasterLiveHost} {...rasterLiveHost.getPanelModel()} />
            <BitmapToolsPanel
              bitmapLayers={rasterLiveHost.getPanelModel().bitmapLayers}
              getGeoreference={layerId =>
                rasterLiveHost.bitmap.getGeoreferences().find(entry => entry.layerId === layerId)
              }
              attachGeoTiff={(layerId, bytes) =>
                rasterLiveHost.bitmap.attachGeoTiff(layerId, bytes)
              }
              applyVisConfig={(layerId, patch) => {
                const layer = store
                  .getState()
                  .keplerGl['compute']?.visState?.layers.find(
                    candidate => candidate.id === layerId
                  );
                if (layer) store.dispatch(wrapTo('compute', layerVisConfigChange(layer, patch)));
              }}
            />
            <SuitabilityPolicyPanel
              suitabilities={listSuitabilityPolicyRecords(
                store.getState().keplerGl['compute']?.visState?.suitabilities
              )}
              setPolicy={(id, missingValues) =>
                store.dispatch(
                  wrapTo('compute', setSuitabilityConfig(id, {missingValues} as never))
                )
              }
              setCategoryScores={(id, categoryScores) =>
                store.dispatch(
                  wrapTo('compute', setSuitabilityConfig(id, {categoryScores} as never))
                )
              }
            />
            <JoinPolicyPanel
              joins={listJoinPolicyRecords(store.getState().keplerGl['compute']?.visState?.joins)}
              setPolicy={(id, change) =>
                store.dispatch(wrapTo('compute', setJoinConfig(id, change as never)))
              }
            />
            <TimeContractPanel {...makeTimeContractPanelProps(store)} />
            <SpatialJoinCrsPanel
              joins={listSpatialJoinCrsRecords(
                store.getState().keplerGl['compute']?.visState?.joins
              )}
              setCrs={(id, change) =>
                store.dispatch(wrapTo('compute', setJoinConfig(id, change as never)))
              }
            />
            <MemoryBudgetPanel runtime={appState.runtime} />
            {appState.workflowNotice ? (
              <div role="alert" data-testid="resident-workflow-notice">
                <p>{appState.workflowNotice}</p>
                <button
                  type="button"
                  onClick={() => {
                    appState.workflowNotice = '';
                    notify();
                  }}
                >
                  Dismiss
                </button>
              </div>
            ) : null}
            {appState.currentError || layerDiagnostics.size || styleDiagnostics.size ? (
              <p role="alert" className="error">
                {appState.currentError ||
                  [...layerDiagnostics.values(), ...styleDiagnostics.values()].join('\n')}
              </p>
            ) : null}
            {categoryCoverageRegistry.list().length ? (
              <p role="status" className="hint" data-testid="category-coverage-warning">
                {categoryCoverageRegistry
                  .list()
                  .map(warning => warning.message)
                  .join('\n')}
              </p>
            ) : null}
            {plotDiagnostics.size ? (
              <p role="status" className="hint" data-testid="plot-diagnostics">
                {[...plotDiagnostics.values()].join('\n')}
              </p>
            ) : null}
            {recovery.phase !== 'ready' || recovery.reason ? (
              <section aria-label="GPU device recovery">
                <h2>GPU device recovery</h2>
                <p>
                  {recovery.phase === 'rebuilding'
                    ? 'Creating a replacement device and restoring the workspace…'
                    : recovery.reason}
                </p>
                <p>
                  {recovery.hasCheckpoint
                    ? `${recovery.sourceCount} source snapshots remain in memory for this page. Recovery restores their configuration and analysis recipes; source rows are not saved to storage or uploaded.`
                    : 'No complete healthy checkpoint is available. Recovery cannot reconstruct this workspace.'}
                </p>
                {appState.automaticRecovery?.status.enabled ? (
                  <p role="status" data-testid="automatic-recovery-status">
                    {formatAutomaticRecoveryStatus(appState.automaticRecovery.status)}
                  </p>
                ) : null}
                <button
                  disabled={
                    !recovery.hasCheckpoint ||
                    (recovery.phase !== 'lost' && recovery.phase !== 'failed')
                  }
                  onClick={() => void appState.deviceRecovery.recover().catch(reportError)}
                >
                  Recover GPU workspace
                </button>
                {recovery.phase === 'rebuilding' ? (
                  <button
                    onClick={() => void appState.deviceRecovery.cancelRecovery().catch(reportError)}
                  >
                    Cancel recovery
                  </button>
                ) : null}
              </section>
            ) : null}
            {appState.runtime && !appState.runtime.session.deviceLost ? (
              <RemoteRefetchSection
                getSources={() =>
                  [...getActiveRuntime().publications.values()].map(published => ({
                    datasetId: published.dataset.id,
                    label: published.label,
                    stream: {
                      origin: published.dataset.source?.metadata?.[STREAM_ORIGIN_METADATA_KEY] as
                        | {kind: 'remote'; url: string}
                        | undefined
                    }
                  }))
                }
                getExistingIds={() =>
                  new Set(
                    Object.keys(store.getState().keplerGl['compute']?.visState?.datasets ?? {})
                  )
                }
                dependencies={{
                  getSession: () => getActiveRuntime().session,
                  getCompletionFence: () => {
                    const owner = getActiveRuntime();
                    const fence = owner.device.createFence();
                    return Promise.race([fence.signaled, owner.device.lost]).finally(() =>
                      fence.destroy()
                    );
                  },
                  attach: async (dataset, label) => {
                    const owner = getActiveRuntime();
                    await attachPublishedDataset(owner, dataset, label);
                  }
                }}
              />
            ) : null}
            {residentEviction.isEnabled ? (
              <section aria-label="GPU memory eviction">
                <p role="status" data-testid="automatic-eviction-status">
                  {formatEvictionStatus(residentEviction.status)}
                </p>
                {residentEviction.status.failedIds.length ? (
                  <button type="button" onClick={() => residentEviction.retryFailed()}>
                    Retry table rebuild
                  </button>
                ) : null}
              </section>
            ) : null}
            {store.getState().keplerGl['compute']?.visState?.datasets[DATASET_ID] ? (
              <p className="count" data-testid="selected-count">
                {recovery.phase !== 'ready'
                  ? 'Device unavailable'
                  : summary
                    ? summary.selectedCount.toLocaleString()
                    : 'Preparing…'}
                <small> selected observations</small>
              </p>
            ) : null}
          </div>
        ),
        analysis: (
          <>
            <AnalysisProfileDeclarations datasets={analysisDatasets} />
            {residentAnalysisDatasets.length > 0 && (
              <AnalysisSuggestionsPanel
                datasetId={selectedAnalysisDatasetId || residentAnalysisDatasets[0].id}
                datasets={residentAnalysisDatasets}
                onLaunch={setAnalysisLaunch}
              />
            )}
            {appState.runtime && !appState.runtime.session.deviceLost ? (
              <AnalysisPanel
                analysis={appState.runtime.analysis}
                selectedDatasetId={selectedAnalysisDatasetId}
                onSelectDataset={setSelectedAnalysisDatasetId}
                sources={[
                  ...(store.getState().keplerGl['compute']?.visState?.datasets[DATASET_ID]
                    ? [
                        {
                          id: DATASET_ID,
                          label: 'Resident observations',
                          getAnalysis: () => getActiveRuntime().analysis
                        }
                      ]
                    : []),
                  ...[...appState.runtime.publications.values()].map(published => ({
                    id: published.dataset.id,
                    label: published.label,
                    polygonAnalysisUnavailableReason: published.polygonAnalysisUnavailableReason,
                    getAnalysis: () => published.getAnalysis()
                  }))
                ]}
              />
            ) : null}
            {appState.runtime && !appState.runtime.session.deviceLost ? (
              <AnalysisCatalogPanel
                launchRequest={analysisLaunch}
                onLaunchConsumed={launch =>
                  setAnalysisLaunch(current => (current === launch ? undefined : current))
                }
                device={appState.runtime.session.device}
                registry={appState.runtime.session.registry}
                getCurrentRegistry={() =>
                  appState.runtime?.session.deviceLost
                    ? undefined
                    : appState.runtime?.session.registry
                }
                residentDatasets={residentAnalysisDatasets}
                datasets={Object.values(
                  store.getState().keplerGl['compute']?.visState?.datasets ?? {}
                )
                  .filter(dataset => !isResidentDataset(dataset.id))
                  .concat(
                    listPointCloudCatalogSources(appState.runtime.publications.values()) as never
                  )}
                trajectorySources={Array.from(appState.runtime.publications.values())
                  .filter(
                    published =>
                      !published.dataset.value.resident &&
                      (!published.dataset.population ||
                        (published.dataset.population.state === 'complete' &&
                          !published.dataset.population.partial))
                  )
                  .map(published => ({
                    id: published.dataset.id,
                    label: published.label,
                    table: published.dataset.value.source
                  }))}
                onPublish={(table, label, geometryColumn, tripOptions, analysisResult) => {
                  const activeRuntime = appState.runtime;
                  setSourceCandidate({
                    table,
                    label,
                    isCurrent: () => appState.runtime === activeRuntime,
                    analysisResult,
                    suggestedGeometryColumn: geometryColumn,
                    suggestedTripOptions: tripOptions,
                    suggestedCoordinates:
                      analysisResult?.coordinates ?? getPointCloudCatalogCoordinates(table, label)
                  });
                }}
              />
            ) : null}
          </>
        ),
        sql: (
          <>
            {appState.runtime ? (
              <NativeSqlExplorer
                runtime={appState.runtime.duckdb}
                gpu={makeNativeSqlGpuExecutor(
                  getResidentSqlGpuRuntime(appState.runtime.session),
                  execution =>
                    attachPublishedDataset(
                      appState.runtime as NonNullable<typeof appState.runtime>,
                      execution.dataset,
                      'SQL result (GPU)'
                    )
                )}
                onPrepareResult={result => {
                  const activeRuntime = appState.runtime;
                  setSourceCandidate({
                    table: result.table,
                    label: 'SQL result',
                    isCurrent: () =>
                      appState.runtime === activeRuntime &&
                      Boolean(activeRuntime?.duckdb.isResultCurrent(result))
                  });
                }}
              />
            ) : null}
          </>
        ),
        sources: (
          <>
            {appState.runtime ? (
              <SourceWorkspacePanel
                candidate={sourceCandidate}
                analysisDatasets={residentAnalysisDatasets}
                onLaunchAnalysis={launch => {
                  setAnalysisLaunch(launch);
                  store.dispatch(wrapTo('compute', toggleModal(null)));
                  if (store.getState().keplerGl['compute']?.uiState?.activeSidePanel !== 'layer')
                    store.dispatch(wrapTo('compute', toggleSidePanel('layer')));
                }}
                datasets={Object.values(
                  store.getState().keplerGl['compute']?.visState?.datasets ?? {}
                ).filter(dataset => !isResidentDataset(dataset.id))}
                resolveNative={datasetId =>
                  store.getState().keplerGl['compute']?.visState?.datasets[datasetId]
                }
                publications={[...appState.runtime.publications.values()].map(published => ({
                  id: published.dataset.id,
                  label: published.label,
                  rowCount: published.dataset.rowCount,
                  selectedCount: appState.runtime?.session.deviceLost
                    ? undefined
                    : published.consumer.summary?.selectedCount,
                  error: appState.runtime?.session.deviceLost
                    ? 'GPU device unavailable; source retained for explicit recovery.'
                    : published.error
                }))}
                onPublish={publishSource}
                onRemove={removePublishedDataset}
              />
            ) : null}
            {appState.runtime ? <ResidentStreamSection owner={appState.runtime} /> : null}
          </>
        ),
        exportData: (
          <>
            {sandboxRuntime ? (
              <SandboxPanel
                mode="export"
                runtime={sandboxRuntime}
                getNativeConfig={() =>
                  KeplerGlSchema.getConfigToSave(store.getState().keplerGl['compute'])
                }
                applyNativeConfig={applyNativeConfig}
                reimportSource={reimportSource}
                restoreBundle={restoreBundle}
              />
            ) : null}
          </>
        ),
        saveWorkspace: (
          <>
            {sandboxRuntime ? (
              <SandboxPanel
                mode="workspace"
                runtime={sandboxRuntime}
                getNativeConfig={() =>
                  KeplerGlSchema.getConfigToSave(store.getState().keplerGl['compute'])
                }
                applyNativeConfig={applyNativeConfig}
                reimportSource={reimportSource}
                restoreBundle={restoreBundle}
              />
            ) : null}
          </>
        ),
        help: (
          <>
            <AssistantPanel host={workbenchAssistantHost} />
            <SandboxCapabilities />
          </>
        )
      }}
    >
      <KeplerGl
        id="compute"
        width={size.width}
        height={Math.max(0, size.height - workbenchDockInset)}
        mapboxApiAccessToken=""
        appName="Kepler"
        cloudProviders={LOCAL_CLOUD_PROVIDERS}
        localeMessages={NATIVE_WORKFLOW_MESSAGES}
        mapStyles={mapStyles}
        mapStylesReplaceDefault
        deckGlProps={{
          deviceProps: {
            type: 'webgpu',
            adapters: [webgpuAdapter],
            requiredLimits: getHostRequiredLimits(),
            // ?maxLimits=1 requests the adapter maximum storage binding and buffer sizes, which
            // raises the neighbor-slot and large-column capacity checks (default limits are 128 MiB).
            ...(new URLSearchParams(window.location.search).get('maxLimits') === '1'
              ? {featureLevel: 'core-max' as const}
              : {})
          }
        }}
        RTLTextPlugin={false}
      />
      <AnalysisResultReportView />
      <WorkbenchMount
        externalRevision={stateRevision}
        sidePanelOpen={Boolean(store.getState().keplerGl['compute']?.uiState?.activeSidePanel)}
      />
    </NativeWorkflows.Provider>
  );
}
