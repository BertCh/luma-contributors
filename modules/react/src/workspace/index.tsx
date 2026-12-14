// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

'use client';

import * as React from 'react';
import {ClassLegend} from '../cartography/class-legend';
import {NaturalBreaksError} from '../charts/distribution';
import {LinkedInspector} from '../inspection';
import {MapStage, type MapRenderer, WorkspaceMapProvider} from './map-stage';
import {toError} from '../core/resources';
import {TimeBrush} from '../temporal';
import {
  MapIcon,
  LayerManager,
  StyleEditor,
  exportMapFeatures,
  getFeatureBounds,
  type MapHandle,
  type Basemap,
  type MapContext
} from '../map';
import {formatAttributeValue, type MapFeature} from '../map/features';
import {createMapStyle, getMapEncoding, type MapStyle} from '../map/style';
import {getAnalysisInput, getAnalysisOptions} from './analysis-options';
import type {MapOperation} from './operations';
import {
  filterRows,
  getInputKind,
  saveLayers,
  type MapDataset,
  type MapSample,
  type MapLayer
} from './session';
import {FeatureInspector, FeatureTable, SpatialTools, fitFeature} from './panels';
import {indexWorkspaceTimeRows, useMapWorkspace, type MapWorkspace} from './controller';
import {AttributeFilter} from './filter';
import {Studio, QuickFind, type MapCommand} from './studio';
import {saveMapProject, type MapViewSettings} from './project';
import {MapReport} from './report';
import {ImportStudio} from './import-studio';
import {DataProfile} from './profile';
import {RecipeStudio} from './recipe-studio';
import './workspace.css';
import {processingTools, getResultEngine, getToolIssue} from './processing/registry';
import type {LabLaunch, LabSettings, CatalogBridge} from './processing/lab';
import {DockedAssistant, useAnalysisChat} from './processing/assistant';
import {suggestedTools, groupMark} from './processing/browser';
import {networkSamples} from './processing/network';
import {motionSamples} from './processing/motion';
import {rasterSample} from './processing/raster';
import './atlas.css';

const ProcessingLab = React.lazy(() =>
  import('./processing/lab').then(module => ({default: module.ProcessingLab}))
);

class ProcessingLabBoundary extends React.Component<
  React.PropsWithChildren<{onClose: () => void}>,
  {failed: boolean}
> {
  override state = {failed: false};

  static getDerivedStateFromError() {
    return {failed: true};
  }

  override render() {
    if (!this.state.failed) return this.props.children;
    return (
      <aside className="gis-panel gis-right" aria-label="Spatial analysis">
        <div className="gis-block">
          <p role="alert">
            The processing toolbox could not open. Save your work before reloading to try again.
          </p>
          <button type="button" className="gis-action" onClick={this.props.onClose}>
            Close analysis
          </button>
        </div>
      </aside>
    );
  }
}

export {
  createResidentInterpolationSession,
  residentInterpolationPipeline,
  useResidentInterpolation,
  type ResidentInterpolationSetup,
  type ResidentInterpolationInput,
  type ResidentInterpolationResult
} from './resident-interpolation';
export {
  createResidentRasterSession,
  type ResidentRasterStep,
  type ResidentRasterSetup,
  type ResidentRasterInput,
  type ResidentRasterResult,
  type ResidentRasterSession
} from './processing/gpu/resident-raster';
export {runMapOperation, type MapExecutionOptions, type MapThreshold} from './map-execution';
export {
  bindResidentMapColumn,
  type ResidentMapColumn,
  runResidentTool,
  type ResidentToolResult,
  type ResidentToolOutput
} from './resident-result';
export {useResidentTool, type ResidentToolSnapshot} from './use-resident-tool';
export {createMapRangeSession, type MapRangeSetup, type MapRangeSettings} from './gpu-filter';
export {
  createResidentPoints,
  type ResidentPoints,
  type ResidentPointOptions
} from './resident-points';
export {runResidentTerrain} from './processing/gpu/surface';
export {acquireSharedDevice, provideSharedDevice} from './processing/gpu/device';
export {
  processingTools,
  getToolDefaults,
  getToolIssue,
  getResultEngine,
  runTool
} from './processing/registry';
export type {
  ProcessingTool,
  ToolEngine,
  ToolImplementation,
  ToolInput,
  ToolRun,
  ToolField,
  ToolValues
} from './processing/types';
export type {LabLaunch, CatalogBridge} from './processing/lab';
export {runWorkflow, readWorkflow, type WorkflowDocument} from './processing/workflow-model';

const PRACTICE_LAYERS = [
  {
    name: 'Valley terrain',
    description: 'Elevation, land cover and reflectance · simulated',
    datasets: [rasterSample]
  },
  {
    name: 'Bridge district',
    description: 'Roads, clinics and households · simulated',
    datasets: networkSamples
  },
  {
    name: 'Harbor fleet',
    description: 'Vessel tracks and harbor zones · simulated',
    datasets: motionSamples.slice(0, 2)
  },
  {
    name: 'Canopy returns',
    description: 'Classified elevation points · simulated',
    datasets: motionSamples.slice(2)
  }
];

export {ImportStudio, DataProfile, RecipeStudio, MapReport};
export {saveMapProject, loadMapProject, type MapViewSettings} from './project';
export {
  runMapRecipe,
  saveMapRecipe,
  loadMapRecipe,
  type MapRecipe,
  type MapRecipeStep,
  type RecipeTrace
} from './recipe';
export type {ProximityOptions, ProximityOperation} from './proximity';
export type {SuitabilityOperation} from './operations';
export {
  getFieldProfile,
  getProfileFields,
  type FieldProfile,
  type ProfileField
} from './profile-data';

export type {MapDataset, MapSample, MapLayer, Filters as MapFilters} from './session';
export {
  getInputKind,
  createLayer as createMapLayer,
  filterRows as filterMapRows,
  loadLayers as loadMapLayers,
  saveLayers as saveMapLayers
} from './session';
export {useMapWorkspace, type MapWorkspace} from './controller';
export {
  calculateField,
  type FieldExpression,
  type AttributeQuery,
  type AttributeRule
} from './attributes';
export {AttributeFilter, type AttributeFilterProps} from './filter';
export type {MapOperation} from './operations';
export {runMapOperation as runMapAnalysis} from './map-execution';
export {createDistanceBandWeights} from './neighborhood';
export {FeatureInspector, FeatureTable, SpatialTools} from './panels';
export type FeatureInspectorProps = React.ComponentProps<typeof FeatureInspector>;
export type FeatureTableProps = React.ComponentProps<typeof FeatureTable>;
export type SpatialToolsProps = React.ComponentProps<typeof SpatialTools>;
export type {MapRenderer} from './map-stage';
type WorkspaceOptions = {
  /** Choose the map renderer. The default uses WebGPU when available and falls back to Canvas. */
  renderer?: MapRenderer;
  brand?: React.ReactNode;
  catalogBridge?: CatalogBridge;
  /** A new request object opens or switches the analysis panel from a host view. */
  labRequest?: LabLaunch;
  actions?: React.ReactNode;
  renderResults?: (workspace: MapWorkspace) => React.ReactNode;
  renderAnalysis?: (
    layer: MapLayer,
    rows: readonly number[],
    add: (dataset: MapDataset) => void
  ) => React.ReactNode;
  context?: MapContext;
  samples?: readonly MapSample[];
  onExplore?: (kind: MapLayer['kind']) => void;
};
export type AnalysisWorkspaceProps = WorkspaceOptions & {initialLayers?: readonly MapDataset[]};
export type MapWorkspaceViewProps = WorkspaceOptions & {workspace: MapWorkspace};
type Tool =
  | {name: 'Import data'; files: File[]}
  | {name: 'Map report'; snapshot: Omit<React.ComponentProps<typeof MapReport>, 'onClose'>}
  | {name: 'Data profile' | 'Map recipes' | 'Quick find'};
type Menu = 'more' | 'data' | 'export' | 'base' | null;
function download(name: string, content: string, type: string) {
  const link = document.createElement('a');
  link.download = name;
  link.href = type === 'image/png' ? content : URL.createObjectURL(new Blob([content], {type}));
  link.click();
  if (type !== 'image/png') setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
const WORLD: [number, number, number, number] = [-170, -55, 170, 75];
const DEFAULT_STYLE = createMapStyle('');
// Older feature exporters ignore the optional CSV mode.
const exportWorkspaceFeatures: (
  features: readonly MapFeature[],
  format: 'geojson' | 'csv',
  mode?: 'spreadsheet-safe'
) => string = exportMapFeatures;
export function AnalysisWorkspace({initialLayers, ...options}: AnalysisWorkspaceProps) {
  const workspace = useMapWorkspace(initialLayers);
  return <MapWorkspaceView workspace={workspace} {...options} />;
}

export function MapWorkspaceView({renderer, ...props}: MapWorkspaceViewProps) {
  // Workspace commands are stable for the lifetime of a controller, including layer history.
  const controller = props.workspace.restoreProject;
  const [scope, setScope] = React.useState({controller, revision: 0});
  if (scope.controller !== controller) setScope({controller, revision: scope.revision + 1});
  return (
    <WorkspaceMapProvider renderer={renderer}>
      <WorkspaceShell key={scope.revision} {...props} />
    </WorkspaceMapProvider>
  );
}

function WorkspaceShell({
  workspace,
  context,
  samples = [],
  onExplore,
  actions,
  brand,
  catalogBridge,
  labRequest,
  renderResults,
  renderAnalysis
}: Omit<MapWorkspaceViewProps, 'renderer'>) {
  const {
    layers,
    active,
    current,
    selected,
    rows,
    included,
    filters,
    filtered,
    updateFilters: updateFilter,
    selectRow: setSelected,
    activateLayer: activate
  } = workspace;
  const resultEngine = getResultEngine(current);
  const {projectGeneration} = workspace;
  const [lab, setLab] = React.useState<
    {settings: LabSettings; revision: number; generation: number} | undefined
  >(labRequest && {settings: labRequest, revision: 0, generation: projectGeneration});
  if (lab && lab.generation !== projectGeneration) {
    const {tab, toolId} = lab.settings;
    setLab({...lab, settings: {tab, toolId}, generation: projectGeneration});
  }
  const launchRevision = React.useRef(0);
  const previousLabRequest = React.useRef(labRequest);
  const chat = useAnalysisChat(projectGeneration);
  const [chatOpen, setChatOpen] = React.useState(false);
  React.useEffect(() => {
    if (labRequest && previousLabRequest.current !== labRequest)
      setLab({
        settings: labRequest,
        revision: ++launchRevision.current,
        generation: projectGeneration
      });
    previousLabRequest.current = labRequest;
  }, [labRequest, projectGeneration]);
  const processingInput = React.useMemo(
    () => (current ? {layer: current, layers, rows, kind: getInputKind(current, rows)} : undefined),
    [current, layers, rows]
  );
  const suggestions = React.useMemo(
    () => (processingInput ? suggestedTools(processingInput) : []),
    [processingInput]
  );
  function showLab(request: LabSettings = {}) {
    setMenu(null);
    closeTool();
    setLab({settings: request, revision: ++launchRevision.current, generation: projectGeneration});
    if (compact) setLeft(false);
    if (bottom === 'time') setBottom(null);
  }
  function showChat() {
    setMenu(null);
    closeTool();
    setLab(undefined);
    if (compact) setLeft(false);
    setChatOpen(true);
  }
  function publish(datasets: MapDataset[], sourceId?: string, keepOpen = false) {
    const added =
      datasets.length === 1
        ? [workspace.addLayer(datasets[0], sourceId)]
        : workspace.addLayers(datasets);
    reveal(added[0]);
    setPanel('Style');
    if (!compact) setLeft(true);
    if (!keepOpen) setLab(undefined);
    return added;
  }
  function focusLayer(layer: MapLayer) {
    workspace.focusLayer(layer.id);
    reveal(layer);
  }
  function practice(datasets: readonly MapDataset[]) {
    const added = workspace.addLayers(datasets);
    reveal(added[0]);
    setPanel('Style');
    setMenu(null);
    if (!compact) setLeft(true);
  }
  const [studio, setStudio] = React.useState<{tool: Tool; generation: number} | null>(null);
  const tool = studio?.generation === projectGeneration ? studio.tool : null;
  if (studio && !tool) setStudio(null);
  function closeTool() {
    setStudio(null);
  }
  function showTool(next: Tool) {
    setMenu(null);
    setStudio({tool: next, generation: projectGeneration});
    setLab(undefined);
    if (bottom === 'time') setBottom(null);
  }
  const [hover, setHover] = React.useState<{
    row: number;
    dataVersion: MapLayer['dataVersion'];
  } | null>(null);
  const dataVersion = current?.dataVersion;
  const highlighted =
    hover && hover.dataVersion === dataVersion && included.has(hover.row) ? hover.row : null;
  const hoverRow = React.useCallback(
    (row: number | null) => setHover(row === null || !dataVersion ? null : {row, dataVersion}),
    [dataVersion]
  );
  React.useLayoutEffect(() => {
    if (highlighted === null && hover) setHover(null);
  }, [highlighted, hover]);
  const [basemap, setBasemap] = React.useState<Basemap>('Light');
  const [showLabels, setLabels] = React.useState(true);
  const [showGrid, setGrid] = React.useState(false);
  const [menu, setMenu] = React.useState<Menu>(null);
  const [left, setLeft] = React.useState(true);
  const [right, setRight] = React.useState(true);
  const [panel, setPanel] = React.useState<'Style' | 'Analyze'>('Style');
  const [launch, setLaunch] = React.useState<{operation: MapOperation['type']; revision: number}>();
  const [bottom, setBottom] = React.useState<'table' | 'time' | null>(null);
  const [comparison, setComparison] = React.useState('');
  const [restoredView, setRestoredView] = React.useState<MapViewSettings>();
  const [split, setSplit] = React.useState(0.5);
  const [error, setError] = React.useState('');
  const [dismissedStyleError, setDismissedStyleError] = React.useState<string>();
  const styleError =
    workspace.styleError === dismissedStyleError ? undefined : workspace.styleError;
  const notice = error || styleError || workspace.drawError;
  React.useEffect(() => {
    if (!workspace.styleError) setDismissedStyleError(undefined);
  }, [workspace.styleError]);
  const [busy, setBusy] = React.useState(false);
  const pendingOpen = React.useRef<{sampleGeneration?: number} | undefined>(undefined);
  React.useLayoutEffect(() => {
    const sampleGeneration = pendingOpen.current?.sampleGeneration;
    if (sampleGeneration !== undefined && sampleGeneration !== projectGeneration) {
      pendingOpen.current = undefined;
      setBusy(false);
    }
  }, [projectGeneration]);
  React.useLayoutEffect(
    () => () => {
      pendingOpen.current = undefined;
    },
    []
  );
  const input = React.useRef<HTMLInputElement>(null);
  const map = React.useRef<MapHandle>(null);
  const pendingFit = React.useRef(false);
  React.useLayoutEffect(() => {
    if (pendingFit.current && current) map.current?.fit(current.bounds);
    pendingFit.current = false;
  }, [layers, current]);
  const layersPanel = React.useRef<HTMLDivElement>(null);
  React.useLayoutEffect(() => {
    const element = layersPanel.current;
    if (!element) return;
    element.scrollTop = 0;
    element.querySelector('li[data-active=true]')?.scrollIntoView({block: 'nearest'});
  }, [active, left]);
  React.useLayoutEffect(() => {
    setLaunch(undefined);
  }, [active]);
  React.useLayoutEffect(() => {
    if (panel === 'Style') setLaunch(undefined);
  }, [panel]);
  React.useLayoutEffect(() => {
    if (launch)
      layersPanel.current?.querySelector<HTMLSelectElement>('.gis-analysis select')?.focus();
  }, [launch]);
  const bar = React.useRef<HTMLDivElement>(null);
  const shell = React.useRef<HTMLDivElement>(null);
  const [narrow, setNarrow] = React.useState(false);
  const [compact, setCompact] = React.useState(false);
  React.useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setCompact(entry.contentRect.width <= 1000);
      setNarrow(entry.contentRect.width <= 715);
    });
    observer.observe(shell.current!);
    return () => observer.disconnect();
  }, []);
  React.useEffect(() => {
    setLeft(!compact);
    setRight(!compact);
  }, [compact]);
  React.useEffect(() => {
    const close = (event: PointerEvent) => {
      const target = event.target;
      if (
        !(
          target instanceof Element &&
          bar.current?.contains(target) &&
          target.closest('.gis-menu,button[aria-expanded]')
        )
      )
        setMenu(null);
    };
    const handleEscape = (event: KeyboardEvent) => {
      if (
        !event.defaultPrevented &&
        event.key === 'Escape' &&
        event.target instanceof Node &&
        shell.current?.contains(event.target)
      ) {
        setMenu(null);
        setError('');
        setLab(undefined);
        if (compact) {
          setLeft(false);
          setRight(false);
          setChatOpen(false);
        }
      }
    };
    window.addEventListener('pointerdown', close);
    window.addEventListener('keydown', handleEscape);
    return () => {
      window.removeEventListener('pointerdown', close);
      window.removeEventListener('keydown', handleEscape);
    };
  }, [compact]);
  const primaryField = current?.style.field;
  const {method, classes, palette, reversed} = current?.style ?? DEFAULT_STYLE;
  const comparisonColumn = current?.columns.find(column => column.key === comparison);
  const rowCount = current?.count;
  const comparisonResult = React.useMemo(() => {
    if (
      !comparison ||
      !comparisonColumn ||
      !primaryField ||
      comparison === primaryField ||
      comparisonColumn.values.length !== rowCount
    )
      return undefined;
    try {
      const style = {...DEFAULT_STYLE, field: comparison, method, classes, palette, reversed};
      return {encoding: getMapEncoding(style, comparisonColumn.values)};
    } catch (problem) {
      if (!(problem instanceof NaturalBreaksError)) throw problem;
      return {message: problem.message};
    }
  }, [comparison, comparisonColumn, primaryField, rowCount, method, classes, palette, reversed]);
  const [workingComparison, setWorkingComparison] = React.useState<{
    column: NonNullable<typeof comparisonColumn>;
    primaryField: string;
    encoding: MapLayer['encoding'];
    method: MapStyle['method'];
  }>();
  const comparisonError = comparisonResult?.message;
  const encoding = comparisonResult?.encoding;
  const previousComparison =
    comparisonError &&
    workingComparison &&
    primaryField === workingComparison.primaryField &&
    current?.columns.includes(workingComparison.column)
      ? workingComparison
      : undefined;
  React.useLayoutEffect(() => {
    if (encoding && comparisonColumn && primaryField)
      setWorkingComparison({column: comparisonColumn, primaryField, encoding, method});
    else if (!comparisonError) setWorkingComparison(undefined);
    if (comparisonError) {
      setError(comparisonError);
      if (previousComparison && previousComparison.column !== comparisonColumn)
        setComparison(previousComparison.column.key);
    }
  }, [encoding, comparisonColumn, primaryField, method, comparisonError, previousComparison]);
  const compared = encoding ?? previousComparison?.encoding;
  const comparedField = compared ? (previousComparison?.column.key ?? comparison) : '';
  const overlays = React.useMemo(
    () =>
      layers
        .filter(layer => layer.visible)
        .map(layer => ({
          ...layer,
          fills: layer.encoding.fills,
          ...(layer === current ? {included, comparison: compared?.fills} : {})
        })),
    [layers, current, included, compared]
  );
  const featureLabels = current?.labels;
  const features = current?.features;
  const labels = React.useMemo(
    () =>
      featureLabels && features && primaryField
        ? featureLabels.map((name, row) => {
            const properties = features[row].properties;
            const value = Object.hasOwn(properties, primaryField) ? properties[primaryField] : null;
            const text =
              value == null
                ? '—'
                : typeof value === 'number'
                  ? value.toLocaleString()
                  : formatAttributeValue(value);
            return `${name}\n${primaryField} · ${text}`;
          })
        : (featureLabels ?? []),
    [featureLabels, features, primaryField]
  );
  const {
    time: timeRange,
    timeExact,
    timeField,
    spatial,
    focus,
    category,
    query,
    attributes
  } = filters;
  const explicitTimeField = timeField || (timeRange ? '' : undefined);
  const dateColumns = current?.dates;
  const numericColumns = current?.columns;
  const times = React.useMemo(
    () =>
      dateColumns && numericColumns
        ? [
            ...dateColumns,
            ...numericColumns.filter(
              column =>
                !dateColumns.some(date => date.key === column.key) &&
                (column.key === explicitTimeField ||
                  /time|date|day|year|timestamp|epoch|month|hour|second|week|minute/i.test(
                    column.key
                  ))
            )
          ]
        : [],
    [dateColumns, numericColumns, explicitTimeField]
  );
  const time = times.find(item => item.key === explicitTimeField) ?? times[0];
  const alternatives =
    current?.columns.filter(column => column.key && column.key !== primaryField) ?? [];
  const needsReferenceRows = Boolean(right && !chatOpen && !lab && filters.range);
  const referencePopulation = React.useMemo(
    () =>
      needsReferenceRows && current
        ? filterRows(current, {
            spatial,
            focus,
            category,
            query,
            attributes
          })
        : undefined,
    [needsReferenceRows, current, spatial, focus, category, query, attributes]
  );
  const referenceTime = React.useMemo(
    () =>
      current && referencePopulation
        ? indexWorkspaceTimeRows(current, referencePopulation, explicitTimeField)
        : undefined,
    [current, referencePopulation, explicitTimeField]
  );
  const referenceRows = React.useMemo(
    () =>
      referencePopulation && timeRange
        ? (referenceTime?.(timeRange, timeExact) ?? [])
        : referencePopulation,
    [referencePopulation, referenceTime, timeRange, timeExact]
  );
  React.useEffect(() => {
    setHover(null);
    setBottom(null);
    setError('');
  }, [active]);
  React.useLayoutEffect(() => {
    setComparison('');
  }, [active, primaryField]);
  React.useLayoutEffect(() => {
    if (!restoredView) return;
    setComparison(restoredView.comparison);
    setBasemap(restoredView.basemap);
    setLabels(restoredView.showLabels);
    setGrid(restoredView.showGrid);
    setSplit(restoredView.split);
    map.current?.setCamera(restoredView.camera);
  }, [restoredView]);
  function reveal(layer: MapLayer) {
    map.current?.fit(layer.bounds);
    if (compact) setLeft(false);
  }
  function add(dataset: MapDataset, derived = false) {
    reveal(workspace.addLayer(dataset, derived ? active : undefined));
    setPanel('Style');
    setMenu(null);
    if (!compact) setLeft(true);
  }
  async function open(
    load: (isCurrent: () => boolean) => Promise<void>,
    sampleGeneration?: number
  ) {
    if (pendingOpen.current) return;
    const request = {sampleGeneration};
    pendingOpen.current = request;
    const isCurrent = () => pendingOpen.current === request;
    setError('');
    setBusy(true);
    setMenu(null);
    try {
      await load(isCurrent);
    } catch (problem) {
      if (isCurrent()) setError(toError(problem).message);
    } finally {
      if (isCurrent()) {
        pendingOpen.current = undefined;
        setBusy(false);
      }
    }
  }
  function openSample(sample: MapSample) {
    return open(async isCurrent => {
      const dataset = await sample.load();
      if (isCurrent()) add(dataset);
    }, projectGeneration);
  }
  function read(files: File[]) {
    if (busy || !files.length || tool) return;
    if (!files.some(file => /\.luma(map|project)$/i.test(file.name))) {
      setError('');
      showTool({name: 'Import data', files});
      return;
    }
    void open(async isCurrent => {
      if (files.length !== 1) throw new Error('Open one project or layer stack at a time.');
      const [file] = files;
      if (/\.lumamap$/i.test(file.name)) {
        const layer = await workspace.restoreLayersFromFile(file);
        if (!isCurrent()) return;
        reveal(layer);
      } else {
        const view = await workspace.restoreProjectFromFile(file);
        if (!isCurrent()) return;
        setRestoredView(view);
        if (compact) {
          setLeft(false);
          setRight(false);
        }
      }
      setLab(undefined);
      setPanel('Style');
    });
  }
  function saveDocument(name: string, serialize: () => string, type = 'application/json') {
    setMenu(null);
    try {
      download(name, serialize(), type);
      setError('');
    } catch (problem) {
      setError(toError(problem).message);
    }
  }
  function saveProject() {
    if (!map.current || !current) return;
    const camera = map.current.getCamera();
    saveDocument(current.name + '.lumaproject', () =>
      saveMapProject(workspace, {
        camera,
        basemap,
        showLabels,
        showGrid,
        comparison: encoding ? comparison : '',
        split
      })
    );
  }
  function captureMapImage() {
    setMenu(null);
    try {
      const image = map.current?.capture();
      if (!image) throw new Error('The map image is unavailable. Try again after the map renders.');
      setError('');
      return image;
    } catch (problem) {
      setError(toError(problem).message);
      return undefined;
    }
  }
  function report() {
    if (!current) return;
    const image = captureMapImage();
    if (!image) return;
    showTool({
      name: 'Map report',
      snapshot: {
        layer: current,
        layers,
        rows,
        image,
        credit: basemap === 'None' ? undefined : context?.credit,
        comparison: compared
          ? {
              field: comparedField,
              encoding: compared,
              method: previousComparison?.method ?? method,
              split
            }
          : undefined
      }
    });
  }
  function exportLayer(format: 'geojson' | 'csv', full = false) {
    if (!current) return;
    saveDocument(
      current.name + '.' + format,
      () =>
        exportWorkspaceFeatures(
          full ? current.features : rows.map(row => current.features[row]),
          format,
          'spreadsheet-safe'
        ),
      format === 'csv' ? 'text/csv' : 'application/geo+json'
    );
  }
  function toggleMenu(next: Menu) {
    setMenu(menu === next ? null : next);
  }
  function inspect(row: number | null) {
    setSelected(row);
    if (row !== null) {
      setRight(true);
      if (compact) setLeft(false);
    }
  }
  const changeSide = (side: 'left' | 'right') => {
    if (compact || side === 'right') setLab(undefined);
    if (side === 'left') {
      setLeft(!left);
      if (compact) setChatOpen(false);
      if (compact) setRight(false);
    } else {
      setRight(Boolean(lab) || chatOpen || !right);
      setChatOpen(false);
      if (compact) setLeft(false);
    }
  };
  const openBottom = (next: 'time' | 'table') => {
    setBottom(bottom === next ? null : next);
    setHover(null);
  };
  function changeStyle(style: MapStyle) {
    if (!current) return;
    setError('');
    setDismissedStyleError(undefined);
    workspace.setLayerStyle(active, style);
  }
  function chooseField(field: string) {
    if (!current) return;
    changeStyle({...current.style, field});
    setPanel('Style');
    closeTool();
    if (compact) {
      setLeft(false);
      setRight(false);
    }
  }
  function showAnalysis(operation?: MapOperation['type']) {
    setPanel('Analyze');
    setLeft(true);
    if (compact) setRight(false);
    if (operation) setLaunch(previous => ({operation, revision: (previous?.revision ?? 0) + 1}));
  }
  function mapCommands(): MapCommand[] {
    const commands: MapCommand[] = [
      {
        label: 'Open local files',
        group: 'Data',
        keywords: 'upload csv geojson tsv project import',
        action: () => input.current?.click()
      },
      {
        label: 'Choose basemap',
        group: 'Map',
        keywords: 'labels dark light graticule',
        action: () => setMenu('base')
      }
    ];
    if (current)
      commands.push(
        {
          label: 'Analyze layer',
          group: 'Analysis',
          keywords: 'tools',
          action: () => showAnalysis()
        },
        {
          label: 'Map recipes',
          group: 'Analysis',
          keywords: 'workflow steps run',
          action: () => showTool({name: 'Map recipes'})
        },
        {
          label: 'Data profile',
          group: 'Analysis',
          keywords: 'summary distribution missing categories',
          action: () => showTool({name: 'Data profile'})
        },
        {label: 'Open table', group: 'Data', action: () => setBottom('table')},
        {label: 'Create map report', group: 'Export', keywords: 'download png', action: report},
        {
          label: 'Save project',
          group: 'Export',
          keywords: 'download layers filters camera',
          action: saveProject
        }
      );
    if (filtered)
      commands.push({label: 'Clear filters', group: 'Data', action: workspace.clearFilters});
    if (current) {
      const input = getAnalysisInput(current, rows);
      for (const option of getAnalysisOptions(current, layers, input)) {
        commands.push({
          label: option.label,
          group: 'Analyze',
          reason: option.reason,
          keywords: option.keywords,
          action: () => showAnalysis(option.type)
        });
      }
    }
    for (const layer of layers)
      commands.push({
        label: layer.name,
        group: 'Layer',
        action: () => {
          activate(layer.id);
          reveal(layer);
        }
      });
    for (const column of current?.columns ?? []) {
      if (column.key)
        commands.push({
          label: column.key,
          group: 'Color by',
          action: () => chooseField(column.key)
        });
    }
    for (const sample of samples)
      commands.push({
        label: sample.name,
        group: 'Add sample',
        action: () => openSample(sample)
      });
    commands.push(
      {label: 'Processing toolbox', group: 'Analysis', action: () => showLab()},
      {label: 'Analysis chat', group: 'Analysis', keywords: 'assistant OpenAI', action: showChat},
      {
        label: 'Model builder',
        group: 'Analysis',
        keywords: 'workflow branches',
        action: () => showLab({tab: 'Model builder'})
      },
      {label: 'SQL workspace', group: 'Analysis', action: () => showLab({tab: 'SQL'})},
      {label: 'Processing history', group: 'Analysis', action: () => showLab({tab: 'History'})},
      {label: 'Discover workflows', group: 'Analysis', action: () => showLab({tab: 'Discover'})}
    );
    if (processingInput) {
      const inline = new Set<string>(
        getAnalysisOptions(
          processingInput.layer,
          layers,
          getAnalysisInput(processingInput.layer, rows)
        ).map(item => item.type)
      );
      for (const operation of processingTools) {
        if (inline.has(operation.id)) continue;
        commands.push({
          label: operation.name,
          group: operation.group,
          keywords: [operation.id, operation.question, ...(operation.contributors ?? [])].join(' '),
          reason: getToolIssue(operation, processingInput),
          action: () => showLab({toolId: operation.id})
        });
      }
    }
    for (const sample of PRACTICE_LAYERS)
      commands.push({
        label: sample.name,
        group: 'Add sample',
        action: () => practice(sample.datasets)
      });
    return commands;
  }
  const secondaryActions = (
    <>
      <button
        type="button"
        aria-label="Analysis chat"
        className="atlas-chat-button"
        title="Analysis chat"
        aria-pressed={chatOpen && !lab}
        onClick={() => (chatOpen && !lab ? setChatOpen(false) : showChat())}
      >
        <MapIcon name="chat" />
        <span>Chat</span>
      </button>
      <button
        type="button"
        className="atlas-model"
        title="Model builder"
        aria-label="Model builder"
        onClick={() => showLab({tab: 'Model builder'})}
      >
        <MapIcon name="line" />
        <span>Model builder</span>
      </button>
      {actions}
      <button
        type="button"
        title="Undo layer change"
        aria-label="Undo layer change"
        disabled={!workspace.canUndo}
        onClick={() => {
          pendingFit.current = true;
          workspace.undo();
        }}
      >
        <MapIcon name="undo" />
        {narrow && <span>Undo layer change</span>}
      </button>
      <button
        type="button"
        title="Redo layer change"
        aria-label="Redo layer change"
        disabled={!workspace.canRedo}
        onClick={() => {
          pendingFit.current = true;
          workspace.redo();
        }}
      >
        <MapIcon name="redo" />
        {narrow && <span>Redo layer change</span>}
      </button>
      <span className="gis-spacer" />
      <button
        className="gis-quick"
        type="button"
        aria-label="Quick find"
        title="Find tools, layers and features (⌘/Ctrl K)"
        disabled={busy}
        onClick={() => showTool({name: 'Quick find'})}
      >
        <MapIcon name="search" />
        <span>Quick find</span>
        <kbd>⌘ / Ctrl K</kbd>
      </button>
      <span className="gis-spacer" />
      <button
        type="button"
        title="Basemap"
        aria-label="Basemap"
        aria-expanded={menu === 'base'}
        onClick={() => toggleMenu('base')}
      >
        <MapIcon name="globe" />
        <span>Basemap</span>
      </button>
      <button
        type="button"
        title="Compare fields"
        aria-label="Compare fields"
        disabled={!current?.visible || !current.style.field || !alternatives.length}
        aria-pressed={Boolean(compared)}
        onClick={() => {
          setError('');
          setComparison(comparison ? '' : alternatives[0].key);
          setSplit(0.5);
        }}
      >
        <MapIcon name="compare" />
        <span>Compare</span>
      </button>
    </>
  );
  return (
    <div
      className="gis-shell"
      ref={shell}
      data-left={left}
      data-right={right || chatOpen || Boolean(lab)}
      onKeyDown={event => {
        if (
          !tool &&
          !lab &&
          !busy &&
          (event.ctrlKey || event.metaKey) &&
          event.key.toLowerCase() === 'k'
        ) {
          event.preventDefault();
          showTool({name: 'Quick find'});
        }
      }}
      onDragOver={event => event.preventDefault()}
      onDrop={event => {
        event.preventDefault();
        read(Array.from(event.dataTransfer.files));
      }}
    >
      <div className="gis-bar" ref={bar} role="group" aria-label="Workspace tools">
        {brand}
        <button
          type="button"
          title="Layers and style"
          aria-label="Layers and style"
          aria-pressed={left}
          onClick={() => changeSide('left')}
        >
          <MapIcon name="layers" />
        </button>
        <button
          type="button"
          className="gis-primary"
          aria-expanded={menu === 'data'}
          onClick={() => toggleMenu('data')}
          disabled={busy}
        >
          <MapIcon name="plus" />
          Add data
        </button>
        <button
          type="button"
          className="atlas-tools"
          title="Processing toolbox"
          aria-label="Processing toolbox"
          aria-pressed={Boolean(lab)}
          onClick={() => (lab ? setLab(undefined) : showLab())}
        >
          <MapIcon name="tools" />
          <span>Toolbox</span>
        </button>
        <input
          type="file"
          hidden
          ref={input}
          multiple
          accept=".geojson,.json,.csv,.tsv,.txt,.lumamap,.lumaproject,.geoarrow,.geojsonl,.ndjson,.jsonl,.tif,.tiff,.geotif,.geotiff,.parquet,.geoparquet,.arrow,.feather,.ipc,.xyz,.las,.laz,.ply,.pcd,.wkt"
          aria-label="Open map data"
          onChange={event => {
            read(Array.from(event.target.files ?? []));
            event.target.value = '';
          }}
        />
        {narrow ? <span className="gis-spacer" /> : secondaryActions}
        <button
          type="button"
          title="Export"
          aria-label="Export"
          aria-expanded={menu === 'export'}
          onClick={() => toggleMenu('export')}
        >
          <MapIcon name="export" />
          <span>Export</span>
        </button>
        <button
          type="button"
          aria-label="Analysis inspector"
          title="Analysis inspector"
          aria-pressed={right && !chatOpen && !lab}
          onClick={() => changeSide('right')}
        >
          <MapIcon name="chart" />
        </button>
        {narrow && (
          <>
            <button
              type="button"
              aria-label="More tools"
              title="More tools"
              aria-expanded={menu === 'more'}
              onClick={() => toggleMenu('more')}
            >
              <MapIcon name="more" size={22} />
            </button>
            {menu === 'more' && (
              <div
                className="gis-menu atlas-more"
                onClick={event => {
                  if (event.target instanceof Element && event.target.closest('button'))
                    setMenu(previous => (previous === 'more' ? null : previous));
                }}
              >
                {secondaryActions}
              </div>
            )}
          </>
        )}
        {menu === 'data' && (
          <div className="gis-menu gis-add">
            <button type="button" onClick={() => input.current?.click()}>
              <strong>Open local files</strong>
              <small>
                GeoJSON, CSV, WKT, Arrow, GeoParquet, GeoTIFF, point clouds or a Luma project
              </small>
            </button>
            {samples.length > 0 && <strong>Sample datasets</strong>}
            {samples.map(sample => (
              <button type="button" key={sample.name} onClick={() => openSample(sample)}>
                <b>{sample.name}</b>
                <small>{sample.description}</small>
              </button>
            ))}
            <strong>Analysis samples</strong>
            {PRACTICE_LAYERS.map(sample => (
              <button type="button" key={sample.name} onClick={() => practice(sample.datasets)}>
                <b>{sample.name}</b>
                <small>{sample.description}</small>
              </button>
            ))}
          </div>
        )}
        {menu === 'base' && (
          <div className="gis-menu gis-base">
            <strong>Basemap</strong>
            {(['Light', 'Dark', 'Paper', 'None'] as const).map(name => (
              <button
                type="button"
                aria-pressed={basemap === name}
                key={name}
                onClick={() => setBasemap(name)}
              >
                {name}
              </button>
            ))}
            <label>
              <input
                type="checkbox"
                checked={showLabels}
                disabled={basemap === 'None'}
                onChange={() => setLabels(!showLabels)}
              />{' '}
              Place labels
            </label>
            <label>
              <input type="checkbox" checked={showGrid} onChange={() => setGrid(!showGrid)} />{' '}
              Graticule
            </label>
          </div>
        )}
        {menu === 'export' && (
          <div className="gis-menu gis-export">
            <strong>All layers · includes unfiltered data</strong>
            <button
              type="button"
              aria-label="Save project"
              disabled={!current}
              onClick={saveProject}
            >
              <b>Save project</b>
              <small>Layers, filters, view, model and run settings · .lumaproject</small>
            </button>
            <button
              type="button"
              disabled={!layers.length}
              onClick={() => saveDocument('Layers.lumamap', () => saveLayers(layers))}
            >
              Save layers and styles
            </button>
            <strong>Current view</strong>
            <button type="button" disabled={!current} onClick={report}>
              Create map report
            </button>
            <button
              type="button"
              onClick={() => {
                const image = captureMapImage();
                if (image) download('Map.png', image, 'image/png');
              }}
            >
              Map image · PNG
            </button>
            <strong>
              {current?.name} · {rows.length.toLocaleString()} {filtered ? 'matching' : ''} features
            </strong>
            <button type="button" disabled={!rows.length} onClick={() => exportLayer('geojson')}>
              Geometry · GeoJSON
            </button>
            <button type="button" disabled={!rows.length} onClick={() => exportLayer('csv')}>
              Attributes and centers · CSV
            </button>
            {filtered && current && (
              <>
                <strong>Full layer · {current.count.toLocaleString()} features</strong>
                <button type="button" onClick={() => exportLayer('geojson', true)}>
                  All geometry · GeoJSON
                </button>
                <button type="button" onClick={() => exportLayer('csv', true)}>
                  All attributes and centers · CSV
                </button>
              </>
            )}
          </div>
        )}
      </div>
      {tool && (
        <Studio
          key={tool.name}
          title={tool.name}
          width={
            {
              'Import data': 760,
              'Quick find': 560,
              'Map recipes': 850,
              'Data profile': 960,
              'Map report': 940
            }[tool.name]
          }
          onClose={closeTool}
        >
          {tool.name === 'Import data' && (
            <ImportStudio
              files={tool.files}
              context={context}
              onClose={closeTool}
              onImport={datasets => {
                const added = workspace.addLayers(datasets);
                reveal(added[0]);
                setPanel('Style');
                if (!compact) setLeft(true);
                closeTool();
              }}
            />
          )}
          {tool.name === 'Quick find' && (
            <QuickFind
              commands={mapCommands()}
              layer={current}
              rows={rows}
              onClose={closeTool}
              onLocate={row => {
                if (current) {
                  inspect(row);
                  map.current?.fit(fitFeature(current, row));
                }
              }}
            />
          )}
          {tool.name === 'Map report' && <MapReport {...tool.snapshot} onClose={closeTool} />}
          {tool.name === 'Data profile' && current && (
            <DataProfile
              key={active}
              layer={current}
              rows={rows}
              onClose={closeTool}
              onStyle={chooseField}
              onFilter={(indices, label) => {
                updateFilter({focus: {label, indices: new Set(indices)}});
                closeTool();
              }}
            />
          )}
          {tool.name === 'Map recipes' && current && (
            <RecipeStudio
              mapOnRun
              key={active}
              layer={current}
              rows={rows}
              onClose={closeTool}
              onPublish={dataset => {
                add(dataset, true);
                closeTool();
              }}
            />
          )}
        </Studio>
      )}
      <div className="gis-body">
        {left && (
          <div className="gis-panel gis-left" ref={layersPanel}>
            <section className="gis-block">
              <div className="gis-line">
                <h2>Layers</h2>
                <small>{layers.length}</small>
                <button
                  className="gis-action"
                  type="button"
                  aria-label="Close layers"
                  onClick={() => setLeft(false)}
                >
                  <MapIcon name="close" />
                </button>
              </div>
              <LayerManager
                layers={layers}
                active={active}
                onSelect={id => {
                  const layer = layers.find(item => item.id === id);
                  if (layer && !layer.visible) focusLayer(layer);
                  else activate(id);
                }}
                onFit={id => {
                  activate(id);
                  reveal(layers.find(layer => layer.id === id)!);
                }}
                onToggle={workspace.toggleLayer}
                onRemove={workspace.removeLayer}
                onMove={workspace.moveLayer}
              />
              {!current && (
                <button className="gis-primary" type="button" onClick={() => setMenu('data')}>
                  Add a layer
                </button>
              )}
            </section>
            {current && (
              <>
                <section className="gis-block">
                  <div className="gis-switch">
                    {(['Style', 'Analyze'] as const).map(name => (
                      <button
                        type="button"
                        key={name}
                        aria-pressed={panel === name}
                        onClick={() => setPanel(name)}
                      >
                        <MapIcon name={name === 'Style' ? 'style' : 'tools'} />
                        {name}
                      </button>
                    ))}
                  </div>
                  {panel === 'Style' ? (
                    <StyleEditor
                      style={current.style}
                      onChange={changeStyle}
                      fields={current.columns.map(column => column.key)}
                      kind={current.kind}
                    />
                  ) : (
                    <>
                      {!rows.length && (
                        <div className="gis-form">
                          <strong role="status">
                            No features match the filters on {current.name}.
                          </strong>
                          <button
                            className="gis-primary"
                            type="button"
                            onClick={workspace.clearFilters}
                          >
                            Use all {current.count.toLocaleString()} features
                          </button>
                        </div>
                      )}
                      <div hidden={!rows.length}>
                        <SpatialTools
                          key={current.id + '-' + (launch?.revision ?? 0)}
                          initialOperation={launch?.operation}
                          layer={current}
                          layers={layers}
                          rows={rows}
                          onAdd={dataset => add(dataset, true)}
                          onError={setError}
                        />
                        {renderAnalysis?.(current, rows, dataset => add(dataset, true))}
                      </div>
                      <button
                        className="gis-recipe-link"
                        type="button"
                        aria-label="Build a recipe"
                        onClick={() => showTool({name: 'Map recipes'})}
                      >
                        <span>
                          Build a recipe<small>Chain and repeat analysis steps</small>
                        </span>
                        <span aria-hidden="true">→</span>
                      </button>
                    </>
                  )}
                </section>
                {(current.summary || current.table) && (
                  <section className="gis-block">
                    {resultEngine && (
                      <small className="gis-result-engine">Engine · {resultEngine}</small>
                    )}
                    <button
                      className="gis-action"
                      type="button"
                      onClick={() => showLab({tab: 'Layer summary'})}
                    >
                      <MapIcon name="chart" /> View analysis summary
                    </button>
                  </section>
                )}
                <section className="gis-block atlas-suggest">
                  <div className="gis-line">
                    <h3>Suggested tools</h3>
                    <button className="gis-action" type="button" onClick={() => showLab()}>
                      All {processingTools.length} →
                    </button>
                  </div>
                  {suggestions.map(item => (
                    <button
                      key={item.id}
                      type="button"
                      title={item.question}
                      onClick={() => showLab({toolId: item.id})}
                    >
                      <MapIcon name={groupMark(item.group)} />
                      <span>{item.name}</span>
                      <MapIcon name="forward" size={15} />
                    </button>
                  ))}
                  <button type="button" onClick={() => showLab({tab: 'Discover'})}>
                    <MapIcon name="grid" />
                    <span>Browse by question</span>
                    <MapIcon name="forward" size={15} />
                  </button>
                </section>
                <section className="gis-block gis-source">
                  <details>
                    <summary>Layer settings</summary>
                    <form
                      key={JSON.stringify([active, current.name])}
                      className="gis-form"
                      onSubmit={event => {
                        event.preventDefault();
                        workspace.renameLayer(
                          active,
                          String(new FormData(event.currentTarget).get('name'))
                        );
                      }}
                    >
                      <label>
                        Layer name
                        <input name="name" required pattern=".*\S.*" defaultValue={current.name} />
                      </label>
                      <div className="gis-line">
                        <button className="gis-action" type="submit">
                          Rename
                        </button>
                        <button
                          type="button"
                          className="gis-action"
                          onClick={() => add({...current, name: current.name + ' copy'})}
                        >
                          Duplicate layer
                        </button>
                      </div>
                    </form>
                  </details>
                  <small>{current.source ?? 'Local layer'}</small>
                  {onExplore && (
                    <button
                      type="button"
                      className="gis-action"
                      onClick={() => onExplore(getInputKind(current, rows))}
                    >
                      Explore related contributors →
                    </button>
                  )}
                </section>
              </>
            )}
          </div>
        )}
        <div className="gis-stage">
          <MapStage
            ref={map}
            initialBounds={current?.bounds ?? WORLD}
            context={context}
            active={active}
            layers={overlays}
            labels={labels}
            selected={selected}
            highlighted={highlighted}
            onSelect={inspect}
            onDraw={workspace.drawFeature}
            onFilter={indices => {
              updateFilter({spatial: new Set(indices)});
              setSelected(null);
            }}
            basemap={basemap}
            showLabels={showLabels}
            showGrid={showGrid}
            split={compared ? split : undefined}
            onSplit={setSplit}
          >
            {comparison && primaryField && current && (
              <div className="gis-compare">
                <span>{current.style.field}</span>
                <select
                  aria-label="Compare with field"
                  value={comparedField}
                  onChange={event => {
                    setError('');
                    setComparison(event.target.value);
                  }}
                >
                  {!compared && (
                    <option value="" disabled>
                      Choose a field
                    </option>
                  )}
                  {alternatives.map(column => (
                    <option key={column.key}>{column.key}</option>
                  ))}
                </select>
              </div>
            )}
            {current && !current.visible && (
              <button
                className="gis-notice"
                type="button"
                onClick={() => workspace.toggleLayer(active)}
              >
                Show {current.name}
              </button>
            )}
            {current && current.visible && current.style.field && (
              <div className="gis-key">
                <b>{current.style.field}</b>
                <div>
                  {current.encoding.classes.map(({color, label}, index) => (
                    <button
                      type="button"
                      key={index}
                      aria-label={'Filter ' + label}
                      title={label}
                      style={{background: color}}
                      aria-pressed={index === filters.category}
                      onClick={() =>
                        updateFilter({category: filters.category === index ? null : index})
                      }
                    />
                  ))}
                </div>
                <div>
                  <span>{current.encoding.classes[0]?.label.split(' – ')[0]}</span>
                  <span>
                    {current.encoding.classes
                      .filter(item => item.label !== 'No data')
                      .at(-1)
                      ?.label.split(' – ')
                      .at(-1)
                      ?.replace('<', '')}
                  </span>
                </div>
              </div>
            )}
            {compared && (
              <div className="gis-key gis-secondary">
                <b>{comparedField}</b>
                <div>
                  {compared.classes.map(({color, label}, index) => (
                    <span key={index} title={label} style={{background: color}} />
                  ))}
                </div>
                <div>
                  <span>{compared.classes[0]?.label.split(' – ')[0]}</span>
                  <span>
                    {compared.classes
                      .filter(item => item.label !== 'No data')
                      .at(-1)
                      ?.label.split(' – ')
                      .at(-1)
                      ?.replace('<', '')}
                  </span>
                </div>
              </div>
            )}
            {notice && (
              <div className="gis-notice" role="alert">
                {notice}
                {(error || styleError) && (
                  <button
                    type="button"
                    className="gis-action"
                    aria-label="Dismiss error"
                    onClick={() => {
                      if (error) setError('');
                      else setDismissedStyleError(styleError);
                    }}
                  >
                    <MapIcon name="close" />
                  </button>
                )}
              </div>
            )}
            {busy && (
              <span className="gis-notice" role="status">
                Loading data…
              </span>
            )}
          </MapStage>
          {current && (
            <div className="gis-dock">
              <button
                type="button"
                aria-pressed={bottom === 'table'}
                onClick={() => openBottom('table')}
              >
                <MapIcon name="grid" />
                Table
              </button>
              <button type="button" onClick={() => showTool({name: 'Data profile'})}>
                <MapIcon name="chart" /> Profile
              </button>
              <button type="button" onClick={() => showTool({name: 'Map recipes'})}>
                <MapIcon name="layers" /> Recipes
              </button>
              {time && (
                <button
                  type="button"
                  aria-pressed={bottom === 'time'}
                  onClick={() => openBottom('time')}
                >
                  <MapIcon name="time" />
                  Timeline
                </button>
              )}
              <button
                type="button"
                title="Processing history"
                aria-label="Processing history"
                onClick={() => showLab({tab: 'History'})}
              >
                <MapIcon name="undo" />
                History
              </button>
              <span className="gis-spacer" />
              <span className="gis-tally" role="status">
                {rows.length.toLocaleString()}
                {filtered ? ' / ' + current.count.toLocaleString() : ''} <span>features</span>
              </span>
              {filtered && (
                <button type="button" onClick={workspace.clearFilters}>
                  Clear filters
                </button>
              )}
            </div>
          )}
          {current && bottom === 'table' && (
            <FeatureTable
              key={current.id}
              layer={current}
              rows={rows}
              selected={selected}
              onSelect={inspect}
              onHover={hoverRow}
            />
          )}
          {bottom === 'time' && current && time && (
            <div className="gis-time">
              <select
                aria-label="Timeline field"
                value={time.key}
                onChange={event => updateFilter({timeField: event.target.value, time: null})}
              >
                {times.map(item => (
                  <option key={item.key}>{item.key}</option>
                ))}
              </select>
              <TimeBrush
                key={`${projectGeneration}:${current.id}:${time.key}`}
                values={time.values}
                dates={Boolean(dateColumns?.includes(time))}
                range={timeRange}
                exact={timeExact}
                onChange={(range, exact) =>
                  workspace.brushFilters({time: range, timeField: time.key, timeExact: exact})
                }
              />
            </div>
          )}
        </div>
        {lab && (
          <ProcessingLabBoundary
            key={`${projectGeneration}:${lab.revision}`}
            onClose={() => setLab(undefined)}
          >
            <React.Suspense
              fallback={
                <div role="status" className="gis-notice">
                  Opening analysis…
                </div>
              }
            >
              <ProcessingLab
                workspace={workspace}
                initial={lab.settings}
                chat={chat}
                onDock={showChat}
                context={context}
                onClose={() => setLab(undefined)}
                onPublish={publish}
                onFocusLayer={focusLayer}
                busy={busy || Boolean(tool)}
                bridge={catalogBridge}
                onImport={() => {
                  setLab(undefined);
                  setMenu('data');
                }}
              />
            </React.Suspense>
          </ProcessingLabBoundary>
        )}
        {chatOpen && !lab && (
          <aside className="gis-panel gis-right atlas-chat-panel">
            <DockedAssistant
              busy={busy || Boolean(tool)}
              input={processingInput}
              workspace={workspace}
              onPublish={publish}
              onFocusLayer={focusLayer}
              chat={chat}
              onClose={() => setChatOpen(false)}
              onPrepare={(draft, source) =>
                showLab({
                  toolId: draft.tool.id,
                  values: draft.values,
                  browserLayerId: source?.layer.id
                })
              }
            />
          </aside>
        )}
        {right && !chatOpen && !lab && (
          <div className="gis-panel gis-right">
            <section className="gis-block">
              <div className="gis-line">
                <h2>Inspector</h2>
                <button
                  type="button"
                  className="gis-action"
                  aria-label="Close inspector"
                  onClick={() => setRight(false)}
                >
                  <MapIcon name="close" />
                </button>
              </div>
              {current ? (
                <div className="gis-search">
                  <MapIcon name="search" />
                  <input
                    type="search"
                    aria-label="Filter features"
                    placeholder="Filter features by attribute"
                    value={filters.query}
                    onChange={event => updateFilter({query: event.target.value})}
                  />
                  <button
                    type="button"
                    className="gis-action"
                    title="Zoom to filtered features"
                    aria-label="Zoom to filtered features"
                    disabled={!rows.length}
                    onClick={() => {
                      map.current?.fit(getFeatureBounds(rows.map(row => current.features[row])));
                      if (compact) setRight(false);
                    }}
                  >
                    <MapIcon name="fit" />
                  </button>
                </div>
              ) : (
                <small>Add data to inspect features.</small>
              )}
              {current && current.keys.length > 0 && (
                <AttributeFilter
                  key={active}
                  layer={current}
                  query={filters.attributes ?? null}
                  onChange={attributes => updateFilter({attributes})}
                />
              )}
              {current &&
                (filters.focus ||
                  filters.spatial ||
                  filters.range ||
                  filters.time ||
                  filters.category !== null) && (
                  <div className="gis-filter-list" aria-label="Active filters" role="group">
                    {filters.focus && (
                      <button
                        type="button"
                        aria-label="Clear result filter"
                        title={filters.focus.label + ' · Snapshot of matching rows'}
                        onClick={() => updateFilter({focus: null})}
                      >
                        <span>{filters.focus.label}</span> ×
                      </button>
                    )}
                    {filters.spatial && (
                      <button
                        type="button"
                        aria-label="Clear spatial filter"
                        onClick={() => updateFilter({spatial: null})}
                      >
                        Map selection ×
                      </button>
                    )}
                    {filters.range && (
                      <button
                        type="button"
                        aria-label="Clear range filter"
                        onClick={() => updateFilter({range: null})}
                      >
                        <span>
                          Range · {filters.range.map(value => value.toLocaleString()).join(' – ')}
                        </span>{' '}
                        ×
                      </button>
                    )}
                    {filters.category !== null && (
                      <button
                        type="button"
                        aria-label="Clear class filter"
                        onClick={() => updateFilter({category: null})}
                      >
                        <span>Class · {current.encoding.classes[filters.category]?.label}</span> ×
                      </button>
                    )}
                    {filters.time && (
                      <button
                        type="button"
                        aria-label="Clear time filter"
                        onClick={() => updateFilter({time: null})}
                      >
                        {filters.timeField} ×
                      </button>
                    )}
                  </div>
                )}
            </section>
            {current && (
              <>
                {selected !== null && (
                  <FeatureInspector
                    layer={current}
                    row={selected}
                    onClose={() => setSelected(null)}
                    onLocate={() => {
                      map.current?.fit(fitFeature(current, selected));
                      if (compact) setRight(false);
                    }}
                  />
                )}
                {renderResults?.(workspace)}
                {current.columns.length > 0 && (
                  <section className="gis-block">
                    <LinkedInspector
                      key={current.id}
                      columns={current.columns}
                      rows={rows}
                      rowsWithoutRange={referenceRows ?? rows}
                      field={current.style.field || current.columns[0].key}
                      colors={current.encoding.colors}
                      breaks={current.encoding.breaks}
                      breaksAreComputed
                      range={filters.range}
                      onRangeChange={range => workspace.brushFilters({range})}
                      selected={selected}
                      onSelect={setSelected}
                      onHover={hoverRow}
                      labels={current.labels}
                      spatialWeights={current.spatialWeights}
                    />
                  </section>
                )}
                <section className="gis-block gis-classes">
                  <h3>Legend</h3>
                  <ClassLegend
                    label="Filter features by class"
                    classes={current.encoding.classes}
                    selected={filters.category}
                    onSelect={category => updateFilter({category})}
                  />
                </section>
              </>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
