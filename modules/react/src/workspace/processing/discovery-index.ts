// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  GPU_ANALYSIS_WORKFLOW_TEMPLATES,
  getGPUAnalysisOperatorQuestions,
  getGPUAnalysisQuestion,
  queryGPUAnalysisOperators,
  resolveGPUAnalysisOperatorKinds,
  searchGPUAnalysisTasks,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisQuestion
} from '@luma-contributors/analysis/catalog';

import type {ProcessingTool} from './types';

// Each reference is a starting point for inspecting the method. A map implementation
// declares its own links on ProcessingTool and may have different options or outputs.
const REFERENCE_EXPORTS: Record<string, string> = {
  'density-surface': 'GPUKernelDensity',
  'hot-spot-map': 'addHotSpotAnalysisRecipe',
  'clusters-and-footprints': 'addClusterAndOutlineRecipe',
  'emerging-hot-spots': 'addSpaceTimeHotSpotsRecipe',
  'period-comparison': 'addPeriodComparisonRecipe',
  'idw-surface': 'GPUInverseDistanceWeighting',
  'kriging-with-diagnostics': 'addInterpolationDiagnosticsRecipe',
  'count-by-area': 'addPointsInPolygonsChoroplethRecipe',
  'distribution-by-zone': 'addZonalDistributionRecipe',
  'straight-line-catchments': 'addStraightLineCatchmentsRecipe',
  'cluster-and-outlier-map': 'GPULocalMoran',
  'rate-cluster-map': 'addRateClusterMapRecipe',
  'excess-risk': 'addExcessRiskRecipe',
  'regression-with-diagnostics': 'addSpatialRegressionRecipe',
  'contiguity-correlogram': 'addContiguityOrderCorrelogramRecipe',
  'change-of-support': 'addChangeOfSupportRecipe',
  'dasymetric-redistribution': 'addDasymetricRedistributionRecipe',
  'drainage-network': 'addDrainageNetworkRecipe',
  'surface-preparation': 'addSurfacePreparationRecipe',
  'zonal-exposure': 'addExposureByZoneRecipe',
  'regional-raster-change': 'addRegionalRasterChangeRecipe',
  'landscape-metrics': 'addLandscapeMetricsRecipe',
  'drive-time-catchments': 'GPUNetworkAccessibility',
  'network-disruption': 'addNetworkDisruptionRecipe',
  'fleet-dwell': 'addFleetDwellRecipe',
  'track-quality': 'addTrackQualityRecipe',
  'cell-flow-topology': 'addCellFlowTopologyRecipe',
  'drive-time-bands': 'addDriveTimeCatchmentRecipe'
};

function getKey(identity: GPUAnalysisOperatorIdentity) {
  return identity.package + ':' + identity.exportName;
}

function normalize(text: string) {
  return text.toLowerCase().replace(/[^a-z0-9]/g, '');
}

function getSearchText(terms: readonly (string | undefined)[]) {
  return terms.map(term => normalize(term ?? '')).join(' ');
}

const OPERATORS = queryGPUAnalysisOperators({includeHelpers: true});
const AMBIGUOUS = new Set<string>();
const NAMES = new Set<string>();
for (const operator of OPERATORS) {
  if (NAMES.has(operator.exportName)) AMBIGUOUS.add(operator.exportName);
  NAMES.add(operator.exportName);
}

export function indexDiscovery(tools: readonly ProcessingTool[]) {
  const methods = OPERATORS.map(operator => {
    const {exportName, forms} = operator;
    const id = getKey(operator);
    const questions = operator.role === 'helper' ? [] : getGPUAnalysisOperatorQuestions(operator);
    const kinds = resolveGPUAnalysisOperatorKinds(operator);
    const related = tools.filter(
      tool =>
        tool.contributors?.includes(id) ||
        (!AMBIGUOUS.has(exportName) &&
          (tool.contributors?.includes(exportName) ||
            tool.templates?.some(template => REFERENCE_EXPORTS[template] === exportName)))
    );
    return {
      id,
      operator,
      questions,
      kinds,
      tools: related,
      name: normalize(exportName),
      search: getSearchText([
        id,
        exportName,
        operator.package,
        operator.summary,
        operator.primaryCapability,
        ...operator.tags,
        ...kinds.inputs,
        ...kinds.outputs,
        forms?.cpu?.exportName,
        forms?.gpu?.exportName,
        ...[...(forms?.arrays ?? []), ...(forms?.variants ?? [])].map(form => form.exportName),
        ...questions.map(question => getGPUAnalysisQuestion(question).label),
        ...related.flatMap(tool => [tool.name, tool.question, ...(tool.templates ?? [])])
      ])
    };
  });
  methods.sort((first, second) => first.name.localeCompare(second.name));
  const guides = GPU_ANALYSIS_WORKFLOW_TEMPLATES.map(template => {
    const reference = REFERENCE_EXPORTS[template.id];
    const method = methods.find(
      item => item.operator.exportName === reference && !AMBIGUOUS.has(reference)
    );
    const related = tools.filter(tool => tool.templates?.includes(template.id));
    return {
      id: template.id,
      template,
      method,
      tools: related,
      name: normalize(template.name),
      search: getSearchText([
        template.id,
        template.title,
        template.name,
        template.method,
        reference,
        getGPUAnalysisQuestion(template.question).label,
        ...template.slots.flatMap(slot => [
          slot.kind,
          slot.label,
          ...slot.fields.map(field => field.label)
        ]),
        ...related.flatMap(tool => [tool.name, tool.question])
      ])
    };
  });
  return {guides, methods};
}

type DiscoveryIndex = ReturnType<typeof indexDiscovery>;
export type DiscoveryGuide = DiscoveryIndex['guides'][number];
export type DiscoveryMethod = DiscoveryIndex['methods'][number];
export type DiscoveryEntry = DiscoveryGuide | DiscoveryMethod;
export type DiscoveryAccess = 'map' | 'input' | 'host';
export type DiscoveryFilters = {
  query: string;
  question: GPUAnalysisQuestion | '';
  access: DiscoveryAccess | 'example' | '';
  packageName: string;
};

export function describeAccess(
  entry: DiscoveryEntry,
  issues: ReadonlyMap<string, string | undefined>
): DiscoveryAccess {
  if (!entry.tools.length) return 'host';
  return entry.tools.some(tool => issues.has(tool.id) && !issues.get(tool.id)) ? 'map' : 'input';
}

export function findDiscovery(
  index: DiscoveryIndex,
  filters: DiscoveryFilters,
  issues: ReadonlyMap<string, string | undefined>,
  examples: ReadonlySet<string>
) {
  const words = filters.query.trim().split(/\s+/).map(normalize).filter(Boolean);
  const exact = words.join('');
  const tasks = new Map(
    searchGPUAnalysisTasks(filters.query).flatMap(task =>
      task.owner === 'analysis' ? [[getKey(task.identity), task.score] as const] : []
    )
  );
  function match(entry: DiscoveryEntry) {
    const method = 'method' in entry ? entry.method : entry;
    if (filters.packageName && method?.operator.package !== filters.packageName) return false;
    if (
      filters.question &&
      ('template' in entry
        ? entry.template.question !== filters.question
        : !entry.questions.includes(filters.question))
    )
      return false;
    if (filters.access === 'example') {
      if (!method || !examples.has(method.id)) return false;
    } else if (filters.access && describeAccess(entry, issues) !== filters.access) return false;
    return (method && tasks.has(method.id)) || words.every(word => entry.search.includes(word));
  }
  function priority(entry: DiscoveryEntry) {
    if (exact) {
      if (entry.name === exact) return 0;
      if (tasks.get(entry.id) === 100 || entry.name.replace(/^gpu|^cpu/, '') === exact) return 1;
      if (entry.name.includes(exact)) return 2;
    }
    return {map: 3, input: 4, host: 5}[describeAccess(entry, issues)];
  }
  function compare(first: DiscoveryEntry, second: DiscoveryEntry) {
    return priority(first) - priority(second);
  }
  const methods = index.methods.filter(match).sort(compare);
  return {
    guides: index.guides.filter(match).sort(compare),
    operators: methods.filter(entry => entry.operator.role !== 'helper'),
    helpers: methods.filter(entry => entry.operator.role === 'helper')
  };
}
