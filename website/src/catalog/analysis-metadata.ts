// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

// Adapt the public ontology source entry point, so development and extraction see unbuilt changes.
import {
  GPU_ANALYSIS_WEBSITE_HELPER_KINDS,
  getGPUAnalysisOperatorCatalog,
  getGPUAnalysisOperatorQuestions,
  getGPUAnalysisPortSuccessors,
  getGPUAnalysisWebsiteDataTypes,
  resolveGPUAnalysisOperatorKinds,
  type GPUAnalysisOperator,
  type GPUAnalysisOperatorIdentity,
  type GPUAnalysisInterpretationSpec,
  type GPUAnalysisQuestion,
  type GPUSpatialAnalysisDataKind
} from '../../../modules/analysis/src/gpu-spatial-analysis/ontology/index';
import type {CatalogEntry} from './schema';

export type {GPUAnalysisPortSuccessor} from '../../../modules/analysis/src/gpu-spatial-analysis/ontology/index';

export type CatalogAnalysisMetadata = {
  questions: readonly GPUAnalysisQuestion[];
  dataKinds: {
    input: readonly GPUSpatialAnalysisDataKind[];
    output: readonly GPUSpatialAnalysisDataKind[];
  };
};

/** Website prose uses the shared caution vocabulary; numerical sentences need actual run facts. */
export type CatalogInterpretation = {
  summary: string;
  /** Shared cautions when applicable, or a method limit independent of any particular run. */
  cautions: readonly (GPUAnalysisInterpretationSpec['cautions'][number] | {text: string})[];
};

export function getCatalogOperatorStability(entry: Pick<CatalogEntry, 'symbol' | 'importPath'>) {
  return findCatalogOperator(entry.symbol, entry.importPath)?.stability;
}

function findCatalogOperator(symbol: string, importPath?: string) {
  const matches = getGPUAnalysisOperatorCatalog().filter(
    operator => operator.exportName === symbol && (!importPath || operator.package === importPath)
  );
  if (matches.length > 1)
    throw new Error(`website-catalog ambiguous symbol "${symbol}"; specify importPath`);
  return matches[0];
}

export type CatalogOperationForms = {
  graphOperation?: GPUAnalysisOperatorIdentity;
  cpuTwin: GPUAnalysisOperator['cpuTwin'];
};

/** Share the form projection between inventory extraction and function pages. */
export function projectCatalogOperationForms(operator: GPUAnalysisOperator): CatalogOperationForms {
  const gpu = operator.forms?.gpu;
  return {
    ...(gpu && {graphOperation: {package: gpu.package, exportName: gpu.exportName}}),
    cpuTwin: operator.cpuTwin
  };
}

export function getCatalogOperationForms(
  entry: Pick<CatalogEntry, 'symbol' | 'importPath'>
): CatalogOperationForms | undefined {
  const operator = findCatalogOperator(entry.symbol, entry.importPath);
  return operator && projectCatalogOperationForms(operator);
}

/** Build the import examples for the function page's operation forms section. */
export function getCatalogOperationFormRows(
  entry: Pick<CatalogEntry, 'symbol' | 'importPath'>
): {description: string; code: string}[] {
  const forms = getCatalogOperationForms(entry);
  const rows = [];
  const formatImport = (form: GPUAnalysisOperatorIdentity) =>
    `import {${form.exportName}} from '${form.package}';`;
  if (forms?.graphOperation) {
    rows.push({
      description: 'Also available as a graph operation.',
      code: formatImport(forms.graphOperation)
    });
  }
  if (forms && forms.cpuTwin !== 'none') {
    rows.push({
      description: 'CPU twin and standalone computation.',
      code: [forms.cpuTwin.operation, forms.cpuTwin.compute].map(formatImport).join('\n')
    });
  }
  return rows;
}

/** Resolve the website entry to its qualified ontology identity before querying successors. */
export function getCatalogPortSuccessors(entry: Pick<CatalogEntry, 'symbol' | 'importPath'>) {
  const operator = findCatalogOperator(entry.symbol, entry.importPath);
  return operator?.package === entry.importPath
    ? getGPUAnalysisPortSuccessors(operator)
    : undefined;
}

// These public factories are inventory entries, but not ontology operators. Their kinds
// describe the real helper contract; keeping exceptions explicit makes new omissions fail closed.
export const CATALOG_HELPER_KINDS: Readonly<Record<string, CatalogAnalysisMetadata['dataKinds']>> =
  {
    ...GPU_ANALYSIS_WEBSITE_HELPER_KINDS,
    createNetworkCentralityContinuation: {
      input: ['network', 'attributes', 'parameters'],
      output: ['attributes', 'summary']
    },
    // Borrows the test's prepared values/weights; publishes draws and replay-count diagnostics.
    createLocalPermutationReplay: {
      input: ['attributes', 'spatial-weights', 'parameters'],
      output: ['attributes', 'summary']
    },
    createGPUComputationCaptures: {input: ['parameters'], output: ['summary']},
    createGPUComputationMetrics: {input: ['parameters'], output: ['summary']},
    createGPUComputationRecord: {input: ['parameters'], output: ['summary']},
    GPUCrossfilterMaskBackend: {
      input: ['attributes', 'pairs', 'parameters'],
      output: ['attributes']
    },
    createA5DGGSJSON: {input: ['cells', 'attributes'], output: ['cells', 'attributes']},
    createHealpixDGGSJSON: {input: ['cells', 'attributes'], output: ['cells', 'attributes']},
    createOGCHealpixDGGSJSON: {input: ['cells', 'attributes'], output: ['cells', 'attributes']},
    makeGPURasterBand: {input: ['attributes', 'parameters'], output: ['surface']},
    makeGPURasterMetadata: {input: ['parameters'], output: ['parameters']},
    makePointCloudLocalPositions: {input: ['points'], output: ['points']}
  };

/** No geometry or domain heuristic: every catalog symbol must resolve or be a named helper. */
export function getCatalogAnalysisMetadata(
  symbol: string,
  importPath?: string
): CatalogAnalysisMetadata {
  const operator = findCatalogOperator(symbol, importPath);
  if (operator) {
    const kinds = resolveGPUAnalysisOperatorKinds(operator);
    return {
      questions: getGPUAnalysisOperatorQuestions(operator),
      dataKinds: {input: kinds.inputs, output: kinds.outputs}
    };
  }
  const helper = Object.hasOwn(CATALOG_HELPER_KINDS, symbol)
    ? CATALOG_HELPER_KINDS[symbol]
    : undefined;
  if (helper) return {questions: ['prepare-data'], dataKinds: helper};
  throw new Error(
    `website-catalog symbol "${symbol}" needs shared analysis metadata or an explicit helper contract`
  );
}

const SPLAT_ANALYSIS_PACKAGE = '@luma-contributors/analysis/splat-analysis';

/**
 * Project shared ports to website facets; dimensionality refines points into 3D clouds (lidar
 * returns, and the points a splat operation samples or casts).
 */
export function getCatalogDataTypes(
  entry: Pick<CatalogEntry, 'symbol' | 'dataKinds'> & Partial<Pick<CatalogEntry, 'importPath'>>
): CatalogEntry['dataTypes'] {
  const kinds =
    entry.dataKinds ?? getCatalogAnalysisMetadata(entry.symbol, entry.importPath).dataKinds;
  const operatorPackage = findCatalogOperator(entry.symbol, entry.importPath)?.package;
  // The splat family uses a supplemental splat facet for derived scene products.
  // Voxel-to-mesh uses its own ports.
  const isSplatFamily = operatorPackage === SPLAT_ANALYSIS_PACKAGE;
  const isPointCloud =
    operatorPackage === '@luma-contributors/analysis/pointcloud-analysis' ||
    isSplatFamily ||
    entry.symbol === 'makePointCloudLocalPositions';
  const projectKinds = (ports: readonly GPUSpatialAnalysisDataKind[]) => [
    ...new Set(
      ports.flatMap(kind =>
        kind === 'points' && isPointCloud
          ? ['point-cloud' as const]
          : getGPUAnalysisWebsiteDataTypes(kind)
      )
    )
  ];
  const input = projectKinds(kinds.input);
  return {
    input:
      isSplatFamily &&
      entry.symbol !== 'GPUSplatToMesh' &&
      entry.symbol !== 'GPUMeshWeld' &&
      entry.symbol !== 'GPUMeshExpansion' &&
      !input.includes('splats')
        ? ['splats', ...input]
        : input,
    output: projectKinds(kinds.output)
  };
}

/** Method limits for the named operations. Dynamic cautions require actual run evidence. */
const NAMED_METHOD_CAUTIONS: Readonly<Record<string, readonly string[]>> = {
  GPUHotSpotAnalysis: [
    'Read the neighbourhood and minimum-neighbour settings before comparing scores; apply a multiple-testing correction when testing many locations.'
  ],
  GPULocalMoran: [
    'Neighbour weights set the meaning of local association. Analytic scores and permutation p-values use different reference distributions.'
  ],
  GPUQuantileLISA: [
    'The chosen quantile defines membership. Account for multiple locations when interpreting significance.'
  ],
  addHotSpotAnalysisRecipe: [
    'Cell size and grid rings define the scale. Cells below the minimum-neighbour count have no score.'
  ],
  addSpaceTimeHotSpotsRecipe: [
    'Time slices and neighbourhoods define the trend scale. Repeated local tests need a stated significance and correction policy.'
  ],
  addRateClusterMapRecipe: [
    'Inspect small populations and islands; smoothing changes the rates being compared. Permutation resolution limits attainable significance.'
  ],
  addSpatialRegressionRecipe: [
    'Inspect residual dependence and model diagnostics. Association does not establish causation.'
  ],
  GPUOrdinaryLeastSquares: [
    'Inspect residuals, collinearity and fit diagnostics. Coefficients describe association rather than causation.'
  ],
  GPUGeographicallyWeightedRegression: [
    'Bandwidth and local collinearity affect coefficients; local estimates are not independent tests.'
  ],
  GPUKriging: [
    'Prediction variance is conditional on the supplied variogram; it is not a guarantee of calibrated uncertainty.'
  ],
  GPUInverseDistanceWeighting: [
    'Distance units, search radius and power determine the surface; this method provides no prediction uncertainty.'
  ],
  GPUKernelDensity: [
    'Bandwidth changes the apparent pattern. Grid boundaries can truncate the kernel support.'
  ],
  GPUDBSCAN: [
    'Radius and minimum points define density groups; noise points are not assigned to a cluster.'
  ],
  addClusterAndOutlineRecipe: [
    'Density thresholds define the groups; a hull is an outline and need not describe occupied space inside it.'
  ],
  addPointsInPolygonsChoroplethRecipe: [
    'Counts reflect population and area as well as intensity; use rates when that is the question.'
  ],
  addZonalDistributionRecipe: [
    'Zone boundaries determine membership; a summary can hide variation within each zone.'
  ],
  addDrainageNetworkRecipe: [
    'Pits and flat cells can interrupt drainage; depression filling and stream threshold change the network.'
  ],
  addDriveTimeCatchmentRecipe: [
    'Travel bands use the supplied edge costs; verify their units and convergence before calling them drive times.'
  ]
};

/** Keep authored explanations as the interpretation source; do not invent a result from a poster. */
export function attachCatalogAnalysisMetadata<
  Entry extends Pick<CatalogEntry, 'symbol'> &
    Partial<Pick<CatalogEntry, 'importPath'>> & {
      explanation?: string;
      interpretation?: CatalogInterpretation;
    }
>(
  entry: Entry
): Omit<Entry, 'dataTypes' | keyof CatalogAnalysisMetadata> &
  CatalogAnalysisMetadata &
  Pick<CatalogEntry, 'dataTypes'> & {interpretation?: CatalogInterpretation} {
  const metadata = getCatalogAnalysisMetadata(entry.symbol, entry.importPath);
  return {
    ...entry,
    ...metadata,
    dataTypes: getCatalogDataTypes({...entry, ...metadata}),
    ...(entry.explanation && !entry.interpretation
      ? {
          interpretation: {
            summary: entry.explanation,
            cautions: (NAMED_METHOD_CAUTIONS[entry.symbol] ?? []).map(text => ({text}))
          }
        }
      : {})
  };
}
