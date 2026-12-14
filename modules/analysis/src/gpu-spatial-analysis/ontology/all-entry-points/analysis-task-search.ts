// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUAnalysisOperatorIdentity} from '../spatial-analysis-ontology';
import {freezeCatalog} from '../freeze-catalog';
import {getAnalysisCommandName} from '../spatial-analysis-operators';
import {queryGPUAnalysisOperators} from './analysis-operator-catalog';
import {getGPUAnalysisOperatorQuestions} from '../analysis-experience/analysis-operator-questions';
import type {GPUAnalysisQuestion} from '../analysis-experience/analysis-experience-types';
import {GPU_ANALYSIS_QUESTIONS} from '../analysis-experience/analysis-experience-types';

/** A task result retains its owner; upstream entries never join the analysis export census. */
export type GPUAnalysisTaskResult = TaskCandidate & Readonly<{score: number}>;

type TaskCandidate = Readonly<{
  questions: readonly GPUAnalysisQuestion[];
}> &
  (
    | Readonly<{owner: 'analysis'; identity: GPUAnalysisOperatorIdentity}>
    | Readonly<{owner: 'upstream'; identity: Readonly<{package: string; exportName: string}>}>
  );

const TASK_ALIASES: Readonly<Record<string, readonly string[]>> = freezeCatalog({
  GPURasterDailyVaporPressure: ['VPD', 'vapour pressure deficit'],
  GPURasterPenmanMonteith: ['ET0', 'FAO 56 reference ET'],
  GPURasterHargreaves: ['ET0', 'Hargreaves reference ET'],
  GPURasterSnowBalance: ['SWE', 'snowmelt'],
  GPURasterRootZoneCapacity: ['TAW', 'RAW soil water'],
  GPURasterVegetationCondition: ['VCI'],
  GPURasterTemperatureCondition: ['TCI'],
  GPURasterVegetationHealth: ['VHI'],
  GPURasterThermalEvapotranspiration: ['SSEBop', 'actual ET'],
  GPURasterOpenChannelFlow: ['flow regime', 'critical flow'],
  GPURasterManningBedShear: ['Manning friction'],
  GPURasterGrainMobility: ['critical Shields stress', 'sediment entrainment'],
  GPURasterPlaneBedLoad: ['bedload', 'Wong Parker'],
  GPURasterOpticalBathymetry: ['satellite derived bathymetry'],
  GPURasterWaterTurbidity: ['FNU'],
  GPURasterOceanChlorophyll: ['OC3M', 'chlorophyll a'],
  GPURasterDiffuseAttenuation: ['Kd490'],
  GPURasterForestFragmentation: ['forest edges', 'forest connectivity'],
  GPURasterLocalLacunarity: ['gliding box', 'gap heterogeneity'],
  GPURasterMapDisagreement: ['allocation disagreement', 'quantity disagreement'],
  GPURasterPhaseClosure: ['InSAR phase closure', 'interferogram closure'],
  GPURasterInterferometricPrecision: ['InSAR precision', 'phase noise'],
  GPURasterPhaseDisplacement: ['InSAR displacement', 'phase to LOS'],
  GPURasterLineOfSightProjection: ['InSAR projection', 'ENU to LOS'],
  GPURasterEastUpObservation: ['InSAR north correction'],
  GPURasterEastUpDecomposition: ['InSAR decomposition', 'vertical ground motion'],
  GPURasterEmbeddingNearestPixels: ['find similar pixels', 'similar pixels', 'nearest pixels'],
  GPUPettittTest: ['change point', 'find a change point', 'single change point'],
  GPULocationChangePoints: ['change point', 'find a change point', 'multiple change points'],
  GPURasterNDVI: ['NDVI', 'normalized difference vegetation index'],
  GPURasterFillHoles: ['fillholes', 'fill holes']
});

function tokenizeTask(text: string): string[] {
  return text
    .replace(/([a-z0-9])([A-Z])/g, '$1 $2')
    .replace(/([A-Z])([A-Z][a-z])/g, '$1 $2')
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

// The catalog is immutable. Build the text index only when the first nonempty query needs it.
let taskIndex: ReturnType<typeof buildTaskIndex> | undefined;

function buildTaskIndex() {
  const candidates: (TaskCandidate & {text: string})[] = [
    ...queryGPUAnalysisOperators().map(operator => ({
      identity: {package: operator.package, exportName: operator.exportName},
      owner: 'analysis' as const,
      questions: getGPUAnalysisOperatorQuestions(operator),
      text: [
        operator.exportName,
        operator.summary ?? '',
        operator.primaryCapability,
        ...operator.tags
      ].join(' ')
    })),
    {
      identity: {package: '@luma.gl/graph/gpu-raster', exportName: 'GPURasterNDVI'},
      owner: 'upstream' as const,
      questions: ['what-is-at-each-place'] as readonly GPUAnalysisQuestion[],
      text: 'GPURasterNDVI NDVI normalized difference vegetation index'
    }
  ];
  return candidates.map(({text, ...result}) => {
    const {identity} = result;
    const aliases = [...(TASK_ALIASES[identity.exportName] ?? [])];
    const command = getAnalysisCommandName(identity.exportName);
    if (command) aliases.push(command);
    // Compact both sides before matching so losing CamelCase boundaries is harmless.
    const compactName = identity.exportName.toLowerCase();
    return {
      result,
      compactName,
      shortName: compactName.replace(/^gpu/, ''),
      compactCommand: command?.toLowerCase(),
      aliases: aliases.map(alias => tokenizeTask(alias).join(' ')),
      words: new Set(tokenizeTask([text, ...aliases].join(' ')))
    };
  });
}

/** Task discovery with approved GIS aliases, token matching and a question facet. */
export function searchGPUAnalysisTasks(
  task: string,
  options: {question?: GPUAnalysisQuestion} = {}
): readonly GPUAnalysisTaskResult[] {
  if (options.question !== undefined && !GPU_ANALYSIS_QUESTIONS.includes(options.question)) {
    throw new Error(
      `searchGPUAnalysisTasks question must be ${GPU_ANALYSIS_QUESTIONS.join(', ')}; received ${options.question}`
    );
  }
  const tokens = tokenizeTask(task);
  if (tokens.length === 0) return [];
  const normalized = tokens.join(' ');
  const results: GPUAnalysisTaskResult[] = [];
  const compact = tokens.join('');
  taskIndex ??= buildTaskIndex();
  for (const candidate of taskIndex) {
    if (options.question && !candidate.result.questions.includes(options.question)) continue;
    const exact =
      candidate.compactName === compact ||
      candidate.shortName === compact ||
      candidate.compactCommand === compact ||
      candidate.aliases.includes(normalized);
    if (!exact && !tokens.every(token => candidate.words.has(token))) continue;
    results.push({...candidate.result, score: exact ? 100 : 10});
  }
  return freezeCatalog(
    results.sort(
      (left, right) =>
        right.score - left.score ||
        left.identity.exportName.localeCompare(right.identity.exportName) ||
        left.identity.package.localeCompare(right.identity.package)
    )
  );
}
