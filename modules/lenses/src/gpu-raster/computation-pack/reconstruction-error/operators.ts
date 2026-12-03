// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {GPUComputationFormulaRef} from '@luma-contributors/analysis/computation-record';
import type {RasterOperatorTable} from '../types';
import {RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID} from './reconstruction-error-metadata';

export const RECONSTRUCTION_ERROR_FORMULA: GPUComputationFormulaRef = {
  id: RASTER_RECONSTRUCTION_ERROR_SCENARIO_ID,
  derivation: 'curated',
  tex: String.raw`\term{psnr}{\mathrm{PSNR}}=20\log_{10}\!\left(\frac{\term{range}{R}}{\term{rmse}{\mathrm{RMSE}}}\right)`,
  ascii:
    'PSNR in decibels is 20 × log10(declared data range / RMSE). Only paired valid cells contribute. Zero error gives +Infinity.',
  symbols: [
    {id: 'psnr', role: 'output', binding: 'wgsl:peakSignalToNoiseRatio'},
    {id: 'range', role: 'input', binding: 'wgsl:dataRangeWord'},
    {id: 'rmse', role: 'intermediate', binding: 'wgsl:rootMeanSquareError'}
  ]
};

/** Recorded tile and whole-field measurements for co-registered reconstructions. */
export const RASTER_RECONSTRUCTION_ERROR_OPERATORS: RasterOperatorTable = {
  GPURepresentationErrorReport: {
    family: 'reconstruction-error',
    descriptor: {scope: 'block', reduction: 'weighted-mean'},
    variables: {
      sourceValues: 'score',
      sourceValidity: 'category',
      representationBytes: 'measure',
      'Block codec bytes': 'measure',
      'Neural tile codec bytes': 'measure',
      blockReconstruction: 'score',
      blockReconstructionValidity: 'category',
      neuralReconstruction: 'score',
      neuralReconstructionValidity: 'category'
    },
    stages: ['representation', 'operator'],
    datumKinds: [{kind: 'tile', label: 'error report tile', indexSpace: '2d'}],
    neighbourhood: 'none',
    guards: [],
    choices: [
      {stage: 'representation', name: 'tileSize', unit: 'cells', sweepable: false},
      {stage: 'representation', name: 'haloSize', unit: 'cells', sweepable: false},
      {stage: 'representation', name: 'model', sweepable: false},
      {stage: 'operator', name: 'dataRange', sweepable: false},
      {stage: 'operator', name: 'tolerance', sweepable: false}
    ],
    formula: RECONSTRUCTION_ERROR_FORMULA,
    sources: [
      'modules/analysis/src/raster-analysis/representation-error/representation-error-kernels.ts'
    ]
  }
};
