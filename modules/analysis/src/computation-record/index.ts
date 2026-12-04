// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export {
  GPU_COMPUTATION_CAPTURES_SCHEMA,
  GPU_COMPUTATION_METRICS_SCHEMA,
  GPU_COMPUTATION_RECORD_SCHEMA
} from './computation-record-types';
export type {
  GPUAnalysisChoice,
  GPUComputationAdapter,
  GPUComputationAttributes,
  GPUComputationAttributeValue,
  GPUComputationAxes,
  GPUComputationAxis,
  GPUComputationBinding,
  GPUComputationDeclaredBinding,
  GPUComputationCapture,
  GPUComputationCaptureElementType,
  GPUComputationCaptureGeometry,
  GPUComputationCaptures,
  GPUComputationDatumBinding,
  GPUComputationDispatch,
  GPUComputationEdge,
  GPUComputationEdgeKind,
  GPUComputationEncodingFlags,
  GPUComputationFormulaRef,
  GPUComputationFormulaSymbol,
  GPUComputationGraph,
  GPUComputationGraphForm,
  GPUComputationKeySpace,
  GPUComputationLoopCoordinate,
  GPUComputationMetrics,
  GPUComputationNode,
  GPUComputationNodeAnnotation,
  GPUComputationNodeKind,
  GPUComputationNodeMetrics,
  GPUComputationRecord,
  GPUComputationRecordScope,
  GPUComputationRecordWithSidecars,
  GPUComputationRefs,
  GPUComputationRelation,
  GPUComputationRelationCardinality,
  GPUComputationRelationRef,
  GPUComputationResource,
  GPUComputationSeries,
  GPUComputationSourceRef,
  GPUComputationWorkload,
  GPUDecisionCandidate,
  GPUDecisionRecord,
  GPUWorkflowInvocation,
  GPUWorkflowRecord
} from './computation-record-types';
export {hashGPUComputationText} from './hash-computation-text';
export {formatGPUComputationNodeRef, parseGPUComputationNodeRef} from './computation-node-ref';
export {
  createGPUComputationRecord,
  getGPUComputationRunId,
  getGPUComputationAdapter
} from './create-computation-record';
export type {
  GPUComputationGraphInput,
  CreateGPUComputationRecordProps
} from './create-computation-record';
export {
  validateGPUComputationRecord,
  validateGPUComputationSidecars,
  resolveGPUComputationCaptureGraph
} from './validate-computation-record';
export type {
  GPUComputationValidationIssue,
  GPUComputationValidationReport
} from './validate-computation-record';
export {createGPUComputationMetrics, createGPUComputationCaptures} from './computation-metrics';
export type {GPUComputationTimingInput} from './computation-metrics';
export {GPUComputationByteLedger} from './byte-ledger/index';
export type {
  GPUComputationByteAccounting,
  GPUComputationByteAllocation,
  GPUComputationByteLedgerProps,
  GPUComputationNodeStorageBytes,
  GPUComputationStorageBytes,
  GPUComputationTransferBytes,
  GPUComputationTransferRange
} from './byte-ledger/index';
export {toChromeTraceEvents} from './export-chrome-trace';
export type {ChromeTraceEvent} from './export-chrome-trace';
export {toModelExplorerGraph} from './export-model-explorer';
export type {
  ModelExplorerGraphCollection,
  ModelExplorerGraph,
  ModelExplorerNode
} from './export-model-explorer';
export {toGraphvizDOT} from './export-graphviz-dot';
export {printGPUComputationGraph, printGPUComputationRecord} from './print-computation-record';
export {GPUSnapshotArena} from './gpu-snapshot-arena';
export type {GPUSnapshotSlot, GPUSnapshotLabel} from './gpu-snapshot-arena';
export {GPUSnapshotTap} from './gpu-snapshot-tap';
export type {GPUSnapshotTapProps} from './gpu-snapshot-tap';
export {GPUComputationRecorder} from './computation-recorder';
export type {
  GPUComputationRecorderProps,
  GPUComputationRecordedNode,
  GPUComputationRecordedResource
} from './computation-recorder';
export {
  createWGSLKernelNodeAnnotation,
  describeGPUCommandGraph,
  describeGPUCommandGraphEncoding,
  getGPUCommandGraphPassIndices
} from './describe-command-graph';
export {submitGPUCommandGraphWithTimings} from './submit-timed-command-graph';
export type {GPUCommandGraphTimedSubmission} from './submit-timed-command-graph';
export type {
  GPUCommandGraphDescription,
  DescribeGPUCommandGraphOptions
} from './describe-command-graph';
export {createGPUKernelAnnotation} from './create-kernel-annotation';
export type {GPUKernelAnnotationProps} from './create-kernel-annotation';
export {GPUTransferMask} from './gpu-transfer-mask';
export type {GPUTransferMaskProps, GPUTransferMaskRelation} from './gpu-transfer-mask';

export {
  serializeGPUComputationCaptures,
  deserializeGPUComputationCaptures
} from './computation-capture-codec';
export {getGPUComputationRasterSamplePosition} from './capture-raster-validation';
