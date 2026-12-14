// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

export const PACKED_CONSUMER_FIXTURE_DEPENDENCIES = [
  '@luma.gl/core',
  '@luma.gl/graph',
  'apache-arrow'
] as const;

export const PACKED_TRANSITION_DIAGNOSTICS_FIXTURE = `class GPUTransitionDiagnostics {
  constructor(props) {
    if (props.output.status.complete) {
      throw new Error(props.id + ' output.status.complete has no writer; supported fields: converged');
    }
    this.props = props;
  }
}`;

/** Shared installed-package contract doubles. Keep dependency/peer probes in the calling spec. */
export function createPackedConsumerContractFixture(mode = 'unchanged') {
  const publicEntryKeys = [
    '.',
    './computation-record',
    './catalog',
    './gpu-spatial-analysis',
    './gpu-network',
    './gpu-terrain',
    './dataframe-analysis',
    './raster-analysis',
    './pointcloud-analysis',
    './splat-analysis',
    './geospatial-analysis',
    './analysis-core',
    './testing/inverse-problem'
  ];
  const exportNames = [
    'GPUZonalStatistics',
    'GPUTransitionDiagnostics',
    'GPUTiledInference',
    'GPUComputationRecorder',
    'getGraphViewChunks',
    'validateGraphViewsBelongToGraph',
    'createWGSLKernelNode',
    'getWGSLKernelNodeRecord',
    'GPUContributorOperation',
    'prepareOvertureTransportationExtract',
    'OVERTURE_TRANSPORTATION_SCHEMA_VERSION',
    'exportGeoArrowResult'
  ];
  // Upstream graphs, GPUVector/GPUData objects, buffers and dispatch validation are real.
  // The fixture symbol emulates analysis's cross-format kernel recording protocol.
  const source = `
    const OVERTURE_TRANSPORTATION_SCHEMA_VERSION = 'packed-fixture';
    function prepareOvertureTransportationExtract({segments, connectors}) {
      if (segments.numRows !== 1 || connectors.numRows !== 2) throw new Error('wrong fixture rows');
      return {
        nodeIds: ['end', 'start'], edges: [{heading: 'backward'}, {heading: 'forward'}],
        topology: {neighbors: Uint32Array.of(1, 0), weights: [11.131949]}, status: {complete: 1}
      };
    }
    function exportGeoArrowResult(table, {format}) {
      if (!(table instanceof arrow.Table)) throw new Error('wrong fixture Arrow table identity');
      return format === 'arrow'
        ? Uint8Array.from(arrow.tableToIPC(table, 'file')).buffer
        : new TextEncoder().encode('PAR1fixturePAR1').buffer;
    }
    const kernelRecordsKey = Symbol.for('packed-fixture/kernel-records');
    ${PACKED_TRANSITION_DIAGNOSTICS_FIXTURE}
    class GPUZonalStatistics {
      constructor(props) {this.props = props; this.sumOrder = 'atomic';}
      getCommandNodes(graph) {
        if (${mode === 'reverse-zonal' ? "moduleFormat === 'import'" : 'false'}) throw new Error('broken upstream aggregation');
        validateGraphViewsBelongToGraph('zonal', graph, [this.props.values, this.props.features.pointFeatureRows, this.props.output.sum]);
        const preparation = {id: 'fixture-zonal-prepare', type: 'compute', resources: [
          {buffer: this.props.output.sum, usage: 'storage-write'}]};
        const accumulation = getGraphViewChunks(this.props.values).map((chunk, index) => ({
          id: 'fixture-zonal-accumulate-' + index, type: 'compute', resources: [
            {buffer: chunk, usage: 'storage-read'},
            {buffer: this.props.output.sum, usage: 'storage-read-write'}]
        }));
        if (${mode === 'reverse-zonal-preparation-only' ? "moduleFormat === 'import'" : 'false'}) return [preparation];
        if (${mode === 'reverse-zonal-missing-second-chunk' ? "moduleFormat === 'import'" : 'false'}) return [preparation, accumulation[0]];
        return [preparation, ...accumulation];
      }
    }
    class GPUTiledInference {
      constructor(props) {this.props = props;}
      getCommandNodes(graph) {
        this.props.model.addTileToGraph(graph, {
          id: 'fixture-tile',
          input: this.props.input[0].storage.values,
          prediction: this.props.output.values
        });
        return [];
      }
    }
    class GPUComputationRecorder {
      recordKernels(graph) {graph[kernelRecordsKey] = new Map(); return graph;}
    }
    function getGraphViewChunks(view) {
      if (${mode === 'foreign-vector' ? 'true' : mode === 'reverse-foreign-vector' ? "moduleFormat === 'import'" : 'false'}) return [view];
      return Array.isArray(view.data) ? view.data : [view];
    }
    function validateGraphViewsBelongToGraph(id, graph, views) {
      for (const view of views) for (const chunk of getGraphViewChunks(view)) {
        if (chunk.buffer.graph !== graph) throw new Error(id + ': wrong graph');
      }
    }
    function createWGSLKernelNode(graph, props) {
      const groups = Math.ceil(props.invocationCount / props.workgroupSize);
      if (groups > graph.device.limits.maxComputeWorkgroupsPerDimension) throw new Error('fixture exceeds one dispatch dimension');
      const layout = {x: groups, y: 1, z: 1};
      if (!(${mode === 'foreign-record' ? 'true' : mode === 'reverse-foreign-record' ? "moduleFormat === 'require'" : 'false'})) {
        graph[kernelRecordsKey]?.set(props.id, {...props,
        source: '@compute @workgroup_size(' + props.workgroupSize + ') fn main() {' + props.body + '}',
        workgroupSize: [props.workgroupSize,1,1], workgroups: [layout.x,layout.y,layout.z]});
      }
      return {id: props.id};
    }
    function getWGSLKernelNodeRecord(graph, id) {return graph[kernelRecordsKey]?.get(id);}
    class GPUContributorOperation {
      constructor(props) {
        const ports = Object.fromEntries(Object.entries(props.outputs).map(([port, output]) => [port, output.value]));
        const outputs = Object.fromEntries(Object.values(props.outputs).map(output => [
          output.value, gpuGraph.vector(output.format, {length: output.length})
        ]));
        return Object.assign(gpuCommand[gpuGraphOperationConfiguration]({
          id: props.id,
          ports: {...props.inputs, ...ports},
          contract: {
            values: [
              ...Object.values(props.inputs).map(value => ({value, access: 'read'})),
              ...Object.values(props.outputs).map(({value, length}) => ({value, access: 'write', shape: {length}}))
            ],
            outputs
          },
          createNodes({resolveVector}) {
            if (${mode === 'foreign-operation' ? 'true' : mode === 'reverse-foreign-operation' ? "moduleFormat === 'require'" : 'false'}) throw new Error(props.id + ' failed graph lowering');
            const resolved = new Map();
            if (${mode === 'output-first' ? 'true' : 'false'}) {
              for (const port of Object.keys(props.outputs)) resolved.set(port, resolveVector(port));
            }
            const contributor = props.createContributor((port, format) => {
              const vector = resolved.get(port) ?? resolveVector(port);
              if (${mode === 'vector-metadata' ? 'true' : 'false'} && (vector.format !== format || vector.length !== 1 || vector.data.length !== 1)) throw new Error('conforming lowering requires full graph vector metadata');
              const view = vector.data[0];
              if (view.format !== format) throw new Error('wrong port format');
              if (${mode === 'reverse-operation-ports' ? "moduleFormat === 'require'" : 'false'} && port === 'selectedInput') return {...view, format: 'uint32'};
              if (${mode === 'operation-input-offset' ? "moduleFormat === 'import' && port === 'selectedInput'" : mode === 'reverse-operation-output-offset' ? "moduleFormat === 'require' && port === 'selectedOutput'" : 'false'}) return {...view, byteOffset: 0};
              return view;
            });
            return ${mode === 'operation-skips-copy' ? '{getCommandNodes: () => []}' : 'contributor'};
          }
        }), {destroy() {}});
      }
    }`;
  const declarationSource = `${[
    'CPUTerrainCatchmentSummaryOperationProps',
    'GPUNetworkIsochronesOutput',
    'GPUSpatialScanStatisticOutput',
    'GPURasterPatchLabelsStatus',
    'CPUPolygonRows',
    'GPUMapColoringPriority',
    'CPUCompositeDimensions',
    'VariogramModelFitDiagnostics',
    'PublishNodeProps',
    'CPURasterOperationBand',
    'RasterGridAffine'
  ]
    .filter(name => mode !== 'missing-public-type' || name !== 'GPUNetworkIsochronesOutput')
    .map(name => `export interface ${name} {fixture: string}`)
    .join('\n')}
    export interface WGSLDispatchGate<Parameters> {parameters: Parameters}
    ${[
      'getGPUAnalysisOperator',
      'getGPUAnalysisOperatorForms',
      'queryGPUAnalysisOperators',
      'searchGPUAnalysisTasks'
    ]
      .map(name => `export declare function ${name}(...args: unknown[]): unknown;`)
      .join('\n')}`;
  return {
    publicEntryKeys,
    exportNames,
    declarationSource,
    esmSource: `import {gpuCommand, gpuGraphOperationConfiguration, gpuGraph} from '@luma.gl/graph/api';
      import * as arrow from 'apache-arrow';
      const moduleFormat = 'import';\n${source}`,
    commonjsSource: `const {gpuCommand, gpuGraphOperationConfiguration, gpuGraph} = require('@luma.gl/graph/api');
      const arrow = require('apache-arrow');
      const moduleFormat = 'require';\n${source}`
  };
}
