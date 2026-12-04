// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {COPCTileSource} from '@loaders.gl/tiles-3d/copc';
import {makeArrowVectorFromArray} from '@luma.gl/graph/arrow';
import {Float64} from 'apache-arrow';
import {
  validateCapacity,
  validateRequirement
} from '../../analysis-core/kernels/gpu-contributor-utils';
import {
  LASPointCloud,
  type LASPointCloudFrame,
  type LASPointCloudSpatialContext
} from '../las-columns/index';
import {
  defineLASPointCloudStorage,
  isFiniteLASTriple,
  resolveLASPointCloudSpatialContext,
  type LASCoordinateTriple
} from '../las-columns/las-point-cloud-frame';
import {getPointCloudLocalOrigin} from '../operations/pointcloud-local-origin';
import {COPC_MAXIMUM_BATCH_SIZE} from './copc-page-limits';
import {getCOPCNativePositions, type COPCUnprojectPosition} from './copc-page-positions';

const COPC_POINT_CLOUD_PAGES_ID = 'copc-point-cloud-pages';
// COPC hierarchy entries store point counts as signed int32, with -1 reserved for page pointers.
const MAXIMUM_NODE_POINT_COUNT = 0x7fffffff;
const POINT_COLUMNS = [
  'classification',
  'intensity',
  'returnNumber',
  'numberOfReturns',
  'GPS_TIME'
] as const;

/** Tile descriptor from COPCTileSource.getRootTile or getChildren. An empty tile can have children. */
export type COPCPointCloudNode = Readonly<
  Pick<Awaited<ReturnType<COPCTileSource['getRootTile']>>, 'id' | 'pointCount'>
>;

export type COPCPointCloudPagesProps = {
  id?: string;
  /** Caller-owned source. Select and visit each desired node using the loader's public hierarchy methods. */
  source: Pick<COPCTileSource, 'metadata' | 'loadTileContentInBatches'>;
  spatialContext: LASPointCloudSpatialContext;
  /** Shared binary64 origin in source units. The frame determines XY when required. */
  origin?: LASCoordinateTriple;
  /** Maximum decoded rows emitted in one page. Defaults to 65,536. Compressed storage is per node. */
  batchSize?: number;
  /**
   * Required if the loader emits longitude/latitude offsets. Invert the exact source-to-WGS84
   * transform used by the loader, including the tile origin's Z. The horizontal inverse must
   * be height-independent. Z offsets are already in the native vertical units.
   */
  unprojectPosition?: COPCUnprojectPosition;
};

export type COPCPointCloudPage = Readonly<{
  nodeId: string;
  /** First zero-based point ordinal within this node's original decoded record order. */
  nodeRowOffset: number;
  /** `cloud.data.sourceRows` holds absolute node ordinals. Use (source, nodeId, sourceRow) as identity. */
  cloud: LASPointCloud;
  /** The loader narrows tile offsets to float32 before exposing them, including projected XY. */
  approximation: 1;
}>;

/** Pages one caller-selected source node at a time without fetching or parsing a hierarchy itself. */
export class COPCPointCloudPages {
  private constructor(
    readonly id: string,
    readonly frame: LASPointCloudFrame,
    readonly batchSize: number,
    private readonly source: COPCPointCloudPagesProps['source'],
    private readonly spatialContext: LASPointCloudSpatialContext,
    private readonly globalEncoding: number,
    private readonly unprojectPosition: COPCUnprojectPosition | undefined
  ) {}

  /** Snapshot the paging configuration and resolve one common frame from loader metadata. */
  static async create(props: COPCPointCloudPagesProps): Promise<COPCPointCloudPages> {
    const {
      id = COPC_POINT_CLOUD_PAGES_ID,
      source,
      spatialContext,
      origin,
      batchSize = COPC_MAXIMUM_BATCH_SIZE,
      unprojectPosition
    } = props;
    validateRequirement(
      COPC_POINT_CLOUD_PAGES_ID,
      typeof id === 'string' && id.length > 0,
      'id must be a nonempty string'
    );
    validateCapacity(id, 'batchSize', batchSize, 1, COPC_MAXIMUM_BATCH_SIZE);
    validateRequirement(
      id,
      source != null &&
        typeof source.loadTileContentInBatches === 'function' &&
        source.metadata != null,
      'source must expose COPCTileSource metadata and loadTileContentInBatches'
    );
    validateRequirement(
      id,
      origin === undefined || isFiniteLASTriple(origin),
      'origin must contain exactly three finite binary64 coordinates'
    );
    validateRequirement(
      id,
      unprojectPosition === undefined || typeof unprojectPosition === 'function',
      'unprojectPosition must be a function when supplied'
    );
    const suppliedOrigin = origin && Object.freeze([...origin] as const);
    const context = resolveLASPointCloudSpatialContext(id, spatialContext, undefined);

    const {formatSpecificMetadata} = await source.metadata;
    const {header, wkt: sourceWKT} = formatSpecificMetadata;
    const {min: minimum, max: maximum, globalEncoding} = header;
    validateRequirement(
      id,
      isFiniteLASTriple(minimum) &&
        isFiniteLASTriple(maximum) &&
        minimum.every((value, axis) => value <= maximum[axis]),
      'source metadata bounds must have finite XYZ minima and maxima in ascending order'
    );
    const axisMetersPerUnit = Object.freeze([
      context.metersPerUnit,
      context.metersPerUnit,
      context.metersPerUnit
    ] as const);
    const declaredContext = {...context.spatialContext, axisMetersPerUnit};
    const checkedContext = resolveLASPointCloudSpatialContext(id, declaredContext, sourceWKT);
    const storage = defineLASPointCloudStorage(
      id,
      checkedContext,
      getPointCloudLocalOrigin([...minimum, ...maximum]),
      suppliedOrigin
    );
    const frame = Object.freeze({...storage, sourceWKT});
    return new COPCPointCloudPages(
      id,
      frame,
      batchSize,
      source,
      {...storage.spatialContext, axisMetersPerUnit},
      globalEncoding,
      unprojectPosition
    );
  }

  /**
   * Yield bounded, consecutive batches in node record order. A full read checks the loader's
   * emitted row count against the node header. Each read starts at ordinal zero, including retries.
   * Caller owns scheduling, cancellation, node selection, and disposal of source and buffers.
   */
  async *readNode(
    node: COPCPointCloudNode,
    signal?: AbortSignal
  ): AsyncIterableIterator<COPCPointCloudPage> {
    const {id: nodeId, pointCount: nodePointCount} = node;
    const {id, batchSize} = this;
    validateRequirement(
      id,
      typeof nodeId === 'string' && /^(?:0|[1-9]\d*)(?:-(?:0|[1-9]\d*)){3}$/.test(nodeId),
      'node.id must be a canonical depth-x-y-z COPCTileSource key'
    );
    const [depth, ...coordinates] = nodeId.split('-').map(Number);
    validateCapacity(id, 'node.id depth', depth, 0, 31);
    const maximumCoordinate = 2 ** depth - 1;
    coordinates.forEach((coordinate, axis) => {
      validateCapacity(id, `node.id ${['x', 'y', 'z'][axis]}`, coordinate, 0, maximumCoordinate);
    });
    validateCapacity(id, 'node.pointCount', nodePointCount, 0, MAXIMUM_NODE_POINT_COUNT);
    signal?.throwIfAborted();
    let nodeRowOffset = 0;
    const nodeLabel = `${id} node ${nodeId}`;
    for await (const content of this.source.loadTileContentInBatches(
      {id: nodeId},
      {batchSize, columns: POINT_COLUMNS, signal}
    )) {
      signal?.throwIfAborted();
      const {pointCount, data} = content;
      validateCapacity(nodeLabel, 'content.pointCount', pointCount, 1, batchSize);
      const remainingPointCount = nodePointCount - nodeRowOffset;
      validateRequirement(
        nodeLabel,
        pointCount <= remainingPointCount,
        `content.pointCount must be at most the remaining declared node count ${remainingPointCount}; received ${pointCount}`
      );
      validateRequirement(
        nodeLabel,
        data.numRows === pointCount,
        'content.data.numRows must equal content.pointCount'
      );
      for (const column of POINT_COLUMNS) {
        validateRequirement(
          nodeLabel,
          data.getChild(column) != null,
          `content.data.${column} must be present`
        );
      }
      const nativePositions = getCOPCNativePositions(nodeLabel, content, this.unprojectPosition);
      const positions = makeArrowVectorFromArray(nativePositions, new Float64(), 3);
      const cloud = new LASPointCloud(
        {
          data: {
            numRows: pointCount,
            getChild: name => (name === 'POSITION' ? positions : data.getChild(name))
          },
          loaderData: {metadata: {globalEncoding: this.globalEncoding, wkt: this.frame.sourceWKT}}
        },
        {
          id: `${id}-${nodeId}-${nodeRowOffset}`,
          origin: this.frame.origin,
          sourceRowOffset: nodeRowOffset,
          spatialContext: this.spatialContext
        }
      );
      const page = Object.freeze({nodeId, nodeRowOffset, cloud, approximation: 1 as const});
      nodeRowOffset += pointCount;
      yield page;
    }
    signal?.throwIfAborted();
    validateRequirement(
      id,
      nodeRowOffset === nodePointCount,
      `node ${nodeId} decoded point count must equal ${nodePointCount}; received ${nodeRowOffset}`
    );
  }
}
