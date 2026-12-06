// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {
  MolmoBox3D,
  MolmoCameraIntrinsics,
  MolmoDepthPoint,
  MolmoNormalPoint,
  MolmoPoint,
  SpatialVector3
} from './molmo-grounding';
import type {SpatialPerceptionToolName, SpatialQueryPixel} from './spatial-perception-tools';
import type {GPUCameraFrameStamp} from '../../analysis-core/contracts/camera-geometry';

/** Retain supplied completeness, overflow and approximation evidence from the final stage. */
export type SpatialQueryStatus = {
  readonly complete?: 0 | 1;
  readonly overflow?: 0 | 1;
  readonly candidateOverflow?: 0 | 1;
  readonly inputIncomplete?: 0 | 1;
  readonly approximation?: 0 | 1;
  readonly requiredCount?: number;
  readonly invalidCount?: number;
  readonly unresolvedCount?: number;
};

/** Original media dimensions and clip time for converting sparse pixels to Molmo coordinates. */
export type SpatialQueryMedia = {
  readonly width: number;
  readonly height: number;
} & (
  | {readonly kind: 'image'}
  | ({
      readonly kind: 'video';
      readonly frameIndex?: GPUCameraFrameStamp['frameIndex'];
    } & (
      | {
          readonly timestampMicroseconds: GPUCameraFrameStamp['timestampMicroseconds'];
          readonly time?: never;
        }
      | {
          readonly timestampMicroseconds?: never /** Legacy custom binding in seconds. */;
          readonly time: number;
        }
    ))
);

/** @internal Adapt older custom stages at the query boundary. Native timestamps are microseconds. */
export function getQueryTimestampMicroseconds(clock: {
  readonly timestampMicroseconds?: GPUCameraFrameStamp['timestampMicroseconds'];
  readonly time?: number | null;
}): GPUCameraFrameStamp['timestampMicroseconds'] | undefined {
  if (clock.timestampMicroseconds !== undefined) {
    return typeof clock.timestampMicroseconds === 'bigint' ||
      Number.isSafeInteger(clock.timestampMicroseconds)
      ? clock.timestampMicroseconds
      : undefined;
  }
  if (clock.time == null) return undefined;
  const converted = Math.round(clock.time * 1_000_000);
  return Number.isSafeInteger(converted) ? converted : undefined;
}

export type SpatialQueryPoint = MolmoPoint & {
  readonly media?: SpatialQueryMedia;
  /** Defaults to integer-center coordinates. Explicit edge coordinates accommodate legacy custom bindings. */
  readonly pixelOrigin?: 'center' | 'edge';
};
type SpatialQueryPointMetadata = Pick<SpatialQueryPoint, 'media' | 'pixelOrigin'>;
export type SpatialQueryBox = Omit<MolmoBox3D, 'mask_2d'> & {
  readonly mask_2d?: never;
  /** Defaults to integer-center coordinates. The Molmo formatter writes edge coordinates. */
  readonly pixelOrigin?: 'center' | 'edge';
  readonly frameIndex?: GPUCameraFrameStamp['frameIndex'];
  readonly timestampMicroseconds?: GPUCameraFrameStamp['timestampMicroseconds'];
};

export type SpatialQueryEvidence<Value> = {
  readonly value: Value;
  readonly status: SpatialQueryStatus;
};

export type SpatialQueryObject = {
  readonly objectId: number;
  readonly className?: string;
  readonly confidence?: number;
  readonly geometryStatus?: 'ok' | 'partial' | 'too-few-points' | 'degenerate';
  /** Bitfield from the v1 box record, including the approximate normals-derived up flag. */
  readonly geometryFlags?: number;
  readonly point?: SpatialQueryPoint;
  readonly box?: SpatialQueryBox;
};

export type SpatialQueryObjects = {
  readonly objects: readonly SpatialQueryObject[];
  /** Common frame of metric box coordinates. */
  readonly metricFrame?: string;
  readonly cameraIntrinsics?: readonly MolmoCameraIntrinsics[];
};

export type SpatialQueryRelation = {
  /** Null when one of the two boxes did not yield a valid separation. */
  readonly distanceMeters: number | null;
  /** Ordered relation names from GPUObjectRelations. */
  readonly relations: readonly string[];
};

export type SpatialQueryPointDistance = {
  /** Null when either endpoint has no usable position in the common metric frame. */
  readonly distanceMeters: number | null;
  readonly depthPoints?: readonly (MolmoDepthPoint & SpatialQueryPointMetadata)[];
  readonly normalPoints?: readonly (MolmoNormalPoint & SpatialQueryPointMetadata)[];
};

export type SpatialQueryDistance = SpatialQueryPointDistance & {
  readonly kind: 'box-to-box' | 'point-to-point' | 'center-to-point';
};

export type SpatialQueryLocation = {
  readonly visibility: 'visible' | 'hidden' | 'outside' | 'no-depth' | 'projected' | 'invalid';
  readonly point: SpatialQueryPoint | null;
  /** If supplied, homogeneous epipolar line coefficients in view B's native pixel coordinates. */
  readonly epipolarLine?: SpatialVector3;
};

export type SpatialQueryTrack = {
  readonly objectId: number;
  /** Identifies the common camera or world coordinate frame of the metric positions. */
  readonly frame: string;
  readonly samples: readonly {
    readonly frameIndex?: GPUCameraFrameStamp['frameIndex'];
    readonly timestampMicroseconds?: GPUCameraFrameStamp['timestampMicroseconds'];
    /** Legacy custom binding in seconds. Native GPU scene answers use timestampMicroseconds. */
    readonly time?: number;
    readonly position: SpatialVector3 | null;
    readonly velocity?: SpatialVector3 | null;
    readonly visibility: 'observed' | 'occluded' | 'missing';
    /** Original video pixel, when a projection is available for Molmo video_tracks. */
    readonly point?: SpatialQueryPoint;
  }[];
};

/** An original-image, packed row-major uint32 label raster for explicit JSON export. */
export type SpatialQueryLabelMask = {
  readonly labels: Uint32Array;
  readonly width: number;
  readonly height: number;
  readonly mediaIndex: number;
  readonly objectId: number;
  /** Raster label value, independent of persistent object ID and detector row. */
  readonly labelValue: number;
  readonly timestampMicroseconds?: GPUCameraFrameStamp['timestampMicroseconds'];
};

export type SpatialPerceptionToolValues = {
  findObjects: SpatialQueryObjects;
  measure: SpatialQueryDistance;
  relate: SpatialQueryRelation;
  count: number;
  locateInView: SpatialQueryLocation;
  track: SpatialQueryTrack;
  describeScene: SpatialQueryObjects;
};

export type SpatialPerceptionAnswer = {
  [Name in SpatialPerceptionToolName]: SpatialQueryEvidence<SpatialPerceptionToolValues[Name]> & {
    readonly name: Name;
  };
}[SpatialPerceptionToolName];

/** A publication reads only the requested result from the submitted graph. */
export type SpatialQueryPublication<Value> = {
  read(): SpatialQueryEvidence<Value> | Promise<SpatialQueryEvidence<Value>>;
};

export type SpatialQueryObjectSelection<ObjectRows> =
  SpatialQueryPublication<SpatialQueryObjects> & {
    /** GPU-resident object selection. May be passed to segmentation before submission. */
    readonly rows: ObjectRows;
  };

/**
 * Bind one query to caller-owned graph views. Methods declare or select GPU work synchronously.
 * PointRows and ObjectRows are GPU handles; none of these methods read them on the host.
 * Readbacks belong inside the returned publications. Only selectMasks publishes a dense value.
 */
export type SpatialPerceptionQueryStages<PointRows, ObjectRows> = {
  /** Filter GPUObjectBoxes3D/scene records by catalog class, or select the whole bounded scene. */
  selectObjects?(className?: string): SpatialQueryObjectSelection<ObjectRows>;
  /** Route GPUTextPointing and retain its instance identities for the object selection. */
  pointByText?(text: string): SpatialQueryObjectSelection<ObjectRows>;
  /** Reduce the GPU class membership over the scene, independent of object-list capacity. */
  countObjects?(className: string): SpatialQueryPublication<number>;
  /** Select an ordered GPUObjectRelations result by stable object IDs. */
  objectRelations?(first: number, second: number): SpatialQueryPublication<SpatialQueryRelation>;
  /** Select clearance and evidence specific to the requested pair. */
  objectDistance?(
    first: number,
    second: number
  ): SpatialQueryPublication<SpatialQueryPointDistance>;
  /** A valid, resolved box has zero separation from itself. */
  selfDistance?(objectId: number): SpatialQueryPublication<SpatialQueryPointDistance>;
  /** GPUPointAttributeSample output for one pixel, retaining validity and media coordinates. */
  samplePoint?(point: SpatialQueryPixel): PointRows;
  /** Gather one GPUObjectBoxes3D center without a CPU transfer. */
  objectCenter?(objectId: number): PointRows;
  /** GPU point-distance mode, aligning both endpoints in one metric frame and retaining validity. */
  pointDistance?(
    first: PointRows,
    second: PointRows
  ): SpatialQueryPublication<SpatialQueryPointDistance>;
  /** One GPUCrossViewPointQuery row from the named source and destination views. */
  crossView?(
    point: SpatialQueryPixel,
    viewB: string
  ): SpatialQueryPublication<SpatialQueryLocation>;
  /** Select time-ordered GPUObjectTracks3D rows for one persistent ID. */
  objectTrack?(objectId: number): SpatialQueryPublication<SpatialQueryTrack>;
  /** Dense label publication for selected objects, requested only by JSON export. */
  selectMasks?(rows: ObjectRows): SpatialQueryPublication<readonly SpatialQueryLabelMask[]>;
  /** Submit all stages in this query. The resulting buffers must remain alive through publication. */
  submit(): void | Promise<void>;
  /** Release query-local resources after success or failure. Caller-owned scene buffers stay alive. */
  close(): void | Promise<void>;
};
