// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import type {Device} from '@luma.gl/core/api';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {MolmoCameraIntrinsics} from './molmo-grounding';
import type {SpatialQueryMedia, SpatialQueryStatus} from './spatial-query-stages';

export type GPUQueryUintView = GraphDataView<'uint32'>;
export type GPUQueryStatusViews = {
  [Field in keyof SpatialQueryStatus]?: GPUQueryUintView;
};

export type GPUQueryMedia = Exclude<
  SpatialQueryMedia,
  {readonly kind: 'video'; readonly time: number}
> & {readonly mediaIndex: number};

/** Structural GPUPointAttributeSample output. */
export type GPUQueryPointSamples = {
  /** Metric XYZ in the view's declared metric frame. */
  readonly positions: GraphDataView<'float32x3'>;
  /** Axial Z in the camera that observed the pixel, in metres. */
  readonly depth: GraphDataView<'float32'>;
  /** Directions in the observing camera frame, even when positions are in a common frame. */
  readonly normals: GraphDataView<'float32x3'>;
  readonly validity: GPUQueryUintView;
  /** Optional sampling evidence, including an upstream completeness certificate when supplied. */
  readonly status?: GPUQueryStatusViews;
};

export type GPUQueryView = {
  readonly media: GPUQueryMedia;
  /** Identifies the common metric coordinates of XYZ. Equality is required for distance. */
  readonly metricFrame: string;
  /** Precomputed samples aligned to every integer pixel center. Fractional queries use the nearest pixel. */
  readonly pointGrid?: GPUQueryPointSamples;
  /** Optional producer declaration for fractional or otherwise on-demand queries. */
  readonly samplePoints?: (queryPixels: GraphDataView<'float32x2'>) => GPUQueryPointSamples;
};

export type GPUQueryCrossViewOutput = {
  readonly pixels: GraphDataView<'float32x2'>;
  readonly rowStatus: GPUQueryUintView;
  readonly epipolarLines?: GraphDataView<'float32x3'>;
  readonly status?: GPUQueryStatusViews;
};

export type GPUQueryTrackOutput = {
  readonly frame: string;
  readonly frameCount: number;
  /** One shared four-word frame stamp per frame. */
  readonly frameStamps: GraphDataView<'uint32x4'>;
  /** All producer views are in [object, frame] order. */
  readonly objectId: GPUQueryUintView;
  readonly xyz: GraphDataView<'float32x3'>;
  readonly velocity: GraphDataView<'float32x3'>;
  readonly validity: GPUQueryUintView;
  readonly velocityValidity: GPUQueryUintView;
  readonly occlusion: GPUQueryUintView;
  readonly status?: GPUQueryStatusViews;
  /** Optional projected original-frame integer-center pixels in that same order. Nonfinite pixels are missing. */
  readonly projection?: {
    readonly pixels: GraphDataView<'float32x2'>;
    readonly media: Pick<GPUQueryMedia, 'mediaIndex' | 'width' | 'height'> & {
      readonly kind: 'video';
    };
  };
};

export type GPUQueryScene = {
  readonly objects?: {
    /** 16 packed uint32 words per SP object box v1 record. */
    readonly boxes: GPUQueryUintView;
    /** [persistent object ID, mask label] per box row. 0xffffffff marks a vacant ID or absent label. */
    readonly identities: GraphDataView<'uint32x2'>;
    readonly status?: GPUQueryStatusViews;
    /** Class catalog captured per query. Published names must be unique. */
    readonly classNames: ReadonlyMap<number, string>;
    /** Names the common camera, rig or world frame. Transform boxes before binding a mixed-frame scene. */
    readonly metricFrame: string;
    /** Projection is available when these box records are in this camera's coordinate frame. */
    readonly camera?: {
      readonly media: GPUQueryMedia;
      /** Original-media [fx, fy, cx, cy] in integer-center pixels for the box camera. */
      readonly intrinsics: readonly [number, number, number, number];
    };
    readonly labels?: {
      readonly pixels: GPUQueryUintView;
      readonly media: GPUQueryMedia;
      readonly status?: GPUQueryStatusViews;
    };
  };
  readonly relations?: {
    /** Row-major [subject box row, reference box row]. */
    readonly flags: GPUQueryUintView;
    readonly distance: GraphDataView<'float32'>;
    /** Scene-wide evidence, including coverage required for visibility and nearest-of-class. */
    readonly status?: GPUQueryStatusViews;
    /**
     * Evidence affecting the selected boxes. It also participates in relate's scene certificate.
     * Supply this port to enable pair-local measurement, with an empty object when no extra
     * evidence is needed. Scene-wide coverage still comes from status.
     */
    readonly pairStatus?: GPUQueryStatusViews;
  };
  readonly views?: ReadonlyMap<string, GPUQueryView>;
  readonly cameraIntrinsics?: readonly MolmoCameraIntrinsics[];
  readonly tracks?: GPUQueryTrackOutput;
  /** Declare the native text producer or return a previously computed producer output. */
  readonly textPointing?: (text: string) => {
    /** GPUTextPointing output with integer-centre X/Y in the declared media grid. */
    readonly points: GraphDataView<'float32x4'>;
    readonly confidence: GraphDataView<'float32'>;
    /** Ranked instance keys. The first row resolving to a scene object supplies its representative. */
    readonly instance: GPUQueryUintView;
    /**
     * Maps each instance key to a scene box row. Phrase pointing keys are original proposal rows.
     * An entry of 0xffffffff marks a key without a scene identity.
     */
    readonly detectorObjectRows: GPUQueryUintView;
    readonly media: GPUQueryMedia;
    readonly status: GPUQueryStatusViews & {readonly count: GPUQueryUintView};
  };
  /** Declare the native cross-view producer with one integer-center-coordinate input pixel. */
  readonly projectPoint?: (
    viewA: string,
    viewB: string,
    queryPixels: GraphDataView<'float32x2'>
  ) => GPUQueryCrossViewOutput;
};

export type GPUQuerySceneProps = {
  readonly id?: string;
  readonly device: Device;
  /** Import snapshot views into this graph or add their producers. No host materialization. */
  readonly bindScene: (graph: GPUCommandGraph) => GPUQueryScene;
};
