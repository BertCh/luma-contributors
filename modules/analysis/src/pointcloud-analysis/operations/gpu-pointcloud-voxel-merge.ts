// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {captureConstructionFields} from '../../analysis-core/kernels/construction-snapshot';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';

import type {
  GPUCommandGraph,
  GPUCommandGraphNode as GPUCommandNode,
  GPUCommandGraphNodeProducer as GPUCommandNodeProducer,
  GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {createTransientView, type GPUGraphVectorView as GraphVectorView} from '@luma.gl/graph/api';
import {
  flattenPointCloudAttribute,
  readPointCloudAttribute,
  writePointCloudAttribute
} from './pointcloud-attribute';
import {
  validatePointCloudPackedViews,
  validatePointCloudScratchBindings
} from './pointcloud-kernel-nodes';
import {
  isGraphVectorView,
  validateCapacity,
  validateCommandNodeBudget,
  validateGraphPorts,
  validateRequirement,
  validateSinglePackedView,
  validateViewLength,
  type GPUGraphPortDescriptor
} from '../../analysis-core/kernels/gpu-contributor-utils';

import {
  planGraphChunkDispatch,
  validateGraphChunkBindingRanges,
  type GraphChunkDispatchViews
} from '../../analysis-core/kernels/graph-chunk-dispatch';

import {
  getPointCloudRuntimeKernelNodes,
  validatePointCloudDispatchParameterBindings,
  validatePointCloudChunkViews
} from './pointcloud-chunk-kernel-nodes';

// Eight bindings plus one source-row word and the common three words fit this fixed slot.
const POINT_CLOUD_VOXEL_MAXIMUM_DISPATCH_WORD_COUNT = 12;

type AttributeFormat = 'float32' | 'float32x2' | 'float32x3' | 'float32x4';
const VOXEL_COUNT_PORT = {
  required: true,
  viewType: 'either',
  formats: ['uint32']
} as const satisfies GPUGraphPortDescriptor;
const VOXEL_CENTROID_PORT = {
  ...VOXEL_COUNT_PORT,
  formats: ['float32x3']
} as const satisfies GPUGraphPortDescriptor;
const VOXEL_ATTRIBUTE_MEAN_PORT = {
  ...VOXEL_COUNT_PORT,
  formats: ['float32', 'float32x2', 'float32x3', 'float32x4']
} as const satisfies GPUGraphPortDescriptor;

const VOXEL_WEIGHTED_MEAN_WGSL = /* wgsl */ `
fn needsScaledVoxelMean(firstMean: f32, secondMean: f32) -> bool {
  let firstExponent = bitcast<u32>(firstMean) & 0x7f800000u;
  let secondExponent = bitcast<u32>(secondMean) & 0x7f800000u;
  // In the top finite binade, rounding the population weights up can make the sum overflow.
  return max(firstExponent, secondExponent) == 0x7f000000u;
}

fn getScaledVoxelMean(firstMean: f32, secondMean: f32, firstWeight: f32, secondWeight: f32) -> f32 {
  let firstHalf = 0.5 * firstMean;
  let secondHalf = 0.5 * secondMean;
  let meanHalf = firstHalf * firstWeight + secondHalf * secondWeight;
  return 2.0 * clamp(meanHalf, min(firstHalf, secondHalf), max(firstHalf, secondHalf));
}
`;

/** Keep the original expression for ordinary components, including lanes beside an extreme mean. */
function getVoxelWeightedMeanSource(
  components: number,
  firstCount: string,
  secondCount: string,
  readSecondMean: string
): string {
  const firstWeight = `(${firstCount}/(${firstCount}+${secondCount}))`;
  const secondWeight = `(${secondCount}/(${firstCount}+${secondCount}))`;
  const scaledMean = (suffix: string) =>
    `getScaledVoxelMean(mean${suffix}, secondMean${suffix}, ${firstWeight}, ${secondWeight})`;
  const ordinaryMean = `mean*${firstWeight}+${readSecondMean}*${secondWeight}`;
  if (components === 1)
    return `let secondMean = ${readSecondMean};
if (needsScaledVoxelMean(mean, secondMean)) { mean = ${scaledMean('')}; }
else { mean = ${ordinaryMean}; }`;

  const lanes = 'xyzw'.slice(0, components).split('');
  const needsScaling = lanes.map(
    lane => `let scale_${lane} = needsScaledVoxelMean(mean.${lane}, secondMean.${lane});`
  );
  const maskExtremeLanes = (value: string) =>
    `vec${components}f(${lanes.map(lane => `select(${value}.${lane}, 0.0, scale_${lane})`).join(', ')})`;
  const replaceScaled = lanes.map(
    lane => `if (scale_${lane}) { result.${lane} = ${scaledMean(`.${lane}`)}; }`
  );
  return `let secondMean = ${readSecondMean};
${needsScaling.join('\n')}
if (${lanes.map(lane => `scale_${lane}`).join(' || ')}) {
  var result = ${maskExtremeLanes('mean')}*${firstWeight}+${maskExtremeLanes('secondMean')}*${secondWeight};
  ${replaceScaled.join('\n  ')}
  mean = result;
} else {
  mean = ${ordinaryMean};
}`;
}

type GPUPointCloudVoxelMergePackedOutput = {
  counts: GraphDataView<'uint32'>;
  centroids: GraphDataView<'float32x3'>;
  representatives: GraphDataView<'uint32'>;
  attribute?: {means: GraphDataView<AttributeFormat>; counts: GraphDataView<'uint32'>};
  /**
   * Per-voxel bit set, zero when clean. Bit 1 (`GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_COUNT_OVERFLOW`):
   * the merged point count exceeds uint32. Bit 2 (`..._REPRESENTATIVE_OVERFLOW`): a representative
   * plus its part's `sourceRowOffset` exceeds the largest row ID. Bit 4
   * (`..._INPUT_INCOMPLETE`): at least one supplied part certificate differs from 1. The bit is
   * set for every voxel, because any voxel could be affected. Reject voxels with nonzero status.
   */
  status: GraphDataView<'uint32'>;
};

type GPUPointCloudVoxelMergePackedProps = {
  id?: string;
  /** Caller certifies every point contributes to exactly one part; halo replicas must be excluded before reduction. All parts use the identical grid. */
  partitionPolicy: 'disjoint-owned-rows';
  parts: readonly {
    counts: GraphDataView<'uint32'>;
    /**
     * Arithmetic mean of the member positions per voxel. Prepare these with
     * `GPUPointCloudVoxelCentroids` or `computePointCloudVoxelMeans`.
     */
    centroids: GraphDataView<'float32x3'>;
    representatives: GraphDataView<'uint32'>;
    /** Adds a stable original-row offset to each nonempty part representative. */
    sourceRowOffset: number;
    attribute?: {means: GraphDataView<AttributeFormat>; counts: GraphDataView<'uint32'>};
    /** Optional one-row packed uint32 certificate covering this whole part. */
    status?: GPUCompletenessStatusPort;
  }[];
  /** Caller-owned result views; their contents are written by the graph. */
  output: GPUPointCloudVoxelMergePackedOutput;
};

type PointCloudVoxelChunkedProps<Value> =
  Value extends GraphDataView<infer Format>
    ? GraphDataView<Format> | GraphVectorView<Format>
    : Value extends readonly (infer Element)[]
      ? readonly PointCloudVoxelChunkedProps<Element>[]
      : Value extends object
        ? {[Key in keyof Value]: PointCloudVoxelChunkedProps<Value[Key]>}
        : Value;

/** All voxel-aligned fields accept identical ordered chunks; parts stay disjoint sufficient statistics. */
type GPUPointCloudVoxelMergePackedPart = GPUPointCloudVoxelMergePackedProps['parts'][number];

export type GPUPointCloudVoxelMergeProps = Omit<
  PointCloudVoxelChunkedProps<GPUPointCloudVoxelMergePackedProps>,
  'parts'
> & {
  parts: readonly (PointCloudVoxelChunkedProps<Omit<GPUPointCloudVoxelMergePackedPart, 'status'>> &
    Pick<GPUPointCloudVoxelMergePackedPart, 'status'>)[];
};

/** Caller-owned voxel statistics with identical ordered chunks for every field. */
export type GPUPointCloudVoxelMergeOutput =
  PointCloudVoxelChunkedProps<GPUPointCloudVoxelMergePackedOutput>;

/** `GPUPointCloudVoxelMerge` status bit 1: the merged count overflows uint32. */
export const GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_COUNT_OVERFLOW = 1;
/** `GPUPointCloudVoxelMerge` status bit 2: a global representative row ID overflows. */
export const GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_REPRESENTATIVE_OVERFLOW = 2;
/** `GPUPointCloudVoxelMerge` status bit 4: a supplied part certificate differs from 1. */
export const GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE = 4;

const CONSTRUCTION_FIELDS = [
  'id',
  'partitionPolicy',
  'parts',
  'output'
] as const satisfies readonly (keyof GPUPointCloudVoxelMergeProps)[];
const OUTPUT_FIELDS = [
  'counts',
  'centroids',
  'representatives',
  'attribute',
  'status'
] as const satisfies readonly (keyof GPUPointCloudVoxelMergeProps['output'])[];

const PART_FIELDS = [
  'counts',
  'centroids',
  'representatives',
  'sourceRowOffset',
  'attribute',
  'status'
] as const satisfies readonly (keyof GPUPointCloudVoxelMergeProps['parts'][number])[];
const ATTRIBUTE_FIELDS = ['means', 'counts'] as const satisfies readonly (keyof NonNullable<
  GPUPointCloudVoxelMergeOutput['attribute']
>)[];
type VoxelAttributeSnapshot = Readonly<
  Pick<NonNullable<GPUPointCloudVoxelMergeOutput['attribute']>, (typeof ATTRIBUTE_FIELDS)[number]>
>;
type VoxelPartSnapshot = Readonly<
  Pick<
    GPUPointCloudVoxelMergeProps['parts'][number],
    Exclude<(typeof PART_FIELDS)[number], 'attribute'>
  > & {
    attribute?: VoxelAttributeSnapshot;
  }
>;

type GPUPointCloudVoxelMergeSnapshot = Readonly<
  Pick<
    GPUPointCloudVoxelMergeProps,
    Exclude<(typeof CONSTRUCTION_FIELDS)[number], 'output' | 'parts'>
  > & {
    parts: readonly VoxelPartSnapshot[];
    output: Readonly<
      Pick<GPUPointCloudVoxelMergeOutput, Exclude<(typeof OUTPUT_FIELDS)[number], 'attribute'>> & {
        attribute?: VoxelAttributeSnapshot;
      }
    >;
  }
>;

function getVoxelFieldDescriptors(path: string, hasAttribute: boolean) {
  return {
    [`${path}.counts`]: VOXEL_COUNT_PORT,
    [`${path}.centroids`]: VOXEL_CENTROID_PORT,
    [`${path}.representatives`]: VOXEL_COUNT_PORT,
    ...(hasAttribute
      ? {
          [`${path}.attribute.means`]: VOXEL_ATTRIBUTE_MEAN_PORT,
          [`${path}.attribute.counts`]: VOXEL_COUNT_PORT
        }
      : {})
  };
}

/** Explicit associative sufficient-statistic merge; no concatenation or halo deduplication is inferred. */
export class GPUPointCloudVoxelMerge implements GPUCommandNodeProducer {
  readonly props: GPUPointCloudVoxelMergeSnapshot;
  readonly id: string;
  readonly estimatedCommandNodeCount: number;
  private readonly chunkContributors?: readonly GPUPointCloudVoxelMerge[];
  private readonly chunkViews?: GraphChunkDispatchViews;
  constructor(inputProps: GPUPointCloudVoxelMergeProps) {
    const captured = captureConstructionFields(inputProps, CONSTRUCTION_FIELDS);
    this.id = captured.id ?? 'gpu-pointcloud-voxel-merge';
    validateRequirement(
      this.id,
      captured.output !== undefined && captured.output !== null,
      'output must be given'
    );
    validateRequirement(this.id, Array.isArray(captured.parts), 'parts must be an array');
    const output = captureConstructionFields(captured.output, OUTPUT_FIELDS);
    const props = Object.freeze({
      ...captured,
      parts: Object.freeze(
        Array.from(captured.parts, (part, index) => {
          validateRequirement(
            this.id,
            part !== null && typeof part === 'object',
            `parts[${index}] must be given as a part descriptor`
          );
          const captured = captureConstructionFields(part, PART_FIELDS);
          return Object.freeze({
            ...captured,
            attribute: captured.attribute
              ? captureConstructionFields(captured.attribute, ATTRIBUTE_FIELDS)
              : undefined,
            status: captured.status
              ? captureConstructionFields(captured.status, ['complete'])
              : undefined
          });
        })
      ),
      output: Object.freeze({
        ...output,
        attribute: output.attribute
          ? captureConstructionFields(output.attribute, ATTRIBUTE_FIELDS)
          : undefined
      })
    });
    this.props = props;
    validateRequirement(
      this.id,
      props.partitionPolicy === 'disjoint-owned-rows',
      "partitionPolicy must be 'disjoint-owned-rows'"
    );
    validateCapacity(this.id, 'parts.length', props.parts.length);
    const outputViews = {
      'output.counts': props.output.counts,
      'output.centroids': props.output.centroids,
      'output.representatives': props.output.representatives,
      'output.status': props.output.status,
      'output.attribute.means': props.output.attribute?.means,
      'output.attribute.counts': props.output.attribute?.counts
    };
    const inputViews = Object.fromEntries(
      props.parts.flatMap((part, index) => [
        [`parts[${index}].counts`, part.counts],
        [`parts[${index}].centroids`, part.centroids],
        [`parts[${index}].representatives`, part.representatives],
        [`parts[${index}].attribute.means`, part.attribute?.means],
        [`parts[${index}].attribute.counts`, part.attribute?.counts]
      ])
    );
    const views = {...outputViews, ...inputViews};
    const partStatusViews = Object.fromEntries(
      props.parts.map(
        (part, index) => [`parts[${index}].status.complete`, part.status?.complete] as const
      )
    );
    const descriptors = {
      ...getVoxelFieldDescriptors('output', Boolean(props.output.attribute)),
      'output.status': VOXEL_COUNT_PORT,
      ...Object.fromEntries(
        props.parts.flatMap((part, index) =>
          Object.entries(getVoxelFieldDescriptors(`parts[${index}]`, Boolean(part.attribute)))
        )
      )
    };
    validateGraphPorts(this.id, views, descriptors);
    for (const [partIndex, part] of props.parts.entries()) {
      const name = `parts[${partIndex}]`;
      validateCapacity(this.id, `${name}.sourceRowOffset`, part.sourceRowOffset, 0, 0xfffffffe);
      const complete = part.status?.complete;
      if (complete !== undefined) {
        const path = `${name}.status.complete`;
        validateGraphPorts(
          this.id,
          {[path]: complete},
          {
            [path]: {required: true, viewType: 'data', formats: ['uint32']}
          }
        );
        validateSinglePackedView(complete, ['uint32'], `${this.id} ${path}`);
        validateViewLength(this.id, path, complete, 1);
      }
      validateRequirement(
        this.id,
        Boolean(part.attribute) === Boolean(props.output.attribute),
        `${name}.attribute must be present exactly when output.attribute is`
      );
      if (part.attribute && props.output.attribute) {
        validateRequirement(
          this.id,
          part.attribute.means.format === props.output.attribute.means.format,
          `${name}.attribute.means must have the format of output.attribute.means`
        );
      }
    }
    if (Object.values(views).some(view => isGraphVectorView(view))) {
      const plan = planGraphChunkDispatch(this.id, views);
      // Each packed child validates its dispatch groups with the exact formats. Check logical
      // overlap across all chunks here, including views bound by different children.
      validatePointCloudChunkViews(
        this.id,
        plan,
        Object.keys(inputViews),
        Object.keys(outputViews),
        partStatusViews,
        []
      );
      this.chunkViews = {...views, ...partStatusViews};
      this.chunkContributors = plan.chunks.map(
        chunk =>
          new GPUPointCloudVoxelMerge({
            id: `${this.id}-chunk-${chunk.chunkIndex}`,
            partitionPolicy: props.partitionPolicy,
            output: {
              counts: chunk.views['output.counts'],
              centroids: chunk.views['output.centroids'],
              representatives: chunk.views['output.representatives'],
              status: chunk.views['output.status'],
              ...(props.output.attribute
                ? {
                    attribute: {
                      means: chunk.views['output.attribute.means'],
                      counts: chunk.views['output.attribute.counts']
                    }
                  }
                : {})
            },
            parts: props.parts.map((part, index) => ({
              sourceRowOffset: part.sourceRowOffset,
              status: part.status,
              counts: chunk.views[`parts[${index}].counts`],
              centroids: chunk.views[`parts[${index}].centroids`],
              representatives: chunk.views[`parts[${index}].representatives`],
              ...(part.attribute
                ? {
                    attribute: {
                      means: chunk.views[`parts[${index}].attribute.means`],
                      counts: chunk.views[`parts[${index}].attribute.counts`]
                    }
                  }
                : {})
            }))
          } as GPUPointCloudVoxelMergePackedProps)
      );
      this.estimatedCommandNodeCount = this.chunkContributors.reduce(
        (count, contributor) =>
          count +
          (contributor.props.output.counts.length ? contributor.estimatedCommandNodeCount : 0),
        0
      );
      validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
      return;
    }
    const packedProps = props as GPUPointCloudVoxelMergePackedProps;
    this.estimatedCommandNodeCount = packedProps.output.counts.length
      ? 2 +
        (packedProps.output.attribute ? 2 : 0) +
        packedProps.parts.length * (packedProps.output.attribute ? 6 : 4) +
        // The completeness dispatch adds its runtime parameter upload and compute node.
        2 * Object.values(partStatusViews).filter(Boolean).length
      : 0;
    validateCommandNodeBudget(this.id, this.estimatedCommandNodeCount);
    const lastPart = packedProps.parts.at(-1)!;
    const metadataInputs = Object.fromEntries(
      packedProps.parts.flatMap((part, index) => [
        [`count ${index}`, part.counts],
        [`representative ${index}`, part.representatives]
      ])
    );
    validatePointCloudPackedViews(
      this.id,
      {...inputViews, ...partStatusViews} as Record<string, GraphDataView | undefined>,
      outputViews as Record<string, GraphDataView | undefined>,
      [
        {
          inputs: {counts: lastPart.counts, representatives: lastPart.representatives},
          outputs: {
            counts: packedProps.output.counts,
            representatives: packedProps.output.representatives,
            status: packedProps.output.status
          }
        },
        {
          inputs: {...metadataInputs, ...partStatusViews},
          outputs: {status: packedProps.output.status}
        },
        {
          inputs: {counts: lastPart.counts, centroids: lastPart.centroids},
          outputs: {centroids: packedProps.output.centroids}
        },
        ...(packedProps.output.attribute
          ? [
              {
                inputs: {
                  attributeCounts: lastPart.attribute?.counts,
                  attributeMeans: lastPart.attribute?.means
                },
                outputs: {
                  attributeCounts: packedProps.output.attribute.counts,
                  attributeMeans: packedProps.output.attribute.means
                }
              }
            ]
          : [])
      ],
      descriptors
    );
    const length = packedProps.output.counts.length;
    validateViewLength(this.id, 'output.centroids', packedProps.output.centroids, length);
    validateViewLength(
      this.id,
      'output.representatives',
      packedProps.output.representatives,
      length
    );
    validateViewLength(this.id, 'output.status', packedProps.output.status, length);
    if (packedProps.output.attribute) {
      validateViewLength(
        this.id,
        'output.attribute.means',
        packedProps.output.attribute.means,
        length
      );
      validateViewLength(
        this.id,
        'output.attribute.counts',
        packedProps.output.attribute.counts,
        length
      );
    }
    for (const [partIndex, part] of packedProps.parts.entries()) {
      const name = `parts[${partIndex}]`;
      validateViewLength(this.id, `${name}.counts`, part.counts, length);
      validateViewLength(this.id, `${name}.centroids`, part.centroids, length);
      validateViewLength(this.id, `${name}.representatives`, part.representatives, length);
      if (part.attribute) {
        validateViewLength(this.id, `${name}.attribute.means`, part.attribute.means, length);
        validateViewLength(this.id, `${name}.attribute.counts`, part.attribute.counts, length);
      }
    }
  }
  getCommandNodes<Parameters>(
    graph: GPUCommandGraph<Parameters>
  ): readonly GPUCommandNode<Parameters>[] {
    if (this.chunkContributors) {
      if (!this.estimatedCommandNodeCount) return [];
      validateGraphChunkBindingRanges(graph, this.id, this.chunkViews!);
      validatePointCloudDispatchParameterBindings(
        graph,
        this.id,
        POINT_CLOUD_VOXEL_MAXIMUM_DISPATCH_WORD_COUNT,
        1
      );
      for (const contributor of this.chunkContributors)
        validatePointCloudScratchBindings(graph, this.id, {
          'chunked voxel means': contributor.props.output.centroids.length * 12,
          'chunked voxel attribute means': contributor.props.output.attribute
            ? contributor.props.output.attribute.means.length *
              contributor.props.output.attribute.means.rowByteLength
            : 0
        });
      return this.chunkContributors.flatMap(contributor =>
        contributor.props.output.counts.length ? [...contributor.getCommandNodes(graph)] : []
      );
    }
    const {
      parts,
      output: {counts, centroids, representatives, status, attribute}
    } = this.props as GPUPointCloudVoxelMergePackedProps;
    if (!counts.length) return [];
    validateGraphChunkBindingRanges(graph, this.id, {
      counts,
      centroids,
      representatives,
      status,
      'attribute.means': attribute?.means,
      'attribute.counts': attribute?.counts,
      ...Object.fromEntries(
        parts.flatMap((part, partIndex) => [
          [`parts[${partIndex}].counts`, part.counts],
          [`parts[${partIndex}].centroids`, part.centroids],
          [`parts[${partIndex}].representatives`, part.representatives],
          [`parts[${partIndex}].status.complete`, part.status?.complete],
          [`parts[${partIndex}].attribute.means`, part.attribute?.means],
          [`parts[${partIndex}].attribute.counts`, part.attribute?.counts]
        ])
      )
    });
    validatePointCloudScratchBindings(graph, this.id, {
      'voxel counts, representatives and status': counts.length * 4,
      'voxel means': counts.length * 12,
      'voxel attribute means': attribute
        ? attribute.means.length * attribute.means.rowByteLength
        : 0
    });
    validatePointCloudDispatchParameterBindings(
      graph,
      this.id,
      POINT_CLOUD_VOXEL_MAXIMUM_DISPATCH_WORD_COUNT,
      1
    );
    const nodes: GPUCommandNode<Parameters>[] = [];
    let previousCounts = createTransientView(
      graph,
      `${this.id}-count-initial`,
      'uint32',
      counts.length
    );
    let previousMeans = createTransientView(
      graph,
      `${this.id}-mean-initial`,
      'float32x3',
      counts.length
    );
    let previousRepresentatives = createTransientView(
      graph,
      `${this.id}-representative-initial`,
      'uint32',
      counts.length
    );
    const previousStatus = status;
    nodes.push(
      ...getPointCloudRuntimeKernelNodes(graph, {
        id: `${this.id}-clear`,
        length: counts.length,
        inputs: {},
        outputs: {previousCounts, previousMeans, previousRepresentatives, previousStatus},
        body: 'writePreviousCounts(index,0u);writePreviousMeans(index,vec3f(0.0));writePreviousRepresentatives(index,0xffffffffu);writePreviousStatus(index,0u);'
      })
    );
    const components = Number(attribute?.means.format.match(/x([234])$/)?.[1] ?? 1);
    let previousAttributeCount = attribute
      ? createTransientView(graph, `${this.id}-attribute-count-initial`, 'uint32', counts.length)
      : undefined;
    let previousAttributeMean = attribute
      ? createTransientView(
          graph,
          `${this.id}-attribute-mean-initial`,
          'float32',
          counts.length * components
        )
      : undefined;

    if (previousAttributeCount && previousAttributeMean)
      nodes.push(
        ...getPointCloudRuntimeKernelNodes(graph, {
          id: `${this.id}-attribute-clear`,
          length: counts.length,
          inputs: {},
          outputs: {count: previousAttributeCount, mean: previousAttributeMean},
          body: `writeCount(index,0u);${Array.from({length: components}, (_, component) => `writeMean(index * ${components}u + ${component}u, 0.0);`).join('')}`
        })
      );
    parts.forEach((part, partIndex) => {
      const complete = part.status?.complete;
      if (complete) {
        nodes.push(
          ...getPointCloudRuntimeKernelNodes(graph, {
            id: `${this.id}-part-completeness-${partIndex}`,
            length: counts.length,
            inputs: {complete},
            outputs: {status},
            body: `if (readComplete(0u) != 1u) {
  writeStatus(index, readStatus(index) | ${GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_INPUT_INCOMPLETE}u);
}`
          })
        );
      }
      const final = partIndex === parts.length - 1;
      const nextCounts = final
        ? counts
        : createTransientView(graph, `${this.id}-count-${partIndex}`, 'uint32', counts.length);
      const nextMeans = final
        ? centroids
        : createTransientView(graph, `${this.id}-mean-${partIndex}`, 'float32x3', counts.length);
      const nextRepresentatives = final
        ? representatives
        : createTransientView(
            graph,
            `${this.id}-representative-${partIndex}`,
            'uint32',
            counts.length
          );
      const nextStatus = status;
      nodes.push(
        ...getPointCloudRuntimeKernelNodes(graph, {
          id: `${this.id}-metadata-${partIndex}`,
          length: counts.length,
          inputs: {
            previousCounts,
            previousRepresentatives,
            partCounts: part.counts,
            partRepresentatives: part.representatives
          },
          outputs: {nextCounts, nextRepresentatives, nextStatus},
          runtimeWords: [part.sourceRowOffset],
          body: `let first=readPreviousCounts(index);let second=readPartCounts(index);let overflow=first>0xffffffffu-second;let representative=readPartRepresentatives(index);let invalid=second>0u&&representative>=0xffffffffu-readDispatchParameter(0u);writeNextCounts(index,first+second);writeNextRepresentatives(index,min(readPreviousRepresentatives(index),select(0xffffffffu,representative+readDispatchParameter(0u),second>0u&&!invalid)));writeNextStatus(index,readNextStatus(index)|select(0u,${GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_COUNT_OVERFLOW}u,overflow)|select(0u,${GPU_POINT_CLOUD_VOXEL_MERGE_STATUS_REPRESENTATIVE_OVERFLOW}u,invalid));`
        })
      );
      nodes.push(
        ...getPointCloudRuntimeKernelNodes(graph, {
          id: `${this.id}-centroid-${partIndex}`,
          length: counts.length,
          inputs: {
            firstCounts: previousCounts,
            firstMeans: previousMeans,
            secondCounts: part.counts,
            secondMeans: part.centroids
          },
          outputs: {nextMeans},
          declarations: VOXEL_WEIGHTED_MEAN_WGSL,
          body: `let first=f32(readFirstCounts(index));let second=f32(readSecondCounts(index));var mean=readFirstMeans(index);if(second>0.0){${getVoxelWeightedMeanSource(3, 'first', 'second', 'readSecondMeans(index)')}}writeNextMeans(index,mean);`
        })
      );
      if (attribute && part.attribute && previousAttributeCount && previousAttributeMean) {
        const nextAttributeCount = final
          ? attribute.counts
          : createTransientView(
              graph,
              `${this.id}-attribute-count-${partIndex}`,
              'uint32',
              counts.length
            );
        const nextAttributeMean = final
          ? flattenPointCloudAttribute(graph, attribute.means, this.id)
          : createTransientView(
              graph,
              `${this.id}-attribute-mean-${partIndex}`,
              'float32',
              counts.length * components
            );
        nodes.push(
          ...getPointCloudRuntimeKernelNodes(graph, {
            id: `${this.id}-attribute-${partIndex}`,
            length: counts.length,
            inputs: {
              firstCounts: previousAttributeCount,
              firstMeans: previousAttributeMean,
              secondCounts: part.attribute.counts,
              secondMeans: flattenPointCloudAttribute(graph, part.attribute.means, this.id)
            },
            outputs: {nextAttributeCount, nextAttributeMean},
            declarations: VOXEL_WEIGHTED_MEAN_WGSL,
            body: `let first=readFirstCounts(index);let second=readSecondCounts(index);var mean=${readPointCloudAttribute('FirstMeans', 'index', components)};if(second>0u){${getVoxelWeightedMeanSource(components, 'f32(first)', 'f32(second)', readPointCloudAttribute('SecondMeans', 'index', components))}}writeNextAttributeCount(index,first+second);${writePointCloudAttribute('NextAttributeMean', 'index', 'mean', components)}`
          })
        );
        previousAttributeCount = nextAttributeCount;
        previousAttributeMean = nextAttributeMean;
      }
      previousCounts = nextCounts;
      previousMeans = nextMeans;
      previousRepresentatives = nextRepresentatives;
    });
    return nodes;
  }
}
