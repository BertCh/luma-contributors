// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {validateLandscapeViews} from '../landscape-ecology/landscape-validation';
import {captureUrbanLandscapeDestinations} from '../landscape-ecology/urban-landscape-destinations';
import {
  measureBuildingStructures,
  validateBuildingStructures,
  type GPUBuildingStructureGeometry
} from './building-structures';
import {validateProvidedRecipeViews} from '../landscape-ecology/urban-landscape-recipe-validation';
import type {GPUCommandGraph, GPUGraphDataView as GraphDataView} from '@luma.gl/graph/api';
import type {GPUSharedPathsOutput} from '../line-clip/gpu-shared-paths';
import type {GPUCompletenessStatusPort} from '../../analysis-core/contracts/status';
import type {GPUPolygonOverlayOutput} from '../polygon-overlay/index';
import {createRecipeKernelNode, getRecipeView} from '../recipes/expansion-recipe-utils';
import {addPreparedRecipe} from '../recipes/prepared-recipe';
import {IS_FINITE_VALUE_WGSL} from '../../analysis-core/kernels/wgsl-common';
import {
  validateGraphViewsBelongToGraph,
  validateRequirement,
  validateViewLength
} from '../../analysis-core/kernels/gpu-contributor-utils';

/**
 * Most buildings: the pair table holds buildings squared float32x4 rows (16 MiB at this limit) and
 * the component kernel walks the upper triangle of that table with one thread.
 */
export const BUILDING_ADJACENCY_MAXIMUM_BUILDING_COUNT = 1024;

export type GPUBuildingAdjacencyOutput = {
  /** `float32x4`, `count` squared rows: shared length, axial angle, adjacency flag, validity. */
  pairs: GraphDataView<'float32x4'>;
  /** `float32`, one row per shared-path run: run length. */
  lengths: GraphDataView<'float32'>;
  /** `float32x4`, one row per building: shared length, cardinal angle, mean neighbor difference, structure perimeter. */
  morphology: GraphDataView<'float32x4'>;
  /** `uint32`, one row per building: lowest building row of its adjacency component. */
  components: GraphDataView<'uint32'>;
  /** `uint32`, one row: one when the shared-path result is complete. */
  complete: GraphDataView<'uint32'>;
  /** `float32`, one row per building, only with `structures`: exterior perimeter of its structure. */
  structurePerimeters: GraphDataView<'float32'>;
};

export type GPUBuildingAdjacencyProps = {
  id?: string;
  /** Existing GPUSharedPaths result between building boundary lines; each unordered pair supplied once. */
  sharedPaths: GPUSharedPathsOutput;
  /** Maps the common boundary-line row order to stable building rows. */
  lineBuildingIds: GraphDataView<'uint32'>;
  /** Axial radians, typically from the existing shape descriptor. NaN preserves missing orientation. */
  orientations: GraphDataView<'float32'>;
  /** Optional explicit Queen/custom neighborhood; absent means positive shared walls. */
  contiguity?: GraphDataView<'uint32x2'>;
} & (
  | {
      /** Enables union and exterior-perimeter analysis on the supplied upstream geometry. */
      structures: GPUBuildingStructureGeometry;
      /** Caller-owned result views. Omitted views are graph-owned transients. */
      output?: Partial<GPUBuildingAdjacencyOutput>;
    }
  | {
      structures?: undefined;
      /** Caller-owned result views. Omitted views are graph-owned transients. */
      output?: Partial<Omit<GPUBuildingAdjacencyOutput, 'structurePerimeters'>> & {
        structurePerimeters?: never;
      };
    }
);

/** Shared-wall adjacency and axial alignment from the existing shared-path topology contributor. */
export function addBuildingAdjacencyRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUBuildingAdjacencyProps
) {
  return addPreparedRecipe(graph, props, declareBuildingAdjacencyRecipe);
}

function declareBuildingAdjacencyRecipe<Parameters>(
  graph: GPUCommandGraph<Parameters>,
  props: GPUBuildingAdjacencyProps
) {
  const id = props.id ?? 'building-adjacency';
  const count = props.orientations.length;
  const {runs, status} = props.sharedPaths;
  validateRequirement(
    id,
    count > 0 && count <= BUILDING_ADJACENCY_MAXIMUM_BUILDING_COUNT,
    `orientations must have between 1 and ${BUILDING_ADJACENCY_MAXIMUM_BUILDING_COUNT} rows`
  );
  validateRequirement(
    id,
    props.lineBuildingIds.length > 0,
    'lineBuildingIds must have at least 1 row'
  );
  validateViewLength(
    id,
    'sharedPaths.runs.rightSourceIds',
    runs.rightSourceIds,
    runs.leftSourceIds.length
  );
  validateViewLength(id, 'sharedPaths.runs.offsets', runs.offsets, runs.leftSourceIds.length + 1);
  const output = captureUrbanLandscapeDestinations(id, {output: props.output}, [
    'pairs',
    'lengths',
    'morphology',
    'components',
    'complete',
    'structurePerimeters'
  ]);
  validateRequirement(
    id,
    output?.structurePerimeters === undefined || Boolean(props.structures),
    'output.structurePerimeters requires structures'
  );
  const geometry = props.structures?.geometry;
  const inputs = {
    'sharedPaths.runs.positions': runs.positions,
    'sharedPaths.runs.offsets': runs.offsets,
    'sharedPaths.runs.leftSourceIds': runs.leftSourceIds,
    'sharedPaths.runs.rightSourceIds': runs.rightSourceIds,
    'sharedPaths.runs.forward': runs.forward,
    'sharedPaths.status.count': status.count,
    'sharedPaths.status.overflow': status.overflow,
    'sharedPaths.status.uncertainCount': status.uncertainCount,
    'sharedPaths.status.candidateOverflow': status.candidateOverflow,
    'sharedPaths.status.requiredCount': status.requiredCount,
    'sharedPaths.status.vertexCount': status.vertexCount,
    'sharedPaths.status.requiredVertexCount': status.requiredVertexCount,
    lineBuildingIds: props.lineBuildingIds,
    orientations: props.orientations,
    contiguity: props.contiguity,
    'structures.geometry.positions': geometry?.positions,
    'structures.geometry.featureOffsets': geometry?.featureOffsets,
    'structures.geometry.polygonOffsets': geometry?.polygonOffsets,
    'structures.geometry.ringOffsets': geometry?.ringOffsets
  };
  validateGraphViewsBelongToGraph(id, graph, Object.values(inputs));
  if (output) {
    // Compare logical ranges across the recipe. Each kernel checks its own co-bound views.
    validateLandscapeViews(
      id,
      inputs,
      Object.fromEntries(Object.entries(output).map(([name, view]) => [`output.${name}`, view])),
      []
    );
  }
  validateProvidedRecipeViews(graph, [
    [`${id}-run-lengths`, 'float32', runs.leftSourceIds.length, output?.lengths],
    [`${id}-pairs`, 'float32x4', count * count, output?.pairs],
    [`${id}-complete`, 'uint32', 1, output?.complete],
    [`${id}-components`, 'uint32', count, output?.components],
    [`${id}-morphology`, 'float32x4', count, output?.morphology]
  ]);
  if (props.structures) {
    validateBuildingStructures(graph, id, count, props.structures, output?.structurePerimeters);
  }
  const lengths = getRecipeView(
    graph,
    `${id}-run-lengths`,
    'float32',
    runs.leftSourceIds.length,
    output?.lengths
  );
  const pairs = getRecipeView(graph, `${id}-pairs`, 'float32x4', count * count, output?.pairs);
  const complete = getRecipeView(graph, `${id}-complete`, 'uint32', 1, output?.complete);
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-evidence`,
      operation: id,
      invocationCount: 1,
      bindings: [
        {name: 'count', view: status.count, type: 'u32', access: 'read'},
        ...(status.overflow
          ? [
              {
                name: 'overflow',
                view: status.overflow,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(status.uncertainCount
          ? [
              {
                name: 'uncertain',
                view: status.uncertainCount,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        ...(
          ['candidateOverflow', 'requiredCount', 'vertexCount', 'requiredVertexCount'] as const
        ).flatMap(name =>
          status[name]
            ? [{name, view: status[name]!, type: 'u32' as const, access: 'read' as const}]
            : []
        ),
        {name: 'complete', view: complete, type: 'u32', access: 'read_write'}
      ],
      body: `complete[completeOffset]=u32(count[countOffset]<=${runs.leftSourceIds.length}u${status.overflow ? '&&overflow[overflowOffset]==0u' : ''}${status.uncertainCount ? '&&uncertain[uncertainOffset]==0u' : ''}${status.candidateOverflow ? '&&candidateOverflow[candidateOverflowOffset]==0u' : ''}${status.requiredCount ? '&&requiredCount[requiredCountOffset]<=count[countOffset]' : ''}${status.vertexCount ? `&&vertexCount[vertexCountOffset]<=${runs.positions.length}u` : ''}${status.requiredVertexCount ? `&&requiredVertexCount[requiredVertexCountOffset]<=${status.vertexCount ? 'vertexCount[vertexCountOffset]' : `${runs.positions.length}u`}` : ''});`
    })
  );
  // Without the producer's aggregate loss word, count alone only describes fitting runs.
  // Keep the input optional, but publish an uncertified result instead of proving completeness.
  if (
    !status.overflow &&
    !(
      status.requiredCount &&
      status.vertexCount &&
      status.requiredVertexCount &&
      status.candidateOverflow &&
      status.uncertainCount
    )
  )
    graph.add(
      createRecipeKernelNode(graph, {
        id: `${id}-uncertified-shared-paths`,
        operation: id,
        invocationCount: 1,
        bindings: [{name: 'certificate', view: complete, type: 'u32', access: 'read_write'}],
        body: 'certificate[certificateOffset]=0u;'
      })
    );
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-measure-paths`,
      operation: id,
      invocationCount: runs.leftSourceIds.length,
      bindings: [
        {name: 'positions', view: runs.positions, type: 'f32', access: 'read'},
        {name: 'offsets', view: runs.offsets, type: 'u32', access: 'read'},
        {name: 'count', view: status.count, type: 'u32', access: 'read'},
        {name: 'output', view: lengths, type: 'f32', access: 'read_write'}
      ],
      body: `var length=0.0;if(index<count[countOffset]){let start=offsets[offsetsOffset+index];let end=offsets[offsetsOffset+index+1u];if(start<=end&&end<=${runs.positions.length}u){for(var vertex=start+1u;vertex<end;vertex++){let first=positionsOffset+2u*(vertex - 1u);let second=positionsOffset+2u*vertex;length+=distance(vec2<f32>(positions[first],positions[first+1u]),vec2<f32>(positions[second],positions[second+1u]));}}else{length=bitcast<f32>(0x7fc00000u | (index & 0u));}}output[outputOffset+index]=length;`
    })
  );
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-pairs`,
      operation: id,
      invocationCount: count * count,
      declarations: IS_FINITE_VALUE_WGSL,
      bindings: [
        {name: 'left', view: runs.leftSourceIds, type: 'u32', access: 'read'},
        {name: 'right', view: runs.rightSourceIds, type: 'u32', access: 'read'},
        {name: 'owners', view: props.lineBuildingIds, type: 'u32', access: 'read'},
        {name: 'lengths', view: lengths, type: 'f32', access: 'read'},
        {name: 'orientations', view: props.orientations, type: 'f32', access: 'read'},
        {name: 'complete', view: complete, type: 'u32', access: 'read'},
        {name: 'output', view: pairs, type: 'f32', access: 'read_write'}
      ],
      body: `let first=index/${count}u;let second=index%${count}u;var sharedLength=0.0;var valid=complete[completeOffset]!=0u;
for(var run=0u;run<${runs.leftSourceIds.length}u;run++){
 let leftLine=left[leftOffset+run];let rightLine=right[rightOffset+run];if(leftLine==0xffffffffu&&rightLine==0xffffffffu){continue;}
 if(leftLine>=${props.lineBuildingIds.length}u||rightLine>=${props.lineBuildingIds.length}u){valid=false;continue;}
 let leftOwner=owners[ownersOffset+leftLine];let rightOwner=owners[ownersOffset+rightLine];valid=valid&&leftOwner<${count}u&&rightOwner<${count}u&&isFiniteValue(lengths[lengthsOffset+run]);
 if(first!=second&&((leftOwner==first&&rightOwner==second)||(leftOwner==second&&rightOwner==first))){sharedLength+=lengths[lengthsOffset+run];}
}
let firstAngle=orientations[orientationsOffset+first];let secondAngle=orientations[orientationsOffset+second];let difference=abs(firstAngle-secondAngle);let wrapped=difference-3.141592653589793*floor(difference/3.141592653589793);let angle=min(wrapped,3.141592653589793-wrapped);let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
output[outputOffset+4u*index]=select(missing,sharedLength,valid);output[outputOffset+4u*index+1u]=select(missing,angle,valid&&isFiniteValue(firstAngle)&&isFiniteValue(secondAngle));output[outputOffset+4u*index+2u]=select(missing,f32(sharedLength>0.0),valid);output[outputOffset+4u*index+3u]=f32(valid);`
    })
  );
  const components = getRecipeView(graph, `${id}-components`, 'uint32', count, output?.components);
  const morphology = getRecipeView(
    graph,
    `${id}-morphology`,
    'float32x4',
    count,
    output?.morphology
  );
  const neighbors = getRecipeView(graph, `${id}-neighbors`, 'uint32', count * count);
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-neighborhood`,
      operation: id,
      invocationCount: count * count,
      bindings: [
        {name: 'pairs', view: pairs, type: 'f32', access: 'read'},
        ...(props.contiguity
          ? [
              {
                name: 'contiguity',
                view: props.contiguity,
                type: 'u32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read_write'}
      ],
      body: `let first=index/${count}u;let second=index%${count}u;var adjacent=pairs[pairsOffset+4u*index+2u]>0.0;var neighborhoodValid=pairs[pairsOffset+4u*index+3u]!=0.0;${props.contiguity ? `adjacent=false;for(var edge=0u;edge<${props.contiguity.length}u;edge++){let left=contiguity[contiguityOffset+2u*edge];let right=contiguity[contiguityOffset+2u*edge+1u];neighborhoodValid=neighborhoodValid&&left<${count}u&&right<${count}u;adjacent=adjacent||((left==first&&right==second)||(left==second&&right==first));}` : ''}neighbors[neighborsOffset+index]=select(0xffffffffu,u32(first!=second&&adjacent),neighborhoodValid);`
    })
  );
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-components`,
      operation: id,
      invocationCount: 1,
      workgroupSize: 2,
      bindings: [
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
        {name: 'components', view: components, type: 'u32', access: 'read_write'}
      ],
      // Union-find over the upper triangle of the neighbor table in one thread: at most
      // BUILDING_ADJACENCY_MAXIMUM_BUILDING_COUNT squared / 2 pair visits. Roots are the lowest
      // building row of each component.
      body: `if(neighbors[neighborsOffset]==0xffffffffu){
  for(var vertex=0u;vertex<${count}u;vertex++){components[componentsOffset+vertex]=0xffffffffu;}
  return;
}
for(var vertex=0u;vertex<${count}u;vertex++){components[componentsOffset+vertex]=vertex;}
for(var first=0u;first<${count}u;first++){
  for(var second=first+1u;second<${count}u;second++){
    if(neighbors[neighborsOffset+first*${count}u+second]==0u){continue;}
    var left=first;
    var right=second;
    loop{let parent=components[componentsOffset+left];if(parent==left){break;}left=parent;}
    loop{let parent=components[componentsOffset+right];if(parent==right){break;}right=parent;}
    components[componentsOffset+max(left,right)]=min(left,right);
  }
}
for(var vertex=0u;vertex<${count}u;vertex++){
  var root=vertex;
  loop{let parent=components[componentsOffset+root];if(root==parent){break;}root=parent;}
  components[componentsOffset+vertex]=root;
}`
    })
  );
  // Named so the emitted declaration references the imported type, not an extensionless path.
  const structures:
    | {perimeters: GraphDataView<'float32'>; overlays: GPUPolygonOverlayOutput[]}
    | undefined = props.structures
    ? measureBuildingStructures(
        graph,
        id,
        components,
        props.structures,
        output?.structurePerimeters
      )
    : undefined;
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${id}-cardinal-alignment`,
      operation: id,
      invocationCount: count,
      declarations:
        IS_FINITE_VALUE_WGSL +
        `
fn cardinal(angle:f32)->f32{let quadrant=angle-1.5707963267948966*floor(angle/1.5707963267948966);return min(quadrant,1.5707963267948966-quadrant)*57.29577951308232;}
`,
      bindings: [
        {name: 'orientations', view: props.orientations, type: 'f32', access: 'read'},
        {name: 'pairs', view: pairs, type: 'f32', access: 'read'},
        {name: 'neighbors', view: neighbors, type: 'u32', access: 'read'},
        {name: 'complete', view: complete, type: 'u32', access: 'read'},
        ...(structures
          ? [
              {
                name: 'perimeters',
                view: structures.perimeters,
                type: 'f32' as const,
                access: 'read' as const
              }
            ]
          : []),
        {name: 'output', view: morphology, type: 'f32', access: 'read_write'}
      ],
      body: `let orientation=orientations[orientationsOffset+index];let own=cardinal(orientation);var sharedLength=0.0;var sum=0.0;var neighborCount=0.0;var neighborhoodValid=neighbors[neighborsOffset+index*${count}u+index]!=0xffffffffu;var valid=complete[completeOffset]!=0u&&isFiniteValue(orientation)&&neighborhoodValid;for(var other=0u;other<${count}u;other++){sharedLength+=pairs[pairsOffset+4u*(index*${count}u+other)];if(neighbors[neighborsOffset+index*${count}u+other]==1u){let angle=orientations[orientationsOffset+other];valid=valid&&isFiniteValue(angle);sum+=abs(own-cardinal(angle));neighborCount+=1.0;}}let missing=bitcast<f32>(0x7fc00000u | (index & 0u));output[outputOffset+4u*index]=select(missing,sharedLength,complete[completeOffset]!=0u);output[outputOffset+4u*index+1u]=select(missing,own,isFiniteValue(orientation));output[outputOffset+4u*index+2u]=select(missing,sum/max(1.0,neighborCount),valid);output[outputOffset+4u*index+3u]=${structures ? 'select(missing,perimeters[perimetersOffset+index],complete[completeOffset]!=0u&&neighborhoodValid)' : 'missing'};`
    })
  );
  /** Certifies the supplied shared-path runs, including their vertex and candidate coverage. */
  const sharedPathStatus: GPUCompletenessStatusPort & {complete: GraphDataView<'uint32'>} = {
    complete
  };
  return {
    outputs: {pairs, lengths, morphology, components},
    structures,
    status: sharedPathStatus,
    provenance: {
      sharedPaths: props.sharedPaths,
      lineBuildingIds: props.lineBuildingIds,
      orientations: props.orientations,
      orientationPeriod: Math.PI,
      cardinalOrientationUnits: 'degrees' as const,
      contiguity: props.contiguity,
      structures: props.structures
    }
  };
}
