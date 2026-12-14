// luma.gl
// SPDX-License-Identifier: MIT
// SPDX-FileCopyrightText: Copyright (c) vis.gl contributors

import {
  createTransientView,
  type GPUCommandGraph,
  type GPUGraphDataView as GraphDataView
} from '@luma.gl/graph/api';
import {GPUReduction} from '@luma.gl/graph/gpu-primitives';
import {
  createRecipeKernelNode,
  getRecipeView
} from '../../../src/gpu-spatial-analysis/recipes/expansion-recipe-utils';

const RETAINED_FINITE_WGSL = /* wgsl */ `
fn isFiniteValue(value: f32) -> bool { return (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u; }
`;

/**
 * Deterministic GPU stages retained from 98487ab5c8fd503a2815652c380a119a09c6d390
 * (landscape-ecology/segregation-counterfactual.ts and segregation-decomposition.ts).
 * Uses the original WGSL and reduction order with prevalidated test views. Keep this snapshot
 * independent of the production recipes so same-device comparisons detect shared arithmetic drift.
 */
export function addRetainedCounterfactual(
  graph: GPUCommandGraph,
  baseline: GraphDataView<'float32x2'>,
  final: GraphDataView<'float32x2'>,
  method: 'composition' | 'dual-composition' | 'share',
  output: {
    compositionOnly: GraphDataView<'float32x2'>;
    spatialOnly: GraphDataView<'float32x2'>;
    indices: GraphDataView<'float32'>;
    validity: GraphDataView<'uint32'>;
    decomposition: GraphDataView<'float32x4'>;
  }
): void {
  const id = 'retained-counterfactual';
  const count = baseline.length;
  const {compositionOnly, spatialOnly, indices, validity, decomposition} = output;
  for (let scenario = 0; scenario < 2; scenario++) {
    const own = scenario === 0 ? baseline : final;
    const other = scenario === 0 ? final : baseline;
    const output = scenario === 0 ? compositionOnly : spatialOnly;
    const scratch = getRecipeView(graph, `${id}-scratch-${scenario}`, 'float32', 6 * count);
    graph.add(
      createRecipeKernelNode(graph, {
        id: `${id}-quantile-${scenario}`,
        operation: id,
        invocationCount: 1,
        workgroupSize: 2,
        declarations:
          RETAINED_FINITE_WGSL +
          `
fn readOwn(unit:u32)->vec2<f32>{return vec2<f32>(scratch[scratchOffset+2u*unit],scratch[scratchOffset+2u*unit+1u]);}
fn readOther(unit:u32,group:u32)->f32{return scratch[scratchOffset+${2 * count}u+2u*unit+group];}
fn writeOther(unit:u32,group:u32,value:f32){scratch[scratchOffset+${2 * count}u+2u*unit+group]=value;}
fn readMapped(unit:u32)->vec2<f32>{return vec2<f32>(scratch[scratchOffset+${4 * count}u+2u*unit],scratch[scratchOffset+${4 * count}u+2u*unit+1u]);}
`,
        bindings: [
          {name: 'own', view: own, type: 'f32', access: 'read'},
          {name: 'other', view: other, type: 'f32', access: 'read'},
          {name: 'output', view: output, type: 'f32', access: 'read_write'},
          {name: 'scratch', view: scratch, type: 'f32', access: 'read_write'}
        ],
        body: `var ownTotal=vec2<f32>(0.0);var otherTotal=vec2<f32>(0.0);var valid=true;
for(var unit=0u;unit<${count}u;unit++){let first=vec2<f32>(own[ownOffset+2u*unit],own[ownOffset+2u*unit+1u]);let second=vec2<f32>(other[otherOffset+2u*unit],other[otherOffset+2u*unit+1u]);valid=valid&&all(first>=vec2<f32>(0.0))&&all(second>=vec2<f32>(0.0))&&isFiniteValue(first.x)&&isFiniteValue(first.y)&&isFiniteValue(second.x)&&isFiniteValue(second.y);ownTotal+=first;otherTotal+=second;}
valid=valid&&all(ownTotal>vec2<f32>(0.0))&&all(otherTotal>vec2<f32>(0.0))&&isFiniteValue(ownTotal.x)&&isFiniteValue(ownTotal.y)&&isFiniteValue(otherTotal.x)&&isFiniteValue(otherTotal.y);
for(var unit=0u;unit<${count}u;unit++){let first=vec2<f32>(own[ownOffset+2u*unit],own[ownOffset+2u*unit+1u]);let second=vec2<f32>(other[otherOffset+2u*unit],other[otherOffset+2u*unit+1u]);
${method === 'share' ? 'let firstValue=first/ownTotal;let secondValue=second/otherTotal;' : 'let firstValue=select(vec2<f32>(0.0),first/(first.x+first.y),first.x+first.y>0.0);let secondValue=select(vec2<f32>(0.0),second/(second.x+second.y),second.x+second.y>0.0);'}
scratch[scratchOffset+2u*unit]=firstValue.x;scratch[scratchOffset+2u*unit+1u]=firstValue.y;writeOther(unit,0u,secondValue.x);writeOther(unit,1u,secondValue.y);
}
for(var group=0u;group<2u;group++){for(var unit=1u;unit<${count}u;unit++){let value=readOther(unit,group);var insertion=unit;loop{if(insertion==0u||readOther(insertion-1u,group)<=value){break;}writeOther(insertion,group,readOther(insertion-1u,group));insertion--;}writeOther(insertion,group,value);}}
var correction=vec2<f32>(0.0);
for(var unit=0u;unit<${count}u;unit++){for(var group=0u;group<2u;group++){var less=0.0;var equal=0.0;let value=readOwn(unit)[group];for(var candidate=0u;candidate<${count}u;candidate++){less+=f32(readOwn(candidate)[group]<value);equal+=f32(readOwn(candidate)[group]==value);}let rank=(less+0.5*(equal+1.0))/${count}.0;let position=rank*${count - 1}.0;let lower=u32(floor(position));let upper=min(lower+1u,${count - 1}u);scratch[scratchOffset+${4 * count}u+2u*unit+group]=mix(readOther(lower,group),readOther(upper,group),fract(position));}correction+=readMapped(unit);}
let missing=bitcast<f32>(0x7fc00000u | (index & 0u));
for(var unit=0u;unit<${count}u;unit++){let total=own[ownOffset+2u*unit]+own[ownOffset+2u*unit+1u];var result=readMapped(unit)*total;
${method === 'composition' ? 'result.y=total-result.x;' : method === 'share' ? 'result=readMapped(unit)/correction*ownTotal;' : ''}
output[outputOffset+2u*unit]=select(missing,result.x,valid);output[outputOffset+2u*unit+1u]=select(missing,result.y,valid);}`
      })
    );
  }
  const populations = [baseline, compositionOnly, spatialOnly, final] as const;
  const decompositionId = `${id}-decomposition`;
  // Every index is built from reductions over the units: unit terms, totals, then the shares.
  for (let scenario = 0; scenario < 4; scenario++) {
    const prefix = `${decompositionId}-index-${scenario}`;
    const focal = createTransientView(graph, `${prefix}-focal`, 'float32', count);
    const complement = createTransientView(graph, `${prefix}-complement`, 'float32', count);
    const invalidUnits = createTransientView(graph, `${prefix}-invalid-units`, 'uint32', count);
    const dissimilarityTerms = createTransientView(graph, `${prefix}-terms`, 'float32', count);
    const focalTotal = createTransientView(graph, `${prefix}-focal-total`, 'float32', 1);
    const complementTotal = createTransientView(graph, `${prefix}-complement-total`, 'float32', 1);
    const invalidTotal = createTransientView(graph, `${prefix}-invalid-total`, 'uint32', 1);
    const dissimilarityTotal = createTransientView(graph, `${prefix}-total`, 'float32', 1);
    graph.add(
      createRecipeKernelNode(graph, {
        id: `${prefix}-units`,
        operation: decompositionId,
        invocationCount: count,
        declarations: RETAINED_FINITE_WGSL,
        bindings: [
          {name: 'population', view: populations[scenario], type: 'f32', access: 'read'},
          {name: 'focal', view: focal, type: 'f32', access: 'read_write'},
          {name: 'complement', view: complement, type: 'f32', access: 'read_write'},
          {name: 'invalidUnits', view: invalidUnits, type: 'u32', access: 'read_write'}
        ],
        body: `let counts=vec2<f32>(population[populationOffset+index*2u],population[populationOffset+index*2u+1u]);
focal[focalOffset+index]=counts.x;
complement[complementOffset+index]=counts.y;
invalidUnits[invalidUnitsOffset+index]=u32(!(isFiniteValue(counts.x)&&isFiniteValue(counts.y)&&all(counts>=vec2<f32>(0.0))));`
      })
    );
    for (const [name, input, total] of [
      ['focal', focal, focalTotal],
      ['complement', complement, complementTotal]
    ] as const) {
      graph.add(
        new GPUReduction({
          id: `${prefix}-${name}-sum`,
          input,
          output: total,
          operation: 'sum'
        }).getCommandNodes(graph)
      );
    }
    graph.add(
      new GPUReduction({
        id: `${prefix}-invalid-sum`,
        input: invalidUnits,
        output: invalidTotal,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    graph.add(
      createRecipeKernelNode(graph, {
        id: `${prefix}-shares`,
        operation: decompositionId,
        invocationCount: count,
        bindings: [
          {name: 'focal', view: focal, type: 'f32', access: 'read'},
          {name: 'complement', view: complement, type: 'f32', access: 'read'},
          {name: 'focalTotal', view: focalTotal, type: 'f32', access: 'read'},
          {name: 'complementTotal', view: complementTotal, type: 'f32', access: 'read'},
          {name: 'terms', view: dissimilarityTerms, type: 'f32', access: 'read_write'}
        ],
        body: `let shares=vec2<f32>(focal[focalOffset+index],complement[complementOffset+index])/vec2<f32>(focalTotal[focalTotalOffset],complementTotal[complementTotalOffset]);
terms[termsOffset+index]=0.5*abs(shares.x-shares.y);`
      })
    );
    graph.add(
      new GPUReduction({
        id: `${prefix}-dissimilarity-sum`,
        input: dissimilarityTerms,
        output: dissimilarityTotal,
        operation: 'sum'
      }).getCommandNodes(graph)
    );
    graph.add(
      createRecipeKernelNode(graph, {
        id: prefix,
        operation: decompositionId,
        invocationCount: 1,
        declarations: RETAINED_FINITE_WGSL,
        bindings: [
          {name: 'invalidTotal', view: invalidTotal, type: 'u32', access: 'read'},
          {name: 'focalTotal', view: focalTotal, type: 'f32', access: 'read'},
          {name: 'complementTotal', view: complementTotal, type: 'f32', access: 'read'},
          {name: 'dissimilarityTotal', view: dissimilarityTotal, type: 'f32', access: 'read'},
          {name: 'indices', view: indices, type: 'f32', access: 'read_write'},
          {name: 'validity', view: validity, type: 'u32', access: 'read_write'}
        ],
        body: `let totals=vec2<f32>(focalTotal[focalTotalOffset],complementTotal[complementTotalOffset]);
let valid=invalidTotal[invalidTotalOffset]==0u&&all(totals>vec2<f32>(0.0))&&isFiniteValue(totals.x)&&isFiniteValue(totals.y);
indices[indicesOffset+${scenario}u]=select(bitcast<f32>(0x7fc00000u | (index & 0u)),dissimilarityTotal[dissimilarityTotalOffset],valid);
validity[validityOffset+${scenario}u]=u32(valid);`
      })
    );
  }
  graph.add(
    createRecipeKernelNode(graph, {
      id: `${decompositionId}-shapley`,
      operation: decompositionId,
      invocationCount: 1,
      declarations: `
fn readOutput(row:u32)->vec4<f32>{return vec4<f32>(output[outputOffset+row*4u+0u],output[outputOffset+row*4u+1u],output[outputOffset+row*4u+2u],output[outputOffset+row*4u+3u]);}
fn writeOutput(row:u32,value:vec4<f32>){output[outputOffset+row*4u+0u]=value[0u];output[outputOffset+row*4u+1u]=value[1u];output[outputOffset+row*4u+2u]=value[2u];output[outputOffset+row*4u+3u]=value[3u];}
`,
      bindings: [
        {name: 'indices', view: indices, type: 'f32', access: 'read'},
        {name: 'output', view: decomposition, type: 'f32', access: 'read_write'}
      ],
      body: `let baseline=indices[indicesOffset];let compositionOnly=indices[indicesOffset+1u];let spatialOnly=indices[indicesOffset+2u];let finalValue=indices[indicesOffset+3u];
let composition=0.5*((compositionOnly-baseline)+(finalValue-spatialOnly));let spatial=0.5*((spatialOnly-baseline)+(finalValue-compositionOnly));let change=finalValue-baseline;
writeOutput(0u,vec4<f32>(change,composition,spatial,change-composition-spatial));`
    })
  );
}
