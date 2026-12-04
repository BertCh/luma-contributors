import{a as e,c as t,i as n,n as r,r as i,s as a,t as o}from"./categorical-permutation-wgsl-DTYwSgju.js";import{d as s}from"./construction-snapshot-DoJVhTks.js";import{r as c}from"./analysis-validation-error-CvcPbFHS.js";import{s as l}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as u,i as d}from"./weights-construction-snapshot-BSTQgOz3.js";import{r as f}from"./wgsl-common-BKrfDSni.js";import{n as p}from"./define-run-CmSjKmXo.js";import{h as m,t as h}from"./inputs-whB07slW.js";import{N as g}from"./pointer-overlay-BrluZLp7.js";import{f_ as _}from"./entry-preview-BpX85BBF.js";function v(e,t,n){let r=t*(t+1)/2,i=2*r+3,a=Math.max(1,e*(e-1)/2),s=Array.from({length:e},()=>`MISSING`).join(`, `);return{declarations:`
${o(e,t)}
${f}
const PAIR_COUNT: u32 = ${r}u;
const STRIDE: u32 = ${i}u;

fn getJoinCounts(
  labels: ptr<function, array<u32, ${e}>>,
  edges: ptr<function, array<u32, ${a}>>,
  edgeCount: u32
) -> array<u32, ${r}> {
  var counts: array<u32, ${r}>;
  for (var edge = 0u; edge < edgeCount; edge++) {
    let endpoints = (*edges)[edge];
    let left = (*labels)[endpoints / ROWS];
    let right = (*labels)[endpoints % ROWS];
    let second = max(left, right);
    let pair = second * (second + 1u) / 2u + min(left, right);
    counts[pair]++;
  }
  return counts;
}
fn getChiSquare(
  counts: ptr<function, array<u32, ${r}>>,
  expected: ptr<function, array<f32, ${r}>>
) -> f32 {
  var score = 0.0;
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    let mean = (*expected)[pair];
    if (mean > 0.0) {
      let difference = f32((*counts)[pair]) - mean;
      score += difference * difference / mean;
    }
  }
  return score;
}`,body:`
  let start = stateOffset + index * STRIDE;
  let missing = bitcast<u32>(getNaN());
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    state[start + pair] = 0u;
    state[start + PAIR_COUNT + pair] = missing;
  }
  state[start + 2u * PAIR_COUNT] = missing;
  state[start + 2u * PAIR_COUNT + 1u] = missing;
  state[start + 2u * PAIR_COUNT + 2u] = 0u;

  let focal = categories[categoriesOffset + index];
  if (inputState[inputStateOffset] != 0u || focal >= CATEGORIES) { return; }

  // The closed window comprises the focal row and its eligible outgoing neighbors.
  var rows: array<u32, ${e}>;
  var positions = array<u32, ${e}>(${s});
  var observedLabels: array<u32, ${e}>;
  var categorySizes: array<u32, ${t}>;
  rows[0] = index;
  positions[index] = 0u;
  observedLabels[0] = focal;
  categorySizes[focal] = 1u;
  var windowCount = 1u;
  let firstSlot = offsets[offsetsOffset + index];
  let lastSlot = offsets[offsetsOffset + index + 1u];
  for (var slot = firstSlot; slot < lastSlot; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    let label = categories[categoriesOffset + neighbor];
    let bits = bitcast<u32>(weights[weightsOffset + slot]);
    if (neighbor != index && label < CATEGORIES && bits > 0u && bits < 0x7f800000u) {
      rows[windowCount] = neighbor;
      positions[neighbor] = windowCount;
      observedLabels[windowCount] = label;
      categorySizes[label]++;
      windowCount++;
    }
  }
  if (windowCount < 2u) { return; }
  var adjacency: array<u32, ${e}>;
  for (var left = 0u; left < windowCount; left++) {
    let row = rows[left];
    let first = offsets[offsetsOffset + row];
    let last = offsets[offsetsOffset + row + 1u];
    for (var slot = first; slot < last; slot++) {
      let right = positions[neighbors[neighborsOffset + slot]];
      let bits = bitcast<u32>(weights[weightsOffset + slot]);
      if (right != MISSING && right != left && bits > 0u && bits < 0x7f800000u) {
        adjacency[min(left, right)] |= 1u << max(left, right);
      }
    }
  }
  var edges: array<u32, ${a}>;
  var edgeCount = 0u;
  for (var left = 0u; left < windowCount; left++) {
    for (var right = left + 1u; right < windowCount; right++) {
      if (((adjacency[left] >> right) & 1u) != 0u) {
        edges[edgeCount] = left * ROWS + right;
        edgeCount++;
      }
    }
  }
  if (edgeCount == 0u) { return; }

  var expected: array<f32, ${r}>;
  for (var second = 0u; second < CATEGORIES; second++) {
    let secondSize = categorySizes[second];
    for (var first = 0u; first <= second; first++) {
      let firstSize = categorySizes[first];
      let arrangements = select(
        2u * firstSize * secondSize,
        secondSize * (max(1u, secondSize) - 1u),
        first == second
      );
      let pair = second * (second + 1u) / 2u + first;
      expected[pair] = f32(edgeCount * arrangements) / f32(windowCount * (windowCount - 1u));
    }
  }

  var observed = getJoinCounts(&observedLabels, &edges, edgeCount);
  let chiSquare = getChiSquare(&observed, &expected);
  // Equal discrepancies can sum the same terms in a different category order.
  // Allow float32 roundoff across the at most 36 nonnegative terms in that comparison.
  let chiThreshold = chiSquare - 4.0e-6 * max(1.0, chiSquare);
  var greater: array<u32, ${r}>;
  var lesser: array<u32, ${r}>;
  var chiGreater = 0u;
  for (var replicate = 1u; replicate <= ${n}u; replicate++) {
    var permuted = observedLabels;
    shuffleCategories(&permuted, windowCount, 0x80000200u + index, replicate);
    var counts = getJoinCounts(&permuted, &edges, edgeCount);
    chiGreater += select(0u, 1u, getChiSquare(&counts, &expected) >= chiThreshold);
    for (var pair = 0u; pair < PAIR_COUNT; pair++) {
      greater[pair] += select(0u, 1u, counts[pair] >= observed[pair]);
      lesser[pair] += select(0u, 1u, counts[pair] <= observed[pair]);
    }
  }

  let denominator = f32(${n+1}u);
  for (var pair = 0u; pair < PAIR_COUNT; pair++) {
    state[start + pair] = observed[pair];
    if (expected[pair] > 0.0) {
      let probability = min(1.0, 2.0 * f32(1u + min(greater[pair], lesser[pair])) / denominator);
      state[start + PAIR_COUNT + pair] = bitcast<u32>(probability);
    }
  }
  state[start + 2u * PAIR_COUNT] = bitcast<u32>(chiSquare);
  state[start + 2u * PAIR_COUNT + 1u] = bitcast<u32>(f32(1u + chiGreater) / denominator);
  state[start + 2u * PAIR_COUNT + 2u] = 1u;`}}var y=class{id;props;rowCount;constructor(t){let r=u(t,[`id`,`weights`,`categories`,`categoryCount`,`permutationCount`,`parameters`,`output`]),i=u(r.output,[`joinCounts`,`joinPValues`,`chiSquare`,`pValues`,`validity`]),a=Object.freeze({...r,weights:d(r.weights),output:i}),o=a.id??`GPULocalCategoryConfiguration`;this.id=o,this.props=a,this.rowCount=n(o,a,32),c(o,!!(i.joinCounts&&i.joinPValues&&i.pValues),`output must supply joinCounts, joinPValues and pValues`);let s=a.categoryCount*(a.categoryCount+1)/2;e(o,a,{"output.joinCounts":[i.joinCounts,`uint32`,this.rowCount*s],"output.joinPValues":[i.joinPValues,`float32`,this.rowCount*s],"output.chiSquare":[i.chiSquare,`float32`,this.rowCount],"output.pValues":[i.pValues,`float32`,this.rowCount],"output.validity":[i.validity,`uint32`,this.rowCount]})}getCommandNodes(e){let{props:t,id:n,rowCount:o}=this,{categoryCount:c,permutationCount:u,weights:d,output:f}=t,p=c*(c+1)/2,m=2*p+3;i(e,n,t,Object.values(f),{"configuration state":o*m*4});let{inputState:h,node:g}=r(e,n,a,d,o),_=s(e,`${n}-configuration-state`,`uint32`,o*m),y=[g,l(e,{id:`${n}-configuration`,operation:a,variant:`conditional-join-counts`,invocationCount:o,bindings:[{name:`inputState`,view:h,type:`u32`,access:`read`},{name:`offsets`,view:d.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:d.neighbors,type:`u32`,access:`read`},{name:`weights`,view:d.weights,type:`f32`,access:`read`},{name:`categories`,view:t.categories,type:`u32`,access:`read`},{name:`parameters`,view:t.parameters,type:`u32`,access:`read`},{name:`state`,view:_,type:`u32`,access:`read_write`}],...v(o,c,u)})],b=[[`join-counts`,f.joinCounts,`u32`,p,0],[`join-p-values`,f.joinPValues,`f32`,p,p],[`chi-square`,f.chiSquare,`f32`,1,2*p],[`p-values`,f.pValues,`f32`,1,2*p+1],[`validity`,f.validity,`u32`,1,2*p+2]];for(let[t,r,i,s,c]of b)r&&y.push(l(e,{id:`${n}-publish-${t}`,operation:a,variant:`publish-${t}`,invocationCount:o*s,bindings:[{name:`state`,view:_,type:`u32`,access:`read`},{name:`result`,view:r,type:i,access:`read_write`}],body:`let row = index / ${s}u;
  let word = state[stateOffset + row * ${m}u + ${c}u + index % ${s}u];
  result[resultOffset + index] = ${i===`f32`?`bitcast<f32>(word)`:`word`};`}));return y}},b=2,x=3,S=Uint32Array.of(0,0,0,0,1,1,1,1),C=[[1,2,3,4,5,6],[0,2,3,4],[0,3],[0,1],[0,5],[4,6],[0,7],[6]],w=Uint32Array.from(C.flatMap((e,t)=>e.flatMap(e=>e>t||!C[e].includes(t)?[t,e]:[]))),T=p({parameters:_,caption:`Synthetic marks. Dot colors show local permutation p-values.`,createInputs:({world:e,pixelRows:t=540})=>{let n=[[.51,.52],[.3,.78],[.17,.56],[.31,.29],[.63,.81],[.83,.66],[.7,.36],[.86,.19]].map(([t,n])=>[t*e.width,n]),r=Float32Array.from(n.flat());return{points:n,positions:r,index:g(r),dotRadius:.06*t}},build(e,n,r){let i=S.length,a=e.allocate(`parameters`,`uint32`,2),o=e.allocate(`join-counts`,`uint32`,i*x),s=e.allocate(`join-p-values`,`float32`,i*x),c=e.allocate(`p-values`,`float32`,i),l=e.upload(`categories`,`uint32`,S);return e.graph.add(new y({weights:m(e,h(i,e=>C[e].map(e=>[e,1]))),categories:l.view,categoryCount:b,permutationCount:r.permutationCount,parameters:a.view,output:{joinCounts:o.view,joinPValues:s.view,pValues:c.view}})),{outputs:{joinCounts:o,pValues:c,positions:e.upload(`positions`,`float32x2`,n.positions),edges:e.upload(`adjacency`,`uint32x2`,w)},update:e=>a.write(t(e.seed,17))}},rebuildOn:[`permutationCount`],buildCache:3,interaction:{kind:`probe`,hint:`inspect local joins`,rest:[.51,.48],resolve(e,{inputs:t,outputs:n,peek:r}){let i=t.index.nearest(e.x,e.y),a=t.points[i],o=r(n.joinCounts)?.subarray(i*x,(i+1)*x),s=r(n.pValues)?.[i],c=S[i]===0?`A`:`B`;return{glyphs:[{shape:`crosshair`,at:a},...C[i].map(e=>({shape:`line`,from:a,to:t.points[e]}))],spotlight:null,readout:`row ${i+1} (${c}) · AA/AB/BB ${o?.join(`/`)??`…`} · p ${s?.toPrecision(2)??`…`}`}}},draw:({inputs:e,outputs:t})=>[{layer:`segments`,context:!0,nodes:t.positions,edges:t.edges},{layer:`dots`,positions:t.positions,values:t.pValues,radius:e.dotRadius,range:[0,1]}]});export{T as default};