import{t as e}from"./weights-review-snapshot-DQqLivTZ.js";import{r as t}from"./analysis-validation-error-CvcPbFHS.js";import{t as n}from"./spatial-weights-count-BVvMxTeV.js";import{t as r}from"./spatial-statistics-bindings-Du05cp3H.js";import{o as i}from"./weights-construction-snapshot-BSTQgOz3.js";import{a,l as o,o as s,r as c,s as l,u}from"./spatial-weights-loss-CW3ZOBX8.js";import{l as d,x as f}from"./spatial-context-DmS4L1rK.js";import{d as p}from"./construction-snapshot-DoJVhTks.js";import{t as m}from"./gpu-sort-DJW-ayr2.js";import{s as h,u as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{a as _}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{a as v}from"./sorted-segment-sums-CXGMYNg_.js";import{D as y,_ as b,j as x,w as S,x as C}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as w,c as T,d as E,i as D,l as O,t as k,u as A}from"./spatial-weights-PUAK1p6Y.js";import{n as j,r as M,t as N}from"./spatial-weights-algebra-wgsl-BcVJIjHh.js";function P(n,r=!1){n=e(n);let i=[`union`,`intersection`,`difference`,`symmetric-difference`,`selfWeight`,`subgraph`,...r?[]:[`higherOrder`,`block`,`spaceTime`]];return t(n.id??(r?`chunked-spatial-weights-algebra`:`spatial-weights-algebra`),i.includes(n.operation),`operation must be one of ${i.join(`, `)}; received ${String(n.operation)}`),n}function F(e,t,n){let{weights:r,output:i,cellCount:a,periodCount:o,layout:s}=n,c=[...n.lags].sort((e,t)=>t.lag-e.lag),l=c.some(e=>e.includeSelf),u=(e,t)=>s===`period-major`?`(${t}) * CELLS + ${e}`:`${e} * PERIODS + (${t})`,d=e=>c.map((t,n)=>{let r=`sourceOf${n}`,i=g(t.weight??1),a=t.includeSelf?`select(spatialWeight, 1.0, neighbor == cell)`:`spatialWeight`;return`if (${r} >= 0 && ${r} < i32(PERIODS)) {
        let id = ${u(`neighbor`,`u32(${r})`)};
        let weightValue = ${i} * ${a};
        ${e}
      }`}).join(`
      `),f=e=>c.map((t,n)=>{if(!t.includeSelf)return``;let r=`sourceOf${n}`;return`if (${r} >= 0 && ${r} < i32(PERIODS)) {
        let id = ${u(`cell`,`u32(${r})`)};
        let weightValue = ${g(t.weight??1)};
        ${e}
      }`}).join(`
      `),p=c.map((e,t)=>`let sourceOf${t}: i32 = i32(period) - (${e.lag});`).join(`
  `),m=e=>{let t=s===`period-major`?`let period = index / CELLS;
  let cell = index % CELLS;`:`let cell = index / PERIODS;
  let period = index % PERIODS;`;if(s===`cell-major`)return`${t}
  ${p}
  let spatialBegin = min(baseOffsets[baseOffsetsOffset + cell], BASE_CAPACITY);
  let spatialEnd = min(baseOffsets[baseOffsetsOffset + cell + 1u], BASE_CAPACITY);
  var selfPending = ${l?`true`:`false`};
  for (var slot = spatialBegin; slot < spatialEnd; slot++) {
    let neighbor = baseNeighbors[baseNeighborsOffset + slot];
    if (neighbor >= CELLS) {
      continue;
    }
    if (selfPending && neighbor >= cell) {
      selfPending = false;
      if (neighbor > cell) {
        ${f(e)}
      }
    }
    let spatialWeight = baseWeights[baseWeightsOffset + slot];
    ${d(e)}
  }
  if (selfPending) {
    ${f(e)}
  }`;let n=c.map((t,n)=>{let r=`sourceOf${n}`,i=g(t.weight??1),a=(t,n)=>`{
          let id = ${u(t,`u32(${r})`)};
          let weightValue = ${i} * ${n};
          ${e}
        }`;return`if (${r} >= 0 && ${r} < i32(PERIODS)) {
    var selfPending = ${t.includeSelf?`true`:`false`};
    for (var slot = spatialBegin; slot < spatialEnd; slot++) {
      let neighbor = baseNeighbors[baseNeighborsOffset + slot];
      if (neighbor >= CELLS) {
        continue;
      }
      if (selfPending && neighbor >= cell) {
        selfPending = false;
        ${a(`cell`,`1.0`)}
        if (neighbor == cell) {
          continue;
        }
      }
      ${a(`neighbor`,`baseWeights[baseWeightsOffset + slot]`)}
    }
    if (selfPending) {
      ${a(`cell`,`1.0`)}
    }
  }`}).join(`
  `);return`${t}
  ${p}
  let spatialBegin = min(baseOffsets[baseOffsetsOffset + cell], BASE_CAPACITY);
  let spatialEnd = min(baseOffsets[baseOffsetsOffset + cell + 1u], BASE_CAPACITY);
  ${n}`};return N(e,{...t,bindings:[{name:`baseOffsets`,view:r.offsets,type:`u32`,access:`read`},{name:`baseNeighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`baseWeights`,view:r.weights,type:`f32`,access:`read`}],declarations:`const CELLS: u32 = ${a}u;
const PERIODS: u32 = ${o}u;
const BASE_CAPACITY: u32 = ${r.neighbors.length}u;`,visit:m,attributes:[{name:`neighbors`,output:i.neighbors,type:`u32`,value:`id`},{name:`weights`,output:i.weights,type:`f32`,value:`weightValue`}]})}function I(e){return e.chunk?`(index - WEIGHTS_ROW_START)`:`index`}function L(e,t,n){let{operation:r,left:i,right:a,output:o}=n,s=[{name:`neighbors`,output:o.neighbors,type:`u32`,value:`id`},{name:`weights`,output:o.weights,type:`f32`,value:`combineWeight(leftSlot, rightSlot)`,bindings:[{name:`leftWeights`,view:i.weights,type:`f32`,access:`read`},{name:`rightWeights`,view:a.weights,type:`f32`,access:`read`}],declarations:`fn combineWeight(leftSlot: u32, rightSlot: u32) -> f32 {
  ${n.isBinaryRule?`return 1.0;`:``}
  if (rightSlot == NO_SLOT) {
    return leftWeights[leftWeightsOffset + leftSlot];
  }
  if (leftSlot == NO_SLOT) {
    return rightWeights[rightWeightsOffset + rightSlot];
  }
  let leftValue = leftWeights[leftWeightsOffset + leftSlot];
  let rightValue = rightWeights[rightWeightsOffset + rightSlot];
  return ${n.combineExpression};
}`}];if(o.distances){let e=a.distances&&r!==`intersection`&&r!==`difference`;s.push({name:`distances`,output:o.distances,type:`f32`,value:`pickDistance(leftSlot, rightSlot)`,bindings:[{name:`leftDistances`,view:i.distances,type:`f32`,access:`read`},...e?[{name:`rightDistances`,view:a.distances,type:`f32`,access:`read`}]:[]],declarations:`fn pickDistance(leftSlot: u32, rightSlot: u32) -> f32 {
  if (leftSlot != NO_SLOT) {
    return leftDistances[leftDistancesOffset + leftSlot];
  }
  ${e?`return rightDistances[rightDistancesOffset + rightSlot];`:`return 0.0;`}
}`})}let c=I(t);return N(e,{...t,bindings:[{name:`leftOffsets`,view:i.offsets,type:`u32`,access:`read`},{name:`leftNeighbors`,view:i.neighbors,type:`u32`,access:`read`},{name:`rightOffsets`,view:a.offsets,type:`u32`,access:`read`},{name:`rightNeighbors`,view:a.neighbors,type:`u32`,access:`read`}],visit:e=>M(r,e,c),attributes:s})}function R(e,t,n){let{weights:r,output:i,selfWeight:a}=n,o=typeof a==`number`?g(a):`selfWeights[selfWeightsOffset + index]`,s=[{name:`neighbors`,output:i.neighbors,type:`u32`,value:`id`},{name:`weights`,output:i.weights,type:`f32`,value:`select(sourceWeights[sourceWeightsOffset + sourceSlot], ${o}, id == index)`,bindings:[{name:`sourceWeights`,view:r.weights,type:`f32`,access:`read`},...typeof a==`number`?[]:[{name:`selfWeights`,view:a,type:`f32`,access:`read`}]]}];i.distances&&s.push({name:`distances`,output:i.distances,type:`f32`,value:`select(sourceDistances[sourceDistancesOffset + sourceSlot], 0.0, id == index)`,bindings:[{name:`sourceDistances`,view:r.distances,type:`f32`,access:`read`}]});let c=I(t);return N(e,{...t,bindings:[{name:`sourceOffsets`,view:r.offsets,type:`u32`,access:`read`},{name:`sourceNeighbors`,view:r.neighbors,type:`u32`,access:`read`}],visit:e=>`var inserted = false;
  for (var slot = sourceOffsets[sourceOffsetsOffset + ${c}]; slot < sourceOffsets[sourceOffsetsOffset + ${c} + 1u]; slot++) {
    let neighbor = sourceNeighbors[sourceNeighborsOffset + slot];
    if (!inserted && neighbor >= index) {
      inserted = true;
      {
        let id = index;
        let sourceSlot = slot;
        ${e}
      }
      if (neighbor == index) {
        continue;
      }
    }
    {
      let id = neighbor;
      let sourceSlot = slot;
      ${e}
    }
  }
  if (!inserted) {
    let id = index;
    let sourceSlot = 0u;
    ${e}
  }`,attributes:s})}function z(e,t,n){let{weights:r,output:i,mask:a}=n,o=[{name:`neighbors`,output:i.neighbors,type:`u32`,value:`id`},{name:`weights`,output:i.weights,type:`f32`,value:`sourceWeights[sourceWeightsOffset + slot]`,bindings:[{name:`sourceWeights`,view:r.weights,type:`f32`,access:`read`}]}];i.distances&&o.push({name:`distances`,output:i.distances,type:`f32`,value:`sourceDistances[sourceDistancesOffset + slot]`,bindings:[{name:`sourceDistances`,view:r.distances,type:`f32`,access:`read`}]});let s=I(t);return N(e,{...t,bindings:[{name:`sourceOffsets`,view:r.offsets,type:`u32`,access:`read`},{name:`sourceNeighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`mask`,view:a,type:`u32`,access:`read`}],visit:e=>`if (mask[maskOffset + index] != 0u) {
    for (var slot = sourceOffsets[sourceOffsetsOffset + ${s}]; slot < sourceOffsets[sourceOffsetsOffset + ${s} + 1u]; slot++) {
      let id = sourceNeighbors[sourceNeighborsOffset + slot];
      if (id < ROWS && mask[maskOffset + id] != 0u) {
        ${e}
      }
    }
  }`,attributes:o})}var B=`GPUSpatialWeightsAlgebra`,V={left:`leftValue`,right:`rightValue`,sum:`leftValue + rightValue`,min:`min(leftValue, rightValue)`,max:`max(leftValue, rightValue)`,product:`leftValue * rightValue`,binary:`1.0`};function H(...e){let t=e[0]??`unknown`;return(t===`raw`||t===`binary`)&&e.every(e=>e===t)?t:`unknown`}function U(...e){return e.every(e=>e.information?.symmetric===!0)?!0:`unknown`}function W(e,t){let n={source:B,criterion:e.operation};switch(e.operation){case`union`:case`intersection`:case`difference`:case`symmetric-difference`:{let r=e.operation===`difference`?[e.left]:[e.left,e.right];return{rowCount:t,transform:e.weightRule===`binary`?`binary`:e.weightRule===`sum`?H(...r.map(e=>e.information?.transform===`binary`?`unknown`:e.information?.transform)):H(...r.map(e=>e.information?.transform)),symmetric:U(e.left,e.right),hasSelfWeights:e.operation===`intersection`&&r.some(e=>e.information?.hasSelfWeights===!1)?!1:r.some(e=>e.information?.hasSelfWeights)?!0:!r.every(e=>e.information?.hasSelfWeights===!1)&&void 0,provenance:n}}case`higherOrder`:return{rowCount:t,transform:`binary`,symmetric:U(e.weights),hasSelfWeights:!1,provenance:{...n,order:e.order}};case`selfWeight`:return{rowCount:t,transform:e.weights.information?.transform===`raw`?`raw`:`unknown`,symmetric:U(e.weights),hasSelfWeights:!0,provenance:n};case`spaceTime`:{let r=e.lags.every(e=>(e.weight??1)===1&&!e.includeSelf),i=e.weights.information?.transform;return{rowCount:t,transform:r&&(i===`raw`||i===`binary`)?i:`unknown`,symmetric:`unknown`,hasSelfWeights:e.weights.information?.hasSelfWeights,provenance:{...n,order:e.lags.length}}}case`subgraph`:return{rowCount:t,transform:H(e.weights.information?.transform),symmetric:U(e.weights),hasSelfWeights:e.weights.information?.hasSelfWeights,provenance:n};default:return{rowCount:t,transform:`binary`,symmetric:!0,hasSelfWeights:!1,provenance:n}}}var G=class{id;props;outputWeights;constructor(e){e=P(e),A(e.id??`spatial-weights-algebra`,e.output.status,!0,!0);let n=e.id??`spatial-weights-algebra`;this.id=n,this.props=e;let{inputIncomplete:r,...a}=e.output.status,o={...e.output,status:a},s=O(n,o,void 0,!0),c=this.getInputWeights(),m=c.length===2?[`left`,`right`]:[`weights`];c.forEach((e,r)=>{let i=m[r];t(n,!(`chunks`in e),`${i}.chunks is unsupported for packed algebra; use GPUChunkedSpatialWeightsAlgebra`),E(n,e.status,`${i}.status`)});let h=u(n,c,!0),g;for(let e of c)g&&e.spatialContext&&d(n,g,e.spatialContext,{purpose:`metric-results`}),g??=e.spatialContext;g&&f(n,g);let v=(e,t)=>{if(T(n,e,t)!==s)throw Error(`${n} ${t}.offsets length must equal output.offsets length`)};switch(e.operation){case`union`:case`intersection`:case`difference`:case`symmetric-difference`:if(v(e.left,`left`),v(e.right,`right`),e.weightRule&&!(e.weightRule in V))throw Error(`${n} unknown weightRule ${e.weightRule}`);if(e.output.distances){let t=e.operation===`union`||e.operation===`symmetric-difference`;if(!e.left.distances||t&&!e.right.distances)throw Error(`${n} output.distances needs operand distances`)}break;case`higherOrder`:v(e.weights,`weights`),b(n,`order`,e.order,1,32),e.workCapacity!==void 0&&b(n,`workCapacity`,e.workCapacity);break;case`selfWeight`:v(e.weights,`weights`),typeof e.selfWeight==`number`?(C(n,`selfWeight`,e.selfWeight),t(n,e.selfWeight>=0,`selfWeight must be >= 0`)):(x(e.selfWeight,[`float32`],`${n} selfWeight`),t(n,e.selfWeight.length===s,`selfWeight view length must equal the row count`));break;case`subgraph`:if(v(e.weights,`weights`),x(e.mask,[`uint32`],`${n} mask`),e.mask.length!==s)throw Error(`${n} mask length must equal the row count`);break;case`spaceTime`:{let t=T(n,e.weights,`weights`);if(b(n,`periodCount`,e.periodCount),t*e.periodCount!==s)throw Error(`${n} output.offsets length must equal cellCount * periodCount + 1`);if(e.layout!==`period-major`&&e.layout!==`cell-major`)throw Error(`${n} layout must be 'period-major' or 'cell-major'`);if(b(n,`lags length`,e.lags.length,1,16),new Set(e.lags.map(e=>e.lag)).size!==e.lags.length)throw Error(`${n} lags must be distinct`);for(let t of e.lags){if(b(n,`lag`,t.lag,-2147483647,2147483647),!(t.weight===void 0||Number.isFinite(t.weight)&&t.weight>0))throw Error(`${n} lag weight must be positive and finite`);if(t.includeSelf&&t.lag===0)throw Error(`${n} includeSelf is not allowed at lag 0`)}break}case`block`:if(x(e.groupIds,[`uint32`],`${n} groupIds`),e.groupIds.length!==s)throw Error(`${n} groupIds length must equal the row count`);b(n,`groupCount`,e.groupCount);break;default:throw Error(`${n} unknown operation`)}if(e.output.distances&&(e.operation===`higherOrder`||e.operation===`block`||e.operation===`spaceTime`))throw Error(`${n} '${e.operation}' has no distances: omit output.distances`);if(e.output.distances&&(e.operation===`selfWeight`||e.operation===`subgraph`)&&!e.weights.distances)throw Error(`${n} output.distances requires weights.distances`);this.outputWeights=k(o,{spatialContext:g,information:W(e,s),status:{...a,requiredCount:e.operation===`higherOrder`&&e.order>1?void 0:e.output.status.requiredCount}});let y=[...w(e.output),...D(e.output,!0)],j=[...c.flatMap(w),...h,e.operation===`subgraph`?e.mask:void 0,e.operation===`block`?e.groupIds:void 0,e.operation===`selfWeight`&&typeof e.selfWeight!=`number`?e.selfWeight:void 0];if(l(n,{inputIncomplete:r},[...j,...c.flatMap(e=>[..._(e,!0),...Object.values(e.status??{})]),...y]),S(n,y,j),e.output.status.candidateOverflow||h.length||e.operation===`higherOrder`){let t=e.output.offsets.buffer.graph,r=`${n}-${e.output.offsets.buffer.id}-${e.output.offsets.byteOffset}`;this.outputWeights={...this.outputWeights,status:{...this.outputWeights.status,candidateOverflow:e.output.status.candidateOverflow??p(t,`${r}-candidate-overflow`,`uint32`,1),...c.some(e=>e.status?.complete)?{complete:p(t,`${r}-complete`,`uint32`,1)}:{}}}}this.outputWeights=i(this.outputWeights)}getInputWeights(){let{props:e}=this;switch(e.operation){case`union`:case`intersection`:case`difference`:case`symmetric-difference`:return[e.left,e.right];case`higherOrder`:case`selfWeight`:case`subgraph`:case`spaceTime`:return[e.weights];default:return[]}}getCommandNodes(e){return[...this.getWeightsCommandNodes(e),...n(e,this.id,this.props.output)]}getWeightsCommandNodes(e){r(e,this.id,this.props,{"row scratch":this.props.output.offsets.length*4,"work scratch":(this.props.operation===`higherOrder`?this.props.workCapacity??this.props.output.neighbors.length:this.props.output.neighbors.length)*4});let{id:t}=this,n={...this.props,output:{...this.props.output,status:{...this.props.output.status,candidateOverflow:this.outputWeights.status?.candidateOverflow}}};y(t,e,[...this.getInputWeights().flatMap(w),...u(t,this.getInputWeights(),!0),...w(n.output),...D(n.output,!0),n.output.status.inputIncomplete,n.operation===`subgraph`?n.mask:void 0,n.operation===`block`?n.groupIds:void 0,n.operation===`selfWeight`&&typeof n.selfWeight!=`number`?n.selfWeight:void 0]);let i=(()=>{switch(n.operation){case`higherOrder`:return this.getHigherOrderNodes(e,n);case`selfWeight`:return this.getSelfWeightNodes(e,n);case`subgraph`:return this.getSubgraphNodes(e,n);case`spaceTime`:return F(e,this.getStageBase(n.output),{...n,cellCount:n.weights.offsets.length-1});case`block`:return this.getBlockNodes(e,n);default:return this.getBinaryNodes(e,n)}})(),l=o(this.getInputWeights(),t,!0),d=n.output.status.candidateOverflow;return[...d?s(e,`${t}-candidate-clear`,[],d):[],...i,...d?s(e,`${t}-inherited-candidate`,[...l.overflow,...l.candidateOverflow],d,!0):[],...c(e,`${t}-complete`,l.complete,this.outputWeights.status),...a(e,t,l.complete,n.output.status.inputIncomplete)]}getBinaryNodes(e,t){let{left:n,right:r,output:i,operation:a}=t,o=t.weightRule??`left`;return L(e,this.getStageBase(i),{operation:a,left:n,right:r,output:i,isBinaryRule:o===`binary`,combineExpression:V[o]})}getStageBase(e){return{id:this.id,operation:B,rows:e.offsets.length-1,targetOffsets:e.offsets,capacity:e.neighbors.length,overflow:e.status.overflow,initializesOverflow:!0,totalNeighbors:e.status.requiredCount}}getHigherOrderNodes(e,t){let{id:n}=this,{weights:r,output:i,order:a}=t,o=t.cumulative??!1,s=i.offsets.length-1,c=t.workCapacity??i.neighbors.length,l=[],u=t=>({offsets:p(e,`${n}-${t}-offsets`,`uint32`,s+1),neighbors:p(e,`${n}-${t}-neighbors`,`uint32`,c)}),d={offsets:i.offsets,neighbors:i.neighbors},f=!0,m=(e,r,i)=>{let a={id:`${n}-${e}`,operation:B,rows:s,targetOffsets:r.offsets,capacity:r.neighbors.length,overflow:i?t.output.status.overflow:t.output.status.candidateOverflow,initializesOverflow:i?!0:f,totalNeighbors:i?t.output.status.requiredCount:void 0,attributes:[{name:`neighbors`,output:r.neighbors,type:`u32`,value:`id`}]};return f=!1,a},h=(e,t)=>({name:e,view:t,type:`u32`,access:`read`}),g=a===1?d:u(`exact-1`);l.push(...N(e,{...m(`exact-1`,g,a===1),bindings:[h(`baseOffsets`,r.offsets),h(`baseNeighbors`,r.neighbors)],visit:e=>`for (var slot = baseOffsets[baseOffsetsOffset + index]; slot < baseOffsets[baseOffsetsOffset + index + 1u]; slot++) {
    let id = baseNeighbors[baseNeighborsOffset + slot];
    if (id != index && id < ROWS) {
      ${e}
    }
  }`}));let _=g,v=g;for(let t=2;t<=a;t++){let n=t===a,i=n&&!o?d:u(`exact-${t}`);if(l.push(...N(e,{...m(`exact-${t}`,i,n&&!o),bindings:[h(`baseOffsets`,r.offsets),h(`baseNeighbors`,r.neighbors),h(`frontierOffsets`,_.offsets),h(`frontierNeighbors`,_.neighbors),h(`visitedOffsets`,v.offsets),h(`visitedNeighbors`,v.neighbors)],declarations:`${j(`baseContains`,`baseNeighbors`)}
${j(`visitedContains`,`visitedNeighbors`)}`,visit:e=>`let frontierBegin = frontierOffsets[frontierOffsetsOffset + index];
  let frontierEnd = frontierOffsets[frontierOffsetsOffset + index + 1u];
  let visitedBegin = visitedOffsets[visitedOffsetsOffset + index];
  let visitedEnd = visitedOffsets[visitedOffsetsOffset + index + 1u];
  for (var frontierSlot = frontierBegin; frontierSlot < frontierEnd; frontierSlot++) {
    let middle = frontierNeighbors[frontierNeighborsOffset + frontierSlot];
    if (middle >= ROWS) {
      continue;
    }
    for (var slot = baseOffsets[baseOffsetsOffset + middle]; slot < baseOffsets[baseOffsetsOffset + middle + 1u]; slot++) {
      let id = baseNeighbors[baseNeighborsOffset + slot];
      if (id == index || id >= ROWS || visitedContains(visitedBegin, visitedEnd, id)) {
        continue;
      }
      var seen = false;
      for (var earlier = frontierBegin; earlier < frontierSlot; earlier++) {
        let earlierMiddle = frontierNeighbors[frontierNeighborsOffset + earlier];
        if (earlierMiddle < ROWS && baseContains(baseOffsets[baseOffsetsOffset + earlierMiddle], baseOffsets[baseOffsetsOffset + earlierMiddle + 1u], id)) {
          seen = true;
          break;
        }
      }
      if (!seen) {
        ${e}
      }
    }
  }`,sortRows:!0})),n&&!o){_=i;break}let s=n?d:u(`visited-${t}`);l.push(...N(e,{...m(`visited-${t}`,s,n),bindings:[h(`leftOffsets`,v.offsets),h(`leftNeighbors`,v.neighbors),h(`rightOffsets`,i.offsets),h(`rightNeighbors`,i.neighbors)],visit:e=>M(`union`,e)})),_=i,v=s}return l.push(K(e,`${n}-weights`,i)),l}getSelfWeightNodes(e,t){return R(e,this.getStageBase(t.output),t)}getSubgraphNodes(e,t){return z(e,this.getStageBase(t.output),t)}getBlockNodes(e,t){let{id:n}=this,{output:r,groupIds:i,groupCount:a}=t,o=r.offsets.length-1,s=p(e,`${n}-sort-keys`,`uint32`,o),c=p(e,`${n}-sort-rows`,`uint32`,o),l=p(e,`${n}-sorted-keys`,`uint32`,o),u=p(e,`${n}-sorted-rows`,`uint32`,o);return[h(e,{id:`${n}-sort-prepare`,operation:B,variant:`sort-prepare`,bindings:[{name:`groupIds`,view:i,type:`u32`,access:`read`},{name:`sortKeys`,view:s,type:`u32`,access:`read_write`},{name:`sortRows`,view:c,type:`u32`,access:`read_write`}],invocationCount:o,declarations:`const GROUP_COUNT: u32 = ${a}u;`,body:`sortKeys[sortKeysOffset + index] = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  sortRows[sortRowsOffset + index] = index;`}),...new m({id:`${n}-sort`,keys:s,values:c,outputKeys:l,outputValues:u,keyBits:v(a)}).getCommandNodes(e),...N(e,{id:n,operation:B,rows:o,targetOffsets:r.offsets,capacity:r.neighbors.length,overflow:t.output.status.overflow,initializesOverflow:!0,totalNeighbors:t.output.status.requiredCount,bindings:[{name:`groupIds`,view:i,type:`u32`,access:`read`},{name:`sortedKeys`,view:l,type:`u32`,access:`read`},{name:`sortedRows`,view:u,type:`u32`,access:`read`}],declarations:`const GROUP_COUNT: u32 = ${a}u;
fn lowerBound(key: u32) -> u32 {
  var low = 0u;
  var high = ${o}u;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (sortedKeys[sortedKeysOffset + middle] < key) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  return low;
}`,visit:e=>`let group = min(groupIds[groupIdsOffset + index], GROUP_COUNT);
  if (group < GROUP_COUNT) {
    let groupEnd = lowerBound(group + 1u);
    for (var position = lowerBound(group); position < groupEnd; position++) {
      let id = sortedRows[sortedRowsOffset + position];
      if (id != index) {
        ${e}
      }
    }
  }`,attributes:[{name:`neighbors`,output:r.neighbors,type:`u32`,value:`id`},{name:`weights`,output:r.weights,type:`f32`,value:`1.0`}]})]}};function K(e,t,n){return h(e,{id:t,operation:B,variant:`weights`,bindings:[{name:`offsets`,view:n.offsets,type:`u32`,access:`read`},{name:`weights`,view:n.weights,type:`f32`,access:`read_write`}],invocationCount:n.offsets.length-1,body:`for (var slot = offsets[offsetsOffset + index]; slot < offsets[offsetsOffset + index + 1u]; slot++) {
    weights[weightsOffset + slot] = 1.0;
  }`})}export{R as a,L as i,G as n,z as o,H as r,P as s,V as t};