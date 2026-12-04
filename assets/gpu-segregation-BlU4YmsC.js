import{d as e,n as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./statistics-kernel-node-DbH0yRV-.js";import{D as r,_ as i,j as a,v as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{c,r as l}from"./spatial-weights-PUAK1p6Y.js";import{r as u}from"./wgsl-common-BKrfDSni.js";import{o as d}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as f}from"./spatial-statistics-bindings-Du05cp3H.js";import{i as p,s as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{r as h}from"./analysis-validation-error-CvcPbFHS.js";function g(e){return{entropy:0,multiGroupDissimilarity:1,diversity:2,dissimilarity:3,isolation:3+e,atkinson:3+2*e,interaction:3+3*e,stride:3+3*e+e*e}}function _(e={},t=`segregation-parameters`){let n=Math.fround(e.selfWeight??1),r=Math.fround(e.atkinsonInequalityAversion??.5);return h(t,Number.isFinite(n)&&n>=0,`selfWeight must round to a finite nonnegative float32`),h(t,r>0&&r<1,`atkinsonInequalityAversion must round to a float32 in (0, 1)`),Float32Array.of(n,r)}var v=(e,t)=>`
const ENVIRONMENT_TOTALS: u32 = ${e*t}u;
const ENVIRONMENT_SCALE: u32 = ${e*t+e}u;
fn getEnvironmentTotal(unit: u32) -> f32 {
  return environment[environmentOffset + ENVIRONMENT_TOTALS + unit];
}
fn getScaleIndex() -> u32 {
  return u32(environment[environmentOffset + ENVIRONMENT_SCALE]);
}`,y=18,b=13,x=`GPUSegregation`,S=256,C=8,w=class{id;props;scaleCount;unitCount;parameterValues;estimatedCommandNodeCount;constructor(e){let n=t(e,[`id`,`parameters`,`groupCount`,`groupCounts`,`missingCountPolicy`,`scales`,`selfWeight`,`spatialForm`,`atkinsonInequalityAversion`,`output`]),r=n.scales&&Object.freeze(n.scales.map(e=>e?d(e):null)),l=Object.freeze({...n,...r?{scales:r}:{},output:t(n.output,[`indices`,`invalidUnitCount`,`localEnvironment`,`localEntropy`,`localDissimilarity`,`localTheil`])}),u=l.id??`segregation`;this.id=u,this.props=l,h(u,l.missingCountPolicy===void 0||l.missingCountPolicy===`zero`||l.missingCountPolicy===`exclude-unit`,`missingCountPolicy must be 'zero' or 'exclude-unit'; received ${String(l.missingCountPolicy)}`),h(u,l.spatialForm===void 0||l.spatialForm===`environment`||l.spatialForm===`smoothed-population`,`spatialForm must be 'environment' or 'smoothed-population'; received ${String(l.spatialForm)}`),l.output.invalidUnitCount&&(a(l.output.invalidUnitCount,[`uint32`],`${u} output.invalidUnitCount`),i(u,`output.invalidUnitCount length`,l.output.invalidUnitCount.length,1,1)),this.parameterValues=_(l,u),l.parameters&&(a(l.parameters,[`float32`],`${u} parameters`),i(u,`parameters length`,l.parameters.length,2,2));let{groupCount:f}=l;i(u,`groupCount`,f,2,16);let m=l.scales??[null];if(m.length<1)throw Error(`${u} scales must not be empty`);this.scaleCount=m.length,this.estimatedCommandNodeCount=y+b*m.length,o(u,this.estimatedCommandNodeCount),a(l.groupCounts,[`float32`],`${u} groupCounts`);let v=l.groupCounts.length/f;if(!Number.isInteger(v)||v<1)throw Error(`${u} groupCounts length must be a positive multiple of groupCount`);this.unitCount=v,m.forEach((e,t)=>{if(e&&c(u,e,`scales[${t}]`)!==v)throw Error(`${u} scales[${t}] must have one row per unit`);for(let n of[`complete`,`converged`,`iterationLimitReached`,`requiredCount`,`unresolvedCount`])h(u,e?.status?.[n]===void 0,`scales[${t}].status.${n} cannot be qualified by GPUSegregation; verify the CSR is complete, then omit this view and retain overflow and candidateOverflow`)});let x=l.atkinsonInequalityAversion??.5;if(!(x>0&&x<1))throw Error(`${u} atkinsonInequalityAversion must be in (0, 1)`);let S=l.selfWeight??1;if(!Number.isFinite(S)||S<0)throw Error(`${u} selfWeight must be finite and non-negative`);let C=g(f),{output:w}=l,T=[[`output.indices`,w.indices,this.scaleCount*C.stride],[`output.localEnvironment`,w.localEnvironment,this.scaleCount*v*f],[`output.localEntropy`,w.localEntropy,this.scaleCount*v],[`output.localDissimilarity`,w.localDissimilarity,this.scaleCount*v*f],[`output.localTheil`,w.localTheil,this.scaleCount*v]];for(let[e,t,n]of T)if(t&&(a(t,[`float32`],`${u} ${e}`),t.length!==n))throw Error(`${u} ${e} must contain ${n} rows`);s(u,this.getOutputViews(),this.getInputViews()),p(u,l.output)}getInputViews(){let e=[this.props.groupCounts,this.props.parameters];for(let t of this.props.scales??[])t&&e.push(t.offsets,t.neighbors,t.weights,t.status?.overflow,t.status?.candidateOverflow);return e}getOutputViews(){let{output:e}=this.props;return[e.indices,e.invalidUnitCount,e.localEnvironment,e.localEntropy,e.localDissimilarity,e.localTheil]}getCommandNodes(t){let{id:i,props:a,unitCount:o}=this,s=3+2*a.groupCount+a.groupCount*a.groupCount;f(t,i,a,{"environment table":(o*(a.groupCount+1)+1)*4,"term partials":s*Math.ceil(o/S)*4,"scale sums":this.scaleCount*s*4,"scale totals":this.scaleCount*(a.groupCount+1)*4}),r(i,t,[...this.getInputViews(),...this.getOutputViews()]);let{groupCount:c,output:d}=a,p=a.missingCountPolicy===`exclude-unit`||!!d.invalidUnitCount,h=p?e(t,`${i}-usable-counts`,`float32`,a.groupCounts.length):a.groupCounts,{indices:_}=d,y={environment:d.localEnvironment,entropy:d.localEntropy,dissimilarity:d.localDissimilarity,theil:d.localTheil},b=a.scales??[null],w=g(c),T=3+2*c+c*c,E=m(t,`${i}-parameters`,a.parameters??this.parameterValues),D={name:`parameters`,view:E.parameters,type:`f32`,access:`read`},O=`SELF_WEIGHT = parameters[parametersOffset]; ATKINSON_B = parameters[parametersOffset + 1u];`,k=[...E.nodes];d.invalidUnitCount&&k.push(n(t,{id:`${i}-clear-invalid-units`,operation:x,invocationCount:1,bindings:[{name:`invalidUnitCount`,view:d.invalidUnitCount,type:`u32`,access:`read_write`}],body:`invalidUnitCount[invalidUnitCountOffset] = 0u;`})),p&&k.push(n(t,{id:`${i}-sanitize-counts`,operation:x,variant:`sanitize-counts`,invocationCount:o,bindings:[{name:`rawCounts`,view:a.groupCounts,type:`f32`,access:`read`},{name:`groupCounts`,view:h,type:`f32`,access:`read_write`},...d.invalidUnitCount?[{name:`invalidUnitCount`,view:d.invalidUnitCount,type:`atomic<u32>`,access:`read_write`}]:[]],declarations:`const K: u32 = ${c}u;`,body:`var invalid = false;
  for (var group = 0u; group < K; group++) {
    let bits = bitcast<u32>(rawCounts[rawCountsOffset + index * K + group]);
    invalid = invalid || (bits & 0x7fffffffu) >= 0x7f800000u || ((bits & 0x80000000u) != 0u && (bits & 0x7fffffffu) != 0u);
  }
  ${d.invalidUnitCount?`if (invalid) { atomicAdd(&invalidUnitCount[invalidUnitCountOffset], 1u); }`:``}
  for (var group = 0u; group < K; group++) {
    let value = rawCounts[rawCountsOffset + index * K + group];
    let usable = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u && value >= 0.0;
    groupCounts[groupCountsOffset + index * K + group] = ${a.missingCountPolicy===`exclude-unit`?`select(select(0.0, value, usable), -1.0, invalid)`:`select(0.0, value, usable)`};
  }`}));let A=`${u}
const UNITS: u32 = ${o}u;
const K: u32 = ${c}u;
const TERM_COUNT: u32 = ${T}u;
var<private> ATKINSON_B: f32;
var<private> SELF_WEIGHT: f32;
fn countAt(unit: u32, group: u32) -> f32 {
  let value = groupCounts[groupCountsOffset + unit * K + group];
  // Negative, NaN and infinite counts are 0.
  let isFinite = (bitcast<u32>(value) & 0x7f800000u) != 0x7f800000u;
  return select(0.0, value, isFinite && value > 0.0);
}
fn unitTotal(unit: u32) -> f32 {
  var total = 0.0;
  for (var group = 0u; group < K; group++) {
    total += countAt(unit, group);
  }
  return total;
}
fn entropyTerm(share: f32) -> f32 {
  return select(0.0, -share * log(share), share > 0.0);
}`,j=Math.ceil(o/S),M=(e,t)=>`${t}
const LANES: u32 = ${S}u;
const GROUPS: u32 = ${j}u;
const COLUMNS: u32 = ${e}u;
const COLUMN_BATCH: u32 = ${C}u;
var<private> columnValues: array<f32, ${e}>;
var<workgroup> batchScratch: array<f32, ${C*S}>;
fn reduceColumns(lane: u32, group: u32) {
  for (var first = 0u; first < COLUMNS; first += COLUMN_BATCH) {
    workgroupBarrier();
    for (var slot = 0u; slot < COLUMN_BATCH; slot++) {
      let column = first + slot;
      batchScratch[slot * LANES + lane] = select(0.0, columnValues[min(column, COLUMNS - 1u)], column < COLUMNS);
    }
    workgroupBarrier();
    for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
      if (lane < stride) {
        for (var slot = 0u; slot < COLUMN_BATCH; slot++) {
          batchScratch[slot * LANES + lane] += batchScratch[slot * LANES + lane + stride];
        }
      }
      workgroupBarrier();
    }
    if (lane < COLUMN_BATCH && first + lane < COLUMNS) {
      partials[partialsOffset + (first + lane) * GROUPS + group] = batchScratch[lane * LANES];
    }
  }
}`,N=(e,r,a,s,l)=>n(t,{id:`${i}-${e}`,operation:x,variant:`column-totals`,bindings:[{name:`partials`,view:r,type:`f32`,access:`read`},{name:`output`,view:s,type:`f32`,access:`read_write`},...l?[{name:`collected`,view:l.view,type:`f32`,access:`read_write`},{name:`environment`,view:l.environment,type:`f32`,access:`read`}]:[]],invocationCount:a*S,workgroupSize:S,guardIndex:!1,declarations:`const LANES: u32 = ${S}u;
const GROUPS: u32 = ${j}u;
${l?`const COLLECTED_STRIDE: u32 = ${l.stride}u;
${v(o,c)}`:``}
var<workgroup> scratch: array<f32, ${S}>;`,body:`let column = index / LANES;
  let lane = localInvocationIndex;
  var sum = 0.0;
  for (var group = lane; group < GROUPS; group += LANES) {
    sum += partials[partialsOffset + column * GROUPS + group];
  }
  scratch[lane] = sum;
  workgroupBarrier();
  for (var stride = LANES / 2u; stride > 0u; stride = stride / 2u) {
    if (lane < stride) {
      scratch[lane] += scratch[lane + stride];
    }
    workgroupBarrier();
  }
  if (lane == 0u) {
    output[outputOffset + column] = scratch[0];
    ${l?`collected[collectedOffset + getScaleIndex() * COLLECTED_STRIDE + column] = scratch[0];`:``}
  }`}),P=e(t,`${i}-all-totals`,`float32`,b.length*(c+1)),F=a.spatialForm===`smoothed-population`,I=(r,a,o)=>{let s=e(t,`${i}-${r}-partials`,`float32`,(c+1)*j),l=e(t,`${i}-${r}`,`float32`,c+1);return k.push(n(t,{id:`${i}-${r}-partials`,operation:x,variant:`total-partials`,bindings:[{name:`groupCounts`,view:a,type:`f32`,access:`read`},{name:`partials`,view:s,type:`f32`,access:`read_write`}],invocationCount:j*S,workgroupSize:S,guardIndex:!1,declarations:M(c+1,A),body:`let lane = localInvocationIndex;
  let group = (index - lane) / LANES;
  if (index < UNITS) {
    for (var column = 0u; column < K; column++) {
      columnValues[column] = countAt(index, column);
    }
    columnValues[K] = unitTotal(index);
  }
  reduceColumns(lane, group);`}),N(r,s,c+1,l,o?{view:P,stride:c+1,environment:o}:void 0)),l},L=(e,r,i)=>n(t,{id:`${e}-collect-totals`,operation:x,variant:`collect-totals`,bindings:[{name:`totals`,view:r,type:`f32`,access:`read`},{name:`allTotals`,view:P,type:`f32`,access:`read_write`},{name:`environment`,view:i,type:`f32`,access:`read`}],invocationCount:c+1,declarations:`const K: u32 = ${c}u;
${v(o,c)}`,body:`allTotals[allTotalsOffset + getScaleIndex() * (K + 1u) + index] = totals[totalsOffset + index];`}),R=F?void 0:I(`totals`,h),z=`${A}
${v(o,c)}
fn getShare(unit: u32, group: u32) -> f32 {
  let total = getEnvironmentTotal(unit);
  return select(0.0, environment[environmentOffset + unit * K + group] / total, total > 0.0);
}
fn getPopulationShare(group: u32) -> f32 {
  let total = totals[totalsOffset + K];
  return select(0.0, totals[totalsOffset + group] / total, total > 0.0);
}
fn getDiversity() -> f32 {
  var diversity = 0.0;
  for (var group = 0u; group < K; group++) {
    diversity += entropyTerm(getPopulationShare(group));
  }
  return diversity;
}`,B=e(t,`${i}-term-sums`,`float32`,b.length*T),V=e(t,`${i}-scale-cursor`,`uint32`,1);k.push(n(t,{id:`${i}-scale-cursor-clear`,operation:x,variant:`scale-cursor-clear`,bindings:[{name:`scaleCursor`,view:V,type:`u32`,access:`read_write`}],invocationCount:1,body:`scaleCursor[scaleCursorOffset] = 0xffffffffu;`}));let H=[];return b.forEach((r,s)=>{let u=`${i}-scale-${s}`,d=e(t,`${u}-environment`,`float32`,o*c+o+1),f=r?.status?.overflow||r?.status?.candidateOverflow?e(t,`${u}-ordinal`,`uint32`,1):void 0;H.push(f);let p=e(t,`${u}-sums`,`float32`,T),m=e(t,`${u}-term-partials`,`float32`,T*j),g=F?d:h;k.push(n(t,{id:`${u}-environment`,operation:x,variant:r?`environment`:`environment-aspatial`,bindings:[D,{name:`groupCounts`,view:h,type:`f32`,access:`read`},...r?[{name:`offsets`,view:r.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:r.neighbors,type:`u32`,access:`read`},{name:`weights`,view:r.weights,type:`f32`,access:`read`}]:[],{name:`environment`,view:d,type:`f32`,access:`read_write`},{name:`scaleCursor`,view:V,type:`u32`,access:`read_write`},...f?[{name:`scaleOrdinal`,view:f,type:`u32`,access:`read_write`}]:[]],invocationCount:o,declarations:r?`${A}
const ROWS: u32 = ${o}u;
const CAPACITY: u32 = 0xffffffffu;`:A,body:`${O}
  if (index == 0u) {
    let scale = scaleCursor[scaleCursorOffset] + 1u;
    scaleCursor[scaleCursorOffset] = scale;
    environment[environmentOffset + UNITS * K + UNITS] = f32(scale);
    ${f?`scaleOrdinal[scaleOrdinalOffset] = scale;`:``}
  }
  ${a.missingCountPolicy===`exclude-unit`?`if (groupCounts[groupCountsOffset + index * K] < 0.0) {
    for (var group = 0u; group < K; group++) { environment[environmentOffset + index * K + group] = 0.0; }
    environment[environmentOffset + UNITS * K + index] = 0.0;
    return;
  }`:``}
  ${r?`var total = 0.0;
  for (var group = 0u; group < K; group++) {
    var sum = SELF_WEIGHT * countAt(index, group);
    ${l(`true`,`sum += weight * countAt(neighbor, group);`)}
    environment[environmentOffset + index * K + group] = sum;
    total += sum;
  }
  environment[environmentOffset + UNITS * K + index] = total;`:`for (var group = 0u; group < K; group++) {
    environment[environmentOffset + index * K + group] = countAt(index, group);
  }
  environment[environmentOffset + UNITS * K + index] = unitTotal(index);`}`}));let _=R??I(`scale-${s}-totals`,g,d);if(k.push(...R?[L(u,_,d)]:[],n(t,{id:`${u}-terms`,operation:x,variant:`terms`,bindings:[D,{name:`groupCounts`,view:g,type:`f32`,access:`read`},{name:`environment`,view:d,type:`f32`,access:`read`},{name:`totals`,view:_,type:`f32`,access:`read`},{name:`partials`,view:m,type:`f32`,access:`read_write`}],invocationCount:j*S,workgroupSize:S,guardIndex:!1,declarations:M(T,z),body:`${O}
  let lane = localInvocationIndex;
  let group = (index - lane) / LANES;
  // A unit whose environment is empty has no composition: it contributes nothing to any sum.
  if (index < UNITS && getEnvironmentTotal(index) > 0.0) {
    let unitPopulation = unitTotal(index);
    var entropy = 0.0;
    var absolute = 0.0;
    for (var member = 0u; member < K; member++) {
      let share = getShare(index, member);
      let deviation = abs(share - getPopulationShare(member));
      entropy += entropyTerm(share);
      absolute += deviation;
      columnValues[2u + member] = unitPopulation * deviation;
      let base = max(1.0 - share, 0.0);
      let atkinson = select(0.0, pow(base, 1.0 - ATKINSON_B) * pow(share, ATKINSON_B), base > 0.0 && share > 0.0);
      columnValues[2u + K + member] = unitPopulation * atkinson;
      for (var other = 0u; other < K; other++) {
        columnValues[2u + 2u * K + member * K + other] = countAt(index, member) * getShare(index, other);
      }
    }
    columnValues[0] = unitPopulation * entropy;
    columnValues[1] = unitPopulation * absolute;
    // H sums t_i(E-E_i) only over units with a defined environment. The
    // population of an empty environment must not reappear in the E term.
    columnValues[TERM_COUNT - 1u] = unitPopulation;
  }
  reduceColumns(lane, group);`}),N(`${u}-sums`,m,T,p,{view:B,stride:T,environment:d})),y.environment||y.entropy||y.dissimilarity||y.theil){let e=[[`localEnvironment`,y.environment],[`localEntropy`,y.entropy],[`localDissimilarity`,y.dissimilarity],[`localTheil`,y.theil]];k.push(n(t,{id:`${u}-local`,operation:x,variant:`local-${e.map(([,e])=>+!!e).join(``)}`,bindings:[{name:`groupCounts`,view:g,type:`f32`,access:`read`},{name:`environment`,view:d,type:`f32`,access:`read`},{name:`totals`,view:_,type:`f32`,access:`read`},...e.flatMap(([e,t])=>t?[{name:e,view:t,type:`f32`,access:`read_write`}]:[])],invocationCount:o,declarations:z,body:`let unitPopulation = unitTotal(index);
  let scaleIndex = getScaleIndex();
  // An empty environment has no composition, so every local value of the unit is NaN.
  let hasEnvironment = getEnvironmentTotal(index) > 0.0;
  let populationTotal = totals[totalsOffset + K];
  let diversity = getDiversity();
  var entropy = 0.0;
  for (var group = 0u; group < K; group++) {
    let share = getShare(index, group);
    entropy += entropyTerm(share);
    ${y.environment?`localEnvironment[localEnvironmentOffset + (scaleIndex * UNITS + index) * K + group] =
      select(getNaN(), share, hasEnvironment);`:``}
    ${y.dissimilarity?`let populationShare = getPopulationShare(group);
    let scale = 2.0 * populationTotal * populationShare * (1.0 - populationShare);
    localDissimilarity[localDissimilarityOffset + (scaleIndex * UNITS + index) * K + group] =
      select(getNaN(), unitPopulation * abs(share - populationShare) / scale, scale > 0.0 && hasEnvironment);`:``}
  }
  ${y.entropy?`localEntropy[localEntropyOffset + scaleIndex * UNITS + index] =
    select(getNaN(), entropy, hasEnvironment);`:``}
  ${y.theil?`localTheil[localTheilOffset + scaleIndex * UNITS + index] =
    select(getNaN(), unitPopulation * (diversity - entropy) / (diversity * populationTotal), diversity > 0.0 && populationTotal > 0.0 && hasEnvironment);`:``}`}))}}),k.push(n(t,{id:`${i}-finalize`,operation:x,variant:`finalize`,bindings:[D,{name:`allTotals`,view:P,type:`f32`,access:`read`},{name:`allSums`,view:B,type:`f32`,access:`read`},{name:`indices`,view:_,type:`f32`,access:`read_write`}],invocationCount:b.length,declarations:`${u}
const K: u32 = ${c}u;
const TERM_COUNT: u32 = ${T}u;
const STRIDE: u32 = ${w.stride}u;
var<private> ATKINSON_B: f32;
fn entropyTerm(share: f32) -> f32 {
  return select(0.0, -share * log(share), share > 0.0);
}`,body:`ATKINSON_B = parameters[parametersOffset + 1u];
  let populationTotal = allTotals[allTotalsOffset + index * (K + 1u) + K];
  let sums = index * TERM_COUNT;
  let base = index * STRIDE;
  var diversity = 0.0;
  var variance = 0.0;
  for (var group = 0u; group < K; group++) {
    let share = select(0.0, allTotals[allTotalsOffset + index * (K + 1u) + group] / populationTotal, populationTotal > 0.0);
    diversity += entropyTerm(share);
    variance += share * (1.0 - share);
  }
  let hasPopulation = populationTotal > 0.0;
  indices[indicesOffset + base + ${w.entropy}u] = select(
    getNaN(), allSums[allSumsOffset + sums + TERM_COUNT - 1u] / populationTotal -
      allSums[allSumsOffset + sums] / (diversity * populationTotal), hasPopulation && diversity > 0.0);
  indices[indicesOffset + base + ${w.multiGroupDissimilarity}u] = select(
    getNaN(), allSums[allSumsOffset + sums + 1u] / (2.0 * populationTotal * variance), hasPopulation && variance > 0.0);
  indices[indicesOffset + base + ${w.diversity}u] = select(getNaN(), diversity, hasPopulation);
  for (var group = 0u; group < K; group++) {
    let groupTotal = allTotals[allTotalsOffset + index * (K + 1u) + group];
    let share = select(0.0, groupTotal / populationTotal, hasPopulation);
    let isMixed = hasPopulation && share > 0.0 && share < 1.0;
    let spread = 2.0 * populationTotal * share * (1.0 - share);
    indices[indicesOffset + base + ${w.dissimilarity}u + group] = select(
      getNaN(), allSums[allSumsOffset + sums + 2u + group] / spread, isMixed);
    let ratio = abs(allSums[allSumsOffset + sums + 2u + K + group] / select(1.0, groupTotal, groupTotal > 0.0));
    let atkinson = 1.0 - share / (1.0 - share) * pow(ratio, 1.0 / (1.0 - ATKINSON_B));
    indices[indicesOffset + base + ${w.atkinson}u + group] = select(getNaN(), atkinson, isMixed);
    for (var other = 0u; other < K; other++) {
      let exposure = allSums[allSumsOffset + sums + 2u + 2u * K + group * K + other];
      let value = select(getNaN(), exposure / groupTotal, groupTotal > 0.0);
      indices[indicesOffset + base + ${w.interaction}u + group * K + other] = value;
      if (other == group) {
        indices[indicesOffset + base + ${w.isolation}u + group] = value;
      }
    }
  }`})),b.forEach((e,r)=>{if(!e?.status?.overflow&&!e?.status?.candidateOverflow)return;let s=[[`overflow`,e.status.overflow],[`candidateOverflow`,e.status.candidateOverflow]],l=[[`indices`,_,w.stride],[`localEnvironment`,a.output.localEnvironment,o*c],[`localEntropy`,a.output.localEntropy,o],[`localDissimilarity`,a.output.localDissimilarity,o*c],[`localTheil`,a.output.localTheil,o]];k.push(n(t,{id:`${i}-scale-${r}-incomplete`,operation:x,variant:`incomplete`,bindings:[{name:`scaleOrdinal`,view:H[r],type:`u32`,access:`read`},...s.flatMap(([e,t])=>t?[{name:e,view:t,type:`u32`,access:`read`}]:[]),...l.flatMap(([e,t])=>t?[{name:e,view:t,type:`f32`,access:`read_write`}]:[])],invocationCount:Math.max(w.stride,o*c),declarations:`${u}
fn getScaleIndex() -> u32 { return scaleOrdinal[scaleOrdinalOffset]; }`,body:`if (!(${s.filter(([,e])=>e).map(([e])=>`${e}[${e}Offset] != 0u`).join(` || `)})) { return; }
  ${l.filter(([,e])=>e).map(([e,,t])=>`if (index < ${t}u${e===`indices`&&!F?` && index != ${w.diversity}u`:``}) { ${e}[${e}Offset + getScaleIndex() * ${t}u + index] = getNaN(); }`).join(`
  `)}`}))}),k}};export{_ as n,g as r,w as t};