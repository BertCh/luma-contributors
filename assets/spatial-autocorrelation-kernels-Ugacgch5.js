import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,v as n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{s as i}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as a,n as o,o as s,u as c}from"./wgsl-common-BKrfDSni.js";import{t as l}from"./statistics-kernel-node-DbH0yRV-.js";import{t as u}from"./spatial-statistics-counts-wgsl-Dz-SZIk5.js";import{r as d,s as f}from"./spatial-weights-PUAK1p6Y.js";import{a as p,c as m,t as h}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as g}from"./parameter-schema-CvzbAiM5.js";import{C as _,_ as v,j as y}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as b}from"./spatial-weights-loss-CW3ZOBX8.js";import{a as x}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as S}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as C}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{n as w,t as T}from"./float32-values-tgmhwQkW.js";function E(e,n,a,o,s,l,u){let d=t(e,`${n}-minimum-rows`,`float32`,a),f=t(e,`${n}-maximum-rows`,`float32`,a),p=t(e,`${n}-minimum`,`float32`,1),m=t(e,`${n}-maximum`,`float32`,1),h=t(e,`${n}-minimum-flags`,`uint32`,a),g=t(e,`${n}-maximum-flags`,`uint32`,a),_=t(e,`${n}-minimum-count`,`uint32`,1),v=t(e,`${n}-maximum-count`,`uint32`,1),y=(e,t,n=`read`)=>({name:e,view:t,type:t.format===`uint32`?`u32`:`f32`,access:n}),b=(t,r,a,o)=>i(e,{id:`${n}-${t}`,operation:`spatial-conditional-population`,variant:t,invocationCount:r,bindings:a,declarations:c,body:o});return[b(`extrema-rows`,a,[y(`statistics`,s),y(`values`,o),y(`minimumRows`,d,`read_write`),y(`maximumRows`,f,`read_write`)],`let value = values[valuesOffset + index]; let finite = isFiniteBits(statistics[statisticsOffset + index]);
minimumRows[minimumRowsOffset + index] = select(3.402823466e38, value, finite); maximumRows[maximumRowsOffset + index] = select(-3.402823466e38, value, finite);`),...new r({id:`${n}-minimum`,input:d,output:p,operation:`min`}).getCommandNodes(e),...new r({id:`${n}-maximum`,input:f,output:m,operation:`max`}).getCommandNodes(e),b(`extrema-flags`,a,[y(`statistics`,s),y(`values`,o),y(`minimum`,p),y(`maximum`,m),y(`minimumFlags`,h,`read_write`),y(`maximumFlags`,g,`read_write`)],`let value = values[valuesOffset + index]; let finite = isFiniteBits(statistics[statisticsOffset + index]);
minimumFlags[minimumFlagsOffset + index] = u32(finite && value == minimum[minimumOffset]); maximumFlags[maximumFlagsOffset + index] = u32(finite && value == maximum[maximumOffset]);`),...new r({id:`${n}-minimum-count`,input:h,output:_,operation:`sum`}).getCommandNodes(e),...new r({id:`${n}-maximum-count`,input:g,output:v,operation:`sum`}).getCommandNodes(e),b(`centered-extrema-rows`,a,[y(`statistics`,s),y(`minimumRows`,d,`read_write`),y(`maximumRows`,f,`read_write`)],`let value = statistics[statisticsOffset + index]; let finite = isFiniteBits(value);
minimumRows[minimumRowsOffset + index] = select(3.402823466e38, value, finite); maximumRows[maximumRowsOffset + index] = select(-3.402823466e38, value, finite);`),...new r({id:`${n}-centered-minimum`,input:d,output:p,operation:`min`}).getCommandNodes(e),...new r({id:`${n}-centered-maximum`,input:f,output:m,operation:`max`}).getCommandNodes(e),b(`conditional-constants`,1,[y(`statistics`,s,`read_write`),y(`minimum`,p),y(`maximum`,m),y(`minimumCount`,_),y(`maximumCount`,v),y(`counts`,l),y(`parameters`,u)],`let others = max(counts[countsOffset], 1u) - 1u; let computed = parameters[parametersOffset + 1u] == 0.0;
statistics[statisticsOffset + ${a+6}u] = minimum[minimumOffset]; statistics[statisticsOffset + ${a+7}u] = maximum[maximumOffset];
statistics[statisticsOffset + ${a+8}u] = f32(u32(computed && minimumCount[minimumCountOffset] >= others));
statistics[statisticsOffset + ${a+9}u] = f32(u32(computed && maximumCount[maximumCountOffset] >= others));`)]}var D=4294967295,O=2**24,k=g({id:`spatial-autocorrelation`,format:`float32`,wordLength:8,fields:[{name:`significanceLevel`,format:`float32`,wordOffset:0,defaultValue:.05,minimum:Number.MIN_VALUE,maximum:1-2**-52/2,dynamic:!0},{name:`useFixedMoments`,format:`float32`,wordOffset:1,defaultValue:0,minimum:0,maximum:1,dynamic:!0},{name:`fixedCount`,format:`float32`,wordOffset:2,defaultValue:0,minimum:0,dynamic:!0},{name:`fixedMean`,format:`float32`,wordOffset:3,defaultValue:0,dynamic:!0},{name:`fixedVariance`,format:`float32`,wordOffset:4,defaultValue:0,minimum:0,dynamic:!0},{name:`fixedCountHigh`,format:`float32`,wordOffset:5,defaultValue:0,minimum:0,maximum:65535,dynamic:!0},{name:`fixedCountLow`,format:`float32`,wordOffset:6,defaultValue:0,minimum:0,maximum:65535,dynamic:!0},{name:`useExtendedFixedCount`,format:`float32`,wordOffset:7,defaultValue:0,minimum:0,maximum:1,dynamic:!0}]}),A=[1.6448536269514722,1.959963984540054,2.5758293035489004],j=[.1,.05,.01],M={NOT_SIGNIFICANT:0,HIGH_HIGH:1,LOW_HIGH:2,LOW_LOW:3,HIGH_LOW:4};function N(t={},n=new Float32Array(8)){let r=`getGPUSpatialAutocorrelationParameterValues`;v(r,`target length`,n.length,8);let i=t.significanceLevel??.05;e(r,Math.fround(i)>0&&Math.fround(i)<1,`significanceLevel must remain in (0, 1) after float32 packing`);let a=t.fixedMoments;a&&(v(r,`fixedMoments.count`,a.count,2,D),e(r,Number.isFinite(Math.fround(a.mean)),`fixedMoments.mean must be finite after float32 packing`),e(r,Number.isFinite(Math.fround(a.variance))&&Math.fround(a.variance)>0,`fixedMoments.variance must be finite and positive after float32 packing`));let o=!!(a&&a.count>O);return n.set([i,+!!a,a?.count??0,a?.mean??0,a?.variance??0,o?Math.floor(a.count/65536):0,o?a.count%65536:0,+!!o]),n}var P=4096,F=4294963199,I=256,L=0,R=1,z=2;function B(e,t){let n=t??1;return v(e,`minimumNeighbors`,n),n}function V(t,r=!1){let{id:i,weights:a}=t,o=m(i,a);if(r?H(i,`weights.status`,a.status):b(i,a),`chunks`in a)for(let[t,n]of a.chunks.entries()){let a=`weights.chunks[${t}].weights.status`,o=n.weights.status;r&&H(i,a,o),e(i,!o?.overflow&&!o?.candidateOverflow,`${a} loss flags must be aggregated on the outer weights.status port`)}if(w(t.values,`${i} values`),y(t.parameters,[`float32`],`${i} parameters`),t.islands!==void 0&&f(i,t.islands),t.weights.status?.overflow&&n(t.weights.status.overflow,`${i} weights.status.overflow`),t.weights.status?.candidateOverflow&&(y(t.weights.status.candidateOverflow,[`uint32`],`${i} weights.status.candidateOverflow`),v(i,`weights.status.candidateOverflow length`,t.weights.status.candidateOverflow.length,1)),v(i,`weights row count`,o,1,F),t.values.length!==o)throw Error(`${i} values length must equal the weights row count`);if(v(i,`parameters length`,t.parameters.length,8),t.mask&&(n(t.mask,`${i} mask`),t.mask.length!==o))throw Error(`${i} mask length must equal the weights row count`);return t.globalCounts&&(y(t.globalCounts,[`uint32`],`${i} output.globalCounts`),v(i,`output.globalCounts length`,t.globalCounts.length,2,2)),t.globalStatistics&&(y(t.globalStatistics,[`float32`],`${i} output.globalStatistics`),v(i,`output.globalStatistics length`,t.globalStatistics.length,5)),o}function H(t,n,r){for(let i of[`converged`,`iterationLimitReached`,`unresolvedCount`])e(t,r?.[i]===void 0,`${n}.${i} cannot be qualified; verify the CSR is complete, then omit this view and retain overflow and candidateOverflow`)}function U(e,t,n=[]){S(e,t.id,8),x(e,t.id,Object.fromEntries([...p(t.weights),t.weights.status?.overflow,t.weights.status?.candidateOverflow,t.values,t.parameters,t.mask,t.globalStatistics,t.globalCounts,...n].map((e,t)=>[`binding ${t}`,e]))),_(e.device,t.id,`statistics scratch`,(t.values.length+10)*4,`reduce packed values rows or request larger device bindings`)}var W=`
${a}
${u}

// A runtime operand keeps the quiet-NaN bit pattern out of constant evaluation.
${s}

// Two-sided normal p-value erfc(|z| / sqrt(2)) through the shared erfcValue (Numerical Recipes
// erfcc Chebyshev fit, fractional error below 1.2e-7), so tiny p-values keep relative accuracy.
${o}

// Floor of every analytic (normal) p-value: the smallest normal f32. f32 exp underflows beyond
// |z| of about 13, where erfc would read exactly 0; a floor keeps such p-values positive, so they
// stay ordered against larger ones in a multiple-testing correction and safe under log(). One
// rule for the global, local, hot-spot and emerging-hot-spot statistics.
const ANALYTIC_P_VALUE_FLOOR: f32 = 1.17549435e-38;

fn getTwoSidedPValue(z: f32) -> f32 {
  return clamp(erfcValue(abs(z) * 0.70710678118654752), ANALYTIC_P_VALUE_FLOOR, 1.0);
}
`;function G(){return`
fn readParameter(slot: u32) -> f32 {
  return parameters[parametersOffset + slot];
}

${W}
`}function K(e,t){return d(`isFiniteFloat(statistics[statisticsOffset + neighbor])`,e,`index`,t)}function q(e,n){U(e,n);let{id:r,operation:i,parameters:a,mask:o,weights:s}=n,c=T(e,`${r}-values`,n.values),u=c.view,f=u.length,p=Math.ceil(f/P),m=G(),g=[...c.nodes],_=n.islands!==void 0,v=n.islands===`keep`,y=s.status?.overflow,b=s.status?.candidateOverflow,x=h(s),S=t(e,`${r}-value-partials`,`float32`,p),w=t(e,`${r}-count-partials`,`uint32`,p),D=_?t(e,`${r}-island-partials`,`uint32`,p):void 0,O=t(e,`${r}-deviation-partials`,`float32`,p),k=t(e,`${r}-square-partials`,`float32`,p),A=t(e,`${r}-statistics`,`float32`,f+10),j=n.globalCounts??t(e,`${r}-counts`,`uint32`,2),M=_?t(e,`${r}-row-states`,`uint32`,f):void 0,N=o?[{name:`mask`,view:o,type:`u32`,access:`read`}]:[],F=`fn isRawRowValid(row: u32) -> bool {
  return ${o?`mask[maskOffset + row] != 0u && `:``}isFiniteFloat(values[valuesOffset + row]);
}`,B=M?[{name:`rowStates`,view:M,type:`u32`,access:`read`}]:N,V=`${W}
const MOMENTS: u32 = ${f}u;
const ROW_COUNT: u32 = ${f}u;
const BLOCK_ROWS: u32 = ${P}u;
const WORKGROUP_SIZE: u32 = ${I}u;
${M?`fn isRowValid(row: u32) -> bool {
  let state = rowStates[rowStatesOffset + row];
  return state == ${R}u || (state == ${z}u && ${v});
}`:F.replace(`isRawRowValid`,`isRowValid`)}`;return M&&g.push(...x.map(t=>C(e,{rowBase:t.rowStart,id:`${r}-row-states${t.idSuffix}`,operation:i,variant:`row-states`,bindings:[{name:`offsets`,view:t.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:t.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t.weights.weights,type:`f32`,access:`read`},{name:`values`,view:u,type:`f32`,access:`read`},...N,{name:`rowStates`,view:M,type:`u32`,access:`read_write`}],invocationCount:t.rowCount,declarations:`${W}
const ROWS: u32 = ${f}u;
${F}`,body:`if (!isRawRowValid(index)) {
    rowStates[rowStatesOffset + index] = ${L}u;
    return;
  }
  var hasNeighbor = false;
  ${d(`isRawRowValid(neighbor)`,`hasNeighbor = true; break;`,`index`,`WEIGHTS_ROW_START`)}
  rowStates[rowStatesOffset + index] = select(${z}u, ${R}u, hasNeighbor);`}))),g.push(l(e,{id:`${r}-moments-blocks`,operation:i,variant:`moments-blocks`,bindings:[{name:`values`,view:u,type:`f32`,access:`read`},...B,{name:`valuePartials`,view:S,type:`f32`,access:`read_write`},{name:`countPartials`,view:w,type:`u32`,access:`read_write`},...D?[{name:`islandPartials`,view:D,type:`u32`,access:`read_write`}]:[]],workgroupSize:I,invocationCount:p*I,guardIndex:!1,declarations:`${V}
var<workgroup> partialSums: array<f32, ${I}>;
var<workgroup> partialCounts: array<u32, ${I}>;
var<workgroup> partialIslands: array<u32, ${I}>;`,body:`let blockIndex = index / WORKGROUP_SIZE;
  let isInRange = index < INVOCATION_COUNT;
  var sum = 0.0;
  var count = 0u;
  var islands = 0u;
  if (isInRange) {
    let end = min((blockIndex + 1u) * BLOCK_ROWS, ROW_COUNT);
    for (var row = blockIndex * BLOCK_ROWS + localInvocationIndex; row < end; row += WORKGROUP_SIZE) {
      if (isRowValid(row)) {
        sum += values[valuesOffset + row];
        count++;
      }
      ${M?`islands += select(0u, 1u, rowStates[rowStatesOffset + row] == ${z}u);`:``}
    }
  }
  partialSums[localInvocationIndex] = sum;
  partialCounts[localInvocationIndex] = count;
  partialIslands[localInvocationIndex] = islands;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
      partialIslands[localInvocationIndex] += partialIslands[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    valuePartials[valuePartialsOffset + blockIndex] = partialSums[0];
    countPartials[countPartialsOffset + blockIndex] = partialCounts[0];
    ${D?`islandPartials[islandPartialsOffset + blockIndex] = partialIslands[0];`:``}
  }`}),l(e,{id:`${r}-moments-mean`,operation:i,variant:`moments-mean`,bindings:[{name:`valuePartials`,view:S,type:`f32`,access:`read`},{name:`countPartials`,view:w,type:`u32`,access:`read`},...D?[{name:`islandPartials`,view:D,type:`u32`,access:`read`}]:[],{name:`statistics`,view:A,type:`f32`,access:`read_write`},{name:`counts`,view:j,type:`u32`,access:`read_write`}],workgroupSize:I,invocationCount:I,guardIndex:!1,declarations:`${W}
const MOMENTS: u32 = ${f}u;
const BLOCK_COUNT: u32 = ${p}u;
const WORKGROUP_SIZE: u32 = ${I}u;
var<workgroup> partialSums: array<f32, ${I}>;
var<workgroup> partialCounts: array<u32, ${I}>;
var<workgroup> partialIslands: array<u32, ${I}>;`,body:`var sum = 0.0;
  var count = 0u;
  var islands = 0u;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += WORKGROUP_SIZE) {
    sum += valuePartials[valuePartialsOffset + blockIndex];
    count += countPartials[countPartialsOffset + blockIndex];
    ${D?`islands += islandPartials[islandPartialsOffset + blockIndex];`:``}
  }
  partialSums[localInvocationIndex] = sum;
  partialCounts[localInvocationIndex] = count;
  partialIslands[localInvocationIndex] = islands;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
      partialCounts[localInvocationIndex] += partialCounts[localInvocationIndex + stride];
      partialIslands[localInvocationIndex] += partialIslands[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    // The count is exact in u32 and converted to f32 only here. The mean is provisional: the
    // deviation pass corrects it.
    counts[countsOffset] = partialCounts[0];
    counts[countsOffset + 1u] = partialIslands[0];
    let total = f32(partialCounts[0]);
    statistics[statisticsOffset + MOMENTS] = total;
    statistics[statisticsOffset + MOMENTS + 1u] = select(getQuietNaN(index), divideBySpatialCount(partialSums[0], partialCounts[0]), total >= 1.0);
    statistics[statisticsOffset + MOMENTS + 4u] = f32(partialIslands[0]);
  }`}),l(e,{id:`${r}-moments-deviations`,operation:i,variant:`moments-deviations`,bindings:[{name:`values`,view:u,type:`f32`,access:`read`},...B,{name:`statistics`,view:A,type:`f32`,access:`read_write`},{name:`deviationPartials`,view:O,type:`f32`,access:`read_write`}],workgroupSize:I,invocationCount:p*I,guardIndex:!1,declarations:`${V}
var<workgroup> partialSums: array<f32, ${I}>;`,body:`let blockIndex = index / WORKGROUP_SIZE;
  let isInRange = index < INVOCATION_COUNT;
  var sum = 0.0;
  if (isInRange) {
    let provisionalMean = statistics[statisticsOffset + MOMENTS + 1u];
    let end = min((blockIndex + 1u) * BLOCK_ROWS, ROW_COUNT);
    for (var row = blockIndex * BLOCK_ROWS + localInvocationIndex; row < end; row += WORKGROUP_SIZE) {
      let valid = isRowValid(row);
      let deviation = values[valuesOffset + row] - provisionalMean;
      statistics[statisticsOffset + row] = select(getQuietNaN(row), deviation, valid);
      sum += select(0.0, deviation, valid);
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    deviationPartials[deviationPartialsOffset + blockIndex] = partialSums[0];
  }`}),l(e,{id:`${r}-moments-correct`,operation:i,variant:`moments-correct`,bindings:[{name:`deviationPartials`,view:O,type:`f32`,access:`read`},{name:`parameters`,view:a,type:`f32`,access:`read`},{name:`statistics`,view:A,type:`f32`,access:`read_write`},{name:`counts`,view:j,type:`u32`,access:`read_write`},...y?[{name:`overflow`,view:y,type:`u32`,access:`read`}]:[],...b?[{name:`candidateOverflow`,view:b,type:`u32`,access:`read`}]:[]],workgroupSize:I,invocationCount:I,guardIndex:!1,declarations:`${m}
const MOMENTS: u32 = ${f}u;
const BLOCK_COUNT: u32 = ${p}u;
const WORKGROUP_SIZE: u32 = ${I}u;
var<workgroup> partialSums: array<f32, ${I}>;`,body:`var sum = 0.0;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += WORKGROUP_SIZE) {
    sum += deviationPartials[deviationPartialsOffset + blockIndex];
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    var total = statistics[statisticsOffset + MOMENTS];
    var mean = statistics[statisticsOffset + MOMENTS + 1u];
    // Mean of the first-pass deviations: what the center pass subtracts from each stored deviation.
    var residualMean = 0.0;
    if (total >= 1.0) {
      residualMean = divideBySpatialCount(partialSums[0], counts[countsOffset]);
    }
    if (readParameter(1u) != 0.0) {
      // Fixed moments: center on the given mean, again through the stored deviations.
      residualMean = readParameter(3u) - mean;
      let packedCount = (u32(readParameter(5u)) << 16u) | u32(readParameter(6u));
      if (readParameter(7u) == 1.0) { counts[countsOffset] = packedCount; }
      else { counts[countsOffset] = u32(readParameter(2u)); }
      total = f32(counts[countsOffset]);
      mean = readParameter(3u);
    } else {
      mean += residualMean;
    }
    ${y||b?`// Incomplete weights: suppress statistics and inference.
    if (${[y?`overflow[overflowOffset] != 0u`:void 0,b?`candidateOverflow[candidateOverflowOffset] != 0u`:void 0].filter(Boolean).join(` || `)}) {
      mean = getQuietNaN(index);
      residualMean = getQuietNaN(index);
    }`:``}
    statistics[statisticsOffset + MOMENTS] = total;
    statistics[statisticsOffset + MOMENTS + 1u] = mean;
    statistics[statisticsOffset + MOMENTS + 5u] = residualMean;
  }`}),l(e,{id:`${r}-center`,operation:i,variant:`center`,bindings:[{name:`values`,view:u,type:`f32`,access:`read`},...B,{name:`statistics`,view:A,type:`f32`,access:`read_write`},{name:`squarePartials`,view:k,type:`f32`,access:`read_write`}],workgroupSize:I,invocationCount:p*I,guardIndex:!1,declarations:`${V}
var<workgroup> partialSums: array<f32, ${I}>;`,body:`let blockIndex = index / WORKGROUP_SIZE;
  let isInRange = index < INVOCATION_COUNT;
  var sum = 0.0;
  if (isInRange) {
    let residualMean = statistics[statisticsOffset + MOMENTS + 5u];
    let end = min((blockIndex + 1u) * BLOCK_ROWS, ROW_COUNT);
    for (var row = blockIndex * BLOCK_ROWS + localInvocationIndex; row < end; row += WORKGROUP_SIZE) {
      let valid = isRowValid(row);
      // The stored first-pass deviation minus the mean of those deviations. It is read back from
      // memory, not recomputed as (x - mean1) - mean2, which a shader compiler may reassociate to
      // x - (mean1 + mean2).
      let centered = statistics[statisticsOffset + row] - residualMean;
      // Rows outside the analysis store quiet NaN, which every later kernel reads as "not a focus
      // row and not a neighbor".
      statistics[statisticsOffset + row] = select(getQuietNaN(row), centered, valid);
      sum += select(0.0, centered * centered, valid);
    }
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (isInRange && localInvocationIndex == 0u) {
    squarePartials[squarePartialsOffset + blockIndex] = partialSums[0];
  }`}),l(e,{id:`${r}-moments-variance`,operation:i,variant:`moments-variance`,bindings:[{name:`squarePartials`,view:k,type:`f32`,access:`read`},{name:`parameters`,view:a,type:`f32`,access:`read`},{name:`statistics`,view:A,type:`f32`,access:`read_write`},{name:`counts`,view:j,type:`u32`,access:`read_write`},...n.globalStatistics?[{name:`globalStatistics`,view:n.globalStatistics,type:`f32`,access:`read_write`}]:[]],workgroupSize:I,invocationCount:I,guardIndex:!1,declarations:`${m}
const MOMENTS: u32 = ${f}u;
const BLOCK_COUNT: u32 = ${p}u;
const WORKGROUP_SIZE: u32 = ${I}u;
var<workgroup> partialSums: array<f32, ${I}>;`,body:`var sum = 0.0;
  for (var blockIndex = localInvocationIndex; blockIndex < BLOCK_COUNT; blockIndex += WORKGROUP_SIZE) {
    sum += squarePartials[squarePartialsOffset + blockIndex];
  }
  partialSums[localInvocationIndex] = sum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (localInvocationIndex == 0u) {
    let count = statistics[statisticsOffset + MOMENTS];
    let mean = statistics[statisticsOffset + MOMENTS + 1u];
    var sumOfSquares = partialSums[0];
    var variance = select(getQuietNaN(index), divideBySpatialCount(sumOfSquares, counts[countsOffset]), count >= 1.0);
    if (readParameter(1u) != 0.0) {
      variance = readParameter(4u);
      sumOfSquares = multiplyBySpatialCount(variance, counts[countsOffset]);
    }
    statistics[statisticsOffset + MOMENTS + 2u] = variance;
    statistics[statisticsOffset + MOMENTS + 3u] = sumOfSquares;
    ${n.globalStatistics?`globalStatistics[globalStatisticsOffset] = count;
    globalStatistics[globalStatisticsOffset + 1u] = mean;
    globalStatistics[globalStatisticsOffset + 2u] = variance;
    globalStatistics[globalStatisticsOffset + 3u] = sqrt(variance);
    globalStatistics[globalStatisticsOffset + 4u] = statistics[statisticsOffset + MOMENTS + 4u];`:``}
  }`})),(i===`GPULocalMoran`||i===`GPUHotSpotAnalysis`)&&g.push(...E(e,r,f,u,A,j,a)),{nodes:g,statistics:A,counts:j}}export{B as a,A as c,k as d,N as f,K as i,j as l,q as n,U as o,G as r,V as s,W as t,M as u};