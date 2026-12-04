import{n as e}from"./permutation-parameters-BP900sLl.js";import{a as t,i as n,r}from"./permutation-cause-status-BU6OcCxl.js";import{l as i}from"./spatial-weights-loss-CW3ZOBX8.js";import{a,i as o,o as s,r as c,t as l}from"./permutation-construction-DW8I_bBM.js";import{c as u,d,i as f,l as p,n as m,o as h,r as g,s as _,u as v}from"./permutation-inference-kernels-BBKnb8qy.js";import{d as y,v as b}from"./construction-snapshot-DoJVhTks.js";import{t as x}from"./gpu-reduction-3lRYdrui.js";import{o as S,t as ee}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as C}from"./statistics-kernel-node-DbH0yRV-.js";import{C as te,D as ne,O as w,_ as T,j as E,v as re,w as D}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as ie,s as O}from"./spatial-weights-PUAK1p6Y.js";import{a as ae,t as k}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{i as A}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as oe}from"./spatial-statistics-collective-node-CzcacNSu.js";import{t as se}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as ce}from"./permutation-random-DeOcgHca.js";import{t as le}from"./permutation-shuffle-zu7WXW69.js";import{t as ue}from"./philox-random-CF1QEW4n.js";import{n as j}from"./define-run-CmSjKmXo.js";import{l as de,s as fe,u as pe}from"./pointer-overlay-BrluZLp7.js";import{h as M}from"./inputs-whB07slW.js";import{n as N,t as me}from"./permutation-chart-Bi1ASSDk.js";import{a as P,m as F,o as I}from"./point-field-B6LCH9wV.js";import{Ur as L}from"./entry-preview-BpX85BBF.js";var he=2048,ge=16777215,R=`GPUGlobalPermutationTest`,z=256,B=he,V=256,H=256,U=128,W=64,_e=2**25,ve=4096,ye=96,be=32,xe={base:4,greater:5,lesser:6,stoppedAt:7,done:8,length:12};function G(e,t){let n=Math.ceil(e/B);return Math.min(t,Math.max(Math.ceil(U/n),Math.ceil(t/W),1))}var Se=ge,K={observed:0,pseudoPValue:1,exceedances:2,permutationCount:3,simulatedMean:4,simulatedStandardDeviation:5,zSimulated:6,pZSimulated:7,minimum:8,maximum:9,islandCount:10,analysisCount:11,length:12};function Ce(e){return k(e).reduce((e,t)=>e+Math.ceil(t.rowCount/B),0)}var we=class{id;props;estimatedCommandNodeCount;constructor(e){e=l(e);let n=e.id??`global-permutation-test`;if(this.id=n,this.props=e,v({...e,id:n,operation:R,analysisCount:e.output.analysisCount,islandCount:e.output.islandCount}),![`moran`,`geary`,`getisOrdG`,`bivariateMoran`,`leesL`].includes(e.statistic))throw Error(`${n} unknown statistic ${e.statistic}`);if(s(n,e.stopAfterExceedances,a(n,e.alternative),e.maximumPermutations),O(n,e.islands),e.permutationBatchSize!==void 0&&(T(n,`permutationBatchSize`,e.permutationBatchSize,1,e.maximumPermutations+1),w(n,`permutationBatchSize x rows`,e.permutationBatchSize*e.values.length,_e),w(n,`permutation batches`,Math.ceil((e.maximumPermutations+ +(e.stopAfterExceedances===void 0))/e.permutationBatchSize),ve)),(e.statistic===`bivariateMoran`||e.statistic===`leesL`)&&!e.secondValues)throw Error(`${n} ${e.statistic} requires secondValues`);w(n,`permutations x row blocks`,(e.maximumPermutations+1)*Ce(e.weights),Se);let r=k(e.weights).length,o=e.stopAfterExceedances!==void 0,c=e.permutationBatchSize??(o?G(e.values.length,e.maximumPermutations):e.maximumPermutations+1),u=Math.ceil((e.maximumPermutations+ +!o)/c),f=e.statistic===`bivariateMoran`||e.statistic===`leesL`||e.statistic===`getisOrdG`,p=i([e.weights],n,!0),m=(e.output.status?.weightsOverflow?Math.max(1,Math.ceil(p.overflow.length/7)):0)+(e.output.status?.candidateOverflow?Math.max(1,Math.ceil(p.candidateOverflow.length/7)):0)+ +!!e.output.status?.invalidInput+ +!!e.output.status?.overflow+ +!!e.output.status?.complete;this.estimatedCommandNodeCount=ye+(f?be:0)+(e.statistic===`getisOrdG`?Math.ceil(Math.log2(e.values.length))+2:0)+ +!!o+m+3*r+d(e.weights).length+u*(r+3),re(n,this.estimatedCommandNodeCount);let{output:h}=e;if(t(n,h.status),E(h.summary,[`float32`],`${n} output.summary`),T(n,`output.summary length`,h.summary.length,K.length),h.referenceDistribution&&(E(h.referenceDistribution,[`float32`],`${n} output.referenceDistribution`),h.referenceDistribution.length!==e.maximumPermutations))throw Error(`${n} referenceDistribution length must equal maximumPermutations`);h.histogram&&(b(h.histogram,`${n} output.histogram`),T(n,`output.histogram length`,h.histogram.length)),A(n,{...e.output,status:void 0,...e.output.status}),D(n,[e.output.summary,e.output.analysisCount,e.output.islandCount,e.output.referenceDistribution,e.output.histogram,...Object.values(e.output.status??{})],[...ae(e.weights,!0),e.values,e.secondValues,e.mask,e.parameters,e.weights.status?.overflow])}getParameterValues(t){return e(t,{maximumPermutations:this.props.maximumPermutations})}getInferenceMetadata(e){let t=this.getParameterValues(e),n=O(this.id,this.props.islands)===`keep`;return{alternative:a(this.id,this.props.alternative),requestedPermutationCount:t[2],stoppingRule:this.props.stopAfterExceedances===void 0?{method:`fixed-count`}:{method:`besag-clifford`,stopAfterExceedances:this.props.stopAfterExceedances},pValueConstruction:a(this.id,this.props.alternative)===`two-sided`?`doubled-minimum-tail`:`upper-tail-count`,seed:t[0]+t[1]*2**32,multipleTesting:`none`,testedRowsDefinition:`one global statistic over the analysis rows (nonzero mask, finite values; islands, `+(n?`rows without a positive-weight neighbor, are kept in n)`:`rows without a positive-weight neighbor, are excluded)`)}}getCommandNodes(e){let{id:t,props:i}=this,{weights:s,parameters:l,statistic:d,maximumPermutations:v}=i,b=k(s);ne(t,e,[...ae(s,!0),i.values,i.secondValues,i.mask,l,s.status?.overflow,i.output.summary,i.output.analysisCount,i.output.islandCount,i.output.referenceDistribution,i.output.histogram,...Object.values(i.output.status??{})]),i.permutationBatchSize!==void 0&&te(e.device,t,`materialized permutation values`,i.permutationBatchSize*i.values.length*Float32Array.BYTES_PER_ELEMENT,`reduce permutationBatchSize or rows`),p(e,{...i,id:t,operation:R},[i.output.summary,i.output.analysisCount,i.output.islandCount,i.output.referenceDistribution,i.output.histogram,...Object.values(i.output.status??{})]),te(e.device,t,`pair partials scratch`,(v+1)*Ce(s)*4,`reduce maximumPermutations or packed rows`);let S=i.values.length,w=d===`leesL`,T=d===`bivariateMoran`||w,E=a(t,i.alternative),re=c(E),D=_(e,{...i,analysisCount:i.output.analysisCount,islandCount:i.output.islandCount,secondValues:T?i.secondValues:void 0,islands:i.islands,id:`${t}-inputs`,operation:R,normalizeValues:T||d===`getisOrdG`,orderedPairMass:d===`getisOrdG`,centerX:d!==`getisOrdG`}),O=D.nodes,{rowPositions:A,compactX:j,compactY:de,totals:fe,islandCount:pe}=D,M=Ce(s),N=v+1,me=y(e,`${t}-partials`,`float32`,N*M),P=y(e,`${t}-pair-sums`,`float32`,N),F=i.permutationBatchSize,I=F!==void 0,L=T?`compactY`:`compactX`,he=w?I?`lag += weight * permutedX[permutedXOffset + slotBase + neighborPosition];
        lagY += weight * permutedY[permutedYOffset + slotBase + neighborPosition];`:`let permutedNeighbor = getPermutedPosition(neighborPosition, permutation, count);
        lag += weight * compactX[compactXOffset + permutedNeighbor];
        lagY += weight * compactY[compactYOffset + permutedNeighbor];`:d===`geary`?`let difference = focus - neighborValue;
        lag += weight * difference * difference;`:`lag += weight * neighborValue;`,ge=w?`partialSum += lag * lagY;`:d===`geary`?`partialSum += lag;`:`partialSum += focus * lag;`,H=i.stopAfterExceedances,U=H!==void 0,W=U||I?y(e,`${t}-batch-state`,`uint32`,xe.length):void 0,_e=W??l,ve=I&&d!==`bivariateMoran`,ye=I&&T,be=ve?y(e,`${t}-permuted-x`,`float32`,F*S):void 0,G=ye?y(e,`${t}-permuted-y`,`float32`,F*S):void 0,Se=[{name:`rowPositions`,view:A,type:`u32`,access:`read`},...I?[...d===`bivariateMoran`?[{name:`compactX`,view:j,type:`f32`,access:`read`}]:[],...be?[{name:`permutedX`,view:be,type:`f32`,access:`read`}]:[],...G?[{name:`permutedY`,view:G,type:`f32`,access:`read`}]:[]]:[{name:`compactX`,view:j,type:`f32`,access:`read`},...T?[{name:`compactY`,view:de,type:`f32`,access:`read`}]:[]],{name:`parameters`,view:_e,type:`u32`,access:`read`},{name:`partials`,view:me,type:`f32`,access:`read_write`}],we=b.map(e=>Math.ceil(e.rowCount/B)),Te=(t,n=b[0])=>{let r=we[n.chunkIndex],i=we.slice(0,n.chunkIndex).reduce((e,t)=>e+t,0),a=n.isWhole?t.invocationCount:t.invocationCount/M*r;return oe(e,{id:`${t.id}${n.idSuffix}`,operation:R,variant:t.variant,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:D.chunks[n.chunkIndex].effective,type:`f32`,access:`read`},...Se],workgroupSize:V,invocationCount:a,parameterValues:[n.rowStart,n.rowCount,r,i],...t.gate,declarations:`const ROWS: u32 = ${S}u;
var<private> CAPACITY: u32;
var<private> WEIGHTS_ROW_START: u32;
var<private> CHUNK_ROW_COUNT: u32;
var<private> BLOCK_BASE: u32;
const PARTIAL_BLOCK_COUNT: u32 = ${M}u;
const INVALID_POSITION: u32 = ${g}u;
const BLOCK_ROWS: u32 = ${B}u;
var<private> BLOCK_COUNT: u32;
const WORKGROUP_SIZE: u32 = ${V}u;
var<workgroup> partialSums: array<f32, ${V}>;
${u(v)}${I?``:`
${ce}
${le(ue.permutationShuffle.id,198)}
fn getPermutedPosition(position: u32, permutation: u32, count: u32) -> u32 {
  if (permutation == 0u) {
    return position;
  }
  return getSwapOrNotPermutationIndex(position, count);
}`}`,body:`CAPACITY = arrayLength(&neighbors) - neighborsOffset;
  WEIGHTS_ROW_START = getChunkParameter(36u);
  CHUNK_ROW_COUNT = getChunkParameter(37u);
  BLOCK_COUNT = getChunkParameter(38u);
  BLOCK_BASE = getChunkParameter(39u);
  let permutationWorkgroupIndex = index / WORKGROUP_SIZE;
  let permutation = ${t.permutationWGSL};
  let permutationBlockIndex = permutationWorkgroupIndex % BLOCK_COUNT;
  let count = rowPositions[rowPositionsOffset + ROWS];
  let runsPermutation = index < INVOCATION_COUNT && permutation <= readValidPermutationCount();${I?`
  // Batch slot of this workgroup's permutation inside the materialized buffers.
  let slotBase = (permutationWorkgroupIndex / BLOCK_COUNT) * ROWS;`:`
  if (runsPermutation && permutation > 0u) {
    loadSwapOrNotRounds(readSeedKey(), permutation, count, localInvocationIndex, WORKGROUP_SIZE);
  }`}
  workgroupBarrier();
  var partialSum = 0.0;
  if (runsPermutation) {
    let chunkRowStart = WEIGHTS_ROW_START;
    let rowEnd = chunkRowStart + min((permutationBlockIndex + 1u) * BLOCK_ROWS, CHUNK_ROW_COUNT);
    for (var row = chunkRowStart + permutationBlockIndex * BLOCK_ROWS + localInvocationIndex; row < rowEnd; row += WORKGROUP_SIZE) {
      let position = rowPositions[rowPositionsOffset + row];
      if (position == INVALID_POSITION) {
        continue;
      }
      // Lee's L has no focus term: it is the product of the two lags.
      let focus = ${w?`0.0`:I?T?`compactX[compactXOffset + position]`:`permutedX[permutedXOffset + slotBase + position]`:`compactX[compactXOffset + ${T?`position`:`getPermutedPosition(position, permutation, count)`}]`};
      var lag = 0.0;
      var lagY = 0.0;
      ${ie(`rowPositions[rowPositionsOffset + neighbor] != INVALID_POSITION`,I?`let neighborPosition = rowPositions[rowPositionsOffset + neighbor];
        let neighborValue = ${T?`permutedY`:`permutedX`}[${T?`permutedY`:`permutedX`}Offset + slotBase + neighborPosition];
        ${he}`:`let neighborPosition = rowPositions[rowPositionsOffset + neighbor];
        let neighborValue = ${L}[${L}Offset +
          getPermutedPosition(neighborPosition, permutation, count)];
        ${he}`,`row`,`WEIGHTS_ROW_START`)}
      ${ge}
    }
  }
  partialSums[localInvocationIndex] = partialSum;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (localInvocationIndex < stride) {
      partialSums[localInvocationIndex] += partialSums[localInvocationIndex + stride];
    }
    workgroupBarrier();
  }
  if (index < INVOCATION_COUNT && localInvocationIndex == 0u${U||I?` && permutation <= MAXIMUM_PERMUTATIONS`:``}) {
    partials[partialsOffset + permutation * PARTIAL_BLOCK_COUNT + BLOCK_BASE + permutationBlockIndex] = partialSums[0];
  }`})},q=e=>b.map(t=>Te({id:e.id,variant:e.variant,invocationCount:e.invocationCount,permutationWGSL:e.permutationWGSL,gate:e.getGate?.(t)},t)),J=t=>se(e,{id:t.id,operation:R,variant:t.variant,bindings:[{name:`partials`,view:me,type:`f32`,access:`read`},{name:`pairSums`,view:P,type:`f32`,access:`read_write`},...t.permutationWGSL?[{name:`parameters`,view:_e,type:`u32`,access:`read`}]:[]],invocationCount:t.invocationCount,...t.gate,declarations:`const BLOCK_COUNT: u32 = ${M}u;${t.permutationWGSL?`\n${u(v)}`:``}`,body:t.permutationWGSL?`let permutation = ${t.permutationWGSL};
  if (permutation > readValidPermutationCount()) {
    return;
  }
  var sum = 0.0;
  for (var permutationBlockIndex = 0u; permutationBlockIndex < BLOCK_COUNT; permutationBlockIndex++) {
    sum += partials[partialsOffset + permutation * BLOCK_COUNT + permutationBlockIndex];
  }
  pairSums[pairSumsOffset + permutation] = sum;`:`var sum = 0.0;
  for (var permutationBlockIndex = 0u; permutationBlockIndex < BLOCK_COUNT; permutationBlockIndex++) {
    sum += partials[partialsOffset + index * BLOCK_COUNT + permutationBlockIndex];
  }
  pairSums[pairSumsOffset + index] = sum;`});I&&W&&F!==void 0?O.push(...this.getMaterializedBatchNodes(e,{batchState:W,batchSize:F,pairSums:P,createPairsNodes:q,createPairSumsNode:J,blockCount:M,compactX:j,compactY:T?de:void 0,rowPositions:A,permutedX:be,permutedY:G})):!U||!W?O.push(...q({id:`${t}-pairs`,variant:`pairs-${d}`,invocationCount:N*M*V,permutationWGSL:`permutationWorkgroupIndex / BLOCK_COUNT`}),J({id:`${t}-pair-sums`,variant:`pair-sums`,invocationCount:N})):O.push(...this.getSequentialBatchNodes(e,{batchState:W,createPairsNodes:q,createPairSumsNode:J,pairSums:P,blockCount:M,alternative:E,stopAfter:H}));let Y=f,X=d===`getisOrdG`?h(e,{id:t,operation:R,rows:S,compactX:j,originalX:D.originalX,rowPositions:A}):void 0;X&&O.push(...X.nodes);let Z=X?y(e,`${t}-positive-count`,`uint32`,1):void 0;if(Z){let n=y(e,`${t}-positive-indicators`,`uint32`,S);O.push(C(e,{id:`${t}-positive-indicators`,operation:R,variant:`positive-indicators`,bindings:[{name:`compactX`,view:j,type:`f32`,access:`read`},{name:`rowPositions`,view:A,type:`u32`,access:`read`},{name:`indicators`,view:n,type:`u32`,access:`read_write`}],invocationCount:S,body:`indicators[indicatorsOffset + index] = select(0u, 1u, index < rowPositions[rowPositionsOffset + ${S}u] && compactX[compactXOffset + index] > 0.0);`}),...new x({id:`${t}-positive-sum`,input:n,output:Z,operation:`sum`}).getCommandNodes(e))}let Ee={moran:`divideSpatialCountByValue(exactCount, totals[totalsOffset + ${Y.s0}u] * totals[totalsOffset + ${Y.sumSquares}u])`,geary:`divideSpatialCountByValue(max(exactCount, 1u) - 1u, 2.0 * totals[totalsOffset + ${Y.s0}u] * totals[totalsOffset + ${Y.sumSquares}u])`,getisOrdG:`1.0 / totals[totalsOffset + ${Y.offDiagonalMass}u]`,bivariateMoran:`divideSpatialCountByValue(exactCount, totals[totalsOffset + ${Y.s0}u] * sqrt(totals[totalsOffset + ${Y.sumSquares}u] * totals[totalsOffset + ${Y.sumSquaresY}u]))`,leesL:`divideSpatialCountByValue(exactCount, totals[totalsOffset + ${Y.s0Squared}u] * sqrt(totals[totalsOffset + ${Y.sumSquares}u] * totals[totalsOffset + ${Y.sumSquaresY}u]))`}[d],Q=K,De=i.output.histogram?.length??0,Oe=[{name:`pairSums`,view:P,type:`f32`,access:`read`},{name:`totals`,view:fe,type:`f32`,access:`read`},{name:`rowPositions`,view:A,type:`u32`,access:`read`},{name:`islandCount`,view:pe,type:`u32`,access:`read`},{name:`parameters`,view:_e,type:`u32`,access:`read`},{name:`results`,view:i.output.summary,type:`f32`,access:`read_write`}];i.output.referenceDistribution&&Oe.push({name:`referenceDistribution`,view:i.output.referenceDistribution,type:`f32`,access:`read_write`});let $=i.output.status?.invalidCount;X?O.push(C(e,{id:`${t}-reject-negative`,operation:R,variant:`reject-negative`,bindings:[{name:`negativeCount`,view:X.negativeCount,type:`u32`,access:`read`},{name:`positiveCount`,view:Z,type:`u32`,access:`read`},{name:`totals`,view:fe,type:`f32`,access:`read_write`},...$?[{name:`invalidCount`,view:$,type:`u32`,access:`read_write`}]:[]],invocationCount:1,declarations:m,body:`if (negativeCount[negativeCountOffset] > 0u || positiveCount[positiveCountOffset] < 2u) {
    totals[totalsOffset + ${Y.count}u] = getQuietNaN(5u);
  }
  ${$?`invalidCount[invalidCountOffset] = negativeCount[negativeCountOffset];`:``}`})):$&&O.push(ee(e,{id:`${t}-invalid-clear`,operation:R,view:$,type:`u32`,value:`0u`,componentCount:1})),i.output.histogram&&Oe.push({name:`histogram`,view:i.output.histogram,type:`atomic<u32>`,access:`read_write`}),O.push(C(e,{id:`${t}-finalize`,operation:R,variant:`finalize`,bindings:Oe,workgroupSize:z,invocationCount:z,guardIndex:!1,declarations:`${u(v)}
${m}
const ROWS: u32 = ${S}u;
const BINS: u32 = ${De}u;
const WORKGROUP_SIZE: u32 = ${z}u;
var<workgroup> scratchFloat: array<f32, ${z}>;
var<workgroup> scratchCount: array<u32, ${z}>;

// Each reduction ends with a barrier so the scratch can be reused; all threads get the result.
fn reduceFloat(local: u32, value: f32, mode: u32) -> f32 {
  scratchFloat[local] = value;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (local < stride) {
      let other = scratchFloat[local + stride];
      scratchFloat[local] = select(select(scratchFloat[local] + other, max(scratchFloat[local], other), mode == 2u), min(scratchFloat[local], other), mode == 1u);
    }
    workgroupBarrier();
  }
  let result = scratchFloat[0];
  workgroupBarrier();
  return result;
}

fn reduceCount(local: u32, value: u32) -> u32 {
  scratchCount[local] = value;
  workgroupBarrier();
  for (var stride = WORKGROUP_SIZE / 2u; stride > 0u; stride = stride / 2u) {
    if (local < stride) {
      scratchCount[local] += scratchCount[local + stride];
    }
    workgroupBarrier();
  }
  let result = scratchCount[0];
  workgroupBarrier();
  return result;
}`,body:`let local = localInvocationIndex;
  // An invalid requested count is never clamped: no permutation is summed and the outputs are NaN.
  ${U?`// A stopped run used the first L permutations; the others the requested count.
  let stoppedAt = parameters[parametersOffset + ${xe.stoppedAt}u];
  let permutations = select(readValidPermutationCount(), stoppedAt, stoppedAt != 0u);`:`let permutations = readValidPermutationCount();`}
  let count = f32(rowPositions[rowPositionsOffset + ROWS]);
  let exactCount = rowPositions[rowPositionsOffset + ROWS];
  let invalidInput = ${X?`!isFiniteFloat(totals[totalsOffset + 0u])`:`false`};
  let scale = select(${Ee}, getQuietNaN(5u), invalidInput);
  let observedSum = pairSums[pairSumsOffset];
  let observedCandidate = scale * observedSum;
  let observed = select(getQuietNaN(0u), observedCandidate, isFiniteFloat(scale) && scale > 0.0 && isFiniteFloat(observedCandidate) && !invalidInput);
  var greaterPart = 0u;
  var lesserPart = 0u;
  var finitePart = 0u;
  var totalPart = 0.0;
  var minimumPart = 3.4028234663852886e38;
  var maximumPart = -3.4028234663852886e38;
  for (var permutation = 1u + local; permutation <= permutations; permutation += WORKGROUP_SIZE) {
    let pairSum = pairSums[pairSumsOffset + permutation];
    let candidate = scale * pairSum;
    let simulated = select(getQuietNaN(permutation), candidate, isFiniteFloat(scale) && scale > 0.0 && isFiniteFloat(candidate) && !invalidInput);
    greaterPart += select(0u, 1u, pairSum >= observedSum);
    lesserPart += select(0u, 1u, pairSum <= observedSum);
    if (isFiniteFloat(simulated)) {
      finitePart++;
      totalPart += simulated;
      minimumPart = min(minimumPart, simulated);
      maximumPart = max(maximumPart, simulated);
    }
    ${i.output.referenceDistribution?`referenceDistribution[referenceDistributionOffset + permutation - 1u] = simulated;`:``}
  }
  ${i.output.referenceDistribution?`for (var permutation = permutations + 1u + local; permutation <= MAXIMUM_PERMUTATIONS; permutation += WORKGROUP_SIZE) {
    referenceDistribution[referenceDistributionOffset + permutation - 1u] = getQuietNaN(permutation);
  }`:``}
  let greater = reduceCount(local, greaterPart);
  let lesser = reduceCount(local, lesserPart);
  let finiteReferenceCount = reduceCount(local, finitePart);
  let completeReference = permutations > 0u && finiteReferenceCount == permutations;
  let total = reduceFloat(local, totalPart, 0u);
  let minimum = reduceFloat(local, minimumPart, 1u);
  let maximum = reduceFloat(local, maximumPart, 2u);
  let mean = select(getQuietNaN(2u), total / f32(permutations), completeReference);
  var squaresPart = 0.0;
  for (var permutation = 1u + local; permutation <= permutations; permutation += WORKGROUP_SIZE) {
    if (completeReference) {
      let deviation = scale * pairSums[pairSumsOffset + permutation] - mean;
      squaresPart += deviation * deviation;
    }
  }
  let squares = reduceFloat(local, squaresPart, 0u);
  let standardDeviation = select(getQuietNaN(3u), sqrt(squares / f32(permutations)), completeReference);
  ${E===`folded`?`var foldedPart = 0u;
  let observedDistance = abs(observed - mean);
  for (var permutation = 1u + local; permutation <= permutations; permutation += WORKGROUP_SIZE) {
    foldedPart += select(0u, 1u, abs(scale * pairSums[pairSumsOffset + permutation] - mean) >= observedDistance);
  }
  let folded = reduceCount(local, foldedPart);`:``}
  ${i.output.histogram?`for (var bin = local; bin < BINS; bin += WORKGROUP_SIZE) {
    atomicStore(&histogram[histogramOffset + bin], 0u);
  }
  storageBarrier();
  workgroupBarrier();
  let range = maximum - minimum;
  for (var permutation = 1u + local; permutation <= permutations; permutation += WORKGROUP_SIZE) {
    let candidate = scale * pairSums[pairSumsOffset + permutation];
    let simulated = select(getQuietNaN(permutation), candidate, isFiniteFloat(scale) && scale > 0.0 && isFiniteFloat(candidate) && !invalidInput);
    if (isFiniteFloat(simulated) && !invalidInput) {
      var bin = 0u;
      if (range > 0.0 && isFiniteFloat(range)) {
        bin = min(u32(max(floor((simulated - minimum) / range * f32(BINS)), 0.0)), BINS - 1u);
      }
      atomicAdd(&histogram[histogramOffset + bin], 1u);
    }
  }`:``}
  if (local == 0u) {
    let larger = ${o(E)};
    let zSimulated = (observed - mean) / standardDeviation;
    let validZ = standardDeviation > 0.0 && isFiniteFloat(zSimulated);
    // Tested: a valid permutation count and an observed statistic that exists (n >= 2, not truncated).
    let tested = completeReference && isFiniteFloat(observed) && !invalidInput;
    results[resultsOffset + ${Q.observed}u] = select(getQuietNaN(0u), observed, isFiniteFloat(observed) && !invalidInput);
    results[resultsOffset + ${Q.pseudoPValue}u] = select(getQuietNaN(1u), ${U?`select(f32(min(${re}u * (larger + 1u), permutations + 1u)) / f32(permutations + 1u), f32(min(${re}u * ${H}u, permutations)) / f32(permutations), stoppedAt != 0u)`:`f32(min(${re}u * (larger + 1u), permutations + 1u)) / f32(permutations + 1u)`}, tested);
    results[resultsOffset + ${Q.exceedances}u] = select(getQuietNaN(1u), f32(larger), tested);
    results[resultsOffset + ${Q.permutationCount}u] = select(getQuietNaN(1u), f32(permutations), permutations > 0u);
    results[resultsOffset + ${Q.simulatedMean}u] = select(mean, getQuietNaN(2u), invalidInput);
    results[resultsOffset + ${Q.simulatedStandardDeviation}u] = select(standardDeviation, getQuietNaN(3u), invalidInput);
    results[resultsOffset + ${Q.zSimulated}u] = select(getQuietNaN(1u), zSimulated, validZ && tested);
    results[resultsOffset + ${Q.pZSimulated}u] = select(getQuietNaN(1u), max(0.5 * getTwoSidedPValue(zSimulated), ANALYTIC_P_VALUE_FLOOR), validZ && tested);
    results[resultsOffset + ${Q.minimum}u] = select(getQuietNaN(4u), minimum, finiteReferenceCount > 0u && !invalidInput);
    results[resultsOffset + ${Q.maximum}u] = select(getQuietNaN(4u), maximum, finiteReferenceCount > 0u && !invalidInput);
    results[resultsOffset + ${Q.islandCount}u] = f32(islandCount[islandCountOffset]);
    results[resultsOffset + ${Q.analysisCount}u] = f32(rowPositions[rowPositionsOffset + ROWS]);
  }`})),O.push(...n(e,{id:t,operation:R,weights:s,parameters:i.parameters,maximumPermutations:v,status:i.output.status}));let ke=i.output.status;return ke?.overflow&&O.push(r(e,{id:t,operation:R,overflow:ke.overflow})),ke?.complete&&O.push(C(e,{id:`${t}-complete`,operation:R,bindings:[{name:`summary`,view:i.output.summary,type:`f32`,access:`read`},{name:`complete`,view:ke.complete,type:`u32`,access:`read_write`}],invocationCount:1,declarations:m,body:`complete[completeOffset] = u32(summary[summaryOffset + ${Q.analysisCount}u] > 0.0 && isFiniteFloat(summary[summaryOffset + ${Q.pseudoPValue}u]));`})),O}getMaterializedBatchNodes(e,t){let{id:n,props:r}=this,{batchState:i,batchSize:o,blockCount:s,rowPositions:c,compactX:l,compactY:d}=t,{permutedX:f,permutedY:p}=t,{maximumPermutations:m,parameters:h}=r,g=r.values.length,_=xe,v=Math.ceil((m+1)/o),y=Math.ceil(g/B),b=[{name:`rowPositions`,view:c,type:`u32`,access:`read`},...f?[{name:`compactX`,view:l,type:`f32`,access:`read`}]:[],...p&&d?[{name:`compactY`,view:d,type:`f32`,access:`read`}]:[],{name:`parameters`,view:i,type:`u32`,access:`read`},...f?[{name:`permutedX`,view:f,type:`f32`,access:`read_write`}]:[],...p?[{name:`permutedY`,view:p,type:`f32`,access:`read_write`}]:[]],x=t=>oe(e,{id:t.id,operation:R,variant:`materialize-${r.statistic}`,bindings:b,workgroupSize:V,invocationCount:t.slotCount*y*V,...t.gate,parameterValues:[t.permutationOffset],declarations:`const ROWS: u32 = ${g}u;
const BLOCK_ROWS: u32 = ${B}u;
const BLOCK_COUNT: u32 = ${y}u;
const WORKGROUP_SIZE: u32 = ${V}u;
${u(m)}
${ce}
${le(ue.permutationShuffle.id,198)}`,body:`let permutationWorkgroupIndex = index / WORKGROUP_SIZE;
  let slot = permutationWorkgroupIndex / BLOCK_COUNT;
  let permutationBlockIndex = permutationWorkgroupIndex % BLOCK_COUNT;
  let permutation = parameters[parametersOffset + ${_.base}u] + getChunkParameter(36u) + slot;
  let count = rowPositions[rowPositionsOffset + ROWS];
  let runsPermutation = index < INVOCATION_COUNT && permutation <= readValidPermutationCount();
  if (runsPermutation && permutation > 0u) {
    loadSwapOrNotRounds(readSeedKey(), permutation, count, localInvocationIndex, WORKGROUP_SIZE);
  }
  workgroupBarrier();
  if (runsPermutation) {
    let end = min((permutationBlockIndex + 1u) * BLOCK_ROWS, count);
    for (var position = permutationBlockIndex * BLOCK_ROWS + localInvocationIndex; position < end; position += WORKGROUP_SIZE) {
      let source = select(getSwapOrNotPermutationIndex(position, count), position, permutation == 0u);${f?`
      permutedX[permutedXOffset + slot * ROWS + position] = compactX[compactXOffset + source];`:``}${p?`
      permutedY[permutedYOffset + slot * ROWS + position] = compactY[compactYOffset + source];`:``}
    }
  }`});if(r.stopAfterExceedances!==void 0)return this.getSequentialBatchNodes(e,{...t,alternative:a(n,r.alternative),stopAfter:r.stopAfterExceedances,createMaterializeNode:x});let S=[C(e,{id:`${n}-materialized-init`,operation:R,variant:`materialized-init`,bindings:[{name:`parameters`,view:h,type:`u32`,access:`read`},{name:`state`,view:i,type:`u32`,access:`read_write`}],invocationCount:_.length,body:`if (index < 4u) { state[stateOffset + index] = parameters[parametersOffset + index]; }
  else { state[stateOffset + index] = 0u; }`})];for(let a=0;a<v;a++)S.push(x({id:`${n}-batch-${a}-materialize`,slotCount:o,permutationOffset:0}),...t.createPairsNodes({id:`${n}-batch-${a}-pairs`,variant:`pairs-${r.statistic}-materialized`,invocationCount:o*s*V,permutationWGSL:`parameters[parametersOffset + ${_.base}u] + permutationWorkgroupIndex / BLOCK_COUNT`}),t.createPairSumsNode({id:`${n}-batch-${a}-pair-sums`,variant:`pair-sums-materialized`,invocationCount:o,permutationWGSL:`parameters[parametersOffset + ${_.base}u] + index`}),C(e,{id:`${n}-batch-${a}-advance`,operation:R,variant:`materialized-advance`,bindings:[{name:`state`,view:i,type:`u32`,access:`read_write`}],invocationCount:1,body:`state[stateOffset + ${_.base}u] = state[stateOffset + ${_.base}u] + ${o}u;`}));return S}getSequentialBatchNodes(e,t){let{id:n,props:r}=this,{batchState:i,pairSums:a,blockCount:s,alternative:c,stopAfter:l}=t,{maximumPermutations:d,parameters:f}=r,p=r.values.length,m=r.permutationBatchSize??G(p,d),h=Math.ceil(d/m),g=Math.ceil(m/H),_=xe,v=m*s*V,y=k(r.weights),b=S(e,{id:`${n}-batch-dispatch`,operation:R,shapes:[...y.map(e=>[m*Math.ceil(e.rowCount/B)*V,V]),[m],...t.createMaterializeNode?[[m*Math.ceil(p/B)*V,V]]:[]]}),x=y.length,ee=[C(e,{id:`${n}-sequential-state`,operation:R,invocationCount:_.length,bindings:[{name:`parameters`,view:f,type:`u32`,access:`read`},{name:`state`,view:i,type:`u32`,access:`read_write`}],body:`if (index < 4u) { state[stateOffset + index] = parameters[parametersOffset + index]; }
  else { state[stateOffset + index] = 0u; }`}),C(e,{id:`${n}-sequential-init`,operation:R,variant:`sequential-init`,bindings:[{name:`parameters`,view:f,type:`u32`,access:`read`},{name:`state`,view:i,type:`u32`,access:`read_write`},b.binding],invocationCount:1,declarations:u(d),body:`if (isPermutationCountValid()) {
    ${b.armWGSL}
  } else {
    state[stateOffset + ${_.done}u] = 1u;
    ${b.disarmWGSL}
  }`}),...t.createMaterializeNode?[t.createMaterializeNode({id:`${n}-materialize-observed`,slotCount:1,permutationOffset:0})]:[],...t.createPairsNodes({id:`${n}-pairs-observed`,variant:`pairs-${r.statistic}-observed`,invocationCount:s*V,permutationWGSL:`0u`}),t.createPairSumsNode({id:`${n}-pair-sums-observed`,variant:`pair-sums`,invocationCount:1})],te=`const BATCH_SIZE: u32 = ${m}u;
const CHUNK_LENGTH: u32 = ${g}u;
const STOP_AFTER_EXCEEDANCES: u32 = ${l}u;
const WORKGROUP_SIZE: u32 = ${H}u;
var<workgroup> chunkGreater: array<u32, ${H}>;
var<workgroup> chunkLesser: array<u32, ${H}>;
fn getExceedanceCount(greater: u32, lesser: u32) -> u32 {
  return ${o(c)};
}`;for(let o=0;o<h;o++){let s=b.getGate(x);ee.push(...t.createMaterializeNode?[t.createMaterializeNode({id:`${n}-batch-${o}-materialize`,slotCount:m,permutationOffset:1,gate:{...b.getGate(x+1),condition:{...b.getGate(x+1).condition,id:`${n}-batch-${o}-materialize-gate`}}})]:[],...t.createPairsNodes({id:`${n}-batch-${o}-pairs`,variant:`pairs-${r.statistic}-batch`,invocationCount:v,permutationWGSL:`parameters[parametersOffset + ${_.base}u] + 1u + permutationWorkgroupIndex / BLOCK_COUNT`,getGate:e=>{let t=b.getGate(e.chunkIndex);return{...t,condition:{...t.condition,id:`${n}-batch-${o}-pairs-gate${e.idSuffix}`}}}}),t.createPairSumsNode({id:`${n}-batch-${o}-pair-sums`,variant:`pair-sums-batch`,invocationCount:m,permutationWGSL:`parameters[parametersOffset + ${_.base}u] + 1u + index`,gate:{...s,condition:{...s.condition,id:`${n}-batch-${o}-sums-gate`}}}),C(e,{id:`${n}-batch-${o}-scan`,operation:R,variant:`sequential-scan`,bindings:[{name:`pairSums`,view:a,type:`f32`,access:`read`},{name:`state`,view:i,type:`u32`,access:`read_write`},b.binding],workgroupSize:H,invocationCount:H,guardIndex:!1,declarations:te,body:`let local = localInvocationIndex;
  let count = state[stateOffset + 2u];
  let base = state[stateOffset + ${_.base}u];
  let isRunning = state[stateOffset + ${_.done}u] == 0u;
  let observedSum = pairSums[pairSumsOffset];
  var greaterPart = 0u;
  var lesserPart = 0u;
  if (isRunning) {
    for (var item = 0u; item < CHUNK_LENGTH; item++) {
      let offset = local * CHUNK_LENGTH + item;
      let permutation = base + 1u + offset;
      if (offset < BATCH_SIZE && permutation <= count) {
        let pairSum = pairSums[pairSumsOffset + permutation];
        greaterPart += select(0u, 1u, pairSum >= observedSum);
        lesserPart += select(0u, 1u, pairSum <= observedSum);
      }
    }
  }
  chunkGreater[local] = greaterPart;
  chunkLesser[local] = lesserPart;
  workgroupBarrier();
  if (local == 0u && isRunning) {
    var greater = state[stateOffset + ${_.greater}u];
    var lesser = state[stateOffset + ${_.lesser}u];
    var stoppedAt = 0u;
    for (var chunk = 0u; chunk < WORKGROUP_SIZE && stoppedAt == 0u; chunk++) {
      let greaterAfter = greater + chunkGreater[chunk];
      let lesserAfter = lesser + chunkLesser[chunk];
      if (getExceedanceCount(greaterAfter, lesserAfter) >= STOP_AFTER_EXCEEDANCES) {
        for (var item = 0u; item < CHUNK_LENGTH; item++) {
          let offset = chunk * CHUNK_LENGTH + item;
          let permutation = base + 1u + offset;
          if (offset < BATCH_SIZE && permutation <= count) {
            let pairSum = pairSums[pairSumsOffset + permutation];
            greater += select(0u, 1u, pairSum >= observedSum);
            lesser += select(0u, 1u, pairSum <= observedSum);
            if (getExceedanceCount(greater, lesser) >= STOP_AFTER_EXCEEDANCES) {
              stoppedAt = permutation;
              break;
            }
          }
        }
      } else {
        greater = greaterAfter;
        lesser = lesserAfter;
      }
    }
    let nextBase = min(base + BATCH_SIZE, count);
    state[stateOffset + ${_.greater}u] = greater;
    state[stateOffset + ${_.lesser}u] = lesser;
    state[stateOffset + ${_.base}u] = nextBase;
    if (stoppedAt != 0u || nextBase >= count) {
      state[stateOffset + ${_.stoppedAt}u] = stoppedAt;
      state[stateOffset + ${_.done}u] = 1u;
      ${b.disarmWGSL}
    }
  }`}))}return ee}},Te=[`moran`,`geary`,`getisOrdG`],q=[`Moran I`,`Geary C`,`Getis-Ord G`],J=999,Y=28,X=fe(L,`permutationCount`),Z=.45,Ee=[.08,.04,.92,.41],Q=j({parameters:L,caption:`Observed statistic against shuffles of the values: more shuffles settle the p-value.`,createInputs:({random:e,world:t})=>I(e,t,500,Z),build(t,n,r){let i=P(n.positions,6),a=t.allocate(`values`,`float32`,n.count),o=t.allocate(`permutation`,`uint32`,4),s=t.allocate(`summary`,`float32`,K.length),c=t.allocate(`histogram`,`uint32`,Y),l=t.allocate(`reference`,`float32`,J),u=t.allocate(`bins`,`float32`,Y);return t.graph.add(new we({weights:M(t,i.weights),values:a.view,statistic:Te[r.statistic],parameters:o.view,maximumPermutations:J,output:{summary:s.view,histogram:c.view,referenceDistribution:l.view}})),{outputs:{valueBuffer:a,summary:s,reference:l,bins:u,positions:t.upload(`positions`,`float32x2`,n.positions)},update:t=>{a.write(F(n.field,n.noise,t.noise)),o.write(e({seed:t.seed,permutationCount:t.permutationCount},{maximumPermutations:J}))}}},rebuildOn:[`statistic`],interaction:{kind:`time`,hint:`sweep the shuffles`,rest:[de(X,X.default),.5],resolve(e,{outputs:t,values:n,world:r,peek:i}){let a=pe(X,e.unitX),o=i(t.summary),s=o?.[K.observed]??NaN,c=o?.[K.pseudoPValue],{glyphs:l}=N({histogram:t.bins,samples:i(t.reference),sampleCount:a,observed:s,rectangle:Ee,world:r,pseudoP:c});return{values:{permutationCount:a},glyphs:l,readout:`${a} shuffles · ${q[n.statistic]} ${Number.isFinite(s)?s.toFixed(3):`…`} · p ${c===void 0?`…`:c.toFixed(3)}`}}},draw:({outputs:e,theme:t,values:n,world:r})=>[{layer:`dots`,positions:e.positions,values:e.valueBuffer,radius:4,range:[0,1]},{layer:`chart`,kind:`bars`,values:e.bins,range:[0,1],rectangle:Ee,color:[...t.categories[0],.9]},{layer:`text`,...me({histogram:e.bins,rectangle:Ee,world:r,statistic:q[n.statistic],decimals:3})}]});export{Q as default};