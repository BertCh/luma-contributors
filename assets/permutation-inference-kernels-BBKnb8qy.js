import{d as e,v as t}from"./construction-snapshot-DoJVhTks.js";import{t as n}from"./gpu-scan-DYqXBYCv.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{s as i,t as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as o}from"./sorted-segment-sums-CXGMYNg_.js";import{o as s,r as c}from"./spatial-weights-PUAK1p6Y.js";import{a as l,c as u,n as d}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{t as f}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{t as p}from"./permutation-parameters-BP900sLl.js";import{C as m,_ as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as g,t as _}from"./float32-values-tgmhwQkW.js";import{a as v}from"./graph-chunk-dispatch-DLy3DHz3.js";import{i as y}from"./graph-chunk-groups-Dy8Uitqd.js";import{t as b}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{d as x,l as S,u as C}from"./spatial-weights-loss-CW3ZOBX8.js";function w(t,n){let{id:r,operation:a,rows:o}=n,s=e(t,`${r}-sums`,`float32`,o),c=e(t,`${r}-pairs`,`float32`,o),l=[i(t,{id:`${r}-values`,operation:a,invocationCount:o,bindings:[...n.bindings,{name:`sums`,view:s,type:`f32`,access:`read_write`},{name:`pairs`,view:c,type:`f32`,access:`read_write`}],declarations:n.declarations,body:`sums[sumsOffset + index] = ${n.value}; pairs[pairsOffset + index] = 0.0;`})];for(let n=o,u=0;n>1;u++){let o=Math.ceil(n/2),d=e(t,`${r}-sums-${u}`,`float32`,o),f=e(t,`${r}-pairs-${u}`,`float32`,o);l.push(i(t,{id:`${r}-merge-${u}`,operation:a,invocationCount:o,bindings:[{name:`sums`,view:s,type:`f32`,access:`read`},{name:`pairs`,view:c,type:`f32`,access:`read`},{name:`nextSums`,view:d,type:`f32`,access:`read_write`},{name:`nextPairs`,view:f,type:`f32`,access:`read_write`}],body:`let left = index * 2u;
  let leftSum = sums[sumsOffset + left];
  var rightSum = 0.0; var rightPairs = 0.0;
  if (left + 1u < ${n}u) { rightSum = sums[sumsOffset + left + 1u]; rightPairs = pairs[pairsOffset + left + 1u]; }
  nextSums[nextSumsOffset + index] = leftSum + rightSum;
  nextPairs[nextPairsOffset + index] = pairs[pairsOffset + left] + rightPairs + 2.0 * leftSum * rightSum;`})),s=d,c=f,n=o}return l.push(i(t,{id:`${r}-store`,operation:a,invocationCount:1,bindings:[{name:`pairs`,view:c,type:`f32`,access:`read`},n.destination],body:`let pairMass = pairs[pairsOffset]; ${n.write}`})),l}function T(e){let t=S([e],`permutation weights`,!0);return[...[...new Set([...t.overflow,...t.candidateOverflow])].map(e=>({view:e,incompleteWhen:`!=`})),...t.complete.map(e=>({view:e,incompleteWhen:`==`}))]}var E=4096,D=4294963199,O=4294967295,k={count:0,sumX:1,sumY:2,sumSquares:3,sumSquaresY:4,s0:5,mean:6,meanY:7,s0Squared:8,offDiagonalMass:9};function A(e){let{id:n}=e,r=u(n,e.weights);if(h(n,`weights row count`,r,2,D),g(e.values,`${n} values`)!==r)throw Error(`${n} values length must equal the weights row count`);if(e.secondValues&&g(e.secondValues,`${n} secondValues`)!==r)throw Error(`${n} secondValues length must equal the weights row count`);if(e.mask&&(t(e.mask,`${n} mask`),e.mask.length!==r))throw Error(`${n} mask length must equal the weights row count`);e.analysisCount&&(t(e.analysisCount,`${n} output.analysisCount`),h(n,`output.analysisCount length`,e.analysisCount.length,1,1)),e.islandCount&&(t(e.islandCount,`${n} output.islandCount`),h(n,`output.islandCount length`,e.islandCount.length)),x(n,e.weights),C(n,[e.weights],!0);for(let t of S([e.weights],n,!0).complete)h(n,`weights.status.complete length`,t.length,1,1);return t(e.parameters,`${n} parameters`),h(n,`parameters length`,e.parameters.length,4),h(n,`maximumPermutations`,e.maximumPermutations,1,p),r}function j(e,t,n=[]){y(e,t.id,8),v(e,t.id,Object.fromEntries([...l(t.weights,!0),t.weights.status?.overflow,t.values,t.secondValues,t.mask,t.parameters,t.islandCount,t.analysisCount,...n].map((e,t)=>[`binding ${t}`,e]))),m(e.device,t.id,`row positions scratch`,(t.values.length+1)*4,`reduce packed rows or request larger device bindings`)}function M(e){return`
const MAXIMUM_PERMUTATIONS: u32 = ${e}u;
fn readSeedKey() -> vec2<u32> {
  return vec2<u32>(parameters[parametersOffset], parameters[parametersOffset + 1u]);
}
fn readPermutationCount() -> u32 {
  return clamp(parameters[parametersOffset + 2u], 1u, MAXIMUM_PERMUTATIONS);
}
fn isPermutationCountValid() -> bool {
  let requested = parameters[parametersOffset + 2u];
  return requested >= 1u && requested <= MAXIMUM_PERMUTATIONS;
}
fn readValidPermutationCount() -> u32 {
  return select(0u, parameters[parametersOffset + 2u], isPermutationCountValid());
}
// Positive, finite float32 strictly below one, including a positive subnormal cutoff.
fn isPermutationSignificanceValid() -> bool {
  let bits = parameters[parametersOffset + 3u];
  return bits > 0u && bits < 0x3f800000u;
}
fn readSignificanceLevel() -> f32 {
  return bitcast<f32>(parameters[parametersOffset + 3u]);
}
`}var N=f;function P(t,o){j(t,o);let{id:l,operation:u,weights:f,mask:p}=o,m=_(t,`${l}-values`,o.values),h=o.secondValues?_(t,`${l}-second-values`,o.secondValues):void 0,g=m.view,v=h?.view,y=(o.islands??`exclude`)===`keep`,x=s(f),S=f.status?.overflow,C=g.length,D=Math.ceil(C/E),k=Array.from({length:8},(n,r)=>e(t,`${l}-column-${r}`,`float32`,C)),A=e=>({name:`column${e}`,view:k[e],type:`f32`,access:`read_write`}),M=e(t,`${l}-flags`,`uint32`,C),P=e(t,`${l}-analysis-flags`,`uint32`,C),I=e(t,`${l}-row-positions`,`uint32`,C+1),L=e(t,`${l}-compact-x`,`float32`,C),R=e(t,`${l}-compact-y`,`float32`,C),z=o.islandCount??e(t,`${l}-island-count`,`uint32`,1),B=d(f),V=B.length===1&&B[0].rowCount===C,H=B.map((n,r)=>({...n,effective:x?e(t,`${l}-scaled-weights${V?``:`-${r}`}`,`float32`,n.weights.neighbors.length):n.weights.weights})),ee=H[0].effective,U=e(t,`${l}-totals-a`,`float32`,2),W=e(t,`${l}-totals-b`,`float32`,2),G=e(t,`${l}-totals-c`,`float32`,4),K=e(t,`${l}-totals`,`float32`,10),q=o.normalizeValues?e(t,`${l}-value-scales`,`float32`,2):void 0,J=`const ROWS: u32 = ${C}u;
const INVALID_POSITION: u32 = ${O}u;
${N}`,Y=(e,t)=>({idSuffix:V?``:`-${t}`,invocationCount:e.rowCount,declarations:J,rowStart:`WEIGHTS_ROW_START`,wrapBody:e=>e}),X=(e,t=!1)=>[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:t?e.effective:e.weights.weights,type:`f32`,access:`read`}],Z=v?[{name:`secondValues`,view:v,type:`f32`,access:`read`}]:[],Q=[...m.nodes,...h?.nodes??[],i(t,{id:`${l}-flags`,operation:u,variant:`flags`,bindings:[{name:`values`,view:g,type:`f32`,access:`read`},...Z,...p?[{name:`mask`,view:p,type:`u32`,access:`read`}]:[],{name:`flags`,view:M,type:`u32`,access:`read_write`}],invocationCount:C,declarations:J,body:`let x = values[valuesOffset + index];
  let y = ${v?`secondValues[secondValuesOffset + index]`:`0.0`};
  let included = ${p?`mask[maskOffset + index] != 0u &&`:``} isFiniteFloat(x) && isFiniteFloat(y);
  flags[flagsOffset + index] = select(0u, 1u, included);`}),a(t,{id:`${l}-island-clear`,operation:u,view:z,type:`u32`,value:`0u`,componentCount:1}),...H.map((e,n)=>{let r=Y(e,n);return b(t,{rowBase:e.rowStart,id:`${l}-analysis${r.idSuffix}`,operation:u,variant:y?`analysis-keep`:`analysis-exclude`,bindings:[...X(e),{name:`flags`,view:M,type:`u32`,access:`read`},{name:`analysisFlags`,view:P,type:`u32`,access:`read_write`},{name:`islandCount`,view:z,type:`atomic<u32>`,access:`read_write`},...S?[{name:`weightsOverflow`,view:S,type:`u32`,access:`read`}]:[]],invocationCount:r.invocationCount,declarations:r.declarations,body:r.wrapBody(`let included = flags[flagsOffset + index] != 0u;
  var hasNeighbor = false;
  if (included) {
    ${c(`flags[flagsOffset + neighbor] != 0u`,`hasNeighbor = true; break;`,`index`,r.rowStart)}
  }
  if (included && !hasNeighbor) {
    atomicAdd(&islandCount[islandCountOffset], 1u);
  }
  let truncated = ${S?`weightsOverflow[weightsOverflowOffset] != 0u`:`false`};
  let analyzed = included && !truncated && ${y?`true`:`hasNeighbor`};
  analysisFlags[analysisFlagsOffset + index] = select(0u, 1u, analyzed);`)})}),...T(f).map(({view:e,incompleteWhen:n},r)=>i(t,{id:`${l}-incomplete-analysis-${r}`,operation:u,variant:`incomplete-input`,bindings:[{name:`loss`,view:e,type:`u32`,access:`read`},{name:`analysisFlags`,view:P,type:`u32`,access:`read_write`}],invocationCount:C,body:`if (loss[lossOffset] ${n} 0u) { analysisFlags[analysisFlagsOffset + index] = 0u; }`})),...q?[0,1].flatMap(e=>{let n=e===0?g:v,a=t.createDataView(q.buffer,{format:`float32`,byteOffset:q.byteOffset+e*4,length:1});return[i(t,{id:`${l}-magnitudes-${e}`,operation:u,invocationCount:C,bindings:[...n?[{name:`source`,view:n,type:`f32`,access:`read`}]:[],{name:`analysisFlags`,view:P,type:`u32`,access:`read`},{name:`magnitudes`,view:k[e],type:`f32`,access:`read_write`}],body:`magnitudes[magnitudesOffset + index] = select(0.0, ${n?`abs(source[sourceOffset + index])`:`0.0`}, analysisFlags[analysisFlagsOffset + index] != 0u);`}),...new r({id:`${l}-maximum-${e}`,input:k[e],output:a,operation:`max`}).getCommandNodes(t)]}):[],i(t,{id:`${l}-moment-inputs`,operation:u,variant:`moment-inputs`,bindings:[{name:`values`,view:g,type:`f32`,access:`read`},...Z,...q?[{name:`valueScales`,view:q,type:`f32`,access:`read`}]:[],{name:`analysisFlags`,view:P,type:`u32`,access:`read`},A(0),A(1)],invocationCount:C,declarations:`${J}
${q?`// Exact powers of two preserve representable spacings before centering.
fn getPermutationInverseScale(maximum: f32) -> f32 {
  let exponent = select(0i, clamp(i32((bitcast<u32>(maximum) >> 23u) & 255u) - 126i, -126i, 126i), maximum > 0.0);
  return bitcast<f32>(u32(127i - exponent) << 23u);
}`:``}`,body:`let analyzed = analysisFlags[analysisFlagsOffset + index] != 0u;
  column0[column0Offset + index] =
    select(0.0, values[valuesOffset + index]${q?` * getPermutationInverseScale(valueScales[valueScalesOffset])`:``}, analyzed);
  column1[column1Offset + index] =
    select(0.0, ${v?`secondValues[secondValuesOffset + index]`:`0.0`}${q?` * getPermutationInverseScale(valueScales[valueScalesOffset + 1u])`:``}, analyzed);`}),...F(t,{id:`${l}-sum-a`,operation:u,columns:k,rows:C,blockCount:D,first:0,count:2,totals:U}),...new n({id:`${l}-scan`,input:P,output:I,mode:`exclusive`}).getCommandNodes(t)],$=i(t,{id:`${l}-positions`,operation:u,variant:`positions`,bindings:[{name:`analysisFlags`,view:P,type:`u32`,access:`read`},{name:`rowPositions`,view:I,type:`u32`,access:`read_write`}],invocationCount:C+1,declarations:J,body:`if (index >= ROWS) { return; }
  let flag = analysisFlags[analysisFlagsOffset + index];
  let position = rowPositions[rowPositionsOffset + index];
  // The last real row owns its prefix and the total, so no other lane reads a replaced prefix.
  if (index == ROWS - 1u) { rowPositions[rowPositionsOffset + ROWS] = position + flag; }
  rowPositions[rowPositionsOffset + index] = select(INVALID_POSITION, position, flag != 0u);`});return $.workload&&($.workload.readByteLength=C*2*Uint32Array.BYTES_PER_ELEMENT),Q.push($,i(t,{id:`${l}-deviations`,operation:u,variant:`deviations`,bindings:[{name:`rowPositions`,view:I,type:`u32`,access:`read`},{name:`totalsA`,view:U,type:`f32`,access:`read`},A(0),A(1),A(2),A(3)],invocationCount:C,declarations:J,body:`let included = rowPositions[rowPositionsOffset + index] != INVALID_POSITION;
  let count = rowPositions[rowPositionsOffset + ROWS];
  column2[column2Offset + index] =
    select(0.0, column0[column0Offset + index] - divideBySpatialCount(totalsA[totalsAOffset], count), included);
  column3[column3Offset + index] =
    select(0.0, column1[column1Offset + index] - divideBySpatialCount(totalsA[totalsAOffset + 1u], count), included);`}),...F(t,{id:`${l}-sum-b`,operation:u,columns:k,rows:C,blockCount:D,first:2,count:2,totals:W}),...[0,1].map(e=>i(t,{id:`${l}-compact-${e}`,operation:u,variant:`compact`,bindings:[{name:`rowPositions`,view:I,type:`u32`,access:`read`},{name:`totalsB`,view:W,type:`f32`,access:`read`},{name:`rawValues`,view:k[e],type:`f32`,access:`read`},{name:`deviations`,view:k[e+2],type:`f32`,access:`read`},{name:`compact`,view:e===0?L:R,type:`f32`,access:`read_write`},{name:`squares`,view:k[e+4],type:`f32`,access:`read_write`}],invocationCount:C,declarations:`${J}\nconst VARIABLE: u32 = ${e}u;`,body:`let position = rowPositions[rowPositionsOffset + index];
  let included = position != INVALID_POSITION;
  let count = rowPositions[rowPositionsOffset + ROWS];
  let centered = deviations[deviationsOffset + index] - divideBySpatialCount(totalsB[totalsBOffset + VARIABLE], count);
  if (included) {
    compact[compactOffset + position] = ${(e===0?o.centerX:o.centerY!==!1)?`centered`:`rawValues[rawValuesOffset + index]`};
  }
  squares[squaresOffset + index] = select(0.0, centered * centered, included);`})),...H.map((e,n)=>{let r=Y(e,n);return b(t,{rowBase:e.rowStart,id:`${l}-row-weights${r.idSuffix}`,operation:u,variant:x?`row-weights-standardize`:`row-weights`,bindings:[...X(e),{name:`rowPositions`,view:I,type:`u32`,access:`read`},A(6),A(7),...x?[{name:`scaledWeights`,view:e.effective,type:`f32`,access:`read_write`}]:[]],invocationCount:r.invocationCount,declarations:r.declarations,body:r.wrapBody(`var rowWeight = 0.0;
  if (rowPositions[rowPositionsOffset + index] != INVALID_POSITION) {
    ${c(`rowPositions[rowPositionsOffset + neighbor] != INVALID_POSITION`,`rowWeight += weight;`,`index`,r.rowStart)}
  }
  // Row-standardized weights are re-standardized over the active slots: a row with any active slot sums to 1.
  column6[column6Offset + index] = ${x?`select(0.0, 1.0, rowWeight > 0.0)`:`rowWeight`};
  column7[column7Offset + index] = ${x?`select(0.0, 1.0, rowWeight > 0.0)`:`rowWeight * rowWeight`};
  ${x?`let scale = select(0.0, 1.0 / rowWeight, rowWeight > 0.0);
  let begin = min(offsets[offsetsOffset + index${r.rowStart?` - WEIGHTS_ROW_START`:``}], CAPACITY);
  let end = min(offsets[offsetsOffset + index${r.rowStart?` - WEIGHTS_ROW_START`:``} + 1u], CAPACITY);
  for (var slot = begin; slot < end; slot++) {
    scaledWeights[scaledWeightsOffset + slot] = weights[weightsOffset + slot] * scale;
  }`:``}`)})}),...F(t,{id:`${l}-sum-c`,operation:u,columns:k,rows:C,blockCount:D,first:4,count:4,totals:G}),i(t,{id:`${l}-totals`,operation:u,variant:`totals`,bindings:[{name:`rowPositions`,view:I,type:`u32`,access:`read`},{name:`totalsA`,view:U,type:`f32`,access:`read`},{name:`totalsB`,view:W,type:`f32`,access:`read`},{name:`totalsC`,view:G,type:`f32`,access:`read`},{name:`totals`,view:K,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`const ROWS: u32 = ${C}u;
${N}`,body:`let count = rowPositions[rowPositionsOffset + ROWS];
  let meanX = divideBySpatialCount(totalsA[totalsAOffset], count) + divideBySpatialCount(totalsB[totalsBOffset], count);
  let meanY = divideBySpatialCount(totalsA[totalsAOffset + 1u], count) + divideBySpatialCount(totalsB[totalsBOffset + 1u], count);
  totals[totalsOffset] = f32(count);
  totals[totalsOffset + 1u] = multiplyBySpatialCount(meanX, count);
  totals[totalsOffset + 2u] = multiplyBySpatialCount(meanY, count);
  totals[totalsOffset + 3u] = totalsC[totalsCOffset];
  totals[totalsOffset + 4u] = totalsC[totalsCOffset + 1u];
  totals[totalsOffset + 5u] = totalsC[totalsCOffset + 2u];
  totals[totalsOffset + 6u] = meanX;
  totals[totalsOffset + 7u] = meanY;
  totals[totalsOffset + 8u] = totalsC[totalsCOffset + 3u];`})),o.orderedPairMass&&Q.push(...w(t,{id:`${l}-g-pair-mass`,operation:u,rows:C,bindings:[{name:`compactX`,view:L,type:`f32`,access:`read`},{name:`positions`,view:I,type:`u32`,access:`read`}],value:`select(0.0, compactX[compactXOffset + index], index < positions[positionsOffset + ${C}u])`,destination:{name:`totals`,view:K,type:`f32`,access:`read_write`},write:`totals[totalsOffset + 9u] = pairMass;`})),o.analysisCount&&Q.push(i(t,{id:`${l}-analysis-count`,operation:u,invocationCount:1,bindings:[{name:`positions`,view:I,type:`u32`,access:`read`},{name:`analysisCount`,view:o.analysisCount,type:`u32`,access:`read_write`}],body:`analysisCount[analysisCountOffset] = positions[positionsOffset + ${C}u];`})),{nodes:Q,rowPositions:I,originalX:g,compactX:L,compactY:R,totals:K,islandCount:z,weights:ee,chunks:H.map(e=>({rowStart:e.rowStart,rowCount:e.rowCount,weights:e.weights,effective:e.effective}))}}function F(e,t){return Array.from({length:t.count},(n,r)=>I(e,{...t,id:`${t.id}-${r}`,matrix:t.columns[t.first+r],first:0,count:1,totals:e.createDataView(t.totals.buffer,{format:`float32`,length:1,byteOffset:t.totals.byteOffset+r*4})})).flat()}function I(t,n){let{id:r,operation:a,rows:s,blockCount:c,first:l,count:u}=n,d=u*c,f=e(t,`${r}-block-offsets`,`uint32`,d+1),p=e(t,`${r}-column-offsets`,`uint32`,u+1),m=e(t,`${r}-partials`,`float32`,d);return[i(t,{id:`${r}-offsets`,operation:a,variant:`sum-offsets`,bindings:[{name:`blockOffsets`,view:f,type:`u32`,access:`read_write`},{name:`columnOffsets`,view:p,type:`u32`,access:`read_write`}],invocationCount:d+1,declarations:`const ROWS: u32 = ${s}u;
const BLOCK_ROWS: u32 = ${E}u;
const BLOCK_COUNT: u32 = ${c}u;
const FIRST_COLUMN: u32 = ${l}u;
const COLUMN_COUNT: u32 = ${u}u;`,body:`let column = index / BLOCK_COUNT;
  let blockIndex = index % BLOCK_COUNT;
  blockOffsets[blockOffsetsOffset + index] = (FIRST_COLUMN + column) * ROWS + min(blockIndex * BLOCK_ROWS, ROWS);
  if (index <= COLUMN_COUNT) {
    columnOffsets[columnOffsetsOffset + index] = index * BLOCK_COUNT;
  }`}),o(t,{id:`${r}-blocks`,operation:a,segmentCount:d,input:n.matrix,segmentOffsets:f,output:m}),o(t,{id:`${r}-columns`,operation:a,segmentCount:u,input:m,segmentOffsets:p,output:n.totals})]}function L(t,n){let{id:a,operation:o,rows:s}=n,c=e(t,`${a}-negative-indicators`,`uint32`,s),l=e(t,`${a}-negative-count`,`uint32`,1);return{negativeCount:l,nodes:[i(t,{id:`${a}-negative-indicators`,operation:o,variant:`negative-indicators`,bindings:[{name:n.originalX?`sourceValues`:`compactX`,view:n.originalX??n.compactX,type:`f32`,access:`read`},{name:`rowPositions`,view:n.rowPositions,type:`u32`,access:`read`},{name:`indicators`,view:c,type:`u32`,access:`read_write`}],invocationCount:s,declarations:`const ROWS: u32 = ${s}u;`,body:`indicators[indicatorsOffset + index] = select(0u, 1u, ${n.originalX?`rowPositions[rowPositionsOffset + index] != 0xffffffffu`:`index < rowPositions[rowPositionsOffset + ROWS]`} && ${n.originalX?`sourceValues[sourceValuesOffset + index]`:`compactX[compactXOffset + index]`} < 0.0);`}),...new r({id:`${a}-negative-sum`,input:c,output:l,operation:`sum`}).getCommandNodes(t)]}}export{I as a,M as c,T as d,w as f,k as i,j as l,N as n,L as o,O as r,P as s,E as t,A as u};