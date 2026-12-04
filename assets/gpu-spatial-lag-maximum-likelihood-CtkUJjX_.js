import{s as e,u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n}from"./exact-orientation-wgsl-Dp1z44NC.js";import{n as r,p as i,r as a}from"./wgsl-common-BKrfDSni.js";import{o,r as s,t as c}from"./chunked-weights-kernels-ClytEkIa.js";import{a as ee,c as l,i as u,n as d,o as f,r as p}from"./regression-row-tiles-DVPh92kO.js";import{t as m}from"./regression-output-dispatches-BS2cuspK.js";import{t as h}from"./regression-certificate-snapshot-CTxcFVl_.js";import{o as te}from"./regression-weights-completeness-IaNDD53t.js";import{n as g,r as ne,t as re}from"./spatial-error-scalar-profile-BqWc9FEc.js";import{i as ie,r as ae}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{n as oe,r as _,t as se}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{a as ce,n as le,r as ue}from"./regression-binding-plans-CCiOaW1L.js";import{a as de}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as fe}from"./construction-snapshot-DoJVhTks.js";import{D as pe,O as v,_ as y,j as b,v as me,w as he}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as ge}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{c as _e}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{i as x,n as S,t as ve}from"./gpu-spatial-weights-traces-BNGh1HIm.js";import{n as ye}from"./spatial-regression-solve-BI7Ti-Za.js";import{a as C,d as be,o as w,r as xe,t as Se}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{r as Ce,t as we}from"./spatial-maximum-likelihood-parameters-DDHmBJzI.js";import{i as Te,r as Ee,t as De}from"./spatial-maximum-likelihood-wgsl-sSiFsSEX.js";import{t as Oe}from"./pairwise-sum-wgsl-iErcC5Or.js";import{t as T}from"./rounded-difference-wgsl-DgXXQtNj.js";import{n as ke,r as E}from"./spatial-exact-log-determinant-DrkXVybU.js";function Ae(t,r,i,o,ee,d){let f=i.response.length,p=u(f),m=c(i.weights,p.tileRowCount),h=m.dispatches[0].weights;return[...m.dispatches.map(c=>e(t,{id:`${r}-constant-lag-witness${c.idSuffix}`,operation:`GPUSpatialLagMaximumLikelihood`,invocationCount:c.rowCount,bindings:[{name:`offsets`,view:c.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:c.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:c.weights.weights,type:`f32`,access:`read`},{name:`referenceOffsets`,view:h.offsets,type:`u32`,access:`read`},{name:`referenceNeighbors`,view:h.neighbors,type:`u32`,access:`read`},{name:`referenceWeights`,view:h.weights,type:`f32`,access:`read`},{name:`response`,view:i.response,type:`f32`,access:`read`},{name:`witness`,view:o,type:`f32`,access:`read_write`}],declarations:`${a}\n${n}\n${c.constantsWGSL}
fn spatialLagAccumulatorBit(words:ptr<function,array<u32,8>>,bit:i32)->u32{if(bit<0i || bit>=256i){return 0u;}return ((*words)[u32(bit)/32u]>>(u32(bit)%32u))&1u;}
fn getSpatialLagRoundedConstant(words:ptr<function,array<u32,8>>,minimum:i32,negative:bool)->f32{
 var highest=-1i;for(var word=8u;word>0u;word--){if((*words)[word-1u]!=0u){highest=i32((word-1u)*32u+31u-countLeadingZeros((*words)[word-1u]));break;}}
 if(highest<0i){return 0.0;}var exponent=minimum+highest;
 var shift=highest-23i;if(exponent< -126i){shift= -149i-minimum;}
 var significand=0u;for(var bit=0u;bit<24u;bit++){significand|=spatialLagAccumulatorBit(words,shift+i32(bit))<<bit;}
 let guard=spatialLagAccumulatorBit(words,shift-1i);var sticky=false;
 for(var word=0u;word<8u;word++){let first=i32(word*32u);if(first+32i<=shift-1i){sticky=sticky||(*words)[word]!=0u;}else if(first<shift-1i){let mask=(1u<<u32(shift-1i-first))-1u;sticky=sticky||((*words)[word]&mask)!=0u;}}
 if(guard!=0u&&(sticky||(significand&1u)!=0u)){significand++;}
 let sign=select(0u,0x80000000u,negative);
 if(exponent< -126i){return bitcast<f32>(sign|significand);}
 if(significand>=0x1000000u){significand>>=1u;exponent++;}
 if(exponent>127i){return getNaN();}
 return bitcast<f32>(sign|(u32(exponent+127i)<<23u)|(significand&0x7fffffu));
}`,body:s(r,c,e=>`witness[witnessOffset+index]=getNaN();
let begin=${e(`index`)};let end=${e(`index`,1)};
let referenceBegin=referenceOffsets[referenceOffsetsOffset];let referenceEnd=referenceOffsets[referenceOffsetsOffset+1u];
if(end<begin || end>${c.weights.weights.length}u || referenceEnd<referenceBegin || referenceEnd>${h.weights.length}u){return;}
var minimum=10000i;var maximum=-10000i;
for(var side=0u;side<2u;side++){
 let first=select(begin,referenceBegin,side==1u);let last=select(end,referenceEnd,side==1u);
 for(var slot=first;slot<last;slot++){
  var neighbor=0u;var weight=0.0;
  if(side==0u){neighbor=neighbors[neighborsOffset+slot];weight=weights[weightsOffset+slot];}
  else{neighbor=referenceNeighbors[referenceNeighborsOffset+slot];weight=referenceWeights[referenceWeightsOffset+slot];}
  if(neighbor>=${f}u){continue;}let value=response[responseOffset+neighbor];
  let firstBits=bitcast<u32>(weight)&0x7fffffffu;let secondBits=bitcast<u32>(value)&0x7fffffffu;
  if(firstBits>=0x7f800000u || secondBits>=0x7f800000u){return;}
  if(firstBits==0u || secondBits==0u){continue;}
  let firstExponent=select(i32(firstBits>>23u)-150,-149,(firstBits>>23u)==0u);
  let secondExponent=select(i32(secondBits>>23u)-150,-149,(secondBits>>23u)==0u);
  minimum=min(minimum,firstExponent+secondExponent);maximum=max(maximum,firstExponent+secondExponent);
 }
}
// Bound the exponent span with enough carry headroom for both CSR capacities.
if(maximum-minimum>${Math.min(180,207-Math.ceil(Math.log2(Math.max(1,c.weights.weights.length+h.weights.length))))}i){return;}
var positive:array<u32,8>;var negative:array<u32,8>;var referencePositive:array<u32,8>;var referenceNegative:array<u32,8>;
for(var side=0u;side<2u;side++){
 let first=select(begin,referenceBegin,side==1u);let last=select(end,referenceEnd,side==1u);
 for(var slot=first;slot<last;slot++){
  var neighbor=0u;var weight=0.0;
  if(side==0u){neighbor=neighbors[neighborsOffset+slot];weight=weights[weightsOffset+slot];}
  else{neighbor=referenceNeighbors[referenceNeighborsOffset+slot];weight=referenceWeights[referenceWeightsOffset+slot];}
  if(neighbor>=${f}u){continue;}let value=response[responseOffset+neighbor];
  let firstBits=bitcast<u32>(weight);let secondBits=bitcast<u32>(value);
  let firstMagnitude=firstBits&0x7fffffffu;let secondMagnitude=secondBits&0x7fffffffu;
  if(firstMagnitude==0u || secondMagnitude==0u){continue;}
  let firstExponent=select(i32(firstMagnitude>>23u)-150,-149,(firstMagnitude>>23u)==0u);
  let secondExponent=select(i32(secondMagnitude>>23u)-150,-149,(secondMagnitude>>23u)==0u);
  let firstSignificand=(firstMagnitude&0x7fffffu)|select(0x800000u,0u,(firstMagnitude>>23u)==0u);
  let secondSignificand=(secondMagnitude&0x7fffffu)|select(0x800000u,0u,(secondMagnitude>>23u)==0u);
  let product=multiply24(firstSignificand,secondSignificand);let shift=u32(firstExponent+secondExponent-minimum);
  let originalSign=(firstBits^secondBits)>>31u;
  if(side==1u){if(originalSign==0u){accumulateShifted(&referencePositive,product.x,product.y,shift);}else{accumulateShifted(&referenceNegative,product.x,product.y,shift);}}
  let subtract=originalSign^side;
  if(subtract==0u){accumulateShifted(&positive,product.x,product.y,shift);}else{accumulateShifted(&negative,product.x,product.y,shift);}
 }
}
for(var word=0u;word<8u;word++){if(positive[word]!=negative[word]){return;}}
var negativeReference=false;
for(var word=8u;word>0u;word--){if(referencePositive[word-1u]!=referenceNegative[word-1u]){negativeReference=referencePositive[word-1u]<referenceNegative[word-1u];break;}}
var magnitude:array<u32,8>;var borrow=0u;
for(var word=0u;word<8u;word++){let first=select(referencePositive[word],referenceNegative[word],negativeReference);let second=select(referenceNegative[word],referencePositive[word],negativeReference);let partial=first-second;let next=partial-borrow;magnitude[word]=next;borrow=select(0u,1u,first<second)|select(0u,1u,partial<borrow);}
let value=getSpatialLagRoundedConstant(&magnitude,minimum,negativeReference);if(isFiniteBits(value)){witness[witnessOffset+index]=value;}`)})),...l(t,{id:`${r}-constant-lag`,operation:`GPUSpatialLagMaximumLikelihood`,variant:`constant-lag`,rowCount:f,layout:p,sumCount:0,maximumCount:1,partial:d,output:ee,bindings:[{name:`witness`,view:o,type:`f32`,access:`read`}],declarations:`${n}
fn accumulateRow(row:u32,terms:ptr<function,array<f32,TERM_COUNT>>){(*terms)[0]=max((*terms)[0],select(1.0,0.0,isFiniteBits(witness[witnessOffset+row])));}`})]}var je=`GPUSpatialLagMaximumLikelihood`,D=64,O=Math.log(2*Math.PI),k=.25,Me=4;function A(e,t,n,r,i=`sum`){return Oe({count:r,name:i,term:`${e}[${e}Offset + ${t} + ${i}Item * ${n}]`})}var Ne=class{id;props;rowCount;maximumPower;tailExtrapolation;exactLogDeterminant;traceMode;tileRowCount;tileCount;estimatedCommandNodeCount;traceTileRowCount;traceTileCount;constructor(e){e=h(e,[`id`,`weights`,`predictors`,`response`,`predictorCount`,`maximumPower`,`traceMode`,`tailExtrapolation`,`logDeterminant`,`eigenvalues`,`traceProbeCount`,`traceParameters`,`tileRowCount`,`output`],[`table`,`summary`,`residuals`,`status`,`powerTraces`,`powerSums`,`powerTraceStandardErrors`,`infinityNorm`],`spatial-lag-maximum-likelihood`);let t=e.id??`spatial-lag-maximum-likelihood`;this.id=t,this.props=e;let{predictorCount:n,output:r}=e;y(t,`predictorCount`,n,1,14);let i=e.maximumPower??128;y(t,`maximumPower`,i,2,256),this.maximumPower=i,this.tailExtrapolation=e.tailExtrapolation??!1,this.tailExtrapolation&&y(t,`maximumPower`,i,3,256);let a=_e(t,e.weights);if(this.exactLogDeterminant=E(t,e,a),b(e.predictors,[`float32`],`${t} predictors`),b(e.response,[`float32`],`${t} response`),e.response.length!==a)throw Error(`${t} response length must equal the weights row count`);if(e.predictors.length!==a*n)throw Error(`${t} predictors length must equal the weights row count * predictorCount`);if(e.traceMode!==void 0&&e.traceMode!==`exact`&&e.traceMode!==`stochastic`)throw Error(`${t} traceMode must be 'exact' or 'stochastic'`);if(this.traceMode=e.traceMode??(a<=4096?`exact`:`stochastic`),this.traceMode===`exact`&&a>16384)throw Error(`${t} exact traces support at most 16384 rows; use traceMode 'stochastic'`);if(e.traceProbeCount!==void 0&&y(t,`traceProbeCount`,e.traceProbeCount),S(t,`traceParameters`,e.traceParameters),b(r.table,[`float32`],`${t} output.table`),r.table.length<(n+2)*4)throw Error(`${t} output.table must hold (predictorCount + 2) * 4 float32 values`);if(b(r.summary,[`float32`],`${t} output.summary`),r.summary.length<22)throw Error(`${t} output.summary must hold 22 float32 values`);if(b(r.status.code,[`uint32`],`${t} output.status.code`),r.status.code.length<1)throw Error(`${t} output.status.code must hold one uint32 row`);if(r.status.converged&&(b(r.status.converged,[`uint32`],`${t} output.status.converged`),r.status.converged.length<1))throw Error(`${t} output.status.converged must hold one uint32 row`);if(r.residuals&&(b(r.residuals,[`float32`],`${t} output.residuals`),r.residuals.length<a))throw Error(`${t} output.residuals must hold one row per input row`);if(r.powerTraces===void 0!=(r.powerSums===void 0)||r.powerTraces===void 0!=(r.infinityNorm===void 0))throw Error(`${t} output.powerTraces, output.powerSums and output.infinityNorm must be provided together`);for(let[e,n]of[[`powerTraces`,r.powerTraces],[`powerSums`,r.powerSums],[`infinityNorm`,r.infinityNorm],[`powerTraceStandardErrors`,r.powerTraceStandardErrors]])if(n&&(b(n,[`float32`],`${t} output.${e}`),n.length<(e===`infinityNorm`?1:i)))throw Error(`${t} output.${e} must hold maximumPower float32 values`);e.tileRowCount!==void 0&&y(t,`tileRowCount`,e.tileRowCount),this.rowCount=a,this.tileRowCount=u(a,e.tileRowCount).tileRowCount,this.tileCount=Math.ceil(a/this.tileRowCount),v(t,`tileCount`,this.tileCount,d),v(t,`weights tileCount`,c(e.weights,this.tileRowCount).tileCount,d);let o=g(t,e.weights,a);this.traceTileRowCount=o.tileRowCount,this.traceTileCount=o.tileCount,this.estimatedCommandNodeCount=x({weights:e.weights,rowCount:a,tileCount:c(e.weights,this.tileRowCount).tileCount,traceTileCount:o.tileCount,maximumPower:i,probeTotal:this.traceMode===`exact`?a:e.traceProbeCount??64,stochastic:this.traceMode===`stochastic`,kind:`lag`})+(this.exactLogDeterminant?c(e.weights,this.tileRowCount).dispatches.length:0),this.estimatedCommandNodeCount+=6+c(e.weights,this.tileRowCount).dispatches.length,me(t,this.estimatedCommandNodeCount),m(this.id,{...r,status:void 0,code:r.status.code,converged:r.status.converged},[[`table`,`summary`,`code`,`converged`],{read:[`infinityNorm`],write:[`powerTraces`,`powerTraceStandardErrors`]},{read:[...this.exactLogDeterminant?[]:[`powerTraces`],`infinityNorm`],write:[`table`,`summary`,`code`,`converged`]}]),he(t,[r.table,r.summary,r.status.code,r.status.converged,r.residuals,r.powerTraces,r.powerSums,r.infinityNorm,r.powerTraceStandardErrors],[e.predictors,e.response,e.eigenvalues,...Object.values(ce(e.weights))])}getCommandNodes(e){let{id:n,props:l,rowCount:d,tileRowCount:m,tileCount:h,maximumPower:g,tailExtrapolation:_}=this,v=_?ne(g,`powerTraces`):``,y=this.exactLogDeterminant,b=ke(`eigenvalues`,d),me=y?b:`${be(g,`powerTraces`,`infinityNorm[infinityNormOffset]`,_)}${v}`,he=y?``:Te(g,`powerTraces`,`infinityNorm[infinityNormOffset]`,_),_e=y?b:`${Te(g,`powerTraces`,`infinityNorm[infinityNormOffset]`,_)}${v}`,{weights:x,output:S,predictorCount:E}=l;pe(n,e,[l.predictors,l.response,l.eigenvalues,...Object.values(ce(x)),S.table,S.summary,S.status.code,S.status.converged,S.residuals,S.powerTraces,S.powerSums,S.infinityNorm,S.powerTraceStandardErrors]),de(e,n,{predictors:l.predictors,response:l.response,eigenvalues:l.eigenvalues,traceParameters:l.traceParameters,...ce(x),...S,status:void 0,code:S.status.code,converged:S.status.converged});let O=E+1,k=O+1,Me=this.traceMode===`stochastic`,Ne=E*(E+1)/2,Fe=E+1,Ie=E+2,Le=E+3,Re=E+4,j=E+5,ze=E+6,Be=E+7,Ve=E+8,He=E+9,Ue=E+10,We=E+11,Ge=E+12,M=Ge+Ne,N=0,Ke={},P=(e,t=1)=>{Ke[e]=N,N+=t};P(`NORM`),P(`BOUND`),P(`PARAMETER`),P(`VALID`),P(`CANDIDATES`),P(`AT_BOUNDARY`),P(`SERIES_LIMITED`),P(`STATUS`),P(`BETA`,O),P(`MEANS`,E),P(`YBAR`),P(`CONDITIONING`,4),P(`TRACES`,3),P(`STANDARD_ERRORS`,O+1),P(`VARIANCE_DEFINED`),P(`WEIGHTED_MEAN`),P(`RUNTIME_ZERO`),P(`ROW_SUM`),P(`MOMENTS`,3),P(`PARAMETER_ZERO`),P(`LAGGED_MEAN`),y&&P(`SCALAR_WEIGHT`);let qe=Object.entries(Ke).map(([e,t])=>`const W_${e}: u32 = ${t}u;`).join(`
`),Je=this.traceTileCount,Ye=this.traceMode===`exact`?d:l.traceProbeCount??64;ie(e.device,n,{...oe(d,E,m),...ue({rowCount:d,edgeCount:le(x),maximumPower:g,tileCount:Je,mode:this.traceMode,probeCount:l.traceProbeCount}),...Object.fromEntries(Object.entries(ae(d,c(x,m).tileCount,Ye,1)).map(([e,t])=>[`information ${e}`,t])),"lag workspace":N,"lag scalar certificate":y?d:0,"lag row sums":2*d,"lag constant witness":d,"lag constant partials":u(d).tileCount,"lag norm partials":2*c(x,m).tileCount,"lag norm merge groups":f(c(x,m).tileCount,2),"lag row scratch":d,"lag residual and fitted scratch":2*d,"lag OLS outputs":Math.max(O,22),"lag mean partials":h*(E+1),"lag merge groups":f(h,Math.max(E+1,M,3)),"lag moment partials":h*3,"lag final partials":h*M,"lag final sums":M});let F=(t,r)=>fe(e,`${n}-${t}`,`float32`,r),Xe=(t,r)=>fe(e,`${n}-${t}`,`uint32`,r),I=Se(e,n,je),L=F(`workspace`,N),R=y?F(`scalar-differences`,d):void 0,z=`const ROWS: u32 = ${d}u;
const K: u32 = ${E}u;
const P: u32 = ${O}u;
const TILE_ROWS: u32 = ${m}u;
const TILE_COUNT: u32 = ${h}u;
const MAXIMUM_POWER: u32 = ${g}u;
${qe}`,B=`${a}
${i}`,V=C,H=e=>[w(`offsets`,e.offsets,`read`),w(`neighbors`,e.neighbors,`read`),V(`weights`,e.weights,`read`)],U=c(x,m),W=U.tileCount,Ze=W>p,Qe=Ze?`NORM_TILE_COUNT`:`${W}u`,G=F(`lagged-response`,d),$e=F(`weights-row-sums`,d*2),et=F(`constant-lag-witness`,d),K=F(`constant-lag-mismatch`,1),tt=F(`constant-lag-partials`,u(d).tileCount),nt=F(`partial-weights-norm`,W*2),q=[F(`ols-residuals-response`,d),F(`ols-residuals-lagged`,2*d)],J=[O,O].map((e,t)=>F(`ols-coefficients-${t}`,e)),rt=[0,1].map(e=>F(`ols-summary-${e}`,22)),it=[0,1].map(e=>Xe(`ols-status-${e}`,1)),at=[0,1].map(t=>new se({id:`${n}-ols-${t===0?`response`:`lagged`}`,predictors:l.predictors,response:t===0?l.response:G,predictorCount:E,tileRowCount:m,output:{coefficients:J[t],standardErrors:F(`ols-standard-errors-${t}`,O),tStatistics:F(`ols-t-statistics-${t}`,O),summary:rt[t],status:{code:it[t]},residuals:q[t]}}).getCommandNodes(e)),Y=S.powerTraces??F(`power-traces`,g),ot=S.powerSums??F(`power-sums`,g),X=S.infinityNorm??F(`traces-infinity-norm`,1),st=F(`partial-means`,h*(E+1)),ct=F(`partial-moments`,h*3),lt=F(`partial-direct-moments`,h*2),ut=S.residuals??F(`residuals`,d),dt=F(`reduced-prediction`,d),ft=[F(`chain-a`,d),F(`chain-b`,d)],pt=F(`weighted-prediction`,d),mt=F(`partial-weighted-mean`,h),ht=F(`partial-final-sums`,h*M),gt=F(`final-sums`,M),Z=(t,r,i,a,o)=>{let s=t===`row-sum-merge`||t===`rho-search`,c=s?[{name:`partialNorm`,termCount:2,tileCount:W,countConstant:`NORM_TILE_COUNT`,maxima:{0:0,1:-3e38}}]:[];if(t!==`row-sum-merge`){let e=r.find(e=>e.name!==`partialNorm`);c.push({name:e.name,termCount:e.view.length/h})}return s&&Ze&&(a+=`\nconst NORM_TILE_COUNT: u32 = ${W}u;`),ee(e,{id:`${n}-${t}`,operation:je,variant:t,bindings:r,invocationCount:i,declarations:a,body:o},{tileCount:h,partials:c})},Q=[...R?U.dispatches.map(e=>I(`scalar-profile-certificate${e.idSuffix}`,[...H(e.weights),V(`eigenvalues`,l.eigenvalues,`read`),V(`scalarDifferences`,R,`read_write`)],e.rowCount,`${z}${e.constantsWGSL?`\n${e.constantsWGSL}`:``}\n${i}`,s(n,e,re))):[],I(`means-tiles`,[V(`design`,l.predictors,`read`),V(`response`,l.response,`read`),V(`partial`,st,`read_write`)],h,z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sums: array<f32, ${E+1}>;
  for (var row = firstRow; row < lastRow; row++) {
    for (var column = 0u; column < K; column++) {
      sums[column] = sums[column] + design[designOffset + row * K + column];
    }
    sums[K] = sums[K] + response[responseOffset + row];
  }
  for (var slot = 0u; slot < ${E+1}u; slot++) {
    partial[partialOffset + index * ${E+1}u + slot] = sums[slot];
  }`,{workgroupSize:D}),...Z(`means-merge`,[V(`partial`,st,`read`),V(`workspace`,L,`read_write`)],E+1,z,`${A(`partial`,`index`,`${E+1}u`,`TILE_COUNT`)}
  workspace[workspaceOffset + W_MEANS + index] = sum / f32(ROWS);
  if (index == 0u) {
    // A zero the compiler cannot see: the runtime zero of getRoundedDifference.
    workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;
  }`),...U.dispatches.map(e=>I(`lagged-response-tiles${e.idSuffix}`,[...H(e.weights),V(`response`,l.response,`read`),V(`workspace`,L,`read`),V(`lagged`,G,`read_write`),V(`rowSums`,$e,`read_write`),V(`partialNorm`,nt,`read_write`)],e.chunkTileCount,`${z}${e.tileConstantsWGSL?`\n${e.tileConstantsWGSL}`:``}
${T}
${ge}`,o(n,e,({getRowOffset:e,firstRow:t,lastRow:n,partialTile:r})=>`let firstRow = ${t};
  let lastRow = ${n};
  let responseMean = workspace[workspaceOffset + W_YBAR];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var largest = 0.0;
  var largestRowSum = -3.0e38;
  for (var row = firstRow; row < lastRow; row++) {
    var sum = 0.0;
    var absoluteSum = 0.0;
    var rowSum = 0.0;
    var rowSumError = 0.0;
    for (var slot = ${e(`row`)}; slot < ${e(`row`,1)}; slot++) {
      let neighbor = neighbors[neighborsOffset + slot];
      if (neighbor >= ROWS) {
        continue;
      }
      let weight = weights[weightsOffset + slot];
      sum += weight * getRoundedDifference(response[responseOffset + neighbor], responseMean, runtimeZero);
      absoluteSum += abs(weight);
      let nextRowSum = rowSum + weight;
      rowSumError += getAdditionRoundingError(rowSum, weight, nextRowSum);
      rowSum = nextRowSum;
    }
    lagged[laggedOffset + row] = sum;
    rowSums[rowSumsOffset + 2u * row] = rowSum;
    rowSums[rowSumsOffset + 2u * row + 1u] = rowSumError;
    largest = max(largest, absoluteSum);
    largestRowSum = max(largestRowSum, rowSum);
  }
  partialNorm[partialNormOffset + 2u * ${r}] = largest;
  partialNorm[partialNormOffset + 2u * ${r} + 1u] = largestRowSum;`),{workgroupSize:D})),...Z(`row-sum-merge`,[V(`partialNorm`,nt,`read`),V(`workspace`,L,`read_write`)],1,z,`var largestRowSum = -3.0e38;
  for (var tile = 0u; tile < ${Qe}; tile++) {
    largestRowSum = max(largestRowSum, partialNorm[partialNormOffset + 2u * tile + 1u]);
  }
  workspace[workspaceOffset + W_ROW_SUM] = largestRowSum;`),...Ae(e,n,l,et,K,tt),I(`lagged-response-shift`,[V(`rowSums`,$e,`read`),V(`lagWitness`,et,`read`),V(`lagMismatch`,K,`read`),V(`workspace`,L,`read`),V(`lagged`,G,`read_write`)],d,`${z}
${T}`,`let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  let rowSumDeviation = getRoundedDifference(rowSums[rowSumsOffset + 2u * index], workspace[workspaceOffset + W_ROW_SUM], runtimeZero)
    + rowSums[rowSumsOffset + 2u * index + 1u];
  if (lagMismatch[lagMismatchOffset] == 0.0) {
    lagged[laggedOffset + index] = lagWitness[lagWitnessOffset] - workspace[workspaceOffset + W_YBAR] * workspace[workspaceOffset + W_ROW_SUM];
  } else {
    lagged[laggedOffset + index] = lagged[laggedOffset + index] + workspace[workspaceOffset + W_YBAR] * rowSumDeviation;
  }`),...at[0],...at[1],I(`constant-lag-coefficients`,[V(`mismatch`,K,`read`),V(`lagged`,G,`read`),V(`coefficients`,J[1],`read_write`)],O,z,`if(mismatch[mismatchOffset]==0.0){coefficients[coefficientsOffset+index]=select(0.0,lagged[laggedOffset],index==0u);}`),I(`constant-lag-residuals`,[V(`mismatch`,K,`read`),V(`residuals`,q[1],`read_write`)],d,z,`if(mismatch[mismatchOffset]==0.0){residuals[residualsOffset+index]=0.0;}`),...new ve({id:`${n}-traces`,tileRowCount:this.traceTileRowCount,weights:x,maximumPower:g,mode:this.traceMode,probeCount:l.traceProbeCount,parameters:l.traceParameters,output:{powerTraces:Y,powerSums:ot,infinityNorm:X,powerTraceStandardErrors:S.powerTraceStandardErrors}}).getCommandNodes(e),I(`moments-tiles`,[V(`residual0`,q[0],`read`),V(`residual1`,q[1],`read`),V(`partial`,ct,`read_write`)],h,z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sumA = 0.0;
  var sumB = 0.0;
  var sumC = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    let e0 = residual0[residual0Offset + row];
    let e1 = residual1[residual1Offset + row];
    sumA += e0 * e0;
    sumB += e0 * e1;
    sumC += e1 * e1;
  }
  partial[partialOffset + index * 3u] = sumA;
  partial[partialOffset + index * 3u + 1u] = sumB;
  partial[partialOffset + index * 3u + 2u] = sumC;`,{workgroupSize:D}),...Z(`moments-merge`,[V(`partialMoments`,ct,`read`),V(`workspace`,L,`read_write`)],1,z,`${A(`partialMoments`,`0u`,`3u`,`TILE_COUNT`,`momentA`)}
  ${A(`partialMoments`,`1u`,`3u`,`TILE_COUNT`,`momentB`)}
  ${A(`partialMoments`,`2u`,`3u`,`TILE_COUNT`,`momentC`)}
  workspace[workspaceOffset + W_MOMENTS] = momentA;
  workspace[workspaceOffset + W_MOMENTS + 1u] = momentB;
  workspace[workspaceOffset + W_MOMENTS + 2u] = momentC;
  // e1'e1 = 0 (the lag column lies in the span of [1, X]): u'u does not depend on rho, and
  // rho0 is 0 by convention.
  workspace[workspaceOffset + W_PARAMETER_ZERO] = select(momentB / momentC, 0.0, momentC == 0.0);`),I(`direct-moments-tiles`,[V(`residual0`,q[0],`read`),V(`residual1`,q[1],`read`),V(`workspace`,L,`read`),V(`partial`,lt,`read_write`)],h,`${z}
${T}`,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  let parameterZero = workspace[workspaceOffset + W_PARAMETER_ZERO];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var sumSquares = 0.0;
  var sumProducts = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    let e1 = residual1[residual1Offset + row];
    // Rounded as written, so the tile sums stay sums of the small differences.
    let residual = getRoundedDifference(residual0[residual0Offset + row], parameterZero * e1, runtimeZero);
    sumSquares += residual * residual;
    sumProducts += residual * e1;
  }
  partial[partialOffset + index * 2u] = sumSquares;
  partial[partialOffset + index * 2u + 1u] = sumProducts;`,{workgroupSize:D}),...Z(`rho-search`,[V(`partialNorm`,nt,`read`),V(`partialDirect`,lt,`read`),...R?[V(`scalarDifferences`,R,`read`)]:[],y?C(`eigenvalues`,l.eigenvalues,`read`):V(`powerTraces`,Y,`read`),V(`infinityNorm`,X,`read`),V(`workspace`,L,`read_write`)],1,`${z}
${B}
${T}
const ROWS_F: f32 = ${d}.0;
${me}
${he}
// u(rho)'u(rho) = residualSquares + laggedSquares (rho - rho*)^2, a sum of two non-negative
// terms, with rho* = parameterZero + parameterCorrection its minimizer.
var<private> residualSquares: f32;
var<private> laggedSquares: f32;
var<private> parameterZero: f32;
var<private> parameterCorrection: f32;
var<private> searchRuntimeZero: u32;

fn getParameterOffset(rho: f32) -> f32 {
  return getRoundedDifference(rho, parameterZero, searchRuntimeZero) - parameterCorrection;
}

fn getSumOfSquares(rho: f32) -> f32 {
  let offset = getParameterOffset(rho);
  return residualSquares + laggedSquares * offset * offset;
}

fn getObjective(rho: f32) -> f32 {
  return -0.5 * ROWS_F * log(getSumOfSquares(rho) / ROWS_F) + getSpatialLogDeterminant(rho);
}

fn getDerivative(rho: f32) -> f32 {
  return -ROWS_F * laggedSquares * getParameterOffset(rho) / getSumOfSquares(rho) + getLogDeterminantDerivative(rho);
}
${De()}`,`var largest = 0.0;
  for (var tile = 0u; tile < ${Qe}; tile++) {
    largest = max(largest, partialNorm[partialNormOffset + 2u * tile]);
  }
  let validNorm = largest > 0.0 && isFiniteValue(largest);
  let seriesLimit = ${t(_||y?we:Ce(g))};
  let stationarity = ${t(we)};
  let bound = select(getNaN(), min(stationarity, seriesLimit) / largest, validNorm);
  workspace[workspaceOffset + W_NORM] = select(getNaN(), largest, validNorm);
  workspace[workspaceOffset + W_BOUND] = bound;
  workspace[workspaceOffset + W_SERIES_LIMITED] = select(0.0, 1.0, seriesLimit < stationarity);
  workspace[workspaceOffset + W_PARAMETER] = getNaN();
  workspace[workspaceOffset + W_VALID] = 0.0;
  workspace[workspaceOffset + W_CANDIDATES] = 0.0;
  workspace[workspaceOffset + W_AT_BOUNDARY] = 0.0;
  ${y?`${Oe({count:`ROWS`,name:`scalarDifferenceSum`,term:`scalarDifferences[scalarDifferencesOffset + scalarDifferenceSumItem]`})}
  workspace[workspaceOffset + W_SCALAR_WEIGHT] = select(0.0, eigenvalues[eigenvaluesOffset], scalarDifferenceSum == 0.0);`:``}
  ${A(`partialDirect`,`0u`,`2u`,`TILE_COUNT`,`directSquares`)}
  ${A(`partialDirect`,`1u`,`2u`,`TILE_COUNT`,`directProducts`)}
  let momentA = workspace[workspaceOffset + W_MOMENTS];
  laggedSquares = workspace[workspaceOffset + W_MOMENTS + 2u];
  parameterZero = workspace[workspaceOffset + W_PARAMETER_ZERO];
  // e1'e1 = 0: a constant sum of squares e0'e0 (directSquares at rho0 = 0), no correction.
  parameterCorrection = select(directProducts / laggedSquares, 0.0, laggedSquares == 0.0);
  residualSquares = directSquares - directProducts * parameterCorrection;
  searchRuntimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  // The likelihood needs u'u > 0 on the whole search interval. S > 0 gives that for every rho.
  // S = 0 (the response residual is a multiple of the lag residual) gives it when the minimizer
  // rho* lies outside the interval, where u'u = e1'e1 (rho - rho*)^2 is positive throughout; S
  // is then a difference that rounds to zero either way, so a rounding-sized negative value
  // (below 1e-6 of r'r) is taken as zero. S = 0 with rho* inside the interval is a pole of the
  // likelihood: no candidate, status 3.
  let minimizer = parameterZero + parameterCorrection;
  let minimizerOutside = laggedSquares > 0.0 && abs(minimizer) > bound;
  let positiveSquares = residualSquares > 0.0 || (minimizerOutside && residualSquares >= -1.0e-6 * directSquares);
  residualSquares = max(residualSquares, 0.0);
  if (validNorm && isFiniteValue(momentA) && isFiniteValue(parameterZero) && isFiniteValue(parameterCorrection)
      && isFiniteValue(residualSquares) && isFiniteValue(laggedSquares) && momentA > 0.0 && laggedSquares >= 0.0 && positiveSquares) {
    var result = searchParameter(bound);
    ${y?`if (workspace[workspaceOffset + W_SCALAR_WEIGHT] != 0.0) { result = SearchResult(-bound, 1u, true); }`:``}
    workspace[workspaceOffset + W_PARAMETER] = result.parameter;
    workspace[workspaceOffset + W_VALID] = select(0.0, 1.0, isFiniteValue(result.parameter));
    workspace[workspaceOffset + W_CANDIDATES] = f32(result.localMaximumCount);
    workspace[workspaceOffset + W_AT_BOUNDARY] = select(0.0, 1.0, result.atBoundary);
  }`),I(`solve-coefficients`,[V(`olsCoefficients0`,J[0],`read`),V(`olsCoefficients1`,J[1],`read`),V(`olsSummary0`,rt[0],`read`),V(`olsSummary1`,rt[1],`read`),w(`olsStatus0`,it[0],`read`),w(`olsStatus1`,it[1],`read`),V(`workspace`,L,`read_write`)],1,`${z}
${B}`,`let rho = workspace[workspaceOffset + W_PARAMETER];
  var code = 0u;
  if (!(f32(ROWS) > f32(K + 2u))) {
    code = 2u;
  } else if (olsSummary0[olsSummary0Offset] != f32(ROWS) || olsSummary1[olsSummary1Offset] != f32(ROWS)) {
    // A non-finite input: the fits skipped a row. Tested before the fit statuses because a
    // non-finite response mean or row sum makes the whole lag column non-finite.
    code = 3u;
  } else if (olsStatus0[olsStatus0Offset] != 0u) {
    code = select(1u, 2u, olsStatus0[olsStatus0Offset] == 2u);
  } else if (olsStatus1[olsStatus1Offset] != 0u) {
    code = select(1u, 2u, olsStatus1[olsStatus1Offset] == 2u);
  } else if (workspace[workspaceOffset + W_VALID] != 1.0 || !isFiniteValue(rho)) {
    code = 3u;
  }
  workspace[workspaceOffset + W_STATUS] = f32(code);
  // The second fit is of the lag column v = W y - ybar s (see lagged-response-shift), so its
  // intercept misses the constant ybar s of the lag.
  let lagShift = workspace[workspaceOffset + W_YBAR] * workspace[workspaceOffset + W_ROW_SUM];
  var laggedMean = olsCoefficients1[olsCoefficients1Offset];
  for (var column = 0u; column < K; column++) {
    laggedMean += workspace[workspaceOffset + W_MEANS + column] * olsCoefficients1[olsCoefficients1Offset + 1u + column];
  }
  workspace[workspaceOffset + W_LAGGED_MEAN] = laggedMean;
  for (var column = 0u; column < P; column++) {
    var laggedCoefficient = olsCoefficients1[olsCoefficients1Offset + column];
    if (column == 0u) {
      laggedCoefficient += lagShift;
    }
    workspace[workspaceOffset + W_BETA + column] = olsCoefficients0[olsCoefficients0Offset + column] - rho * laggedCoefficient;
  }
  for (var slot = 0u; slot < 4u; slot++) {
    workspace[workspaceOffset + W_CONDITIONING + slot] = olsSummary0[olsSummary0Offset + 18u + slot];
  }`),I(`residuals`,[V(`design`,l.predictors,`read`),V(`response`,l.response,`read`),V(`lagged`,G,`read`),V(`residual0`,q[0],`read`),V(`residual1`,q[1],`read_write`),V(`residualOut`,ut,`read_write`),V(`reduced`,dt,`read_write`),V(`workspace`,L,`read`)],d,`${z}\n${T}`,`let rho = workspace[workspaceOffset + W_PARAMETER];
  residualOut[residualOutOffset + index] = residual0[residual0Offset + index] - rho * residual1[residual1Offset + index];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var fittedCentered = rho * getRoundedDifference(lagged[laggedOffset + index], workspace[workspaceOffset + W_LAGGED_MEAN], runtimeZero);
  for (var column = 0u; column < K; column++) {
    let centered = getRoundedDifference(design[designOffset + index * K + column], workspace[workspaceOffset + W_MEANS + column], runtimeZero);
    fittedCentered += centered * workspace[workspaceOffset + W_BETA + 1u + column];
  }
  // Retain the original lag residual in the first half for the stationarity check. Packing
  // the fitted deviation alongside it keeps final-moments within eight storage bindings.
  residual1[residual1Offset + ROWS + index] = fittedCentered;
  // X b = (y - e0) - rho (W y - e1): the OLS fitted values of y and W y, with W y the lag column
  // plus the constant it was formed about.
  let lagShift = workspace[workspaceOffset + W_YBAR] * workspace[workspaceOffset + W_ROW_SUM];
  reduced[reducedOffset + index] = (response[responseOffset + index] - residual0[residual0Offset + index])
    - rho * ((lagged[laggedOffset + index] + lagShift) - residual1[residual1Offset + index]);`)];for(let e=1;e<g;e++){let t=e===1;Q.push(...U.dispatches.map(r=>I(`inverse-series-${e}${r.idSuffix}`,[...H(r.weights),V(`reduced`,dt,`read`),...t?[]:[V(`vectorIn`,ft[e%2],`read`)],V(`vectorOut`,ft[(e-1)%2],`read_write`),V(`workspace`,L,`read`)],r.rowCount,`${z}${r.constantsWGSL?`\n${r.constantsWGSL}`:``}`,s(n,r,e=>`let rho = workspace[workspaceOffset + W_PARAMETER];
  var sum = 0.0;
  for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) {
      continue;
    }
    sum += weights[weightsOffset + slot] * ${t?`reduced[reducedOffset + neighbor]`:`vectorIn[vectorInOffset + neighbor]`};
  }
  vectorOut[vectorOutOffset + index] = reduced[reducedOffset + index] + rho * sum;`))))}let _t=ft[(g-2)%2];Q.push(...U.dispatches.map(e=>I(`weighted-prediction${e.idSuffix}`,[...H(e.weights),V(`vectorIn`,_t,`read`),V(`vectorOut`,pt,`read_write`)],e.rowCount,`${z}${e.constantsWGSL?`\n${e.constantsWGSL}`:``}`,s(n,e,e=>`var sum = 0.0;
  for (var slot = ${e(`index`)}; slot < ${e(`index`,1)}; slot++) {
    let neighbor = neighbors[neighborsOffset + slot];
    if (neighbor >= ROWS) {
      continue;
    }
    sum += weights[weightsOffset + slot] * vectorIn[vectorInOffset + neighbor];
  }
  vectorOut[vectorOutOffset + index] = sum;`))),I(`weighted-mean-tiles`,[V(`weighted`,pt,`read`),V(`partial`,mt,`read_write`)],h,z,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  var sum = 0.0;
  for (var row = firstRow; row < lastRow; row++) {
    sum += weighted[weightedOffset + row];
  }
  partial[partialOffset + index] = sum;`,{workgroupSize:D}),...Z(`weighted-mean-merge`,[V(`partial`,mt,`read`),V(`workspace`,L,`read_write`)],1,z,`${A(`partial`,`0u`,`1u`,`TILE_COUNT`)}
  workspace[workspaceOffset + W_WEIGHTED_MEAN] = sum / f32(ROWS);
  workspace[workspaceOffset + W_RUNTIME_ZERO] = 0.0;`),I(`final-moments-tiles`,[V(`design`,l.predictors,`read`),V(`response`,l.response,`read`),V(`residual`,ut,`read`),V(`residual1`,q[1],`read`),V(`prediction`,_t,`read`),V(`weighted`,pt,`read`),V(`workspace`,L,`read`),V(`partial`,ht,`read_write`)],h,`${z}
${T}`,`let firstRow = index * TILE_ROWS;
  let lastRow = min(firstRow + TILE_ROWS, ROWS);
  let ybar = workspace[workspaceOffset + W_YBAR];
  let weightedMean = workspace[workspaceOffset + W_WEIGHTED_MEAN];
  let runtimeZero = bitcast<u32>(workspace[workspaceOffset + W_RUNTIME_ZERO]);
  var sums: array<f32, ${M}>;
  var centered: array<f32, ${E}>;
  for (var row = firstRow; row < lastRow; row++) {
    // Each difference from a mean is rounded as written (getRoundedDifference), so the tile sums
    // below cannot be regrouped into sums of the raw values less a multiple of the mean.
    let y = getRoundedDifference(response[responseOffset + row], ybar, runtimeZero);
    let u = residual[residualOffset + row];
    let e = getRoundedDifference(prediction[predictionOffset + row], ybar, runtimeZero);
    // W A X b about its mean, rounded as written so the sums below stay sums of deviations.
    let wp = getRoundedDifference(weighted[weightedOffset + row], weightedMean, runtimeZero);
    sums[0] += wp;
    sums[${Fe}] += wp * wp;
    sums[${Ie}] += y * y;
    sums[${j}] += u * u;
    sums[${ze}] += y * e;
    sums[${Be}] += e * e;
    sums[${Ve}] += e;
    sums[${He}] += u * residual1[residual1Offset + row];
    for (var column = 0u; column < K; column++) {
      centered[column] = getRoundedDifference(design[designOffset + row * K + column], workspace[workspaceOffset + W_MEANS + column], runtimeZero);
      sums[1u + column] += centered[column] * wp;
    }
    let fittedCentered = residual1[residual1Offset + ROWS + row];
    sums[${Le}] += y * fittedCentered;
    sums[${Re}] += fittedCentered * fittedCentered;
    sums[${Ue}] += fittedCentered;
    sums[${We}] += y;
    for (var first = 0u; first < K; first++) {
      for (var second = 0u; second <= first; second++) {
        sums[${Ge}u + first * (first + 1u) / 2u + second] += centered[first] * centered[second];
      }
    }
  }
  for (var slot = 0u; slot < ${M}u; slot++) {
    partial[partialOffset + index * ${M}u + slot] = sums[slot];
  }`,{workgroupSize:D}),...Z(`final-merge`,[V(`partial`,ht,`read`),V(`finalSums`,gt,`read_write`)],M,z,`${A(`partial`,`index`,`${M}u`,`TILE_COUNT`)}
  finalSums[finalSumsOffset + index] = sum;`));let $=xe(e,{id:`${n}-tr3`,operation:je,weights:x,rowCount:d,maximumPower:g,mode:this.traceMode,probeCount:l.traceProbeCount??64,seedParameters:l.traceParameters,tileRowCount:m,tileCount:h,workspace:L,parameterSlot:Ke.PARAMETER});Q.push(...$.nodes);let vt=Me?`1.0 / f32(${$.probeTotal}u)`:`1.0`;return Q.push(I(`variance`,[V(`finalSums`,gt,`read`),V(`dots`,$.dots,`read`),y?C(`eigenvalues`,l.eigenvalues,`read`):V(`powerTraces`,Y,`read`),V(`infinityNorm`,X,`read`),V(`workspace`,L,`read_write`)],1,`${z}
${B}
${_e}
${ye(k)}`,`let n = f32(ROWS);
  let rho = workspace[workspaceOffset + W_PARAMETER];
  let sigma2 = finalSums[finalSumsOffset + ${j}u] / n;
  let nan = getNaN();
  for (var slot = 0u; slot < P + 1u; slot++) {
    workspace[workspaceOffset + W_STANDARD_ERRORS + slot] = nan;
  }
  workspace[workspaceOffset + W_VARIANCE_DEFINED] = 0.0;
  let traceOne = getTraceOne(rho);
  let traceTwo = getTraceTwo(rho);
  ${$.dotsSumWGSL}
  let traceThree = sum * ${vt};
  workspace[workspaceOffset + W_TRACES] = traceOne;
  workspace[workspaceOffset + W_TRACES + 1u] = traceTwo;
  workspace[workspaceOffset + W_TRACES + 2u] = traceThree;
  ${y?`if (workspace[workspaceOffset + W_SCALAR_WEIGHT] != 0.0) { return; }`:``}
  if (!(sigma2 > 0.0) || !isFiniteValue(sigma2) || !isFiniteValue(traceThree) || !isFiniteValue(rho)) {
    return;
  }
  // Information matrix on [intercept (centered), b (K), rho]; the sigma2 row is eliminated. The
  // rho column is W A X b about its mean (the sums of final-moments-tiles), which leaves the
  // variances of b and rho unchanged and moves the intercept, mapped back below.
  var a: array<f32, ${k*k}>;
  a[0] = n / sigma2;
  for (var first = 0u; first < K; first++) {
    for (var second = 0u; second <= first; second++) {
      let value = finalSums[finalSumsOffset + ${Ge}u + first * (first + 1u) / 2u + second] / sigma2;
      a[(1u + first) * ${k}u + 1u + second] = value;
      a[(1u + second) * ${k}u + 1u + first] = value;
    }
  }
  for (var column = 0u; column < P; column++) {
    let value = finalSums[finalSumsOffset + 0u + column] / sigma2;
    a[column * ${k}u + P] = value;
    a[P * ${k}u + column] = value;
  }
  a[P * ${k}u + P] = traceTwo + traceThree + finalSums[finalSumsOffset + ${Fe}u] / sigma2 - 2.0 * traceOne * traceOne / n;
  var scale: array<f32, ${k}>;
  for (var column = 0u; column < ${k}u; column++) {
    let diagonal = a[column * ${k}u + column];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) {
      return;
    }
    scale[column] = sqrt(diagonal);
  }
  for (var row = 0u; row < ${k}u; row++) {
    for (var column = 0u; column < ${k}u; column++) {
      a[row * ${k}u + column] = a[row * ${k}u + column] / (scale[row] * scale[column]);
    }
  }
  if (!choleskyFactor_${k}(&a)) {
    return;
  }
  // Covariance V = D^-1 (scaled inverse) D^-1, one unit solve per column.
  var covariance: array<f32, ${k*k}>;
  for (var column = 0u; column < ${k}u; column++) {
    var unit: array<f32, ${k}>;
    unit[column] = 1.0;
    choleskySolve_${k}(&a, &unit);
    for (var row = 0u; row < ${k}u; row++) {
      covariance[row * ${k}u + column] = unit[row] / (scale[row] * scale[column]);
    }
  }
  // Intercept of the uncentered model: b0 = a0 - m'b - mean(W A X b) rho, with a0 the constant
  // of the model on the centered predictors and the centered W A X b column.
  var shift: array<f32, ${k}>;
  for (var column = 0u; column < K; column++) {
    shift[1u + column] = workspace[workspaceOffset + W_MEANS + column];
  }
  shift[P] = workspace[workspaceOffset + W_WEIGHTED_MEAN];
  var interceptVariance = covariance[0];
  for (var first = 1u; first < ${k}u; first++) {
    interceptVariance -= 2.0 * shift[first] * covariance[first];
    for (var second = 1u; second < ${k}u; second++) {
      interceptVariance += shift[first] * shift[second] * covariance[first * ${k}u + second];
    }
  }
  workspace[workspaceOffset + W_STANDARD_ERRORS] = sqrt(interceptVariance);
  for (var column = 1u; column < P; column++) {
    workspace[workspaceOffset + W_STANDARD_ERRORS + column] = sqrt(covariance[column * ${k}u + column]);
  }
  workspace[workspaceOffset + W_STANDARD_ERRORS + P] = sqrt(covariance[P * ${k}u + P]);
  workspace[workspaceOffset + W_VARIANCE_DEFINED] = 1.0;`),I(`finish`,[V(`finalSums`,gt,`read`),y?C(`eigenvalues`,l.eigenvalues,`read`):V(`powerTraces`,Y,`read`),V(`infinityNorm`,X,`read`),V(`workspace`,L,`read`),V(`tableOut`,S.table,`read_write`),V(`summaryOut`,S.summary,`read_write`),w(`statusOut`,S.status.code,`read_write`),...S.status.converged?[w(`convergedOut`,S.status.converged,`read_write`)]:[]],1,`${z}
${B}
${r}
${me}
${Ee()}
${Pe({predictorCount:E,maximumPower:g,stochastic:Me,sumResponseSquares:Ie,sumResponseFitted:Le,sumFittedSquares:Re,sumResidualSquares:j,sumResponsePrediction:ze,sumPredictionSquares:Be,sumPrediction:Ve,sumResidualLagged:He,sumFittedTotal:Ue,sumResponseTotal:We,hasConverged:S.status.converged!==void 0,tailExtrapolation:_,exact:y})}`,`finish();`)),[...Q,...te(e,n,l.weights,l.output,void 0,{table:(E+2)*4,summary:22,residuals:d,powerTraces:g,powerSums:g,powerTraceStandardErrors:g,infinityNorm:1})]}};function Pe(e){let{predictorCount:n}=e,r=n+2,i=e=>`summaryOut[summaryOutOffset + ${e}u]`,a=e=>`finalSums[finalSumsOffset + ${e}u]`;return`
fn fail(status: u32) {
  let nan = getNaN();
  for (var slot = 0u; slot < ${r*4}u; slot++) {
    tableOut[tableOutOffset + slot] = nan;
  }
  for (var slot = 0u; slot < 22u; slot++) {
    summaryOut[summaryOutOffset + slot] = nan;
  }
  ${i(0)} = f32(ROWS);
  statusOut[statusOutOffset] = status;
${e.hasConverged?`  convergedOut[convergedOutOffset] = 0u;`:``}
}

fn finish() {
  let code = u32(workspace[workspaceOffset + W_STATUS]);
  if (code != 0u) {
    fail(code);
    return;
  }
  let n = f32(ROWS);
  let rho = workspace[workspaceOffset + W_PARAMETER];
  let sigma2 = ${a(e.sumResidualSquares)} / n;
  if (!(sigma2 > 0.0) || !isFiniteValue(sigma2)) {
    fail(3u);
    return;
  }
  // The first-order condition of an interior estimate, from the published residuals: the
  // derivative of the concentrated log-likelihood at rho against the square root of its
  // curvature (see STATIONARITY_TOLERANCE). u'u and u'e1 are per-row sums of the published
  // residuals, not the sums the search used; the traces are those of the variance kernel at
  // rho. Only ratios of the sums are formed (u'e1 / u'u, e1'e1 / u'u), so the test does not
  // depend on the scale of the response: the products of two sums overflowed float32 for a
  // response of 1e10. The allowance for the float32 spacing of rho is the change of the
  // derivative over STATIONARITY_PARAMETER_STEPS steps of rho, curvature times that distance.
  if (workspace[workspaceOffset + W_AT_BOUNDARY] != 1.0) {
    let residualSquares = sigma2 * n;
    let laggedRatio = ${a(e.sumResidualLagged)} / residualSquares;
    let score = n * laggedRatio - workspace[workspaceOffset + W_TRACES];
    let curvature = n * (workspace[workspaceOffset + W_MOMENTS + 2u] / residualSquares - 2.0 * laggedRatio * laggedRatio)
      + workspace[workspaceOffset + W_TRACES + 1u];
    // One float32 step of rho, from its bit pattern.
    let parameterStep = bitcast<f32>(bitcast<u32>(abs(rho)) + 1u) - abs(rho);
    let allowance = sqrt(${t(k)} * curvature)
      + curvature * ${t(Me)} * parameterStep;
    if (!(curvature > 0.0) || !(abs(score) <= allowance)) {
      fail(3u);
      return;
    }
  }
  let defined = workspace[workspaceOffset + W_VARIANCE_DEFINED] == 1.0;
  for (var row = 0u; row < P; row++) {
    writeTableRow(row, workspace[workspaceOffset + W_BETA + row], workspace[workspaceOffset + W_STANDARD_ERRORS + row]);
  }
  writeTableRow(P, rho, workspace[workspaceOffset + W_STANDARD_ERRORS + P]);
  let logDeterminant = getSpatialLogDeterminant(rho);
  let logLikelihood = -0.5 * n * log(sigma2) + logDeterminant - 0.5 * n * (${t(O)} + 1.0);
  let parameterCount = f32(P + 1u);
  // Squared correlations of y with y - u and with (I - rho W)^-1 X b.
  let predictionTotal = ${a(e.sumFittedTotal)};
  let responseTotal = ${a(e.sumResponseTotal)};
  let responseSquares = ${a(e.sumResponseSquares)} - (responseTotal / n) * responseTotal;
  let predictionCovariance = ${a(e.sumResponseFitted)} - (predictionTotal / n) * responseTotal;
  let predictionVariance = ${a(e.sumFittedSquares)} - (predictionTotal / n) * predictionTotal;
  let spatialCovariance = ${a(e.sumResponsePrediction)} - (${a(e.sumPrediction)} / n) * responseTotal;
  let spatialVariance = ${a(e.sumPredictionSquares)} - ${a(e.sumPrediction)} * ${a(e.sumPrediction)} / n;
  let conditionNumber = workspace[workspaceOffset + W_CONDITIONING];
  let correlationCondition = workspace[workspaceOffset + W_CONDITIONING + 1u];
  let bound = workspace[workspaceOffset + W_BOUND];
  let norm = workspace[workspaceOffset + W_NORM];
  let scaled = abs(rho) * norm;
  let atBoundary = workspace[workspaceOffset + W_AT_BOUNDARY] == 1.0;
  ${i(0)} = n;
  ${i(1)} = rho;
  ${i(2)} = sigma2;
  ${i(3)} = logLikelihood;
  ${i(4)} = 2.0 * parameterCount - 2.0 * logLikelihood;
  ${i(5)} = parameterCount * log(n) - 2.0 * logLikelihood;
  // Ratios first: the product of two sums of squares overflows float32 for a response of 1e10.
  ${i(6)} = (predictionCovariance / responseSquares) * (predictionCovariance / predictionVariance);
  ${i(7)} = (spatialCovariance / responseSquares) * (spatialCovariance / spatialVariance);
  ${i(8)} = sigma2 * n;
  ${i(9)} = conditionNumber;
  ${i(10)} = correlationCondition;
  ${i(11)} = workspace[workspaceOffset + W_CONDITIONING + 2u];
  ${i(12)} = select(0.0, 1.0, correlationCondition > ${t(_)});
  ${i(13)} = bound;
  ${i(14)} = ${e.stochastic?`1.0`:`0.0`};
  ${i(15)} = select(0.0, 1.0, !atBoundary);
  ${i(16)} = select(0.0, 1.0, atBoundary);
  ${i(17)} = workspace[workspaceOffset + W_SERIES_LIMITED];
  ${i(18)} = select(
    1.0e38,
    n * pow(scaled, ${e.maximumPower+1}.0) / (${e.maximumPower+1}.0 * (1.0 - scaled)),
    scaled < 1.0
  );
  ${e.exact?`${i(18)} = 0.0;`:``}
  ${!e.exact&&e.tailExtrapolation?`${i(18)} += abs(getSeriesTailLogDeterminant(rho * workspace[workspaceOffset + W_NORM]));`:``}
  ${i(19)} = select(0.0, 1.0, defined);
  ${i(20)} = workspace[workspaceOffset + W_CANDIDATES];
  ${i(21)} = logDeterminant;
  statusOut[statusOutOffset] = 0u;
${e.hasConverged?`  convergedOut[convergedOutOffset] = select(0u, 1u, !atBoundary);`:``}
}
`}export{Ne as t};