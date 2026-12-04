import{d as e,u as t}from"./spatial-weights-loss-CW3ZOBX8.js";import{r as n}from"./analysis-validation-error-CvcPbFHS.js";import{d as r,n as i}from"./construction-snapshot-DoJVhTks.js";import{s as a,t as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{rt as s}from"./dist-DkmyNt-b.js";import{t as c}from"./gpu-compaction-By9Qv3eQ.js";import{t as l}from"./gpu-reduction-3lRYdrui.js";import{t as u}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{t as d}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as f}from"./scaled-quotient-wgsl-UDyhQag6.js";import{t as p}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{t as m}from"./spatial-statistics-collective-node-CzcacNSu.js";import{c as h,l as g,r as _,t as v}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as ee,r as y,s as b}from"./spatial-weights-PUAK1p6Y.js";import{i as x,n as S}from"./weights-construction-snapshot-BSTQgOz3.js";import{t as C}from"./statistics-kernel-node-DbH0yRV-.js";import{a as w,f as te,t as T}from"./permutation-inference-kernels-BBKnb8qy.js";import{t as E}from"./gpu-sort-DJW-ayr2.js";import{t as ne}from"./spatial-statistics-bindings-Du05cp3H.js";import{n as D,t as O}from"./float32-values-tgmhwQkW.js";import{t as re}from"./gpu-chunked-spatial-weights-transpose-Cr8Em_JY.js";import{a as ie}from"./sorted-segment-sums-CXGMYNg_.js";import{t as k}from"./spatial-statistics-writable-dispatches-sx6Zbbgy.js";import{C as A,D as j,_ as M,j as N,v as P,w as F}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as I}from"./inference-CGICo8RY.js";import{t as L}from"./slot-grouping-DoCTO5oV.js";import{n as R}from"./status-MPS6789t.js";var z=[`sum`,`squares`,`pairs`,`squarePairs`,`mixedPairs`,`triples`,`mixedTriples`,`quadruples`];function ae(e,t){let n=`GPUGlobalSpatialStatistics`,i=(n,i)=>Object.fromEntries(z.map(a=>[a,r(e,`${t.id}-${a}${n}`,`float32`,i)])),s=i(``,t.rows),c=(e,t=!1,n=s)=>({name:t?`next_${e}`:e,view:n[e],type:`f32`,access:t?`read_write`:`read`}),l=[a(e,{id:`${t.id}-values`,operation:n,invocationCount:t.rows,bindings:[...t.bindings,c(`sum`,!0),c(`squares`,!0)],body:`let value = ${t.value}; next_sum[next_sumOffset + index] = value; next_squares[next_squaresOffset + index] = value * value;`})];for(let r of z.slice(2))l.push(o(e,{id:`${t.id}-clear-${r}`,operation:n,view:s[r],type:`f32`,value:`0.0`}));for(let r=t.rows,o=0;r>1;o++){let u=Math.ceil(r/2),d=i(`-${o}`,u),f=(i,s,f)=>l.push(a(e,{id:`${t.id}-merge-${o}-${i}`,operation:n,invocationCount:u,bindings:[...s.map(e=>c(e)),...f.map(([e])=>c(e,!0,d))],body:`let left = index * 2u;
${s.map(e=>`let left_${e} = ${e}[${e}Offset + left]; var right_${e} = 0.0;
if (left + 1u < ${r}u) { right_${e} = ${e}[${e}Offset + left + 1u]; }`).join(`
`)}
${f.map(([e,t])=>`next_${e}[next_${e}Offset + index] = ${t};`).join(`
`)}`}));f(`sums`,[`sum`,`squares`,`pairs`],[[`sum`,`left_sum + right_sum`],[`squares`,`left_squares + right_squares`],[`pairs`,`left_pairs + right_pairs + 2.0 * left_sum * right_sum`]]),f(`pairs`,[`sum`,`squares`,`squarePairs`,`mixedPairs`],[[`squarePairs`,`left_squarePairs + right_squarePairs + 2.0 * left_squares * right_squares`],[`mixedPairs`,`left_mixedPairs + right_mixedPairs + left_squares * right_sum + left_sum * right_squares`]]),f(`triples`,[`sum`,`squares`,`pairs`,`mixedPairs`,`triples`,`mixedTriples`],[[`triples`,`left_triples + right_triples + 3.0 * (left_pairs * right_sum + left_sum * right_pairs)`],[`mixedTriples`,`left_mixedTriples + right_mixedTriples + left_squares * right_pairs + left_pairs * right_squares + 2.0 * (left_mixedPairs * right_sum + left_sum * right_mixedPairs)`]]),f(`quadruples`,[`sum`,`pairs`,`triples`,`quadruples`],[[`quadruples`,`left_quadruples + right_quadruples + 4.0 * (left_triples * right_sum + left_sum * right_triples) + 6.0 * left_pairs * right_pairs`]]),s=d,r=u}return l.push(a(e,{id:`${t.id}-store`,operation:n,invocationCount:1,bindings:[c(`pairs`),c(`squarePairs`),c(`mixedTriples`),c(`quadruples`),t.destination],body:`let mass = pairs[pairsOffset];
  counters[countersOffset + 29u] = bitcast<u32>(select(0.0, squarePairs[squarePairsOffset] / mass / mass, mass > 0.0));
  counters[countersOffset + 30u] = bitcast<u32>(select(0.0, mixedTriples[mixedTriplesOffset] / mass / mass, mass > 0.0));
  counters[countersOffset + 31u] = bitcast<u32>(select(0.0, quadruples[quadruplesOffset] / mass / mass, mass > 0.0));`})),l}function oe(e,t){let n=v(t.weights),i=t.values.length,a=n.reduce((e,t)=>e+t.weights.neighbors.length,0),h=`${t.id}-geary-deviations`,g=(t,n,a=i)=>r(e,`${h}-${t}`,n,a),_=r(e,`${h}-state`,`uint32`,64,s.STORAGE|s.UNIFORM),y=(t,n)=>e.createDataView(_.buffer,{format:n,byteOffset:t*4,length:1}),b=g(`scales`,`float32`),x=g(`flags`,`uint32`),S=g(`row-ids`,`uint32`),C=g(`valid-rows`,`uint32`),w=g(`squares`,`float32`),te=g(`fourths`,`float32`),T=g(`candidates`,`float32`),E=g(`union-terms`,`uint32`),ne=g(`out`,`float32`),D=g(`s1`,`float32`),O=g(`s2`,`float32`),re=g(`quadratic`,`float32`),ie=g(`observed`,`float32`),k=g(`incoming`,`float32`),A=g(`totals`,`float32`,5),j=n.map((e,t)=>g(`high-${t}`,`float32`,e.weights.neighbors.length)),M=n.map((e,t)=>g(`low-${t}`,`float32`,e.weights.neighbors.length)),N=n.map((e,t)=>g(`factors-${t}`,`uint32`,e.weights.neighbors.length)),P=n.map((e,t)=>g(`delta-${t}`,`float32`,e.weights.neighbors.length)),F=(e,t,n=`read`)=>({name:e,view:t,access:n,type:t.format===`uint32`?`u32`:`f32`}),I=`${p}\n${u}\n${d}\n${f}
fn controlFloat(word:u32)->f32{return bitcast<f32>(getStatisticsControl(word));}
fn pairDelta(high:f32,low:f32)->f32{return getRoundedDifference(high,controlFloat(3u),getStatisticsControl(8u))+getRoundedDifference(low,controlFloat(4u),getStatisticsControl(8u));}`,L=(t,n,r,i,a=[],o=``)=>{let s=r.some(e=>e.view===_&&e.access===`read_write`);return m(e,{id:`${h}-${t}`,operation:`GPUGlobalSpatialStatistics`,variant:t,invocationCount:n,bindings:r,control:s?void 0:_,parameterValues:a,declarations:`${s?`fn getStatisticsControl(word:u32)->u32{return controlState[controlStateOffset+word];}`:``}\n${I}\n${o}`,body:`if(index>=INVOCATION_COUNT){return;}\n${i}`})},R=(t,n,r,i)=>new l({id:`${h}-${t}`,input:n,output:r,operation:i}).getCommandNodes(e),z=[o(e,{id:`${h}-clear`,operation:`GPUGlobalSpatialStatistics`,view:_,type:`u32`,value:`0u`}),L(`initialize`,1,[F(`counters`,t.counters),F(`summary`,t.summary),F(`controlState`,_,`read_write`)],`let n=counters[countersOffset];let pairs=multiplyUint32Wide(n,max(n,1u)-1u);
controlState[controlStateOffset]=n;controlState[controlStateOffset+1u]=counters[countersOffset+5u];controlState[controlStateOffset+2u]=bitcast<u32>(summary[summaryOffset+1u]);
controlState[controlStateOffset+5u]=u32(n>=4u&&pairs.x==0u&&pairs.y<=${a*2}u&&isFiniteFloat(summary[summaryOffset+1u])&&summary[summaryOffset+1u]>0.0);`),L(`rows`,i,[F(`centered`,t.centered),...ee(t.weights)?[F(`rowScale`,t.rowScale)]:[],F(`scales`,b,`read_write`),F(`flags`,x,`read_write`),F(`rowIds`,S,`read_write`),F(`squareTerms`,w,`read_write`),F(`fourthTerms`,te,`read_write`)],`let value=centered[centeredOffset+index*${t.centeredStride}u];let valid=isFiniteFloat(value);
scales[scalesOffset+index]=select(0.0,${ee(t.weights)?`select(-1.0,rowScale[rowScaleOffset+index],rowScale[rowScaleOffset+index]>0.0)`:`1.0`},valid);flags[flagsOffset+index]=u32(valid);rowIds[rowIdsOffset+index]=index;
let square=value*value;squareTerms[squareTermsOffset+index]=select(0.0,square,valid);fourthTerms[fourthTermsOffset+index]=select(0.0,square*square,valid);`),...new c({id:`${h}-compact`,input:S,flags:x,output:C,count:y(0,`uint32`)}).getCommandNodes(e),...R(`squares`,w,y(6,`float32`),`sum`),...R(`fourths`,te,y(7,`float32`),`sum`)];for(let[e,t]of n.entries())for(let[r,i]of n.entries())for(let n of[`high`,`low`,`factor`]){let a=n===`high`?j[e]:n===`low`?M[e]:N[e];z.push(L(`pairs-${e}-${r}-${n}`,t.rowCount,[F(`offsets`,t.weights.offsets),F(`neighbors`,t.weights.neighbors),F(`weights`,t.weights.weights),F(`targetOffsets`,i.weights.offsets),F(`targetNeighbors`,i.weights.neighbors),F(`targetWeights`,i.weights.weights),F(`scales`,b),F(`pairOutput`,a,`read_write`)],`if(getStatisticsControl(5u)==0u){return;}let row=index+getChunkParameter(36u);let targetStart=getChunkParameter(37u);let targetEnd=targetStart+getChunkParameter(38u);
for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){
 let neighbor=neighbors[neighborsOffset+slot];if(neighbor<targetStart||neighbor>=targetEnd){continue;}
 var firstWeight=0.0;var reverse=0.0;
 let raw=weights[weightsOffset+slot];let valid=row!=neighbor&&scales[scalesOffset+row]!=0.0&&scales[scalesOffset+neighbor]!=0.0&&raw>0.0&&isFiniteFloat(raw);
 if(valid){firstWeight=raw*max(0.0,scales[scalesOffset+row]);var begin=targetOffsets[targetOffsetsOffset+neighbor-targetStart];let end=targetOffsets[targetOffsetsOffset+neighbor-targetStart+1u];var finish=end;
 while(begin<finish){let middle=begin+(finish-begin)/2u;if(targetNeighbors[targetNeighborsOffset+middle]<row){begin=middle+1u;}else{finish=middle;}}
 if(begin<end&&targetNeighbors[targetNeighborsOffset+begin]==row){let weight=targetWeights[targetWeightsOffset+begin];if(weight>0.0&&isFiniteFloat(weight)){reverse=weight*max(0.0,scales[scalesOffset+neighbor]);}}}
 let firstHalf=firstWeight*0.5;let secondHalf=reverse*0.5;let sum=getRoundedDifference(firstHalf+secondHalf,0.0,getStatisticsControl(8u));
 pairOutput[pairOutputOffset+slot]=${n===`high`?`select(0.0,sum,valid)`:n===`low`?`select(0.0,getAdditionRoundingError(firstHalf,secondHalf,sum),valid)`:`select(0u,select(2u,1u,reverse>0.0),valid)`};
}`,[t.rowStart,i.rowStart,i.rowCount]))}for(let[e,t]of n.entries())z.push(L(`metadata-${e}`,t.rowCount,[F(`offsets`,t.weights.offsets),F(`high`,j[e]),F(`factors`,N[e]),F(`candidates`,T,`read_write`),F(`unionTerms`,E,`read_write`)],`let row=index+getChunkParameter(36u);var minimum=3.402823466e38;var count=0u;
if(getStatisticsControl(5u)!=0u){for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){let factor=factors[factorsOffset+slot];if(factor!=0u){minimum=min(minimum,high[highOffset+slot]);count+=factor;}}}
candidates[candidatesOffset+row]=select(-3.402823466e38,minimum,count>0u);unionTerms[unionTermsOffset+row]=count;`,[t.rowStart]));z.push(...R(`anchor-high`,T,y(3,`float32`),`max`),...R(`union`,E,y(9,`uint32`),`sum`),L(`ready`,1,[F(`controlState`,_,`read_write`)],`let n=getStatisticsControl(0u);let pairs=multiplyUint32Wide(n,max(n,1u)-1u);controlState[controlStateOffset+5u]=u32(getStatisticsControl(5u)!=0u&&pairs.x==0u&&pairs.y==getStatisticsControl(9u)&&controlFloat(6u)>0.0&&isFiniteFloat(controlFloat(6u)));`));for(let[e,t]of n.entries())z.push(L(`anchor-low-${e}`,t.rowCount,[F(`offsets`,t.weights.offsets),F(`high`,j[e]),F(`low`,M[e]),F(`factors`,N[e]),F(`candidates`,T,`read_write`)],`let row=index+getChunkParameter(36u);var minimum=3.402823466e38;var found=false;
if(getStatisticsControl(5u)!=0u){for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){if(factors[factorsOffset+slot]!=0u&&high[highOffset+slot]==controlFloat(3u)){minimum=min(minimum,low[lowOffset+slot]);found=true;}}}
candidates[candidatesOffset+row]=select(-3.402823466e38,minimum,found);`,[t.rowStart]));z.push(...R(`anchor-low`,T,y(4,`float32`),`max`),o(e,{id:`${h}-clear-incoming`,operation:`GPUGlobalSpatialStatistics`,view:k,type:`f32`,value:`0.0`}));for(let[e,r]of n.entries())z.push(L(`moments-${e}`,r.rowCount,[F(`offsets`,r.weights.offsets),F(`high`,j[e]),F(`low`,M[e]),F(`factors`,N[e]),F(`delta`,P[e],`read_write`),F(`outTerms`,ne,`read_write`),F(`s1Terms`,D,`read_write`)],`let row=index+getChunkParameter(36u);var sum=0.0;var squares=0.0;
for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){var value=0.0;let factor=factors[factorsOffset+slot];if(getStatisticsControl(5u)!=0u&&factor!=0u){value=getScaledQuotient(pairDelta(high[highOffset+slot],low[lowOffset+slot]),controlFloat(2u),1.0,0);}let weighted=f32(factor)*value;delta[deltaOffset+slot]=weighted;sum+=weighted;squares+=2.0*f32(factor)*value*value;}
outTerms[outTermsOffset+row]=sum;s1Terms[s1TermsOffset+row]=squares;`,[r.rowStart])),z.push(L(`quadratic-${e}`,r.rowCount,[F(`offsets`,r.weights.offsets),F(`neighbors`,r.weights.neighbors),F(`delta`,P[e]),F(`values`,t.values),F(`quadTerms`,re,`read_write`)],`let row=index+getChunkParameter(36u);var sum=0.0;
if(getStatisticsControl(5u)!=0u){for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){let weighted=delta[deltaOffset+slot];if(weighted==0.0){continue;}let neighbor=neighbors[neighborsOffset+slot];let difference=getRoundedDifference(values[valuesOffset+row]*controlFloat(1u),values[valuesOffset+neighbor]*controlFloat(1u),getStatisticsControl(8u));let normalized=getScaledQuotient(difference,sqrt(controlFloat(6u)/f32(getStatisticsControl(0u))),1.0,0);sum+=weighted*normalized*normalized;}}
quadTerms[quadTermsOffset+row]=sum;`,[r.rowStart])),z.push(L(`observed-${e}`,r.rowCount,[F(`offsets`,r.weights.offsets),F(`neighbors`,r.weights.neighbors),F(`high`,j[e]),F(`low`,M[e]),F(`factors`,N[e]),F(`values`,t.values),F(`observedTerms`,ie,`read_write`)],`let row=index+getChunkParameter(36u);var sum=0.0;
if(getStatisticsControl(5u)!=0u){for(var slot=offsets[offsetsOffset+index];slot<offsets[offsetsOffset+index+1u];slot++){let factor=factors[factorsOffset+slot];if(factor==0u){continue;}let neighbor=neighbors[neighborsOffset+slot];let difference=getRoundedDifference(values[valuesOffset+row]*controlFloat(1u),values[valuesOffset+neighbor]*controlFloat(1u),getStatisticsControl(8u));let normalized=getScaledQuotient(difference,sqrt(controlFloat(6u)/f32(getStatisticsControl(0u))),1.0,0);let weight=getScaledQuotient(high[highOffset+slot],controlFloat(2u),1.0,0)+getScaledQuotient(low[lowOffset+slot],controlFloat(2u),1.0,0);sum+=f32(factor)*weight*normalized*normalized;}}
observedTerms[observedTermsOffset+row]=sum;`,[r.rowStart])),z.push(L(`incoming-${e}`,i,[F(`offsets`,r.weights.offsets),F(`neighbors`,r.weights.neighbors),F(`delta`,P[e]),F(`validRows`,C),F(`scales`,b),F(`incoming`,k,`read_write`)],`if(getStatisticsControl(5u)==0u||scales[scalesOffset+index]==0.0){return;}let targetStart=getChunkParameter(36u);let targetEnd=targetStart+getChunkParameter(37u);let n=getStatisticsControl(0u);var low=0u;var high=n;
while(low<high){let middle=low+(high-low)/2u;if(validRows[validRowsOffset+middle]<targetStart){low=middle+1u;}else{high=middle;}}
var sum=0.0;for(var position=low;position<n;position++){let row=validRows[validRowsOffset+position];if(row>=targetEnd){break;}if(row==index){continue;}var begin=offsets[offsetsOffset+row-targetStart];let end=offsets[offsetsOffset+row-targetStart+1u];var finish=end;
while(begin<finish){let middle=begin+(finish-begin)/2u;if(neighbors[neighborsOffset+middle]<index){begin=middle+1u;}else{finish=middle;}}if(begin<end&&neighbors[neighborsOffset+begin]==index){sum+=delta[deltaOffset+begin];}}
incoming[incomingOffset+index]+=sum;`,[r.rowStart,r.rowCount]));z.push(L(`degrees`,i,[F(`outTerms`,ne),F(`incoming`,k),F(`s2Terms`,O,`read_write`)],`let degree=outTerms[outTermsOffset+index]+incoming[incomingOffset+index];s2Terms[s2TermsOffset+index]=degree*degree;`));for(let[t,n]of[ne,D,O,re,ie].entries())z.push(...R(`sum-${t}`,n,e.createDataView(A.buffer,{format:`float32`,byteOffset:t*4,length:1}),`sum`));return z.push(L(`finalize`,1,[F(`totals`,A),F(`results`,t.summary,`read_write`)],`if(getStatisticsControl(5u)==0u){return;}let n=f32(getStatisticsControl(0u));let d0=totals[totalsOffset];let r0=d0;let r1=totals[totalsOffset+1u];let r2=totals[totalsOffset+2u];let kappa=n*(controlFloat(7u)/controlFloat(6u))/controlFloat(6u);
let normal=((2.0*r1+r2)*(n-1.0)-4.0*r0*r0)/(2.0*(n+1.0));
let random=((n-1.0)*r1*(n*n-3.0*n+3.0-(n-1.0)*kappa)-0.25*(n-1.0)*r2*(n*n+3.0*n-6.0-(n*n-n+2.0)*kappa)+r0*r0*(n*n-3.0-(n-1.0)*(n-1.0)*kappa))/(n*(n-2.0)*(n-3.0));
let difference=(n-1.0)/(2.0*n)*totals[totalsOffset+3u]-d0;var zn=getQuietNaN(0u);var zr=getQuietNaN(0u);if(normal>0.0){zn=difference/sqrt(normal);}if(random>0.0){zr=difference/sqrt(random);}
let observed=(n-1.0)/(2.0*n)*totals[totalsOffset+4u];
${[`select(observed,1.0+difference,abs(difference)<0.5)`,`1.0`,`normal`,`zn`,`getPValue(zn)`,`random`,`zr`,`getPValue(zr)`].map((e,t)=>`results[resultsOffset+${16+t}u]=${e};`).join(`
`)}`,[],t.pValueDeclarations)),z}function se(e,t,n){let r=t.output.status?.invalidCount;return r?[a(e,{id:`${t.id??`global-spatial-statistics`}-invalid-count`,operation:`GPUGlobalSpatialStatistics`,invocationCount:1,bindings:[{name:`counters`,view:n,type:`u32`,access:`read`},{name:`invalidCount`,view:r,type:`u32`,access:`read_write`}],body:`invalidCount[invalidCountOffset] = ${t.statistics.includes(`getisOrdG`)?`counters[countersOffset + 1u]`:`0u`};`})]:[]}function ce(e,t){let n=t.id??`global-spatial-statistics`,i=t.weights.status,o=t.output.status,s=i?.overflow||i?.candidateOverflow||i?.complete?r(e,`${n}-weights-incomplete`,`uint32`,1):void 0;if(!s&&!o?.overflow&&!o?.candidateOverflow&&!o?.inputIncomplete)return{nodes:[]};let c=[];for(let[e,t,n]of[[`inputOverflow`,i?.overflow,`read`],[`inputCandidateOverflow`,i?.candidateOverflow,`read`],[`inputComplete`,i?.complete,`read`],[`incomplete`,s,`read_write`],[`overflow`,o?.overflow,`read_write`],[`candidateOverflow`,o?.candidateOverflow,`read_write`],[`inputIncomplete`,o?.inputIncomplete,`read_write`]])t&&c.push({name:e,view:t,type:`u32`,access:n});return{incomplete:s,nodes:[a(e,{id:`${n}-weights-status`,operation:`GPUGlobalSpatialStatistics`,invocationCount:1,bindings:c,body:`let finalLoss = ${i?.overflow?`u32(inputOverflow[inputOverflowOffset] != 0u)`:`0u`};
  let candidateLoss = ${i?.candidateOverflow?`u32(inputCandidateOverflow[inputCandidateOverflowOffset] != 0u)`:`0u`};
  ${i?.complete?`let certificateLoss = u32(inputComplete[inputCompleteOffset] == 0u);`:``}
  ${s?`incomplete[incompleteOffset] = finalLoss | candidateLoss${i?.complete?` | certificateLoss`:``};`:``}
  ${o?.overflow?`overflow[overflowOffset] = finalLoss;`:``}
  ${o?.candidateOverflow?`candidateOverflow[candidateOverflowOffset] = candidateLoss;`:``}
  ${o?.inputIncomplete?`inputIncomplete[inputIncompleteOffset] = ${i?.complete?`certificateLoss`:`0u`};`:``}`})]}}var le=4096,B=4294963199,V=2147483647,ue=54,de=`${p}
${u}
fn addCompensated(pair: vec2<f32>, term: f32) -> vec2<f32> {
  let next = pair.x + term;
  return vec2<f32>(next, pair.y + getAdditionRoundingError(pair.x, term, next));
}
fn readControlFloat(word: u32) -> f32 { return bitcast<f32>(getStatisticsControl(word)); }
var<private> ROW_START: u32;
var<private> ROW_COUNT: u32;
var<private> CAPACITY: u32;
fn activeWeight(weight: f32) -> bool { return weight > 0.0 && isFiniteFloat(weight); }
`;function fe(e,t,n,i,a){let c=t.id??`global-spatial-statistics`,u=v(t.weights),d=u.reduce((e,t)=>e+t.weights.neighbors.length,0),f=!u[0].isWhole&&(t.symmetryStrategy===`transpose`||t.symmetryStrategy!==`pairwise`&&d*4<=e.device.limits.maxStorageBufferBindingSize),p=u.reduce((e,t)=>e+t.rowCount,0),h=Math.max(...u.map(e=>e.weights.neighbors.length)),g=Math.ceil(p/le);ne(e,c,t,{"row scratch":p*4,"column offsets":(p+1)*4,"transpose scratch":(f?d:h)*4,"tile partials":g*8*2*4,"totals and control":256});let _=ce(e,t),y=[..._.nodes],b=(t,n,i=p)=>r(e,`${c}-${t}`,n,i),x=O(e,`${c}-values`,t.values),S=t.secondValues?O(e,`${c}-second-values`,t.secondValues):void 0;y.push(...x.nodes,...S?.nodes??[]);let C=x.view,w=S?.view,T=b(`base-states`,`uint32`),D=b(`analysis-states`,`uint32`),k=b(`centered-x`,`float32`),A=b(`centered-y`,`float32`),j=b(`row-scale`,`float32`),M=b(`temporary`,`float32`),N=b(`incoming-weight`,`float32`),P=b(`incoming-weight-error`,`float32`),F=b(`incoming-degree`,`uint32`),I=b(`incoming-lag`,`float32`),L=b(`incoming-lag-error`,`float32`),R=b(`tile-partials`,`float32`,g*8*2),z=b(`compensated-totals`,`float32`,ue),B=r(e,`${c}-control`,`uint32`,64,s.STORAGE|s.UNIFORM),V=(e,t,n=`read`,r=t.format===`uint32`?`u32`:`f32`)=>({name:e,view:t,access:n,type:r}),fe=(t,n,r)=>y.push(o(e,{id:`${c}-clear-${t}`,operation:`GPUGlobalSpatialStatistics`,view:n,type:r,value:r===`f32`?`0.0`:`0u`}));fe(`control`,B,`u32`),fe(`totals`,z,`f32`);for(let[e,t]of Object.entries({incomingWeight:N,incomingWeightError:P,incomingLag:I,incomingLagError:L}))fe(e,t,`f32`);fe(`incoming-degree`,F,`u32`);let H=(t,n,r,i,a=``,o=[],s=!0)=>{let l=r.find(e=>e.view===B&&e.access===`read_write`),u=l?`fn getStatisticsControl(word: u32) -> u32 { return ${l.type===`atomic<u32>`?`atomicLoad(&counters[countersOffset + word])`:`counters[countersOffset + word]`}; }`:``;y.push(m(e,{id:`${c}-${t}`,operation:`GPUGlobalSpatialStatistics`,variant:t.replace(/-\d+/g,``),invocationCount:n,bindings:r,control:l?void 0:B,parameterValues:o,declarations:`${u}\n${de}\n${a}`,body:`${s?`if (index >= INVOCATION_COUNT) { return; }`:``}
ROW_START = getChunkParameter(36u); ROW_COUNT = getChunkParameter(37u);
${r.some(e=>e.name===`neighbors`)?`CAPACITY = arrayLength(&neighbors) - neighborsOffset;`:``}
{ ${i} }`}))},U=e=>{let t=u[e].weights;return[V(`offsets`,t.offsets),V(`neighbors`,t.neighbors),V(`weights`,t.weights)]},W=(e,t=`rowScale[rowScaleOffset + neighbor] != 0.0`)=>`
for (var slot = min(offsets[offsetsOffset + index - ROW_START], CAPACITY); slot < min(offsets[offsetsOffset + index - ROW_START + 1u], CAPACITY); slot++) {
 let neighbor = neighbors[neighborsOffset + slot]; let weight = weights[weightsOffset + slot];
 if (neighbor >= ${p}u || neighbor == index || !activeWeight(weight)) { continue; }
 if (!(${t})) { continue; }
 ${e}
}`,G=(e,t,n,r,i=``)=>{let a=u[t];H(`${e}-${t}`,a.rowCount,n,`let index = index + ROW_START;\n${r}`,i,[a.rowStart,a.rowCount])},pe=(e,t,n,r)=>{let i=u[t],a=e===`islands`?[0,1,9,10,24,25,26,27]:[2,3,4],o=r(e=>`&groupCounts[${e}u]`);H(`${e}-${t}`,i.rowCount,n,`
if (localInvocationIndex < 28u) { atomicStore(&groupCounts[localInvocationIndex], select(0u, 0xffffffffu, localInvocationIndex == 24u || localInvocationIndex == 26u)); }
workgroupBarrier();
if (index < INVOCATION_COUNT) { let index = index + ROW_START; ${o} }
workgroupBarrier();
if (localInvocationIndex == 0u) {
 ${a.map(e=>`atomic${e===24||e===26?`Min`:e===25||e===27?`Max`:`Add`}(&counters[countersOffset + ${e}u], atomicLoad(&groupCounts[${e}u]));`).join(`
 `)}
}`,`var<workgroup> groupCounts: array<atomic<u32>, 28>;`,[i.rowStart,i.rowCount],!1)},K=(e,t,n,r,i,a,o=``,s=[])=>{let c=Math.ceil(n/le);H(`${e}-tiles`,c*256,[...i,V(`partials`,R,`read_write`)],`
let tileIndex = index / 256u;
var sums: array<vec2<f32>, ${r.length}>;
for (var step = 0u; step < 16u; step++) {
 let index = ROW_START + tileIndex * 4096u + localInvocationIndex + step * 256u;
 if (index < ROW_START + ROW_COUNT) {
  var contribution: array<f32, ${r.length}>;
  ${a}
  for (var field = 0u; field < ${r.length}u; field++) { sums[field] = addCompensated(sums[field], contribution[field]); }
 }
}
for (var field = 0u; field < ${r.length}u; field++) {
 reductionPairs[localInvocationIndex] = sums[field]; workgroupBarrier();
 for (var stride = 128u; stride > 0u; stride /= 2u) {
  if (localInvocationIndex < stride) {
   var pair = addCompensated(reductionPairs[localInvocationIndex], reductionPairs[localInvocationIndex + stride].x);
   pair = addCompensated(pair, reductionPairs[localInvocationIndex + stride].y);
   reductionPairs[localInvocationIndex] = pair;
  }
  workgroupBarrier();
 }
 if (localInvocationIndex == 0u) {
  let destination = partialsOffset + (field * getChunkParameter(38u) + tileIndex) * 2u;
  partials[destination] = reductionPairs[0].x; partials[destination + 1u] = reductionPairs[0].y;
 }
 workgroupBarrier();
}`,`var<workgroup> reductionPairs: array<vec2<f32>, 256>;\n${o}`,[t,n,c,...s],!1),H(`${e}-merge`,r.length,[V(`partials`,R),V(`totals`,z,`read_write`)],`
let columns = array<u32, ${r.length}>(${r.map(e=>`${e}u`).join(`, `)});
let destination = totalsOffset + columns[index] * 2u;
var pair = vec2<f32>(totals[destination], totals[destination + 1u]);
for (var tileIndex = 0u; tileIndex < getChunkParameter(38u); tileIndex++) {
 let source = partialsOffset + (index * getChunkParameter(38u) + tileIndex) * 2u;
 pair = addCompensated(pair, partials[source]); pair = addCompensated(pair, partials[source + 1u]);
}
totals[destination] = pair.x; totals[destination + 1u] = pair.y;`,``,[0,0,c])};H(`extrema-initialize`,1,[V(`counters`,B,`read_write`)],`counters[countersOffset + 24u] = 0xffffffffu; counters[countersOffset + 26u] = 0xffffffffu;`),H(`include`,p,[V(`values`,C),...w?[V(`secondValues`,w)]:[],...t.mask?[V(`mask`,t.mask)]:[],V(`baseStates`,T,`read_write`)],`baseStates[baseStatesOffset + index] = u32(isFiniteFloat(values[valuesOffset + index]) ${w?`&& isFiniteFloat(secondValues[secondValuesOffset + index])`:``} ${t.mask?`&& mask[maskOffset + index] != 0u`:``});`);for(let[e]of u.entries())pe(`islands`,e,[...U(e),V(`baseStates`,T),V(`values`,C),...w?[V(`secondValues`,w)]:[],V(`analysisStates`,D,`read_write`),V(`counters`,B,`read_write`,`atomic<u32>`)],e=>`
let includedBase = baseStates[baseStatesOffset + index] != 0u; var hasNeighbor = false;
if (includedBase) { ${W(`hasNeighbor = true;`,`baseStates[baseStatesOffset + neighbor] != 0u`)} }
let island = includedBase && !hasNeighbor;
let included = includedBase && ${t.islands===`keep`?`true`:`!island`};
analysisStates[analysisStatesOffset + index] = u32(included);
if (island) { atomicAdd(${e(9)}, 1u); }
if (included) {
 atomicAdd(${e(0)}, 1u);
 let value = values[valuesOffset + index];
 let valueBits = bitcast<u32>(value); let ordered = select(valueBits ^ 0x80000000u, ~valueBits, (valueBits & 0x80000000u) != 0u);
 atomicMin(${e(24)}, ordered); atomicMax(${e(25)}, ordered);
 ${w?`let secondBits = bitcast<u32>(secondValues[secondValuesOffset + index]); let secondOrdered = select(secondBits ^ 0x80000000u, ~secondBits, (secondBits & 0x80000000u) != 0u); atomicMin(${e(26)}, secondOrdered); atomicMax(${e(27)}, secondOrdered);`:``}
 if (value < 0.0) { atomicAdd(${e(1)}, 1u); }
 if (value != 0.0) { atomicAdd(${e(10)}, 1u); }
}`);for(let[t,n]of[C,w??C].entries()){H(`magnitude-${t}`,p,[V(`values`,n),V(`analysisStates`,D),V(`temporary`,M,`read_write`)],`temporary[temporaryOffset + index] = select(0.0, abs(values[valuesOffset + index]), analysisStates[analysisStatesOffset + index] != 0u);`);let r=e.createDataView(B.buffer,{format:`float32`,byteOffset:(17+t)*4,length:1});y.push(...new l({id:`${c}-maximum-${t}`,input:M,output:r,operation:`max`}).getCommandNodes(e))}H(`scales`,1,[V(`counters`,B,`read_write`)],`for (var variable = 0u; variable < 2u; variable++) {
 let magnitude = bitcast<f32>(counters[countersOffset + 17u + variable]);
 let exponent = select(0, clamp(i32((bitcast<u32>(magnitude) >> 23u) & 255u) - 126, -126, 126), magnitude > 0.0);
 counters[countersOffset + 5u + variable * 2u] = u32(127 - exponent) << 23u;
 counters[countersOffset + 6u + variable * 2u] = u32(127 + exponent) << 23u;
}`),K(`means`,0,p,[1,2],[V(`values`,C),...w?[V(`secondValues`,w)]:[],V(`analysisStates`,D)],`if (analysisStates[analysisStatesOffset + index] != 0u) { contribution[0] = values[valuesOffset + index] * readControlFloat(5u); contribution[1] = ${w?`secondValues[secondValuesOffset + index] * readControlFloat(7u)`:`0.0`}; }`);let q=`fn readTotal(column: u32) -> f32 { return totals[totalsOffset + column * 2u] + totals[totalsOffset + column * 2u + 1u]; }
fn readMean(column: u32, count: u32) -> f32 {
 let high = totals[totalsOffset + column * 2u]; let low = totals[totalsOffset + column * 2u + 1u];
 let quotient = divideBySpatialCount(high, count);
 if (count <= 16777216u) { return quotient + (fma(-quotient, f32(count), high) + low) / f32(count); }
 return quotient + divideBySpatialCount(low, count);
}`;H(`mean-control`,1,[V(`totals`,z),V(`counters`,B,`read_write`)],`let count = counters[countersOffset]; counters[countersOffset + 13u] = bitcast<u32>(readMean(1u, count)); counters[countersOffset + 15u] = bitcast<u32>(readMean(2u, count));`,q),H(`deviate`,p,[V(`values`,C),...w?[V(`secondValues`,w)]:[],V(`analysisStates`,D),V(`centeredX`,k,`read_write`),V(`centeredY`,A,`read_write`)],`let included = analysisStates[analysisStatesOffset + index] != 0u;
centeredX[centeredXOffset + index] = select(getQuietNaN(index), values[valuesOffset + index] * readControlFloat(5u) - readControlFloat(13u), included);
centeredY[centeredYOffset + index] = select(getQuietNaN(index), ${w?`secondValues[secondValuesOffset + index] * readControlFloat(7u) - readControlFloat(15u)`:`0.0`}, included);`),K(`mean-correction`,0,p,[25,26],[V(`centeredX`,k),V(`centeredY`,A)],`let x = centeredX[centeredXOffset + index]; if (isFiniteFloat(x)) { contribution[0] = x; contribution[1] = centeredY[centeredYOffset + index]; }`),H(`correction-control`,1,[V(`totals`,z),V(`counters`,B,`read_write`)],`let count = counters[countersOffset]; counters[countersOffset + 14u] = bitcast<u32>(readMean(25u, count)); counters[countersOffset + 16u] = bitcast<u32>(readMean(26u, count));`,q),H(`center`,p,[V(`centeredX`,k,`read_write`),V(`centeredY`,A,`read_write`)],`centeredX[centeredXOffset + index] = select(centeredX[centeredXOffset + index] - readControlFloat(14u), 0.0, getStatisticsControl(24u) == getStatisticsControl(25u) && isFiniteFloat(centeredX[centeredXOffset + index])); centeredY[centeredYOffset + index] = select(centeredY[centeredYOffset + index] - readControlFloat(16u), 0.0, getStatisticsControl(26u) == getStatisticsControl(27u) && isFiniteFloat(centeredY[centeredYOffset + index]));`),K(`moments`,0,p,[3,4,5,6],[V(`centeredX`,k),V(`centeredY`,A)],`let x = centeredX[centeredXOffset + index]; if (isFiniteFloat(x)) { let square = x * x; let y = centeredY[centeredYOffset + index]; contribution[0] = square; contribution[1] = square * x; contribution[2] = square * square; contribution[3] = y * y; }`);for(let[e]of u.entries())G(`row-scale`,e,[...U(e),V(`analysisStates`,D),V(`rowScale`,j,`read_write`)],`var scale = 0.0; if (analysisStates[analysisStatesOffset + index] != 0u) {
 var sum = vec2<f32>(0.0); ${W(`sum = addCompensated(sum, weight);`,`analysisStates[analysisStatesOffset + neighbor] != 0u`)}
 scale = ${ee(t.weights)?`select(-1.0, 1.0 / (sum.x + sum.y), sum.x + sum.y > 0.0)`:`1.0`};
} rowScale[rowScaleOffset + index] = scale;`);let J=f?{offsets:b(`symmetry-offsets`,`uint32`,p+1),neighbors:b(`symmetry-neighbors`,`uint32`,d),weights:b(`symmetry-weights`,`float32`,d)}:void 0;J&&y.push(...new re({id:`${c}-symmetry-transpose`,weights:t.weights,output:J}).getCommandNodes(e));let me=J?[{rowStart:0,rowCount:p,weights:J}]:u;for(let[t,n]of u.entries()){K(`pairs-${t}`,n.rowStart,n.rowCount,[8,10,11,12,13,14],[...U(t),V(`centeredX`,k),V(`centeredY`,A),V(`values`,C),V(`rowScale`,j)],`
if (rowScale[rowScaleOffset + index] != 0.0) {
 let x = centeredX[centeredXOffset + index]; let scale = max(0.0, rowScale[rowScaleOffset + index]);
 var sums: array<vec2<f32>, 5>; var degree = 0u;
 ${W(`let scaled = weight * scale; let neighborX = centeredX[centeredXOffset + neighbor]; let difference = x - neighborX;
 sums[0] = addCompensated(sums[0], scaled);
 sums[1] = addCompensated(sums[1], scaled * x * neighborX);
 sums[2] = addCompensated(sums[2], scaled * difference * difference);
 sums[3] = addCompensated(sums[3], scaled * (values[valuesOffset + index] * readControlFloat(5u)) * (values[valuesOffset + neighbor] * readControlFloat(5u)));
 sums[4] = addCompensated(sums[4], scaled * x * centeredY[centeredYOffset + neighbor]); degree++;`)}
 for (var field = 0u; field < 5u; field++) { contribution[field] = sums[field].x + sums[field].y; }
 contribution[5] = f32(degree);
}`),pe(`joins`,t,[...U(t),V(`values`,C),V(`rowScale`,j),V(`counters`,B,`read_write`,`atomic<u32>`)],e=>`var blackBlack = 0u; var blackWhite = 0u; var whiteWhite = 0u;
if (rowScale[rowScaleOffset + index] != 0.0) { let black = values[valuesOffset + index] != 0.0;
 ${W(`let neighborBlack = values[valuesOffset + neighbor] != 0.0; if (black && neighborBlack) { blackBlack++; } else if (black != neighborBlack) { blackWhite++; } else { whiteWhite++; }`)}
} atomicAdd(${e(2)}, blackBlack); atomicAdd(${e(3)}, blackWhite); atomicAdd(${e(4)}, whiteWhite);`);for(let[e,r]of me.entries())K(`symmetry-${t}-${e}`,n.rowStart,n.rowCount,[9,15],[...U(t),V(`targetOffsets`,r.weights.offsets),V(`targetNeighbors`,r.weights.neighbors),V(`targetWeights`,r.weights.weights),V(`rowScale`,j)],`
if (rowScale[rowScaleOffset + index] != 0.0) {
 var symmetry = vec2<f32>(0.0); var binarySymmetry = 0u;
 ${W(`if (neighbor >= getChunkParameter(39u) && neighbor - getChunkParameter(39u) < getChunkParameter(40u)) {
  let targetRow = select(neighbor - getChunkParameter(39u), index, getChunkParameter(41u) != 0u); let targetColumn = select(index, neighbor, getChunkParameter(41u) != 0u); let targetCapacity = arrayLength(&targetNeighbors) - targetNeighborsOffset;
  var low = min(targetOffsets[targetOffsetsOffset + targetRow], targetCapacity); let end = min(targetOffsets[targetOffsetsOffset + targetRow + 1u], targetCapacity); var high = end;
  while (low < high) { let middle = low + (high - low) / 2u; if (targetNeighbors[targetNeighborsOffset + middle] < targetColumn) { low = middle + 1u; } else { high = middle; } }
  var reverse = -1.0; if (low < end && targetNeighbors[targetNeighborsOffset + low] == targetColumn) { let value = targetWeights[targetWeightsOffset + low]; if (activeWeight(value)) { reverse = value * max(0.0, rowScale[rowScaleOffset + neighbor]); } }
  let scaled = weight * max(0.0, rowScale[rowScaleOffset + index]);
  symmetry = addCompensated(symmetry, select(scaled * scaled, 0.5 * (scaled + reverse) * (scaled + reverse), reverse >= 0.0)); binarySymmetry += select(1u, 2u, reverse > 0.0);
 }`)}
 contribution[0] = symmetry.x + symmetry.y; contribution[1] = f32(binarySymmetry);
}`,``,[r.rowStart,r.rowCount,Number(f)]);let r=n.weights.neighbors.length;if(r===0)continue;let i=b(`slot-rows-${t}`,`uint32`,r),a=b(`keys-${t}`,`uint32`,r),o=b(`slot-identifiers-${t}`,`uint32`,r),s=b(`column-offsets-${t}`,`uint32`,p+1);G(`slot-rows`,t,[...U(t).slice(0,2),V(`rowScale`,j),V(`slotRows`,i,`read_write`)],`let source = select(${p}u, index, rowScale[rowScaleOffset + index] != 0.0);
for (var slot = min(offsets[offsetsOffset + index - ROW_START], CAPACITY); slot < min(offsets[offsetsOffset + index - ROW_START + 1u], CAPACITY); slot++) { slotRows[slotRowsOffset + slot] = source; }`),H(`transpose-keys-${t}`,r,[...U(t),V(`rowScale`,j),V(`slotRows`,i),V(`keys`,a,`read_write`),V(`slotIdentifiers`,o,`read_write`)],`let used = index < min(offsets[offsetsOffset + ROW_COUNT], CAPACITY); var source = ${p}u; if (used) { source = slotRows[slotRowsOffset + index]; } let neighbor = neighbors[neighborsOffset + index]; var key = ${p}u;
if (source < ${p}u && neighbor < ${p}u && neighbor != source && activeWeight(weights[weightsOffset + index])) { if (rowScale[rowScaleOffset + neighbor] != 0.0) { key = neighbor; } }
keys[keysOffset + index] = key; slotIdentifiers[slotIdentifiersOffset + index] = index;`,``,[n.rowStart,n.rowCount]);let l=b(`sorted-keys-${t}`,`uint32`,r),u=b(`sorted-slots-${t}`,`uint32`,r);y.push(...new E({id:`${c}-transpose-${t}-sort`,keys:a,values:o,outputKeys:l,outputValues:u,keyBits:ie(p)}).getCommandNodes(e)),H(`column-offsets-${t}`,p+1,[V(`sortedKeys`,l),V(`columnOffsets`,s,`read_write`)],`var low = 0u; var high = arrayLength(&sortedKeys) - sortedKeysOffset;
while (low < high) { let middle = low + (high - low) / 2u; if (sortedKeys[sortedKeysOffset + middle] < index) { low = middle + 1u; } else { high = middle; } }
columnOffsets[columnOffsetsOffset + index] = low;`);let d=[V(`columnOffsets`,s),V(`sortedSlots`,u),V(`slotRows`,i),V(`weights`,n.weights.weights),V(`rowScale`,j)],m=e=>`for (var position = columnOffsets[columnOffsetsOffset + index]; position < columnOffsets[columnOffsetsOffset + index + 1u]; position++) { let slot = sortedSlots[sortedSlotsOffset + position]; let source = slotRows[slotRowsOffset + slot]; let weight = weights[weightsOffset + slot] * max(0.0, rowScale[rowScaleOffset + source]); ${e} }`;H(`incoming-weight-${t}`,p,[...d,V(`incomingWeight`,N,`read_write`),V(`incomingWeightError`,P,`read_write`),V(`incomingDegree`,F,`read_write`)],`var pair = vec2<f32>(incomingWeight[incomingWeightOffset + index], incomingWeightError[incomingWeightErrorOffset + index]); var degree = incomingDegree[incomingDegreeOffset + index]; ${m(`pair = addCompensated(pair, weight); degree++;`)} incomingWeight[incomingWeightOffset + index] = pair.x; incomingWeightError[incomingWeightErrorOffset + index] = pair.y; incomingDegree[incomingDegreeOffset + index] = degree;`),H(`incoming-lag-${t}`,p,[...d,V(`centeredX`,k),V(`incomingLag`,I,`read_write`),V(`incomingLagError`,L,`read_write`)],`var pair = vec2<f32>(incomingLag[incomingLagOffset + index], incomingLagError[incomingLagErrorOffset + index]); ${m(`pair = addCompensated(pair, weight * centeredX[centeredXOffset + source]);`)} incomingLag[incomingLagOffset + index] = pair.x; incomingLagError[incomingLagErrorOffset + index] = pair.y;`)}H(`incoming-round`,p,[V(`incomingWeight`,N,`read_write`),V(`incomingWeightError`,P),V(`incomingLag`,I,`read_write`),V(`incomingLagError`,L)],`incomingWeight[incomingWeightOffset + index] += incomingWeightError[incomingWeightErrorOffset + index]; incomingLag[incomingLagOffset + index] += incomingLagError[incomingLagErrorOffset + index];`);for(let e of[!1,!0]){for(let[t,n]of u.entries())K(`${e?`degree-deviations`:`degrees`}-${t}`,n.rowStart,n.rowCount,e?[22,23,24]:[16,17,18,20,21],[...U(t),V(`rowScale`,j),V(`incomingWeight`,N),V(`incomingDegree`,F),V(`incomingLag`,I)],`if (rowScale[rowScaleOffset + index] != 0.0) {
 var outgoing = vec2<f32>(0.0); var degree = 0u; ${W(`outgoing = addCompensated(outgoing, weight * max(0.0, rowScale[rowScaleOffset + index])); degree++;`)}
 let weightedDegree = outgoing.x + outgoing.y + incomingWeight[incomingWeightOffset + index]; let binaryDegree = f32(degree + incomingDegree[incomingDegreeOffset + index]); let lag = incomingLag[incomingLagOffset + index];
 ${e?`let deviation = weightedDegree - readControlFloat(19u); let binaryDeviation = binaryDegree - readControlFloat(20u); let lagDeviation = lag - readControlFloat(21u); contribution[0] = deviation * deviation; contribution[1] = binaryDeviation * binaryDeviation; contribution[2] = lagDeviation * lagDeviation;`:`contribution[0] = weightedDegree; contribution[1] = binaryDegree; contribution[2] = lag; contribution[3] = weightedDegree * weightedDegree; contribution[4] = binaryDegree * binaryDegree;`}
}`);e||H(`degree-control`,1,[V(`totals`,z),V(`counters`,B,`read_write`)],`let count = counters[countersOffset]; for (var column = 0u; column < 3u; column++) { counters[countersOffset + 19u + column] = bitcast<u32>(readMean(16u + column, count)); }`,q)}H(`publish`,1,[V(`totals`,z,`read_write`),V(`counters`,B)],`totals[totalsOffset + 7u * 2u] = f32(counters[countersOffset + 10u]); totals[totalsOffset + 19u * 2u] = f32(counters[countersOffset + 9u]);`);let Y=t.output.counts;return Y&&H(`exact-counts`,1,[V(`counters`,B),V(`counts`,Y,`read_write`)],`counts[countsOffset] = counters[countersOffset]; counts[countsOffset + 1u] = counters[countersOffset + 9u]; counts[countsOffset + 2u] = counters[countersOffset + 10u];`),y.push(...se(e,t,B)),t.statistics.includes(`getisOrdG`)&&y.push(...te(e,{id:`${c}-g-pair-mass`,operation:`GPUGlobalSpatialStatistics`,rows:p,bindings:[V(`values`,C),V(`analysisStates`,D),V(`counters`,B)],value:`select(0.0, values[valuesOffset + index] * bitcast<f32>(counters[countersOffset + 5u]), analysisStates[analysisStatesOffset + index] != 0u)`,destination:V(`counters`,B,`read_write`),write:`counters[countersOffset + 28u] = bitcast<u32>(pairMass);`})),t.statistics.includes(`getisOrdG`)&&y.push(...ae(e,{id:`${c}-g-product-moments`,rows:p,bindings:[V(`values`,C),V(`analysisStates`,D),V(`counters`,B),V(`totals`,z)],value:`select(0.0, values[valuesOffset + index] * bitcast<f32>(counters[countersOffset + 5u]), analysisStates[analysisStatesOffset + index] != 0u && bitcast<f32>(counters[countersOffset + 28u]) < (totals[totalsOffset + 6u] + totals[totalsOffset + 7u]) * 0.001)`,destination:V(`counters`,B,`read_write`)})),H(`finalize-tiled`,1,[V(`totals`,z),V(`counters`,B),V(`results`,t.output.summary,`read_write`),...t.output.joinCounts?[V(`joinCounts`,t.output.joinCounts,`read_write`)]:[],..._.incomplete?[V(`overflow`,_.incomplete)]:[]],i,`${q}\n${n}`),t.statistics.includes(`geary`)&&y.push(...oe(e,{id:c,weights:t.weights,values:C,centered:k,centeredStride:1,rowScale:j,counters:B,summary:t.output.summary,pValueDeclarations:a})),y}var H={summary:0,moran:8,geary:16,getisOrdG:24,bivariateMoran:32,joinCount:40,length:52},U={count:0,s0:1,s1:2,s2:3,mean:4,variance:5,blackCount:6,islandCount:7},W={statistic:0,expected:1,varianceNormality:2,zNormality:3,pNormality:4,varianceRandomization:5,zRandomization:6,pRandomization:7},G=`GPUGlobalSpatialStatistics`,pe=256,K=[`moran`,`geary`,`getisOrdG`,`bivariateMoran`,`joinCount`],q={included:0,x:1,y:2,centeredSquare:3,centeredCube:4,centeredFourth:5,centeredSquareY:6,black:7,rowWeight:8,s1:9,moranCross:10,gearySum:11,gCross:12,bivariateCross:13,binaryOutDegree:14,binaryS1:15,degree:16,binaryDegree:17,columnLag:18,island:19,degreeSquare:20,binaryDegreeSquare:21,degreeDeviation:22,binaryDegreeDeviation:23,columnLagDeviation:24,deviationX:25,deviationY:26},J=27,me={first:0,count:3},Y={first:3,count:19},he={first:22,count:3},ge={first:25,count:2},_e={first:0,count:2},X={inverseX:5,x:6,inverseY:7,y:8},ve=32,ye=2**24;function be(e){let t=i(e,[`id`,`mode`,`symmetryStrategy`,`weights`,`values`,`secondValues`,`mask`,`statistics`,`islands`,`analyticAlternative`,`output`]),r=i(t.output,[`summary`,`joinCounts`,`counts`,`status`]),a=[`overflow`,`candidateOverflow`,`invalidCount`,`inputIncomplete`],{status:o}=r;if(o){let e=a;for(let r of S(o))e.includes(r)||n(t.id??`global-spatial-statistics`,Reflect.get(o,r)===void 0,`output.status.${String(r)} has no writer`)}return Object.freeze({...t,weights:x(t.weights),analyticAlternative:t.analyticAlternative,...t.statistics?{statistics:Object.freeze([...t.statistics])}:{},output:Object.freeze({...r,...o?{status:i(o,a)}:{}})})}var Z=class{id;props;islands;analyticAlternative;constructor(r){let i=be(r),a=i.id??`global-spatial-statistics`;this.id=a,this.props=i,t(a,[i.weights],!0),e(a,i.weights),this.islands=b(a,i.islands),this.analyticAlternative=Q(a,i.analyticAlternative);let o=h(a,i.weights);if(`chunks`in i.weights){R(`${a} weights.status`,i.weights.status??{});for(let[e,t]of i.weights.chunks.entries())n(a,!t.weights.status?.overflow&&!t.weights.status?.candidateOverflow,`weights.chunks[${e}].weights.status loss flags must be aggregated on the outer weights.status port`),n(a,!t.weights.status?.complete,`weights.chunks[${e}].weights.status.complete must be aggregated on the outer weights.status port`)}if(M(a,`weights.rowCount (GLOBAL_SPATIAL_STATISTICS_MAXIMUM_ROWS)`,o,1,B),i.mode!==void 0&&i.mode!==`tiled`&&i.mode!==`reference`)throw Error(`${a} mode must be tiled or reference`);i.mode===`reference`&&M(a,`weights.rowCount (GLOBAL_SPATIAL_STATISTICS_REFERENCE_MAXIMUM_ROWS)`,o,1,ye-1),P(a,v(i.weights).length**2*(i.statistics.includes(`geary`)?11:8)+v(i.weights).length*(i.statistics.includes(`geary`)?230:220)+(i.statistics.includes(`geary`)?300:100));let s=v(i.weights).reduce((e,t)=>e+t.weights.neighbors.length,0);if(M(a,`weights.capacity (GLOBAL_SPATIAL_STATISTICS_MAXIMUM_SLOTS)`,s,0,V),D(i.values,`${a} values`)!==o)throw Error(`${a} values needs one row per weights row`);if(i.secondValues&&D(i.secondValues,`${a} secondValues`)!==o)throw Error(`${a} secondValues needs one row per weights row`);if(i.mask&&(N(i.mask,[`uint32`],`${a} mask`),i.mask.length!==o))throw Error(`${a} mask needs one row per weights row`);if(i.statistics.length===0)throw Error(`${a} statistics must name at least one statistic`);for(let e of i.statistics)if(!K.includes(e))throw Error(`${a} unknown statistic ${e}`);if(i.statistics.includes(`bivariateMoran`)&&!i.secondValues)throw Error(`${a} bivariateMoran requires secondValues`);let{output:c}=i;R(a,c.status??{});for(let[e,t]of Object.entries(c.status??{}))t&&(N(t,[`uint32`],`${a} output.status.${e}`),M(a,`output.status.${e} length`,t.length,1,1));if(N(c.summary,[`float32`],`${a} output.summary`),c.summary.length<H.length)throw Error(`${a} output.summary needs ${H.length} values`);if(c.joinCounts&&(N(c.joinCounts,[`uint32`],`${a} output.joinCounts`),c.joinCounts.length<3))throw Error(`${a} output.joinCounts needs 3 values`);c.counts&&(N(c.counts,[`uint32`],`${a} output.counts`),M(a,`output.counts.length`,c.counts.length,3)),k(a,{summary:c.summary,joinCounts:c.joinCounts,counts:c.counts,overflow:c.status?.overflow,invalidCount:c.status?.invalidCount,inputIncomplete:c.status?.inputIncomplete,candidateOverflow:c.status?.candidateOverflow},[[`summary`,`joinCounts`],[`overflow`,`candidateOverflow`,`inputIncomplete`]]),F(a,[c.summary,c.joinCounts,c.counts,...Object.values(c.status??{})],[...we(i.weights),i.weights.status?.overflow,i.weights.status?.candidateOverflow,i.weights.status?.complete,i.values,i.secondValues,i.mask])}getInferenceMetadata(){return{alternative:this.analyticAlternative,permutationCount:0,multipleTesting:`none`,testedRowsDefinition:`included rows with finite values${this.islands===`exclude`?`, islands excluded`:` (islands kept, as esda)`}; one test per statistic`}}getCommandNodes(e){let{id:t,props:n}=this,{weights:i,mask:a,output:s}=n;if(n.mode!==`reference`)return fe(e,n,`${Object.entries(q).map(([e,t])=>`const COLUMN_${xe(e)}: u32 = ${t}u;`).join(`
`)}
${Se}
${Ee(this.analyticAlternative)}
fn writeBlock(offset: u32, statisticBlock: array<f32, 8>, enabled: bool) {
 for (var field = 0u; field < 8u; field++) { results[resultsOffset + offset + field] = select(getQuietNaN(field), statisticBlock[field], enabled); }
}`,De(n,!!(i.status?.overflow||i.status?.candidateOverflow||i.status?.complete),{correctedMean:`readControlFloat(13u) + readControlFloat(14u)`,blackProportion:`divideSpatialCounts(counters[countersOffset + 10u], count)`,blackPredecessorCount:`f32(counters[countersOffset + 10u] - min(counters[countersOffset + 10u], 1u))`}),Ee(this.analyticAlternative));let c=v(i).reduce((e,t)=>e+t.rowCount,0),l=v(i).reduce((e,t)=>e+t.weights.neighbors.length,0);ne(e,t,n,{matrix:J*c*4,centered:c*8,magnitudes:c*8,"column parts":c*12,"transpose offsets":(c+1)*4,"transpose slots":l*4}),j(t,e,[...we(i),i.status?.overflow,i.status?.candidateOverflow,i.status?.complete,n.values,n.secondValues,a,s.summary,s.joinCounts,s.counts,...Object.values(s.status??{})]);let u=ce(e,n),d=O(e,`${t}-values`,n.values),f=n.secondValues?O(e,`${t}-second-values`,n.secondValues):void 0,m=d.view,h=f?.view,_=v(i),b=_[0].isWhole,x=_.reduce((e,t)=>e+t.rowCount,0),S=_.reduce((e,t)=>e+t.weights.neighbors.length,0),E=u.incomplete,D=ee(i),ie=this.islands===`keep`,k=Math.ceil(x/T),M=e=>`const ROWS: u32 = ${x}u;
const CAPACITY: u32 = ${e?e.weights.neighbors.length:S}u;${e&&!e.isWhole?`\nconst CHUNK_ROWS: u32 = ${e.rowCount}u;\nconst CHUNK_INDEX: u32 = ${e.chunkIndex}u;\n${e.constantsWGSL}`:``}
${Object.entries(q).map(([e,t])=>`const COLUMN_${xe(e)}: u32 = ${t}u;`).join(`
`)}
fn getMatrixIndex(column: u32, row: u32) -> u32 {
  return column * ROWS + row;
}
// total / count with one remainder correction. WGSL division may be 2.5 ulp off (Metal computes
// it through a reciprocal), so 24 / 12 can miss 2; the correction makes the quotient correctly
// rounded in practice, so constant values center to exactly 0 and their statistics are NaN, not
// the ratio of rounding residues.
fn getMeanQuotient(total: f32, count: f32) -> f32 {
  let quotient = total / count;
  return quotient + fma(-quotient, count, total) / count;
}
${p}`,N=M(),P=`isFiniteFloat(centered[centeredOffset + neighbor * 2u])`;A(e.device,t,`matrix`,J*x*4,`reduce the row count`);let F=r(e,`${t}-matrix`,`float32`,J*x),I=r(e,`${t}-centered`,`float32`,x*2),R=r(e,`${t}-totals-a`,`float32`,me.count),z=r(e,`${t}-totals-b`,`float32`,Y.count),le=r(e,`${t}-totals-c`,`float32`,he.count),B=r(e,`${t}-totals-d`,`float32`,ge.count),V=r(e,`${t}-magnitudes`,`float32`,_e.count*x),ue=r(e,`${t}-magnitude-totals`,`float32`,_e.count),de=r(e,`${t}-base-states`,`uint32`,x),H=r(e,`${t}-counters`,`uint32`,ve),U=r(e,`${t}-row-scale`,`float32`,x),W=b?void 0:r(e,`${t}-column-parts`,`float32`,x*3),K=[...h?[{name:`secondValues`,view:h,type:`f32`,access:`read`}]:[],...a?[{name:`mask`,view:a,type:`u32`,access:`read`}]:[]],ye=e=>e.isWhole?`ROWS`:`WEIGHTS_ROW_START + CHUNK_ROWS`,be=e=>e.isWhole?`index`:`(index - WEIGHTS_ROW_START)`,Z=(e,t,n)=>{let r=`isFiniteFloat(weight) && (${t})`;return e.isWhole?y(r,n):y(r,n,`index`,`WEIGHTS_ROW_START`)},Q=e=>[{name:`offsets`,view:e.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:e.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:e.weights.weights,type:`f32`,access:`read`}],Oe=_.map(n=>C(e,{id:`${t}-islands${n.idSuffix}`,operation:G,variant:`islands`,bindings:[...Q(n),{name:`baseStates`,view:de,type:`u32`,access:`read`},{name:`counters`,view:H,type:`atomic<u32>`,access:`read_write`},{name:`matrix`,view:F,type:`f32`,access:`read_write`},{name:`magnitudes`,view:V,type:`f32`,access:`read_write`}],invocationCount:n.rowCount,workgroupSize:pe,guardIndex:!1,declarations:`${M(n)}
var<workgroup> groupIncluded: atomic<u32>;
var<workgroup> groupNegative: atomic<u32>;`,body:g(n,`if (index < ${ye(n)}) {
  let base = baseStates[baseStatesOffset + index] != 0u;
  var hasNeighbor = false;
  if (base) {
    ${Z(n,`baseStates[baseStatesOffset + neighbor] != 0u`,`hasNeighbor = true;`)}
  }
  let island = base && !hasNeighbor;
  let included = base && ${ie?`true`:`!island`};
  if (included) {
    atomicAdd(&groupIncluded, 1u);
    if (matrix[matrixOffset + getMatrixIndex(COLUMN_X, index)] < 0.0) {
      atomicAdd(&groupNegative, 1u);
    }
  } else {
    // Missing rows and excluded islands leave the sums.
    matrix[matrixOffset + getMatrixIndex(COLUMN_X, index)] = 0.0;
    matrix[matrixOffset + getMatrixIndex(COLUMN_Y, index)] = 0.0;
    magnitudes[magnitudesOffset + index] = 0.0;
    magnitudes[magnitudesOffset + ROWS + index] = 0.0;
  }
  matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] = select(0.0, 1.0, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_ISLAND, index)] = select(0.0, 1.0, island);
  }
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    atomicAdd(&counters[countersOffset], atomicLoad(&groupIncluded));
    atomicAdd(&counters[countersOffset + 1u], atomicLoad(&groupNegative));
  }`)})),ke=D?_.map(n=>C(e,{id:`${t}-row-scale${n.idSuffix}`,operation:G,variant:`row-scale`,bindings:[...Q(n),{name:`centered`,view:I,type:`f32`,access:`read`},{name:`rowScale`,view:U,type:`f32`,access:`read_write`}],invocationCount:n.rowCount,declarations:M(n),body:g(n,`var sum = 0.0;
  if (isFiniteFloat(centered[centeredOffset + index * 2u])) {
    ${Z(n,P,`sum += weight;`)}
  }
  rowScale[rowScaleOffset + index] = select(0.0, 1.0 / sum, sum > 0.0);`)})):[],Ae=_.map(n=>{let i=n.weights.neighbors.length,a=r(e,`${t}-slot-rows${n.idSuffix}`,`uint32`,i),o=r(e,`${t}-transpose-keys${n.idSuffix}`,`uint32`,i),s=r(e,`${t}-slot-ids${n.idSuffix}`,`uint32`,i),c=r(e,`${t}-column-offsets${n.idSuffix}`,`uint32`,x+1),l=L(e,{id:`${t}-transpose${n.idSuffix}`,operation:G,slotKeys:o,slotIndices:s,columns:x,columnOffsets:c}),u=be(n),d=n.isWhole?`ROWS`:`CHUNK_ROWS`;return{nodes:[C(e,{id:`${t}-slot-rows${n.idSuffix}`,operation:G,variant:`slot-rows`,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`centered`,view:I,type:`f32`,access:`read`},{name:`slotRows`,view:a,type:`u32`,access:`read_write`}],invocationCount:n.rowCount,declarations:M(n),body:g(n,`let source = select(ROWS, index, isFiniteFloat(centered[centeredOffset + index * 2u]));
  let begin = min(offsets[offsetsOffset + ${u}], CAPACITY);
  let end = min(offsets[offsetsOffset + ${u} + 1u], CAPACITY);
  for (var slot = begin; slot < end; slot++) {
    slotRows[slotRowsOffset + slot] = source;
  }`)}),C(e,{id:`${t}-transpose-keys${n.idSuffix}`,operation:G,variant:`transpose-keys`,bindings:[...Q(n),{name:`slotRows`,view:a,type:`u32`,access:`read`},{name:`centered`,view:I,type:`f32`,access:`read`},{name:`transposeKeys`,view:o,type:`u32`,access:`read_write`},{name:`slotIds`,view:s,type:`u32`,access:`read_write`}],invocationCount:i,declarations:M(n),body:`let used = index < min(offsets[offsetsOffset + ${d}], CAPACITY);
  let source = select(ROWS, slotRows[slotRowsOffset + index], used);
  let neighbor = neighbors[neighborsOffset + index];
  var key = ROWS;
  if (source < ROWS && neighbor < ROWS && neighbor != source &&
      weights[weightsOffset + index] > 0.0 && isFiniteFloat(weights[weightsOffset + index]) &&
      isFiniteFloat(centered[centeredOffset + neighbor * 2u])) {
    key = neighbor;
  }
  transposeKeys[transposeKeysOffset + index] = key;
  slotIds[slotIdsOffset + index] = index;`}),...l.nodes],slotRows:a,columnOffsets:c,sortedSlots:l.sortedSlots}}),je=Ae.flatMap(e=>e.nodes),Me=e=>{let t=!e.isWhole;return g(e,`var blackBlack = 0u;
  var blackWhite = 0u;
  var whiteWhite = 0u;
  if (index < ${ye(e)}) {
  let centeredX = centered[centeredOffset + index * 2u];
  var rowWeight = 0.0;
  var s1 = 0.0;
  var lag = 0.0;
  var gearySum = 0.0;
  var rawLag = 0.0;
  var lagY = 0.0;
  var outDegree = 0u;
  var binaryS1 = 0u;
  let x = values[valuesOffset + index];
  // General G uses the raw values in scaled units; the black test uses them unscaled.
  let inverseScaleX = bitcast<f32>(atomicLoad(&counters[countersOffset + ${X.inverseX}u]));
  if (isFiniteFloat(centeredX)) {
    let black = x != 0.0;
    let scale = getRowScale(index);
    ${Z(e,P,`let neighborX = centered[centeredOffset + neighbor * 2u];
      let scaled = weight * scale;
      ${t?``:`let reverse = findWeight(neighbor, index);
      s1 += select(scaled * scaled, 0.5 * (scaled + reverse) * (scaled + reverse), reverse >= 0.0);
      binaryS1 += select(1u, 2u, reverse > 0.0);`}
      rowWeight += scaled;
      lag += scaled * neighborX;
      let difference = centeredX - neighborX;
      gearySum += scaled * difference * difference;
      rawLag += scaled * (values[valuesOffset + neighbor] * inverseScaleX);
      lagY += scaled * centered[centeredOffset + neighbor * 2u + 1u];
      outDegree++;
      let neighborBlack = values[valuesOffset + neighbor] != 0.0;
      if (black && neighborBlack) {
        blackBlack++;
      } else if (black != neighborBlack) {
        blackWhite++;
      } else {
        whiteWhite++;
      }`)}
  }
  let included = isFiniteFloat(centeredX);
  matrix[matrixOffset + getMatrixIndex(COLUMN_ROW_WEIGHT, index)] = rowWeight;
  ${t?``:`matrix[matrixOffset + getMatrixIndex(COLUMN_S1, index)] = s1;`}
  matrix[matrixOffset + getMatrixIndex(COLUMN_MORAN_CROSS, index)] = select(0.0, centeredX * lag, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_GEARY_SUM, index)] = gearySum;
  matrix[matrixOffset + getMatrixIndex(COLUMN_G_CROSS, index)] = select(0.0, (x * inverseScaleX) * rawLag, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BIVARIATE_CROSS, index)] = select(0.0, centeredX * lagY, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_OUT_DEGREE, index)] = f32(outDegree);
  ${t?``:`matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_S1, index)] = f32(binaryS1);`}
  }
  atomicAdd(&groupBlackBlack, blackBlack);
  atomicAdd(&groupBlackWhite, blackWhite);
  atomicAdd(&groupWhiteWhite, whiteWhite);
  workgroupBarrier();
  if (localInvocationIndex == 0u) {
    atomicAdd(&counters[countersOffset + 2u], atomicLoad(&groupBlackBlack));
    atomicAdd(&counters[countersOffset + 3u], atomicLoad(&groupBlackWhite));
    atomicAdd(&counters[countersOffset + 4u], atomicLoad(&groupWhiteWhite));
  }`)},Ne=D?[{name:`rowScale`,view:U,type:`f32`,access:`read`}]:[],Pe=[],Fe=!b&&(n.symmetryStrategy===`transpose`||n.symmetryStrategy!==`pairwise`&&S*4<=e.device.limits.maxStorageBufferBindingSize),$=Fe?{offsets:r(e,`${t}-symmetry-offsets`,`uint32`,x+1),neighbors:r(e,`${t}-symmetry-neighbors`,`uint32`,S),weights:r(e,`${t}-symmetry-weights`,`float32`,S)}:void 0;$&&!b&&Pe.push(...new re({id:`${t}-symmetry`,weights:i,output:$}).getCommandNodes(e));for(let n of _){let r=!n.isWhole;if(Pe.push(C(e,{id:`${t}-pairs${n.idSuffix}`,operation:G,variant:r?`pairs-chunk`:`pairs`,bindings:[...Q(n),{name:`values`,view:m,type:`f32`,access:`read`},...Ne,{name:`centered`,view:I,type:`f32`,access:`read`},{name:`matrix`,view:F,type:`f32`,access:`read_write`},{name:`counters`,view:H,type:`atomic<u32>`,access:`read_write`}],invocationCount:n.rowCount,workgroupSize:pe,guardIndex:!1,declarations:`${M(n)}
var<workgroup> groupBlackBlack: atomic<u32>;
var<workgroup> groupBlackWhite: atomic<u32>;
var<workgroup> groupWhiteWhite: atomic<u32>;
${Te(D)}
${r?``:`
fn getRowEnd(row: u32) -> u32 {
  return min(offsets[offsetsOffset + row + 1u], CAPACITY);
}

// Effective weight w'_row,column by binary search of the ascending neighbor IDs of row, or -1 when
// the slot is absent or not active (zero weight).
fn findWeight(row: u32, column: u32) -> f32 {
  var low = min(offsets[offsetsOffset + row], CAPACITY);
  let end = getRowEnd(row);
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (neighbors[neighborsOffset + middle] < column) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && neighbors[neighborsOffset + low] == column) {
    let weight = weights[weightsOffset + low];
    return select(-1.0, weight * getRowScale(row), weight > 0.0 && isFiniteFloat(weight));
  }
  return -1.0;
}`}`,body:Me(n)})),r){if(Fe&&$)Pe.push(C(e,{id:`${t}-reverse${n.idSuffix}-transpose`,operation:G,variant:`reverse-transpose`,bindings:[...Q(n),{name:`targetOffsets`,view:$.offsets,type:`u32`,access:`read`},{name:`targetNeighbors`,view:$.neighbors,type:`u32`,access:`read`},{name:`targetWeights`,view:$.weights,type:`f32`,access:`read`},...Ne,{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:n.rowCount,declarations:`${M(n)}
const TARGET_CAPACITY: u32 = ${$.neighbors.length}u;
${Te(D)}

// Effective reverse weight: the row of the transpose lists its source rows ascending. -1 when
// the slot is absent or not active (zero weight).
fn findReverseWeight(row: u32, column: u32) -> f32 {
  var low = min(targetOffsets[targetOffsetsOffset + row], TARGET_CAPACITY);
  let end = min(targetOffsets[targetOffsetsOffset + row + 1u], TARGET_CAPACITY);
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (targetNeighbors[targetNeighborsOffset + middle] < column) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && targetNeighbors[targetNeighborsOffset + low] == column) {
    let weight = targetWeights[targetWeightsOffset + low];
    return select(-1.0, weight * getRowScale(column), weight > 0.0 && isFiniteFloat(weight));
  }
  return -1.0;
}`,body:g(n,`var s1 = 0.0;
  var binaryS1 = 0u;
  if (matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] != 0.0) {
    let scale = getRowScale(index);
    ${Z(n,`matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, neighbor)] != 0.0`,`let scaled = weight * scale;
      let reverse = findReverseWeight(index, neighbor);
      s1 += select(scaled * scaled, 0.5 * (scaled + reverse) * (scaled + reverse), reverse >= 0.0);
      binaryS1 += select(1u, 2u, reverse > 0.0);`)}
  }
  matrix[matrixOffset + getMatrixIndex(COLUMN_S1, index)] = s1;
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_S1, index)] = f32(binaryS1);`)}));else for(let r of _)Pe.push(C(e,{id:`${t}-reverse${n.idSuffix}-target${r.chunkIndex}`,operation:G,variant:`reverse-chunk`,bindings:[...Q(n),{name:`targetOffsets`,view:r.weights.offsets,type:`u32`,access:`read`},{name:`targetNeighbors`,view:r.weights.neighbors,type:`u32`,access:`read`},{name:`targetWeights`,view:r.weights.weights,type:`f32`,access:`read`},...Ne,{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:n.rowCount,declarations:`${M(n)}
const TARGET_START: u32 = ${r.rowStart}u;
const TARGET_END: u32 = ${r.rowStart+r.rowCount}u;
const TARGET_CAPACITY: u32 = ${r.weights.neighbors.length}u;
const TARGET_INDEX: u32 = ${r.chunkIndex}u;
${Te(D)}

// Effective weight w'_row,column by binary search of the ascending neighbor IDs of a target chunk
// row, or -1 when the slot is absent or not active (zero weight).
fn findWeight(row: u32, column: u32) -> f32 {
  let local = row - TARGET_START;
  var low = min(targetOffsets[targetOffsetsOffset + local], TARGET_CAPACITY);
  let end = min(targetOffsets[targetOffsetsOffset + local + 1u], TARGET_CAPACITY);
  var high = end;
  while (low < high) {
    let middle = (low + high) / 2u;
    if (targetNeighbors[targetNeighborsOffset + middle] < column) {
      low = middle + 1u;
    } else {
      high = middle;
    }
  }
  if (low < end && targetNeighbors[targetNeighborsOffset + low] == column) {
    let weight = targetWeights[targetWeightsOffset + low];
    return select(-1.0, weight * getRowScale(row), weight > 0.0 && isFiniteFloat(weight));
  }
  return -1.0;
}`,body:g(n,`var s1 = 0.0;
  var binaryS1 = 0u;
  if (TARGET_INDEX > 0u) {
    s1 = matrix[matrixOffset + getMatrixIndex(COLUMN_S1, index)];
    binaryS1 = u32(matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_S1, index)]);
  }
  if (matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] != 0.0) {
    let scale = getRowScale(index);
    ${Z(n,`matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, neighbor)] != 0.0 && neighbor >= TARGET_START && neighbor < TARGET_END`,`let scaled = weight * scale;
      let reverse = findWeight(neighbor, index);
      s1 += select(scaled * scaled, 0.5 * (scaled + reverse) * (scaled + reverse), reverse >= 0.0);
      binaryS1 += select(1u, 2u, reverse > 0.0);`)}
  }
  matrix[matrixOffset + getMatrixIndex(COLUMN_S1, index)] = s1;
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_S1, index)] = f32(binaryS1);`)}))}}let Ie=_.map((n,r)=>{let i=Ae[r],a=[{name:`columnOffsets`,view:i.columnOffsets,type:`u32`,access:`read`},{name:`sortedSlots`,view:i.sortedSlots,type:`u32`,access:`read`},{name:`slotRows`,view:i.slotRows,type:`u32`,access:`read`},{name:`weights`,view:n.weights.weights,type:`f32`,access:`read`},...D?[{name:`rowScale`,view:U,type:`f32`,access:`read`}]:[],{name:`centered`,view:I,type:`f32`,access:`read`}];if(W){let i=e=>r>0?`columnParts[columnPartsOffset + index * 3u + ${e}u]`:`0.0`;return C(e,{id:`${t}-columns${n.idSuffix}`,operation:G,variant:`columns-chunk`,bindings:[...a,{name:`columnParts`,view:W,type:`f32`,access:`read_write`}],invocationCount:x,declarations:`${M(n)}
${Te(D)}`,body:`let begin = columnOffsets[columnOffsetsOffset + index];
  let end = columnOffsets[columnOffsetsOffset + index + 1u];
  var columnWeight = ${i(0)};
  var inDegree = ${i(1)};
  var columnLag = ${i(2)};
  for (var position = begin; position < end; position++) {
    let slot = sortedSlots[sortedSlotsOffset + position];
    let source = slotRows[slotRowsOffset + slot];
    let weight = weights[weightsOffset + slot] * getRowScale(source);
    columnWeight += weight;
    inDegree += 1.0;
    columnLag += weight * centered[centeredOffset + source * 2u];
  }
  columnParts[columnPartsOffset + index * 3u] = columnWeight;
  columnParts[columnPartsOffset + index * 3u + 1u] = inDegree;
  columnParts[columnPartsOffset + index * 3u + 2u] = columnLag;`})}return C(e,{id:`${t}-columns`,operation:G,variant:`columns`,bindings:[...a,{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:x,declarations:`${N}
${Te(D)}`,body:`let included = isFiniteFloat(centered[centeredOffset + index * 2u]);
  let begin = columnOffsets[columnOffsetsOffset + index];
  let end = columnOffsets[columnOffsetsOffset + index + 1u];
  var columnWeight = 0.0;
  var inDegree = 0u;
  var columnLag = 0.0;
  for (var position = begin; position < end; position++) {
    let slot = sortedSlots[sortedSlotsOffset + position];
    // Only active slots are keyed into columns, so every weight here is positive.
    let source = slotRows[slotRowsOffset + slot];
    let weight = weights[weightsOffset + slot] * getRowScale(source);
    columnWeight += weight;
    inDegree++;
    columnLag += weight * centered[centeredOffset + source * 2u];
  }
  ${Ce}`})});W&&Ie.push(C(e,{id:`${t}-columns-finalize`,operation:G,variant:`columns-finalize`,bindings:[{name:`centered`,view:I,type:`f32`,access:`read`},{name:`columnParts`,view:W,type:`f32`,access:`read`},{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:x,declarations:N,body:`let included = isFiniteFloat(centered[centeredOffset + index * 2u]);
  let columnWeight = columnParts[columnPartsOffset + index * 3u];
  let inDegree = u32(columnParts[columnPartsOffset + index * 3u + 1u]);
  let columnLag = columnParts[columnPartsOffset + index * 3u + 2u];
  ${Ce}`}));let Le=[...u.nodes,...d.nodes,...f?.nodes??[],o(e,{id:`${t}-counters-clear`,operation:G,view:H,type:`u32`,value:`0u`}),C(e,{id:`${t}-include`,operation:G,variant:`include`,bindings:[{name:`values`,view:m,type:`f32`,access:`read`},...K,{name:`baseStates`,view:de,type:`u32`,access:`read_write`},{name:`matrix`,view:F,type:`f32`,access:`read_write`},{name:`magnitudes`,view:V,type:`f32`,access:`read_write`}],invocationCount:x,declarations:N,body:`let x = values[valuesOffset + index];
  let y = ${h?`secondValues[secondValuesOffset + index]`:`0.0`};
  let included = ${a?`mask[maskOffset + index] != 0u &&`:``} isFiniteFloat(x) && isFiniteFloat(y);
  baseStates[baseStatesOffset + index] = select(0u, 1u, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_X, index)] = select(0.0, x, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_Y, index)] = select(0.0, y, included);
  magnitudes[magnitudesOffset + index] = select(0.0, abs(x), included);
  magnitudes[magnitudesOffset + ROWS + index] = select(0.0, abs(y), included);`}),...Oe,...w(e,{id:`${t}-sum-a`,operation:G,matrix:F,rows:x,blockCount:k,...me,totals:R}),...w(e,{id:`${t}-sum-magnitudes`,operation:G,matrix:V,rows:x,blockCount:k,..._e,totals:ue}),C(e,{id:`${t}-value-scales`,operation:G,variant:`value-scales`,bindings:[{name:`magnitudeTotals`,view:ue,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${N}
// Binary exponent e with 2^(e - 1) <= mean magnitude < 2^e, read from the float bits (exact), or 0
// when the mean magnitude is zero or not finite. Clamped so that 2^e and 2^-e are normal floats.
fn getScaleExponent(totalMagnitude: f32, count: f32) -> i32 {
  let meanMagnitude = totalMagnitude / count;
  if (!(meanMagnitude > 0.0) || !isFiniteFloat(meanMagnitude)) {
    return 0;
  }
  let biasedExponent = i32((bitcast<u32>(meanMagnitude) >> 23u) & 0xffu);
  return clamp(biasedExponent - 126, -126, 126);
}
// Bit pattern of the float 2^exponent.
fn getPowerOfTwoBits(exponent: i32) -> u32 {
  return u32(exponent + 127) << 23u;
}`,body:`let count = f32(counters[countersOffset]);
  let exponentX = getScaleExponent(magnitudeTotals[magnitudeTotalsOffset], count);
  let exponentY = getScaleExponent(magnitudeTotals[magnitudeTotalsOffset + 1u], count);
  counters[countersOffset + ${X.inverseX}u] = getPowerOfTwoBits(-exponentX);
  counters[countersOffset + ${X.x}u] = getPowerOfTwoBits(exponentX);
  counters[countersOffset + ${X.inverseY}u] = getPowerOfTwoBits(-exponentY);
  counters[countersOffset + ${X.y}u] = getPowerOfTwoBits(exponentY);`}),C(e,{id:`${t}-deviate`,operation:G,variant:`deviate`,bindings:[{name:`totalsA`,view:R,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`},{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:x,declarations:N,body:`let included = matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] != 0.0;
  let count = f32(counters[countersOffset]);
  let inverseScaleX = bitcast<f32>(counters[countersOffset + ${X.inverseX}u]);
  let inverseScaleY = bitcast<f32>(counters[countersOffset + ${X.inverseY}u]);
  let x = matrix[matrixOffset + getMatrixIndex(COLUMN_X, index)] * inverseScaleX;
  let y = matrix[matrixOffset + getMatrixIndex(COLUMN_Y, index)] * inverseScaleY;
  matrix[matrixOffset + getMatrixIndex(COLUMN_DEVIATION_X, index)] =
    select(0.0, x - getMeanQuotient(totalsA[totalsAOffset + COLUMN_X], count) * inverseScaleX, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_DEVIATION_Y, index)] =
    select(0.0, y - getMeanQuotient(totalsA[totalsAOffset + COLUMN_Y], count) * inverseScaleY, included);`}),...w(e,{id:`${t}-sum-d`,operation:G,matrix:F,rows:x,blockCount:k,...ge,totals:B}),C(e,{id:`${t}-center`,operation:G,variant:`center`,bindings:[{name:`totalsD`,view:B,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`},{name:`centered`,view:I,type:`f32`,access:`read_write`},{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:x,declarations:N,body:`let included = matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] != 0.0;
  let count = f32(counters[countersOffset]);
  let x = matrix[matrixOffset + getMatrixIndex(COLUMN_X, index)];
  let centeredX = matrix[matrixOffset + getMatrixIndex(COLUMN_DEVIATION_X, index)] - getMeanQuotient(totalsD[totalsDOffset], count);
  let centeredY = ${h?`matrix[matrixOffset + getMatrixIndex(COLUMN_DEVIATION_Y, index)] - getMeanQuotient(totalsD[totalsDOffset + 1u], count)`:`0.0`};
  let square = centeredX * centeredX;
  centered[centeredOffset + index * 2u] = select(getQuietNaN(index), centeredX, included);
  centered[centeredOffset + index * 2u + 1u] = select(getQuietNaN(index), centeredY, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_CENTERED_SQUARE, index)] = select(0.0, square, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_CENTERED_CUBE, index)] = select(0.0, square * centeredX, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_CENTERED_FOURTH, index)] = select(0.0, square * square, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_CENTERED_SQUARE_Y, index)] = select(0.0, centeredY * centeredY, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BLACK, index)] =
    select(0.0, 1.0, included && x != 0.0);`}),...ke,...je,...Pe,...Ie,...w(e,{id:`${t}-sum-b`,operation:G,matrix:F,rows:x,blockCount:k,...Y,totals:z}),C(e,{id:`${t}-deviations`,operation:G,variant:`deviations`,bindings:[{name:`totalsB`,view:z,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`},{name:`matrix`,view:F,type:`f32`,access:`read_write`}],invocationCount:x,declarations:`${N}
const BATCH_B_FIRST: u32 = ${Y.first}u;
fn readTotalB(column: u32) -> f32 {
  return totalsB[totalsBOffset + column - BATCH_B_FIRST];
}
fn getSquaredDeviation(column: u32, row: u32, count: f32) -> f32 {
  let deviation = matrix[matrixOffset + getMatrixIndex(column, row)] - readTotalB(column) / count;
  return deviation * deviation;
}`,body:`let included = matrix[matrixOffset + getMatrixIndex(COLUMN_INCLUDED, index)] != 0.0;
  let count = f32(counters[countersOffset]);
  matrix[matrixOffset + getMatrixIndex(COLUMN_DEGREE_DEVIATION, index)] =
    select(0.0, getSquaredDeviation(COLUMN_DEGREE, index, count), included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_DEGREE_DEVIATION, index)] =
    select(0.0, getSquaredDeviation(COLUMN_BINARY_DEGREE, index, count), included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_COLUMN_LAG_DEVIATION, index)] =
    select(0.0, getSquaredDeviation(COLUMN_COLUMN_LAG, index, count), included);`}),...w(e,{id:`${t}-sum-c`,operation:G,matrix:F,rows:x,blockCount:k,...he,totals:le}),...se(e,n,H),...n.statistics.includes(`getisOrdG`)?te(e,{id:`${t}-g-pair-mass`,operation:G,rows:x,bindings:[{name:`matrix`,view:F,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`}],value:`select(0.0, matrix[matrixOffset + ${q.x*x}u + index] * bitcast<f32>(counters[countersOffset + 5u]), matrix[matrixOffset + index] != 0.0)`,destination:{name:`counters`,view:H,type:`u32`,access:`read_write`},write:`counters[countersOffset + 28u] = bitcast<u32>(pairMass);`}):[],...n.statistics.includes(`getisOrdG`)?ae(e,{id:`${t}-g-product-moments`,rows:x,bindings:[{name:`matrix`,view:F,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`},{name:`totalsB`,view:z,type:`f32`,access:`read`}],value:`select(0.0, matrix[matrixOffset + ${q.x*x}u + index] * bitcast<f32>(counters[countersOffset + 5u]), bitcast<f32>(counters[countersOffset + 28u]) < totalsB[totalsBOffset] * 0.001)`,destination:{name:`counters`,view:H,type:`u32`,access:`read_write`}}):[],C(e,{id:`${t}-finalize`,operation:G,variant:`finalize`,bindings:[{name:`totalsA`,view:R,type:`f32`,access:`read`},{name:`totalsB`,view:z,type:`f32`,access:`read`},{name:`totalsC`,view:le,type:`f32`,access:`read`},{name:`totalsD`,view:B,type:`f32`,access:`read`},{name:`counters`,view:H,type:`u32`,access:`read`},{name:`results`,view:s.summary,type:`f32`,access:`read_write`},...s.joinCounts?[{name:`joinCounts`,view:s.joinCounts,type:`u32`,access:`read_write`}]:[],...E?[{name:`overflow`,view:E,type:`u32`,access:`read`}]:[]],invocationCount:1,declarations:`${N}
${Se}
const BATCH_B_FIRST: u32 = ${Y.first}u;
const BATCH_C_FIRST: u32 = ${he.first}u;
const BATCH_D_FIRST: u32 = ${ge.first}u;
fn readTotal(column: u32) -> f32 {
  if (column < BATCH_B_FIRST) {
    return totalsA[totalsAOffset + column];
  }
  if (column < BATCH_C_FIRST) {
    return totalsB[totalsBOffset + column - BATCH_B_FIRST];
  }
  if (column < BATCH_D_FIRST) {
    return totalsC[totalsCOffset + column - BATCH_C_FIRST];
  }
  return totalsD[totalsDOffset + column - BATCH_D_FIRST];
}
${Ee(this.analyticAlternative)}
fn writeBlock(offset: u32, statisticBlock: array<f32, 8>, enabled: bool) {
  for (var field = 0u; field < 8u; field++) {
    results[resultsOffset + offset + field] = select(getQuietNaN(field), statisticBlock[field], enabled);
  }
}`,body:De(n,!!E,{correctedMean:`divideBySpatialCount(readTotal(COLUMN_X), count) * inverseScaleX + divideBySpatialCount(readTotal(COLUMN_DEVIATION_X), count)`,blackProportion:`divide(blackCount, n)`,blackPredecessorCount:`(blackCount - 1.0)`})})];return s.counts&&Le.push(C(e,{id:`${t}-reference-counts`,operation:G,invocationCount:1,bindings:[{name:`counters`,view:H,type:`u32`,access:`read`},{name:`totalsB`,view:z,type:`f32`,access:`read`},{name:`counts`,view:s.counts,type:`u32`,access:`read_write`}],body:`counts[countsOffset] = counters[countersOffset]; counts[countsOffset + 1u] = u32(totalsB[totalsBOffset + ${q.island-Y.first}u]); counts[countsOffset + 2u] = u32(totalsB[totalsBOffset + ${q.black-Y.first}u]);`})),n.statistics.includes(`geary`)&&Le.push(...oe(e,{id:t,weights:i,values:m,centered:I,centeredStride:2,rowScale:U,counters:H,summary:s.summary,pValueDeclarations:Ee(this.analyticAlternative)})),Le}};function Q(e,t){let r=t===void 0?I:t;switch(r){case`two-sided`:case`greater`:return r;case`lesser`:return r;default:return n(e,!1,`analyticAlternative must be 'two-sided', 'greater' or 'lesser'; received ${String(r)}`),`two-sided`}}function xe(e){return e.replace(/([A-Z])/g,`_$1`).toUpperCase()}var Se=`
fn getFinite(value: f32) -> f32 {
  return select(getQuietNaN(0u), value, isFiniteFloat(value));
}

// Division that never relies on the implementation-defined result of x / 0.
fn divide(numerator: f32, denominator: f32) -> f32 {
  return select(getQuietNaN(0u), getFinite(numerator / denominator), denominator != 0.0 && isFiniteFloat(denominator));
}

fn getZScore(statistic: f32, expected: f32, variance: f32) -> f32 {
  let z = (statistic - expected) / sqrt(variance);
  return select(getQuietNaN(0u), z, variance > 0.0 && isFiniteFloat(z));
}

// The moment formulas below are esda's with numerator and denominator divided by S0^2, so the
// weights enter only as the ratios r1 = S1 / S0^2 and r2 = S2 / S0^2 and the product n^3 S0^2
// (above the f32 range for about 1e7 rows with tens of neighbors) is never formed.

// esda.Moran: (expected, VI_norm, VI_rand).
fn getMoranMoments(count: u32, s0: f32, s1: f32, s2: f32, kurtosis: f32) -> vec3<f32> {
  let n = f32(count);
  let n2 = n * n;
  let r1 = s1 / s0 / s0;
  let r2 = s2 / s0 / s0;
  let expected = -divideSpatialCounts(1u, count - min(count, 1u));
  let varianceNormality = (n2 * r1 - n * r2 + 3.0) / (n2 - 1.0) - expected * expected;
  let a = n * ((n2 - 3.0 * n + 3.0) * r1 - n * r2 + 3.0);
  let b = kurtosis * ((n2 - n) * r1 - 2.0 * n * r2 + 6.0);
  let varianceRandomization =
    (a - b) / (f32(count - min(count, 1u)) * f32(count - min(count, 2u)) * f32(count - min(count, 3u))) - expected * expected;
  return vec3<f32>(expected, varianceNormality, varianceRandomization);
}

// esda.Geary: (VC_norm, VC_rand).
fn getGearyMoments(count: u32, s0: f32, s1: f32, s2: f32, kurtosis: f32) -> vec2<f32> {
  let n = f32(count);
  let n2 = n * n;
  let r1 = s1 / s0 / s0;
  let r2 = s2 / s0 / s0;
  let varianceNormality = ((2.0 * r1 + r2) * f32(count - min(count, 1u)) - 4.0) / (2.0 * (n + 1.0));
  let a = f32(count - min(count, 1u)) * r1 * (n2 - 3.0 * n + 3.0 - f32(count - min(count, 1u)) * kurtosis);
  let b = 0.25 * f32(count - min(count, 1u)) * r2 * (n2 + 3.0 * n - 6.0 - (n2 - n + 2.0) * kurtosis);
  let c = n2 - 3.0 - f32(count - min(count, 1u)) * f32(count - min(count, 1u)) * kurtosis;
  let varianceRandomization = (a - b + c) / (n * f32(count - min(count, 2u)) * f32(count - min(count, 3u)));
  return vec2<f32>(varianceNormality, varianceRandomization);
}

// Randomization variance of x'Wx (zero diagonal) with x = mean + z, sum z = 0:
// mean^2 Var(d'z) + 2 mean Cov(d'z, z'Wz) + Var(z'Wz), d_i = w_i. + w_.i, Vd = sum (d - mean d)^2.
fn getQuadraticFormVariance(
  count: u32, s0: f32, s1: f32, s2: f32, degreeDeviation: f32, mean: f32,
  sumSquares: f32, sumCubes: f32, sumFourths: f32
) -> f32 {
  let n = f32(count);
  // A constant input has an invariant quadratic form under every permutation.
  if (sumSquares == 0.0) { return 0.0; }
  let kurtosis = multiplyBySpatialCount(sumFourths / sumSquares, count) / sumSquares;
  let moranVariance = getMoranMoments(count, s0, s1, s2, kurtosis).z;
  let scale = divideBySpatialCount(s0 * sumSquares, count);
  let linearVariance = sumSquares * degreeDeviation / f32(count - min(count, 1u));
  let covariance = -sumCubes * degreeDeviation / (f32(count - min(count, 1u)) * f32(count - min(count, 2u)));
  return mean * mean * linearVariance + 2.0 * mean * covariance + moranVariance * scale * scale;
}
`,Ce=`let degree = matrix[matrixOffset + getMatrixIndex(COLUMN_ROW_WEIGHT, index)] + columnWeight;
  let binaryDegree = matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_OUT_DEGREE, index)] + f32(inDegree);
  matrix[matrixOffset + getMatrixIndex(COLUMN_DEGREE, index)] = select(0.0, degree, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_DEGREE, index)] = select(0.0, binaryDegree, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_COLUMN_LAG, index)] = select(0.0, columnLag, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_DEGREE_SQUARE, index)] = select(0.0, degree * degree, included);
  matrix[matrixOffset + getMatrixIndex(COLUMN_BINARY_DEGREE_SQUARE, index)] =
    select(0.0, binaryDegree * binaryDegree, included);`;function we(e){return[...v(e).flatMap(e=>[e.weights.offsets,e.weights.neighbors,e.weights.weights]),..._(e).loss]}function Te(e){return e?`fn getRowScale(row: u32) -> f32 {
  return rowScale[rowScaleOffset + row];
}`:`fn getRowScale(row: u32) -> f32 {
  return 1.0;
}`}function Ee(e){let t=`0.70710678118654752`;return`const P_VALUE_FLOOR: f32 = ANALYTIC_P_VALUE_FLOOR;
fn getPValue(z: f32) -> f32 {
  return select(getQuietNaN(0u), max(${{"two-sided":`getTwoSidedPValue(z)`,greater:`min(0.5 * erfcValue(z * ${t}), 1.0)`,lesser:`min(0.5 * erfcValue(-z * ${t}), 1.0)`}[e]}, P_VALUE_FLOOR), isFiniteFloat(z));
}`}function De(e,t,n){let r=t=>e.statistics.includes(t)?t===`getisOrdG`?`!truncated && !hasNegative`:`!truncated`:`false`,i=H;return`let count = counters[countersOffset];
  let n = f32(count);
  let hasNegative = counters[countersOffset + 1u] > 0u;
  let truncated = ${t?`overflow[overflowOffset] != 0u`:`false`};
  // Every moment below is in scaled units (values divided by a power of two near their mean
  // magnitude); only the reported mean and variance are scaled back.
  let inverseScaleX = bitcast<f32>(counters[countersOffset + ${X.inverseX}u]);
  let scaleX = bitcast<f32>(counters[countersOffset + ${X.x}u]);
  // Mean with the second-pass correction sum(x - mean) / n.
  let mean = ${n.correctedMean};
  let sumSquares = readTotal(COLUMN_CENTERED_SQUARE);
  let sumCubes = readTotal(COLUMN_CENTERED_CUBE);
  let sumFourths = readTotal(COLUMN_CENTERED_FOURTH);
  let s0 = readTotal(COLUMN_ROW_WEIGHT);
  let s1 = readTotal(COLUMN_S1);
  let s2 = readTotal(COLUMN_DEGREE_SQUARE);
  let blackCount = readTotal(COLUMN_BLACK);
  let degreeDeviation = readTotal(COLUMN_DEGREE_DEVIATION);
  let kurtosis = divide(multiplyBySpatialCount(divide(sumFourths, sumSquares), count), sumSquares);
  let valid = n >= 4.0 && s0 > 0.0 && sumSquares > 0.0;

  results[resultsOffset + ${i.summary}u] = n;
  results[resultsOffset + ${i.summary+1}u] = select(s0, getQuietNaN(1u), truncated);
  results[resultsOffset + ${i.summary+2}u] = select(s1, getQuietNaN(2u), truncated);
  results[resultsOffset + ${i.summary+3}u] = select(s2, getQuietNaN(3u), truncated);
  results[resultsOffset + ${i.summary+4}u] = select(getFinite(mean * scaleX), getQuietNaN(4u), truncated);
  results[resultsOffset + ${i.summary+5}u] =
    select(getFinite(divideBySpatialCount(sumSquares, count) * scaleX * scaleX), getQuietNaN(5u), truncated);
  results[resultsOffset + ${i.summary+6}u] = blackCount;
  results[resultsOffset + ${i.summary+7}u] = readTotal(COLUMN_ISLAND);

  // Moran's I.
  {
    let statistic = divide(multiplyBySpatialCount(readTotal(COLUMN_MORAN_CROSS), count), s0 * sumSquares);
    let moments = getMoranMoments(count, s0, s1, s2, kurtosis);
    let varianceNormality = select(getQuietNaN(1u), getFinite(moments.y), valid);
    let varianceRandomization = select(getQuietNaN(1u), getFinite(moments.z), valid);
    let zNormality = getZScore(statistic, moments.x, varianceNormality);
    let zRandomization = getZScore(statistic, moments.x, varianceRandomization);
    // E[I] = -1 / (n - 1) is undefined below two rows (n = 0 would give 1).
    let expected = select(getQuietNaN(1u), getFinite(moments.x), n >= 2.0);
    writeBlock(${i.moran}u, array<f32, 8>(statistic, expected, varianceNormality,
      zNormality, getPValue(zNormality), varianceRandomization, zRandomization,
      getPValue(zRandomization)), ${r(`moran`)});
  }
  // Geary's C.
  {
    let statistic = divide(multiplyBySpatialCount(readTotal(COLUMN_GEARY_SUM), count - min(count, 1u)), 2.0 * s0 * sumSquares);
    let moments = getGearyMoments(count, s0, s1, s2, kurtosis);
    let varianceNormality = select(getQuietNaN(1u), getFinite(moments.x), valid);
    let varianceRandomization = select(getQuietNaN(1u), getFinite(moments.y), valid);
    let zNormality = getZScore(statistic, 1.0, varianceNormality);
    let zRandomization = getZScore(statistic, 1.0, varianceRandomization);
    writeBlock(${i.geary}u, array<f32, 8>(statistic, select(getQuietNaN(1u), 1.0, n >= 2.0),
      varianceNormality, zNormality,
      getPValue(zNormality), varianceRandomization, zRandomization, getPValue(zRandomization)),
      ${r(`geary`)});
  }
  // Getis-Ord General G.
  {
    let denominator = bitcast<f32>(counters[countersOffset + 28u]);
    let statistic = divide(readTotal(COLUMN_G_CROSS), denominator);
    let expected = divide(s0, n * f32(count - min(count, 1u)));
    // Centered moments are stable for offset/near-constant data; sparse products need direct
    // distinct-index moments because centered terms can cancel at the scale of the pair mass.
    var varianceNumerical = getQuadraticFormVariance(count, s0, s1, s2,
      degreeDeviation, mean, sumSquares, sumCubes, sumFourths) / denominator / denominator;
    if (denominator < sumSquares * 0.001 && count >= 4u) {
      let moment22 = bitcast<f32>(counters[countersOffset + 29u]);
      let moment211 = bitcast<f32>(counters[countersOffset + 30u]);
      let moment1111 = bitcast<f32>(counters[countersOffset + 31u]);
      let secondMoment = (s1 / n / f32(count - 1u)) * moment22
        + ((s2 - 2.0 * s1) / n / f32(count - 1u) / f32(count - 2u)) * moment211
        + ((s0 * s0 + s1 - s2) / n / f32(count - 1u) / f32(count - 2u) / f32(count - 3u)) * moment1111;
      varianceNumerical = max(0.0, secondMoment - expected * expected);
    }
    let variance = select(getQuietNaN(1u), getFinite(varianceNumerical),
      n >= 4.0 && s0 > 0.0 && denominator > 0.0);
    let z = getZScore(statistic, expected, variance);
    // esda calls these VG / z_norm; retain the randomization aliases for compatibility.
    writeBlock(${i.getisOrdG}u, array<f32, 8>(statistic, expected, variance,
      z, getPValue(z), variance, z, getPValue(z)), ${r(`getisOrdG`)});
  }
  // Bivariate Moran's I, randomization of y.
  {
    let sumSquaresY = readTotal(COLUMN_CENTERED_SQUARE_Y);
    let scale = divideSpatialCountByValue(count, s0);
    let statistic = divide(scale * readTotal(COLUMN_BIVARIATE_CROSS), sqrt(sumSquares * sumSquaresY));
    let variance = select(getQuietNaN(1u), getFinite(scale * scale *
      readTotal(COLUMN_COLUMN_LAG_DEVIATION) / (f32(count - min(count, 1u)) * sumSquares)), valid && sumSquaresY > 0.0 && isFiniteFloat(sumSquaresY));
    let z = getZScore(statistic, 0.0, variance);
    writeBlock(${i.bivariateMoran}u, array<f32, 8>(statistic, 0.0, getQuietNaN(2u),
      getQuietNaN(2u), getQuietNaN(2u), variance, z, getPValue(z)), ${r(`bivariateMoran`)});
  }
  // Join counts over the binarized weights.
  {
    let enabled = ${r(`joinCount`)};
    let blackBlack2 = counters[countersOffset + 2u];
    let blackWhite2 = counters[countersOffset + 3u];
    let whiteWhite2 = counters[countersOffset + 4u];
    ${e.output.joinCounts?`joinCounts[joinCountsOffset] = select(0u, blackBlack2, enabled);
    joinCounts[joinCountsOffset + 1u] = select(0u, blackWhite2, enabled);
    joinCounts[joinCountsOffset + 2u] = select(0u, whiteWhite2, enabled);`:``}
    let b0 = readTotal(COLUMN_BINARY_OUT_DEGREE);
    let b1 = readTotal(COLUMN_BINARY_S1);
    let b2 = readTotal(COLUMN_BINARY_DEGREE_SQUARE);
    let p = ${n.blackProportion};
    let q = 1.0 - p;
    let blackSquares = n * p * q;
    let blackCubes = blackSquares * (q - p);
    let blackFourths = blackSquares * (p * p * p + q * q * q);
    let binaryValid = n >= 4.0 && b0 > 0.0;
    // A single colour makes every join count constant: zero variance.
    let oneColour = blackCount == 0.0 || blackCount == n;
    let expectedBlackBlack = getFinite(0.5 * b0 * blackCount * ${n.blackPredecessorCount} / (n * f32(count - min(count, 1u))));
    let varianceBlackBlack = select(getQuietNaN(3u), getFinite(0.25 * getQuadraticFormVariance(count,
      b0, b1, b2, readTotal(COLUMN_BINARY_DEGREE_DEVIATION), p, blackSquares, blackCubes,
      blackFourths)), binaryValid);
    let varianceBlackBlackOrZero = select(varianceBlackBlack, 0.0, binaryValid && oneColour);
    let expectedBlackWhite = getFinite(b0 * blackSquares / f32(count - min(count, 1u)));
    let blackKurtosis = n * (blackFourths / blackSquares) / blackSquares;
    let blackWhiteScale = b0 * blackSquares / f32(count - min(count, 1u));
    let varianceBlackWhite = select(getQuietNaN(3u), getFinite(getGearyMoments(count, b0, b1, b2,
      blackKurtosis).y * blackWhiteScale * blackWhiteScale), binaryValid && !oneColour);
    let varianceBlackWhiteOrZero = select(varianceBlackWhite, 0.0, binaryValid && oneColour);
    let blackBlack = 0.5 * f32(blackBlack2);
    let blackWhite = 0.5 * f32(blackWhite2);
    let zBlackBlack = getZScore(blackBlack, expectedBlackBlack, varianceBlackBlackOrZero);
    let zBlackWhite = getZScore(blackWhite, expectedBlackWhite, varianceBlackWhiteOrZero);
    let statisticBlock = array<f32, 12>(blackBlack, blackWhite, 0.5 * f32(whiteWhite2), 0.5 * b0,
      expectedBlackBlack, varianceBlackBlackOrZero, zBlackBlack, getPValue(zBlackBlack),
      expectedBlackWhite, varianceBlackWhiteOrZero, zBlackWhite, getPValue(zBlackWhite));
    for (var field = 0u; field < 12u; field++) {
      results[resultsOffset + ${i.joinCount}u + field] = select(getQuietNaN(field), statisticBlock[field], enabled);
    }
  }`}export{W as i,H as n,U as r,Z as t};