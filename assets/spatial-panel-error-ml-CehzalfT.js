import{C as e,d as t,s as n,u as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{d as i,n as a}from"./construction-snapshot-DoJVhTks.js";import{n as o,p as s,r as c,u as l}from"./wgsl-common-BKrfDSni.js";import{c as u,i as d,t as f}from"./regression-row-tiles-DVPh92kO.js";import{i as p,n as m,t as h}from"./spatial-likelihood-allocations-tqj8KK4u.js";import{n as g,t as _}from"./gpu-spatial-error-maximum-likelihood-D3kgDlic.js";import{C as v,D as y,N as b,_ as x,j as S,v as C,w}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as T,t as E}from"./gpu-ordinary-least-squares-SArEMDw9.js";import{a as D,i as O,n as k}from"./regression-weights-completeness-IaNDD53t.js";import{n as A,r as j,t as M}from"./panel-QDPTG8ZH.js";import{t as N}from"./rounded-difference-wgsl-DgXXQtNj.js";import{t as P}from"./addition-rounding-error-wgsl-JFCqC7qh.js";import{n as F}from"./exact-orientation-wgsl-Dp1z44NC.js";import{t as I}from"./regression-certificate-snapshot-CTxcFVl_.js";import{t as L}from"./regression-output-dispatches-BS2cuspK.js";import{r as R}from"./spatial-exact-log-determinant-DrkXVybU.js";import{n as z}from"./gpu-spatial-weights-traces-BNGh1HIm.js";import{c as B}from"./spatial-maximum-likelihood-nodes-D7UdqALP.js";import{a as V}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as H}from"./spatial-weights-PUAK1p6Y.js";import{t as ee}from"./gpu-reduction-3lRYdrui.js";import{t as te}from"./gpu-segmented-reduction-CKOHljCl.js";import{r as U}from"./analysis-validation-error-CvcPbFHS.js";import{o as ne}from"./sorted-segment-sums-CXGMYNg_.js";import{a as re,n as W}from"./spatial-regression-solve-BI7Ti-Za.js";import{Ni as ie}from"./entry-preview-BpX85BBF.js";import{s as ae}from"./regression-Dh9q1Z7f.js";function G(e,t){let n=t+1,r=n*(n+1)/2+n,i=d(e).tileCount;return{"diagnostic precise partials":i*r*2,"diagnostic precise reduction":Math.max(1,Math.ceil(i/2))*r*2,"diagnostic precise lag pairs":e*2,"diagnostic precise scales":t,"diagnostic precise scale partials":i*t,"diagnostic precise coefficients":(n+1)*2+t}}function oe(t,r,a,o){let s=a.response.length,f=a.predictorCount,m=f+1,h=m*(m+1)/2,g=h+m,_=d(s),v=a.weights.offsets.length-1;p(t.device,r,G(s,f));let y=(e,n)=>i(t,`${r}-diagnostic-precise-${e}`,`float32`,n),b=y(`partials`,_.tileCount*g*2),x=y(`reduction`,Math.max(1,Math.ceil(_.tileCount/2))*g*2),S=y(`pooled`,(m+1)*2+f),C=y(`projection`,(m+1)*2+f),w=y(`lag-pairs`,s*2),T=y(`maximum`,f),E=y(`scale-partials`,_.tileCount*f),D=[],O=(e,t,n=`read`,r=`f32`)=>({name:e,view:t,access:n,type:r}),k=(i,a,o,s,u=``)=>D.push(n(t,{id:`${r}-diagnostic-precise-${i}`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,invocationCount:a,bindings:o,body:s,declarations:`${c}\n${l}\n${u}`,modules:[e]}));D.push(...u(t,{id:`${r}-diagnostic-precise-scale`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`diagnostic-scales`,rowCount:s,layout:_,sumCount:0,maximumCount:f,partial:E,output:T,bindings:[O(`predictors`,a.predictors)],declarations:`fn accumulateRow(row:u32,terms:ptr<function,array<f32,TERM_COUNT>>){for(var column=0u;column<${f}u;column++){(*terms)[column]=max((*terms)[column],abs(predictors[predictorsOffset+row*${f}u+column]));}}`}));let A=(e,t)=>{k(`${e}-tiles`,_.tileCount,[O(`predictors`,a.predictors),O(`maximum`,T),O(`response`,e===`pooled`?a.response:w),O(`partial`,b,`read_write`)],`
var totals:array<f32,${g*2}>;
for(var row=index*${_.tileRowCount}u;row<min((index+1u)*${_.tileRowCount}u,${s}u);row++){
 let responseDeviation=${e===`pooled`?`sub_fp64(vec2f(response[responseOffset+row],0.0),vec2f(response[responseOffset],0.0))`:`sub_fp64(vec2f(response[responseOffset+row*2u],response[responseOffset+row*2u+1u]),vec2f(response[responseOffset],response[responseOffset+1u]))`};
 for(var first=0u;first<${m}u;first++){
  for(var second=0u;second<=first;second++){let slot=first*(first+1u)/2u+second;let total=sum_fp64(vec2f(totals[slot*2u],totals[slot*2u+1u]),mul_fp64(readDesign(row,first),readDesign(row,second)));totals[slot*2u]=total.x;totals[slot*2u+1u]=total.y;}
  let slot=(${h}u+first)*2u;let total=sum_fp64(vec2f(totals[slot],totals[slot+1u]),mul_fp64(readDesign(row,first),responseDeviation));totals[slot]=total.x;totals[slot+1u]=total.y;
 }
}
for(var slot=0u;slot<${g}u;slot++){partial[partialOffset+(index*${g}u+slot)*2u]=totals[slot*2u];partial[partialOffset+(index*${g}u+slot)*2u+1u]=totals[slot*2u+1u];}`,`fn readDesign(row:u32,column:u32)->vec2f{if(column==0u){return vec2f(1.0,0.0);}let exponent=i32((bitcast<u32>(maximum[maximumOffset+column-1u])>>23u)&255u)-127;return sub_fp64(fp64_scale_fp64(vec2f(predictors[predictorsOffset+row*${f}u+column-1u],0.0),-exponent),fp64_scale_fp64(vec2f(predictors[predictorsOffset+column-1u],0.0),-exponent));}`);let n=_.tileCount,r=b,i=x,o=0;for(;n>1;){let t=Math.ceil(n/2);k(`${e}-merge-${o++}`,t*g,[O(`source`,r),O(`mergeOutput`,i,`read_write`)],`let tile=index/${g}u;let term=index%${g}u;let first=(tile*2u*${g}u+term)*2u;var value=vec2f(source[sourceOffset+first],source[sourceOffset+first+1u]);if(tile*2u+1u<${n}u){let second=first+${g*2}u;value=sum_fp64(value,vec2f(source[sourceOffset+second],source[sourceOffset+second+1u]));}mergeOutput[mergeOutputOffset+index*2u]=value.x;mergeOutput[mergeOutputOffset+index*2u+1u]=value.y;`),n=t,[r,i]=[i,r]}k(`${e}-solve`,m,[O(`totals`,r),O(`maximum`,T),O(`coefficients`,t,`read_write`),O(`reference`,e===`pooled`?a.response:w)],`
var matrix:array<f32,${m*(m+1)*2}>;
for(var row=0u;row<${m}u;row++){for(var column=0u;column<${m}u;column++){let high=max(row,column);let low=min(row,column);writeMatrix(&matrix,row,column,readPair(high*(high+1u)/2u+low));}writeMatrix(&matrix,row,${m}u,readPair(${h}u+row));}
for(var pivot=0u;pivot<${m}u;pivot++){
 var chosen=pivot;for(var row=pivot+1u;row<${m}u;row++){if(abs(readMatrix(&matrix,row,pivot).x)>abs(readMatrix(&matrix,chosen,pivot).x)){chosen=row;}}
 for(var column=0u;column<${m+1}u;column++){let temporary=readMatrix(&matrix,pivot,column);let replacement=readMatrix(&matrix,chosen,column);writeMatrix(&matrix,pivot,column,replacement);writeMatrix(&matrix,chosen,column,temporary);}
 let divisor=readMatrix(&matrix,pivot,pivot);if(divisor.x==0.0){coefficients[coefficientsOffset+index*2u]=getNaN();coefficients[coefficientsOffset+index*2u+1u]=0.0;return;}
 for(var column=pivot+1u;column<${m+1}u;column++){let value=div_fp64(readMatrix(&matrix,pivot,column),divisor);writeMatrix(&matrix,pivot,column,value);}writeMatrix(&matrix,pivot,pivot,vec2f(1.0,0.0));
 for(var row=0u;row<${m}u;row++){if(row==pivot){continue;}let multiplier=readMatrix(&matrix,row,pivot);for(var column=pivot+1u;column<${m+1}u;column++){let value=sub_fp64(readMatrix(&matrix,row,column),mul_fp64(multiplier,readMatrix(&matrix,pivot,column)));writeMatrix(&matrix,row,column,value);}writeMatrix(&matrix,row,pivot,vec2f(0.0));}
}
if(index<${f}u){coefficients[coefficientsOffset+${(m+1)*2}u+index]=f32(i32((bitcast<u32>(maximum[maximumOffset+index])>>23u)&255u)-127);}
let value=readMatrix(&matrix,index,${m}u);coefficients[coefficientsOffset+index*2u]=value.x;coefficients[coefficientsOffset+index*2u+1u]=value.y;
if(index==0u){let center=sum_fp64(div_fp64(readPair(${h}u),vec2f(${s}.0,0.0)),${e===`pooled`?`vec2f(reference[referenceOffset],0.0)`:`vec2f(reference[referenceOffset],reference[referenceOffset+1u])`});coefficients[coefficientsOffset+${m*2}u]=center.x;coefficients[coefficientsOffset+${m*2+1}u]=center.y;}`,`fn readPair(slot:u32)->vec2f{return vec2f(totals[totalsOffset+slot*2u],totals[totalsOffset+slot*2u+1u]);}
fn readMatrix(matrix:ptr<function,array<f32,${m*(m+1)*2}>>,row:u32,column:u32)->vec2f{let slot=(row*${m+1}u+column)*2u;return vec2f((*matrix)[slot],(*matrix)[slot+1u]);}
fn writeMatrix(matrix:ptr<function,array<f32,${m*(m+1)*2}>>,row:u32,column:u32,value:vec2f){let slot=(row*${m+1}u+column)*2u;(*matrix)[slot]=value.x;(*matrix)[slot+1u]=value.y;}`)};A(`pooled`,S);let j=`fn pooledFit(row:u32)->vec2f{var value=sum_fp64(vec2f(response[responseOffset],0.0),vec2f(pooled[pooledOffset],pooled[pooledOffset+1u]));for(var column=0u;column<${f}u;column++){let exponent=i32(pooled[pooledOffset+${(m+1)*2}u+column]);let coordinate=sub_fp64(fp64_scale_fp64(vec2f(predictors[predictorsOffset+row*${f}u+column],0.0),-exponent),fp64_scale_fp64(vec2f(predictors[predictorsOffset+column],0.0),-exponent));value=sum_fp64(value,mul_fp64(coordinate,vec2f(pooled[pooledOffset+(column+1u)*2u],pooled[pooledOffset+(column+1u)*2u+1u])));}return value;}`;return k(`lags`,s,[O(`offsets`,a.weights.offsets,`read`,`u32`),O(`neighbors`,a.weights.neighbors,`read`,`u32`),O(`weights`,a.weights.weights),O(`predictors`,a.predictors),O(`response`,a.response),O(`pooled`,S),O(`lags`,o.lags,`read_write`),O(`pairs`,w,`read_write`)],`
let base=lagsOffset+index*4u;if(!isFiniteBits(lags[base])){pairs[pairsOffset+index*2u]=getNaN();pairs[pairsOffset+index*2u+1u]=0.0;return;}
let entity=index%${v}u;let period=index-entity;var lagFit=vec2f(0.0);var lagResidual=vec2f(0.0);
for(var slot=offsets[offsetsOffset+entity];slot<offsets[offsetsOffset+entity+1u];slot++){let row=period+neighbors[neighborsOffset+slot];let weight=vec2f(weights[weightsOffset+slot],0.0);let fitted=pooledFit(row);lagFit=sum_fp64(lagFit,mul_fp64(weight,fitted));lagResidual=sum_fp64(lagResidual,mul_fp64(weight,sub_fp64(vec2f(response[responseOffset+row],0.0),fitted)));}
pairs[pairsOffset+index*2u]=lagFit.x;pairs[pairsOffset+index*2u+1u]=lagFit.y;lags[base+1u]=lagResidual.x+lagResidual.y;`,j),A(`projection`,C),k(`publish`,s,[O(`predictors`,a.predictors),O(`response`,a.response),O(`pooled`,S),O(`projection`,C),O(`pairs`,w),O(`lags`,o.lags,`read_write`),O(`residuals`,o.residuals,`read_write`),O(`projected`,o.projected,`read_write`)],`
let value=vec2f(pairs[pairsOffset+index*2u],pairs[pairsOffset+index*2u+1u]);var projectedValue=sub_fp64(sub_fp64(value,vec2f(pairs[pairsOffset],pairs[pairsOffset+1u])),vec2f(projection[projectionOffset],projection[projectionOffset+1u]));
for(var column=0u;column<${f}u;column++){let exponent=i32(pooled[pooledOffset+${(m+1)*2}u+column]);let coordinate=sub_fp64(fp64_scale_fp64(vec2f(predictors[predictorsOffset+index*${f}u+column],0.0),-exponent),fp64_scale_fp64(vec2f(predictors[predictorsOffset+column],0.0),-exponent));projectedValue=sub_fp64(projectedValue,mul_fp64(coordinate,vec2f(projection[projectionOffset+(column+1u)*2u],projection[projectionOffset+(column+1u)*2u+1u])));}
let centered=sub_fp64(value,vec2f(projection[projectionOffset+${m*2}u],projection[projectionOffset+${m*2+1}u]));let residual=sub_fp64(vec2f(response[responseOffset+index],0.0),pooledFit(index));
projected[projectedOffset+index]=projectedValue.x+projectedValue.y;residuals[residualsOffset+index]=residual.x+residual.y;lags[lagsOffset+index*4u+2u]=centered.x+centered.y;`,j),D}function se(e){return 8+2*Math.ceil(Math.log2(d(e).tileCount))}var K=41,ce=`
fn addDiagnosticLimb(accumulator:ptr<function,array<u32,20>>,value:u32,shift:u32){
 let first=shift/32u;let bit=shift%32u;let low=value<<bit;var high=0u;
 if(bit>0u){high=value>>(32u-bit);}
 var carry=0u;
 for(var word=first;word<20u;word++){
  var addend=0u;if(word==first){addend=low;}else if(word==first+1u){addend=high;}else if(carry==0u){break;}
  let next=(*accumulator)[word]+addend;let firstCarry=select(0u,1u,next<addend);
  let total=next+carry;let secondCarry=select(0u,1u,total<next);
  (*accumulator)[word]=total;carry=firstCarry|secondCarry;
 }
}
fn addDiagnosticProduct(first:u32,second:u32,positive:ptr<function,array<u32,20>>,negative:ptr<function,array<u32,20>>)->bool{
 let firstMagnitude=first&0x7fffffffu;let secondMagnitude=second&0x7fffffffu;
 let firstEncoded=firstMagnitude>>23u;let secondEncoded=secondMagnitude>>23u;
 if(firstEncoded==255u || secondEncoded==255u){return false;}
 if(firstMagnitude==0u || secondMagnitude==0u){return true;}
 let firstSignificand=(firstMagnitude&0x7fffffu)|select(0u,0x800000u,firstEncoded!=0u);
 let secondSignificand=(secondMagnitude&0x7fffffu)|select(0u,0x800000u,secondEncoded!=0u);
 let firstExponent=select(-149i,i32(firstEncoded)-150i,firstEncoded!=0u);
 let secondExponent=select(-149i,i32(secondEncoded)-150i,secondEncoded!=0u);
 let shift=u32(firstExponent+secondExponent+298i);
 let low=(firstSignificand&4095u)*(secondSignificand&4095u);
 let middle=(firstSignificand>>12u)*(secondSignificand&4095u)+(firstSignificand&4095u)*(secondSignificand>>12u)+(low>>12u);
 let upper=(firstSignificand>>12u)*(secondSignificand>>12u)+(middle>>12u);
 let limbs=array<u32,4>(low&4095u,middle&4095u,upper&4095u,upper>>12u);
 for(var limb=0u;limb<4u;limb++){
  if(((first^second)>>31u)!=0u){addDiagnosticLimb(negative,limbs[limb],shift+12u*limb);}
  else{addDiagnosticLimb(positive,limbs[limb],shift+12u*limb);}
 }
 return true;
}`;function le(e,t){let{id:r,predictorCount:a,predictors:o,response:s,diagnostics:l}=t,u=a+1,f=s.length,{tileCount:p,tileRowCount:m}=d(f),h=u*p*K;for(let[t,n]of[[`exact diagnostic dot partials`,h],[`exact diagnostic dot flags`,u]])v(e.device,r,t,n*4,`reduce panel dimensions`);let g=i(e,`${r}-diagnostic-dot-partials`,`uint32`,h),_=i(e,`${r}-diagnostic-dot-zero`,`uint32`,u);return[n(e,{id:`${r}-diagnostic-dot-tiles`,operation:`PanelDiagnosticOrthogonality`,invocationCount:u*p,bindings:[{name:`predictors`,view:o,type:`u32`,access:`read`},{name:`response`,view:s,type:`u32`,access:`read`},{name:`partial`,view:g,type:`u32`,access:`read_write`}],declarations:ce,body:`let column=index/${p}u;let tile=index%${p}u;let base=partialOffset+index*${K}u;
var positive:array<u32,20>;var negative:array<u32,20>;var invalid=0u;
for(var row=tile*${m}u;row<min((tile+1u)*${m}u,${f}u);row++){
 var value=0x3f800000u;if(column>0u){value=predictors[predictorsOffset+row*${a}u+column-1u];}
 if(!addDiagnosticProduct(value,response[responseOffset+row],&positive,&negative)){invalid=1u;}
}
for(var word=0u;word<20u;word++){partial[base+word]=positive[word];partial[base+20u+word]=negative[word];}
partial[base+40u]=invalid;`}),n(e,{id:`${r}-diagnostic-dot-merge`,operation:`PanelDiagnosticOrthogonality`,invocationCount:u,bindings:[{name:`partial`,view:g,type:`u32`,access:`read`},{name:`zero`,view:_,type:`u32`,access:`read_write`}],body:`var positive:array<u32,20>;var negative:array<u32,20>;var valid=true;
for(var tile=0u;tile<${p}u;tile++){
 let base=partialOffset+(index*${p}u+tile)*${K}u;valid=valid && partial[base+40u]==0u;
 var positiveCarry=0u;var negativeCarry=0u;
 for(var word=0u;word<20u;word++){
  let first=positive[word]+partial[base+word];let firstCarry=select(0u,1u,first<positive[word]);let total=first+positiveCarry;
  positive[word]=total;positiveCarry=firstCarry|select(0u,1u,total<first);
  let second=negative[word]+partial[base+20u+word];let secondCarry=select(0u,1u,second<negative[word]);let other=second+negativeCarry;
  negative[word]=other;negativeCarry=secondCarry|select(0u,1u,other<second);
 }
}
for(var word=0u;word<20u;word++){valid=valid && positive[word]==negative[word];}
zero[zeroOffset+index]=select(0u,1u,valid);`}),n(e,{id:`${r}-diagnostic-zero-fit`,operation:`PanelDiagnosticOrthogonality`,invocationCount:1,bindings:[{name:`zero`,view:_,type:`u32`,access:`read`},{name:`tests`,view:l.tests,type:`f32`,access:`read_write`},{name:`status`,view:l.status,type:`u32`,access:`read_write`}],declarations:c,body:`if(status[statusOffset]==1u){return;}var exact=true;for(var column=0u;column<${u}u;column++){exact=exact && zero[zeroOffset+column]!=0u;}
if(exact){status[statusOffset]=2u;for(var slot=0u;slot<6u;slot++){tests[testsOffset+slot]=getNaN();}}`})]}function q(e,t,n=`read`,r=`f32`){return{name:e,view:t,access:n,type:r}}function ue(e,t,r){let{id:a,props:s}=t,f=r?{nodes:[],loss:r}:D(e,`${a}-diagnostic`,s.weights),p=s.diagnostics,m=s.response.length,h=s.weights.offsets.length-1,g=s.predictorCount+1,_=s.weights.neighbors.length;y(a,e,Object.values(p)),v(e.device,a,`diagnostic lags`,(m*4+1)*4,`use fewer panel rows for pooled diagnostics`);let b=(t,n)=>i(e,`${a}-diagnostic-${t}`,`float32`,n),x=b(`residuals`,m),S=b(`fitted`,m),C=b(`lags`,m*4+1),w=b(`lagged-fit`,m),T=b(`projected-residuals`,m),O=b(`summary`,22),k=b(`centered-predictors`,s.predictors.length),M=b(`centered-response`,m),F=j(1,m,s.predictorCount).meanLength,I=b(`pooled-centers`,F),L=i(e,`${a}-diagnostic-fit-status`,`uint32`,1),R=i(e,`${a}-diagnostic-projection-status`,`uint32`,1),z=[...A(e,{id:`${a}-diagnostic-center`,entityCount:1,periodCount:m,predictorCount:s.predictorCount,predictors:s.predictors,response:s.response,output:{predictors:k,response:M,means:I}}),...new E({id:`${a}-diagnostic-pooled`,predictors:k,predictorCount:s.predictorCount,response:M,output:{coefficients:b(`coefficients`,g),standardErrors:b(`errors`,g),tStatistics:b(`statistics`,g),summary:O,residuals:x,fitted:S,status:{code:L}}}).getCommandNodes(e)];z.push(n(e,{id:`${a}-diagnostic-lags`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`pooled-diagnostic-lags`,invocationCount:m,bindings:[q(`offsets`,s.weights.offsets,`read`,`u32`),q(`neighbors`,s.weights.neighbors,`read`,`u32`),q(`weights`,s.weights.weights),q(`pooledCenters`,I),q(`residuals`,x),q(`fitted`,S),q(`lags`,C,`read_write`),...s.weights.status?.overflow?[q(`overflow`,s.weights.status.overflow,`read`,`u32`)]:[]],declarations:`${c}\n${l}\n${N}\n${P}`,body:`let entity=index%${h}u;let periodStart=index-entity;let base=lagsOffset+index*4u;
if(index==0u){lags[lagsOffset+${m*4}u]=0.0;}
for(var component=0u;component<4u;component++){lags[base+component]=getNaN();}
${s.weights.status?.overflow?`if(overflow[overflowOffset]!=0u){return;}`:``}
let begin=offsets[offsetsOffset+entity];let end=offsets[offsetsOffset+entity+1u];
let referenceBegin=offsets[offsetsOffset];let referenceEnd=offsets[offsetsOffset+1u];
if(end<begin || end>${_}u || referenceEnd<referenceBegin || referenceEnd>${_}u){return;}
var referenceSum=0.0;var referenceError=0.0;
for(var slot=referenceBegin;slot<referenceEnd;slot++){let weight=weights[weightsOffset+slot];let next=referenceSum+weight;referenceError+=getAdditionRoundingError(referenceSum,weight,next);referenceSum=next;}
var rowSum=0.0;var rowError=0.0;var lagResidual=0.0;var lagFitted=0.0;var trace=0.0;
for(var slot=begin;slot<end;slot++){
 let neighbor=neighbors[neighborsOffset+slot];let weight=weights[weightsOffset+slot];
 if(neighbor>=${h}u || neighbor==entity || !isFiniteBits(weight) || (slot>begin && neighbors[neighborsOffset+slot-1u]>=neighbor)){return;}
 var reciprocal=0.0;for(var other=offsets[offsetsOffset+neighbor];other<min(offsets[offsetsOffset+neighbor+1u],${_}u);other++){if(neighbors[neighborsOffset+other]==entity){reciprocal=weights[weightsOffset+other];}}
 trace+=weight*(weight+reciprocal);
 lagResidual+=weight*residuals[residualsOffset+periodStart+neighbor];lagFitted+=weight*fitted[fittedOffset+periodStart+neighbor];
 let next=rowSum+weight;rowError+=getAdditionRoundingError(rowSum,weight,next);rowSum=next;
}
let runtimeZero=bitcast<u32>(pooledCenters[pooledCentersOffset+${F-1}u]);
let rowDifference=getRoundedDifference(rowSum,referenceSum,runtimeZero)+getRoundedDifference(rowError,referenceError,runtimeZero);
// W fitted - mean(y)*(W1)[0]: only a constant is removed. Nonconstant W1 remains signal.
lagFitted+=pooledCenters[pooledCentersOffset]*rowDifference+pooledCenters[pooledCentersOffset+1u]*rowDifference;
lags[base]=0.0;lags[base+1u]=lagResidual;lags[base+2u]=lagFitted;lags[base+3u]=trace;`})),z.push(n(e,{id:`${a}-diagnostic-project-input`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`diagnostic-project-input`,invocationCount:m,bindings:[q(`lags`,C),q(`laggedFit`,w,`read_write`)],declarations:N,body:`laggedFit[laggedFitOffset+index]=getRoundedDifference(lags[lagsOffset+index*4u+2u],lags[lagsOffset+2u],bitcast<u32>(lags[lagsOffset+${m*4}u]));`})),z.push(...new E({id:`${a}-diagnostic-projection`,predictors:k,predictorCount:s.predictorCount,response:w,output:{coefficients:b(`projection-coefficients`,g),standardErrors:b(`projection-errors`,g),tStatistics:b(`projection-statistics`,g),summary:b(`projection-summary`,22),residuals:T,status:{code:R}}}).getCommandNodes(e)),z.push(...oe(e,a,s,{lags:C,residuals:x,projected:T}));let B=d(m),V=b(`sums`,6);z.push(...u(e,{id:`${a}-diagnostic-sums`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`pooled-panel-lm-sums`,rowCount:m,layout:B,sumCount:6,partial:b(`partials`,B.tileCount*6),output:V,bindings:[q(`residuals`,x),q(`lags`,C),q(`projected`,T)],declarations:`${N}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
 let base = lagsOffset + row * 4u;
 let residual = residuals[residualsOffset + row]; let projectedValue = projected[projectedOffset + row];
 (*terms)[0] += residual * lags[base + 1u];
 (*terms)[1] += residual * projectedValue;
 (*terms)[2] += lags[base + 3u];
 (*terms)[3] += projectedValue * projectedValue;
 let centeredLag = lags[base + 2u];
 (*terms)[4] += centeredLag * centeredLag;
 (*terms)[5] += centeredLag;
}`})),z.push(n(e,{id:`${a}-diagnostic-tests`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`pooled-panel-lm-tests`,invocationCount:1,bindings:[q(`sums`,V),q(`summary`,O),q(`fitStatus`,L,`read`,`u32`),q(`projectionStatus`,R,`read`,`u32`),q(`tests`,p.tests,`read_write`),q(`status`,p.status,`read_write`,`u32`)],declarations:`${c}\n${l}\n${o}\n${N}
fn upperChiSquareOne(statistic:f32)->f32 { return erfcValue(sqrt(max(0.0,statistic)*0.5)); }`,body:`status[statusOffset] = 1u;
${Array.from({length:6},(e,t)=>`tests[testsOffset + ${t}u] = getNaN();`).join(` `)}
if (fitStatus[fitStatusOffset] != 0u || projectionStatus[projectionStatusOffset] != 0u || summary[summaryOffset] != ${m}.0) { return; }
let residualLag = sums[sumsOffset]; let projectedScore = sums[sumsOffset + 1u];
let trace = sums[sumsOffset + 2u]; let projectedSquares = sums[sumsOffset + 3u];
let laggedFitSum = sums[sumsOffset + 5u];
let laggedFitSquares = sums[sumsOffset + 4u];
let variance = summary[summaryOffset + 3u]; let projectedInformation = projectedSquares / variance;
let information = projectedInformation + trace; status[statusOffset] = 2u;
// A residual norm at most 1e-6 of the projected input is numerical rank zero at f32 precision.
// In particular W1=1, Wx=-x must not turn QR/Cholesky roundoff into robust-test information.
if (!(variance > 0.0 && trace > 0.0 && projectedInformation > 0.0 && projectedSquares / laggedFitSquares > 1e-12) || !isFiniteBits(laggedFitSquares) || !isFiniteBits(laggedFitSum) || !isFiniteBits(projectedInformation) || !isFiniteBits(residualLag) || !isFiniteBits(projectedScore)) { return; }
// Normalize before squaring: response scale cancels here, before either square can overflow.
let errorScore = residualLag / variance;
let error = errorScore * errorScore / trace;
let lagContrast = projectedScore / variance;
let robustLag = lagContrast * lagContrast / projectedInformation;
let errorContrast = projectedInformation / information * (residualLag / variance) - trace / information * lagContrast;
let robustError = errorContrast * errorContrast / (trace * (projectedInformation/information));
if (!(error >= 0.0 && robustLag >= 0.0 && robustError >= 0.0) || !isFiniteBits(error) || !isFiniteBits(robustLag) || !isFiniteBits(robustError)) { return; }
let errorProbability=upperChiSquareOne(error);let lagProbability=upperChiSquareOne(robustLag);let robustProbability=upperChiSquareOne(robustError);
if (!isFiniteBits(errorProbability) || !isFiniteBits(lagProbability) || !isFiniteBits(robustProbability)) { return; }
tests[testsOffset] = error; tests[testsOffset + 1u] = errorProbability;
tests[testsOffset + 2u] = robustLag; tests[testsOffset + 3u] = lagProbability;
tests[testsOffset + 4u] = robustError; tests[testsOffset + 5u] = robustProbability;
status[statusOffset] = 0u;`})),z.push(...le(e,{id:a,predictorCount:s.predictorCount,predictors:s.predictors,response:s.response,diagnostics:p}));for(let[t,r]of(f.loss?[f.loss]:[]).entries())z.push(n(e,{id:`${a}-diagnostic-incomplete-${t}`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`pooled-diagnostic-incomplete`,invocationCount:6,bindings:[q(`flag`,r,`read`,`u32`),q(`tests`,p.tests,`read_write`),q(`status`,p.status,`read_write`,`u32`)],declarations:c,body:`if (flag[flagOffset] != 0u) { if (index == 0u) { status[statusOffset] = 1u; } tests[testsOffset + index] = getNaN(); }`}));return[...f.nodes,...z]}var J=`
fn normalizePanelAffineBits(value: u32) -> u32 {
  return select(value, 0u, (value & 0x7fffffffu) == 0u);
}
fn isPanelAffineNormal(value: u32) -> bool {
  let magnitude = value & 0x7fffffffu;
  let exponent = magnitude >> 23u;
  return magnitude == 0u || (exponent > 0u && exponent < 255u);
}`,de=`
fn panelParallel(a:vec2f,b:vec2f,c:vec2f,d:vec2f)->bool {
  var left = array<f32,8>(b.x,b.x,a.x,a.x,b.y,b.y,a.y,a.y);
  var right = array<f32,8>(d.y,-c.y,-d.y,c.y,-d.x,c.x,d.x,-c.x);
  var minimum = 100000; var maximum = -100000;
  for(var term=0u;term<8u;term++) {
    let x=bitcast<u32>(left[term]) & 0x7fffffffu; let y=bitcast<u32>(right[term]) & 0x7fffffffu;
    if(x==0u || y==0u){continue;}
    let exponent=i32(x>>23u)+i32(y>>23u)-300;
    minimum=min(minimum,exponent); maximum=max(maximum,exponent);
  }
  if(minimum>maximum){return true;} if(maximum-minimum>200){return false;}
  var positive:array<u32,8>; var negative:array<u32,8>;
  for(var term=0u;term<8u;term++) {
    let x=bitcast<u32>(left[term]); let y=bitcast<u32>(right[term]);
    if((x & 0x7fffffffu)==0u || (y & 0x7fffffffu)==0u){continue;}
    let product=multiply24((x & 0x7fffffu)|0x800000u,(y & 0x7fffffu)|0x800000u);
    let shift=u32(i32((x & 0x7fffffffu)>>23u)+i32((y & 0x7fffffffu)>>23u)-300-minimum);
    if(((x^y)>>31u)!=0u){accumulateShifted(&negative,product.x,product.y,shift);}
    else {accumulateShifted(&positive,product.x,product.y,shift);}
  }
  for(var word=0u;word<8u;word++){if(positive[word]!=negative[word]){return false;}}
  return true;
}`;function fe(e,t){let{tileCount:n}=d(e);return{"affine certificate partials":n*t,"affine certificate anchors":t,"affine certificate columns":t,"affine certificate flags":2}}function Y(e,t,r,a=!1){let o=r.response.length,{predictorCount:s,output:l,diagnostics:u}=r,{tileCount:f,tileRowCount:p}=d(o),m=i(e,`${t}-affine-partials`,`uint32`,f*s),h=i(e,`${t}-affine-anchors`,`uint32`,s),g=i(e,`${t}-affine-columns`,`uint32`,s),_=i(e,`${t}-affine-flags`,`uint32`,2),v=o/r.periodCount,y=e=>r.effects===`time`?`(${e} / ${v}u) * ${v}u`:`${e} % ${v}u`,b=e=>`vec2f(bitcast<f32>(predictorBits[predictorBitsOffset + (${e}) * ${s}u + column]),bitcast<f32>(responseBits[responseBitsOffset + (${e})]))`,x=[{name:`predictorBits`,view:r.predictors,type:`u32`,access:`read`},{name:`responseBits`,view:r.response,type:`u32`,access:`read`}],S=[n(e,{id:`${t}-affine-anchor-tiles`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-anchor-tiles`,invocationCount:f*s,workgroupSize:64,bindings:[x[0],{name:`partial`,view:m,type:`u32`,access:`read_write`}],declarations:J,body:a?`let column=index/${f}u; let tile=index%${f}u; var candidate=0xffffffffu;
for(var row=tile*${p}u;row<min((tile+1u)*${p}u,${o}u);row++) {
if(normalizePanelAffineBits(predictorBits[predictorBitsOffset+row*${s}u+column])!=normalizePanelAffineBits(predictorBits[predictorBitsOffset+(${y(`row`)})*${s}u+column])){candidate=min(candidate,row);}}
partial[partialOffset+index]=candidate;`:`let column = index / ${f}u;
let tile = index % ${f}u;
let first = normalizePanelAffineBits(predictorBits[predictorBitsOffset + column]);
var candidate = 0xffffffffu;
for (var row = tile * ${p}u; row < min((tile + 1u) * ${p}u, ${o}u); row++) {
  let value = normalizePanelAffineBits(predictorBits[predictorBitsOffset + row * ${s}u + column]);
  if (isPanelAffineNormal(value) && value != first) { candidate = min(candidate, row); }
}
partial[partialOffset + index] = candidate;`}),n(e,{id:`${t}-affine-anchor-merge`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-anchor-merge`,invocationCount:s,workgroupSize:64,bindings:[{name:`partial`,view:m,type:`u32`,access:`read`},{name:`anchors`,view:h,type:`u32`,access:`read_write`}],body:`var candidate = 0xffffffffu;
for (var tile = 0u; tile < ${f}u; tile++) { candidate = min(candidate, partial[partialOffset + index * ${f}u + tile]); }
anchors[anchorsOffset + index] = candidate;`}),n(e,{id:`${t}-affine-proof-tiles`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-proof-tiles`,invocationCount:f*s,workgroupSize:64,bindings:[...x,{name:`anchors`,view:h,type:`u32`,access:`read`},{name:`partial`,view:m,type:`u32`,access:`read_write`}],declarations:`${J}\n${F}\n${de}
fn supportedPanelRow(row:u32,column:u32)->bool {
return isPanelAffineNormal(predictorBits[predictorBitsOffset+row*${s}u+column]) && isPanelAffineNormal(responseBits[responseBitsOffset+row]);
}`,body:a?`let column=index/${f}u; let tile=index%${f}u; partial[partialOffset+index]=0u;
let anchor=anchors[anchorsOffset+column]; if(anchor>=${o}u){return;}
if(!supportedPanelRow(anchor,column) || !supportedPanelRow(${y(`anchor`)},column)){return;}
let first=${b(y(`anchor`))}; let second=${b(`anchor`)};
if(!isPanelAffineNormal(bitcast<u32>(first.x)) || !isPanelAffineNormal(bitcast<u32>(first.y)) || !isPanelAffineNormal(bitcast<u32>(second.x)) || !isPanelAffineNormal(bitcast<u32>(second.y))){return;}
for(var row=tile*${p}u;row<min((tile+1u)*${p}u,${o}u);row++) {
if(!supportedPanelRow(row,column) || !supportedPanelRow(${y(`row`)},column)){return;}
let base=${b(y(`row`))}; let current=${b(`row`)};
if(!isPanelAffineNormal(bitcast<u32>(base.x)) || !isPanelAffineNormal(bitcast<u32>(base.y)) || !isPanelAffineNormal(bitcast<u32>(current.x)) || !isPanelAffineNormal(bitcast<u32>(current.y)) || !panelParallel(first,second,base,current)){return;}}
partial[partialOffset+index]=1u;`:`let column = index / ${f}u;
let tile = index % ${f}u;
partial[partialOffset + index] = 0u;
let firstHorizontal = normalizePanelAffineBits(predictorBits[predictorBitsOffset + column]);
let firstVertical = normalizePanelAffineBits(responseBits[responseBitsOffset]);
if (!isPanelAffineNormal(firstHorizontal) || !isPanelAffineNormal(firstVertical)) { return; }
let first = vec2f(bitcast<f32>(firstHorizontal), bitcast<f32>(firstVertical));
let anchor = anchors[anchorsOffset + column];
var second = first;
if (anchor < ${o}u) {
  let horizontal = normalizePanelAffineBits(predictorBits[predictorBitsOffset + anchor * ${s}u + column]);
  let vertical = normalizePanelAffineBits(responseBits[responseBitsOffset + anchor]);
  if (!isPanelAffineNormal(horizontal) || !isPanelAffineNormal(vertical)) { return; }
  second = vec2f(bitcast<f32>(horizontal), bitcast<f32>(vertical));
}
for (var row = tile * ${p}u; row < min((tile + 1u) * ${p}u, ${o}u); row++) {
  let horizontal = normalizePanelAffineBits(predictorBits[predictorBitsOffset + row * ${s}u + column]);
  let vertical = normalizePanelAffineBits(responseBits[responseBitsOffset + row]);
  if (!isPanelAffineNormal(horizontal) || !isPanelAffineNormal(vertical)) { return; }
  if (anchor == 0xffffffffu) {
    if (horizontal != firstHorizontal || vertical != firstVertical) { return; }
  } else if (orientExact(first, second, vec2f(bitcast<f32>(horizontal), bitcast<f32>(vertical))) != 0) { return; }
}
partial[partialOffset + index] = 1u;`}),n(e,{id:`${t}-affine-proof-merge`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-proof-merge`,invocationCount:s,workgroupSize:64,bindings:[{name:`partial`,view:m,type:`u32`,access:`read`},{name:`columns`,view:g,type:`u32`,access:`read_write`}],body:`var certified = 1u;
for (var tile = 0u; tile < ${f}u; tile++) { certified &= partial[partialOffset + index * ${f}u + tile]; }
columns[columnsOffset + index] = certified;`}),n(e,{id:`${t}-affine-proof`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-proof`,invocationCount:1,bindings:[{name:`columns`,view:g,type:`u32`,access:`read`},{name:`flags`,view:_,type:`u32`,access:`read_write`}],body:`var certified = 0u;
for (var column = 0u; column < ${s}u; column++) { certified |= columns[columnsOffset + column]; }
flags[flagsOffset] = certified;
flags[flagsOffset + 1u] = 0u;`}),n(e,{id:`${t}-affine-reject-fit`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-reject-fit`,invocationCount:1,bindings:[{name:`flags`,view:_,type:`u32`,access:`read_write`},{name:`code`,view:l.status.code,type:`u32`,access:`read_write`},{name:`table`,view:l.table,type:`f32`,access:`read_write`},{name:`summary`,view:l.summary,type:`f32`,access:`read_write`},...l.status.converged?[{name:`converged`,view:l.status.converged,type:`u32`,access:`read_write`}]:[]],declarations:c,body:`if (flags[flagsOffset] == 0u || code[codeOffset] != 0u) { return; }
flags[flagsOffset + 1u] = 1u;
code[codeOffset] = 3u;
${l.status.converged?`converged[convergedOffset] = 0u;`:``}
for (var slot = 0u; slot < ${(s+2)*4}u; slot++) { table[tableOffset + slot] = getNaN(); }
for (var slot = 0u; slot < 22u; slot++) { summary[summaryOffset + slot] = getNaN(); }
summary[summaryOffset] = ${o}.0;`})];return u&&!a&&S.push(n(e,{id:`${t}-affine-reject-diagnostics`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-reject-diagnostics`,invocationCount:1,bindings:[{name:`flags`,view:_,type:`u32`,access:`read`},{name:`status`,view:u.status,type:`u32`,access:`read_write`},{name:`tests`,view:u.tests,type:`f32`,access:`read_write`}],declarations:c,body:`if (flags[flagsOffset] != 0u && status[statusOffset] == 0u) {
status[statusOffset] = 2u;
${Array.from({length:6},(e,t)=>`tests[testsOffset + ${t}u] = getNaN();`).join(`
`)}
}`})),l.residuals&&S.push(n(e,{id:`${t}-affine-reject-residuals`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`affine-reject-residuals`,invocationCount:o,bindings:[{name:`flags`,view:_,type:`u32`,access:`read`},{name:`residuals`,view:l.residuals,type:`f32`,access:`read_write`}],declarations:c,body:`if (flags[flagsOffset + 1u] != 0u) { residuals[residualsOffset + index] = getNaN(); }`})),a||S.push(...Y(e,`${t}-effects`,r,!0)),S}var X=`GPUSpatialPanelErrorMaximumLikelihood`,pe=4,Z=`
const BREAD_UNAVAILABLE: f32 = 0.0;
const BREAD_INVERSE: f32 = 1.0;
const BREAD_SCALED_FACTOR: f32 = 2.0;
`;function me(e,t,n=`output.clusteredCovariance.axis`){U(e,t===`entity`||t===`time`,`${n} must be 'entity' or 'time'`)}function Q(e,t,n,r,i){let a=i===`entity`?e:t,o=i===`entity`?t:e,s=d(o),c=d(e*t),l=d(a),u=n*(n+1)/2;return{clusterCount:a,clusterSize:o,scoreLayout:s,gramLayout:c,covarianceLayout:l,gramTermCount:u,breadLength:1+Math.max(r*n,n+u),covarianceTermCount:r*(r+1)/2,scoreCount:a*n}}function he(e,t,n,r,i){let a=Q(e,t,n,r,i);return{"clustered covariance filtered rows":e*t*(n+1),"clustered covariance profile residuals":e*t,"clustered covariance Gram partials":a.gramLayout.tileCount*a.gramTermCount,"clustered covariance Gram":a.gramTermCount,"clustered covariance bread":a.breadLength,"clustered covariance numerical failure":1,"clustered covariance score partials":a.scoreCount*a.scoreLayout.tileCount,"clustered covariance scores":a.scoreCount,"clustered covariance score offsets":a.scoreCount+1,"clustered covariance group sum offsets":a.clusterCount+1,"clustered covariance partials":a.covarianceLayout.tileCount*a.covarianceTermCount,"clustered covariance triangle":a.covarianceTermCount}}function ge(e,t){return 10+(t?514+2*e+pe:0)}function _e(e,a){let{id:o,entityCount:l,periodCount:d,predictorCount:f,designWidth:p,axis:m,clusterIds:h}=a,g=l*d,{clusterCount:_,clusterSize:v,scoreLayout:y,gramLayout:b,covarianceLayout:x,gramTermCount:S,breadLength:C,covarianceTermCount:w,scoreCount:T}=Q(l,d,p,f,m),E=`${o}-clustered-covariance`,D=(t,n)=>i(e,`${E}-${t}`,`float32`,n),O=D(`filtered`,g*(p+1)),k=D(`gram`,S),A=D(`bread`,C),j=i(e,`${E}-numerical-failure`,`uint32`,1),M=D(`score-partials`,T*y.tileCount),N=D(`scores`,T),P=i(e,`${E}-score-offsets`,`uint32`,T+1),F=D(`triangle`,w),I=r(2**(63-Math.ceil(Math.log2(_)/2))),L=t,R=(e,n)=>t(e,n,`read_write`),z=`const WIDTH: u32 = ${p}u;
const ROW_WIDTH: u32 = ${p+1}u;`,B=`fn triangleIndex(first: u32, second: u32) -> u32 {
  let high = max(first, second);
  return high * (high + 1u) / 2u + min(first, second);
}`,V=[n(e,{id:`${E}-filter`,operation:X,invocationCount:g,bindings:[L(`offsets`,a.offsets),L(`neighbors`,a.neighbors),L(`weights`,a.weights),L(`design`,a.predictors),L(`profileResiduals`,a.profileResiduals),L(`summary`,a.summary),L(`code`,a.code),R(`filtered`,O)],declarations:`${z}
fn designValue(row: u32, column: u32) -> f32 {
  if (column == 0u) { return 1.0; }
  if (column == WIDTH) { return profileResiduals[profileResidualsOffset + row]; }
  return design[designOffset + row * (WIDTH - 1u) + column - 1u];
}`,body:`let destination = filteredOffset + index * ROW_WIDTH;
  let lambda = summary[summaryOffset + 1u];
  if (code[codeOffset] != 0u) {
    for (var column = 0u; column < ROW_WIDTH; column++) {
      filtered[destination + column] = 0.0;
    }
    return;
  }
  var lagged: array<f32, ${p+1}>;
  let begin = offsets[offsetsOffset + index];
  let end = offsets[offsetsOffset + index + 1u];
  for (var edge = begin; edge < end; edge++) {
    let neighbor = neighbors[neighborsOffset + edge];
    if (neighbor >= ${g}u) { continue; }
    let weight = weights[weightsOffset + edge];
    for (var column = 0u; column < ROW_WIDTH; column++) {
      lagged[column] += weight * designValue(neighbor, column);
    }
  }
  for (var column = 0u; column < ROW_WIDTH; column++) {
    filtered[destination + column] = designValue(index, column) - lambda * lagged[column];
  }`}),...u(e,{id:`${E}-gram`,operation:X,variant:`filtered-gram`,rowCount:g,layout:b,sumCount:S,partial:D(`gram-partials`,b.tileCount*S),output:k,bindings:[L(`filtered`,O)],declarations:`${z}
fn accumulateRow(row: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let base = filteredOffset + row * ROW_WIDTH;
  for (var first = 0u; first < WIDTH; first++) {
    for (var second = 0u; second <= first; second++) {
      (*terms)[first * (first + 1u) / 2u + second] += filtered[base + first] * filtered[base + second];
    }
  }
}`}),n(e,{id:`${E}-bread`,operation:X,invocationCount:1,bindings:[L(`gram`,k),L(`code`,a.code),R(`bread`,A),R(`numericalFailure`,j)],declarations:`${z}
${Z}
${B}
${s}
${W(p)}
fn inverseEntryNeedsFactor(value: f32, firstScale: f32, secondScale: f32) -> bool {
  if (!isFiniteValue(value)) { return true; }
  if (value == 0.0) { return false; }
  let numerator = frexp(abs(value));
  let firstDivisor = frexp(firstScale);
  let secondDivisor = frexp(secondScale);
  let intermediate = frexp(numerator.fract / firstDivisor.fract);
  let quotient = frexp(intermediate.fract / secondDivisor.fract);
  let intermediateExponent = numerator.exp - firstDivisor.exp + intermediate.exp;
  // Route the highest exponent bin to the factor as well, leaving room for division rounding.
  return intermediateExponent > 127i || intermediateExponent - secondDivisor.exp + quotient.exp > 127i;
}`,body:`numericalFailure[numericalFailureOffset] = 0u;
  bread[breadOffset] = BREAD_UNAVAILABLE;
  if (code[codeOffset] != 0u) { return; }
  var scales: array<f32, ${p}>;
  for (var column = 0u; column < WIDTH; column++) {
    let diagonal = gram[gramOffset + triangleIndex(column, column)];
    if (!(diagonal > 0.0) || !isFiniteValue(diagonal)) { return; }
    scales[column] = sqrt(diagonal);
  }
  var factor: array<f32, ${p**2}>;
  for (var first = 0u; first < WIDTH; first++) {
    for (var second = 0u; second <= first; second++) {
      factor[first * WIDTH + second] = (gram[gramOffset + triangleIndex(first, second)] / scales[first]) / scales[second];
    }
  }
  if (!choleskyFactor_${p}(&factor)) { return; }
  for (var slope = 0u; slope < ${f}u; slope++) {
    var direction: array<f32, ${p}>;
    direction[slope + 1u] = 1.0;
    choleskySolve_${p}(&factor, &direction);
    for (var column = 0u; column < WIDTH; column++) {
      if (inverseEntryNeedsFactor(direction[column], scales[column], scales[slope + 1u])) {
        // The public fit applies this pivot limit to the normalized Gram. Recheck it before
        // using a fallback factor: roundoff can give a dependent column a positive pivot.
        for (var pivot = 0u; pivot < WIDTH; pivot++) {
          if (!(factor[pivot * WIDTH + pivot] >= ${r(re)})) {
            return;
          }
        }
        // Replace any partial inverse with the solve layout.
        for (var row = 0u; row < WIDTH; row++) {
          bread[breadOffset + 1u + row] = scales[row];
          for (var factorColumn = 0u; factorColumn <= row; factorColumn++) {
            bread[breadOffset + 1u + WIDTH + triangleIndex(row, factorColumn)] =
              factor[row * WIDTH + factorColumn];
          }
        }
        bread[breadOffset] = BREAD_SCALED_FACTOR;
        return;
      }
      let value = (direction[column] / scales[column]) / scales[slope + 1u];
      if (!isFiniteValue(value)) { return; }
      bread[breadOffset + 1u + slope * WIDTH + column] = value;
    }
  }
  bread[breadOffset] = BREAD_INVERSE;`}),n(e,{id:`${E}-score-tiles`,operation:X,invocationCount:_*y.tileCount,workgroupSize:64,bindings:[L(`filtered`,O),L(`bread`,A),L(`numericalFailure`,j,`atomic`),R(`scorePartials`,M)],declarations:`${z}
${Z}
fn scoreProductInRange(designValue: f32, innovation: f32) -> bool {
  let designBits = bitcast<u32>(designValue) & 0x7fffffffu;
  let innovationBits = bitcast<u32>(innovation) & 0x7fffffffu;
  let designExponent = designBits >> 23u;
  let innovationExponent = innovationBits >> 23u;
  if (designExponent == 255u || innovationExponent == 255u) { return false; }
  if (designBits == 0u || innovationBits == 0u) { return true; }
  let exponentSum = designExponent + innovationExponent;
  // For normal operands this bounds a nonzero product in [2^-126, 2^100). With at most
  // 2^24 rows, the upper bound leaves room for both tile and grouped score reductions.
  return designExponent > 0u && innovationExponent > 0u && exponentSum >= 128u && exponentSum <= 352u;
}`,body:`let cluster = index / ${y.tileCount}u;
  let first = (index % ${y.tileCount}u) * ${y.tileRowCount}u;
  let last = min(first + ${y.tileRowCount}u, ${v}u);
  let useFactor = bread[breadOffset] == BREAD_SCALED_FACTOR;
  var scoreOutOfRange = false;
  var terms: array<f32, ${p}>;
  for (var observation = first; observation < last; observation++) {
    let row = ${m===`entity`?`observation * ${l}u + cluster`:`cluster * ${l}u + observation`};
    let base = filteredOffset + row * ROW_WIDTH;
    let innovation = filtered[base + WIDTH];
    for (var column = 0u; column < WIDTH; column++) {
      if (useFactor && !scoreProductInRange(filtered[base + column], innovation)) {
        scoreOutOfRange = true;
        continue;
      }
      terms[column] += filtered[base + column] * innovation;
    }
  }
  if (scoreOutOfRange) { atomicStore(&numericalFailure[numericalFailureOffset], 1u); }
  for (var column = 0u; column < WIDTH; column++) {
    scorePartials[scorePartialsOffset + column * ${_*y.tileCount}u + index] = terms[column];
  }`}),n(e,{id:`${E}-score-offsets`,operation:X,invocationCount:T+1,bindings:[R(`scoreOffsets`,P)],body:`scoreOffsets[scoreOffsetsOffset + index] = index * ${y.tileCount}u;`}),...new te({id:`${E}-score-merge`,input:M,segmentOffsets:P,output:N,operation:`sum`}).getCommandNodes(e)],H=N,U;if(h){H=D(`grouped-scores`,T),U=i(e,`${E}-largest-cluster-id`,`uint32`,1);let t=(t,n)=>e.createDataView(t.buffer,{format:`float32`,length:_,byteOffset:n*_*4});V.push(...new ee({id:`${E}-check-cluster-ids`,input:h,output:U,operation:`max`}).getCommandNodes(e),...ne(e,{id:`${E}-group-scores`,operation:X,segmentCount:_,segmentKeys:h,reductions:Array.from({length:p},(e,n)=>({name:`column-${n}`,contributions:t(N,n),output:t(H,n)}))}))}return V.push(...u(e,{id:`${E}-sandwich`,operation:X,variant:`cluster-influence-outer-products`,rowCount:_,layout:x,sumCount:w,partial:D(`partials`,x.tileCount*w),output:F,bindings:[L(`score`,H),L(`bread`,A),L(`numericalFailure`,j,`atomic`)],declarations:`${z}
${Z}
${B}
${s}
${W(p)}
const MAXIMUM_SCALED_SCORE: f32 = ${r(2**60)};
const MAXIMUM_INFLUENCE: f32 = ${I};
fn solveScaledInfluence(cluster: u32, influence: ptr<function, array<f32, ${f}>>) -> bool {
  // With S = diag(sqrt(G_jj)), the stored factor is for S^-1 G S^-1.
  // Solve L L^T z = S^-1 s_g, then take the slope entries of S^-1 z.
  var factor: array<f32, ${p**2}>;
  var scaledScore: array<f32, ${p}>;
  for (var row = 0u; row < WIDTH; row++) {
    let clusterScore = score[scoreOffset + row * ROW_COUNT + cluster];
    let columnScale = bread[breadOffset + 1u + row];
    if (!(abs(clusterScore) <= MAXIMUM_SCALED_SCORE * columnScale)) { return false; }
    scaledScore[row] = clusterScore / columnScale;
    for (var column = 0u; column <= row; column++) {
      factor[row * WIDTH + column] = bread[breadOffset + 1u + WIDTH + triangleIndex(row, column)];
    }
  }
  var factorization = getCholeskyFactorization_${p}();
  if (!solveDenseCholesky_${p}(&factor, &factorization, &scaledScore)) { return false; }
  for (var slope = 0u; slope < ${f}u; slope++) {
    let column = slope + 1u;
    let columnScale = bread[breadOffset + 1u + column];
    if (!(abs(scaledScore[column]) <= MAXIMUM_INFLUENCE * columnScale)) { return false; }
    (*influence)[slope] = scaledScore[column] / columnScale;
  }
  return true;
}
fn accumulateRow(cluster: u32, terms: ptr<function, array<f32, TERM_COUNT>>) {
  let mode = bread[breadOffset];
  if (mode == BREAD_UNAVAILABLE) { return; }
  var influence: array<f32, ${f}>;
  if (mode == BREAD_SCALED_FACTOR) {
    if (!solveScaledInfluence(cluster, &influence)) {
      atomicStore(&numericalFailure[numericalFailureOffset], 1u);
      return;
    }
  } else {
    for (var slope = 0u; slope < ${f}u; slope++) {
      for (var column = 0u; column < WIDTH; column++) {
        influence[slope] += bread[breadOffset + 1u + slope * WIDTH + column] * score[scoreOffset + column * ROW_COUNT + cluster];
      }
    }
  }
  for (var first = 0u; first < ${f}u; first++) {
    for (var second = 0u; second <= first; second++) {
      (*terms)[first * (first + 1u) / 2u + second] += influence[first] * influence[second];
    }
  }
}`}),n(e,{id:`${E}-publish`,operation:X,invocationCount:1,bindings:[L(`bread`,A),L(`covariance`,F),L(`numericalFailure`,j),...U?[L(`largestClusterId`,U)]:[],R(`matrix`,a.matrix),R(`validity`,a.validity)],declarations:`${B}
${Z}
${c}
${s}`,body:`let mode = bread[breadOffset];
  var usable = (mode == BREAD_INVERSE || mode == BREAD_SCALED_FACTOR) &&
    numericalFailure[numericalFailureOffset] == 0u;
  ${U?`usable = usable && largestClusterId[largestClusterIdOffset] < ${_}u;`:``}
  for (var slot = 0u; slot < ${w}u; slot++) {
    usable = usable && isFiniteValue(covariance[covarianceOffset + slot]);
  }
  validity[validityOffset] = select(0u, 1u, usable);
  for (var first = 0u; first < ${f}u; first++) {
    for (var second = 0u; second < ${f}u; second++) {
      matrix[matrixOffset + first * ${f}u + second] =
        select(getNaN(), covariance[covarianceOffset + triangleIndex(first, second)], usable);
    }
  }`})),V}var $=f,ve=$,ye=class{id;props;estimatedCommandNodeCount;constructor(e){U(e.id??`spatial-panel-error-maximum-likelihood`,!(`exactSpectrumRepetitionCount`in e),`exactSpectrumRepetitionCount is not a panel prop; supply entityCount or entityCount * periodCount eigenvalues`),e=I(e,[`id`,`weights`,`predictors`,`response`,`predictorCount`,`periodCount`,`effects`,`maximumPower`,`traceMode`,`traceProbeCount`,`tailExtrapolation`,`logDeterminant`,`eigenvalues`,`traceParameters`,`tileRowCount`,`diagnostics`,`output`],[`table`,`summary`,`residuals`,`status`,`powerTraceStandardErrors`,`clusteredCovariance`],`spatial-panel-error-maximum-likelihood`);let t=e.output.clusteredCovariance?a(e.output.clusteredCovariance,[`axis`,`matrix`,`validity`,`clusterIds`]):void 0;e=Object.freeze({...e,output:Object.freeze({...e.output,...t?{clusteredCovariance:t}:{}}),diagnostics:e.diagnostics&&a(e.diagnostics,[`tests`,`status`])}),this.props=e,this.id=e.id??`spatial-panel-error-maximum-likelihood`,U(this.id,[`unit`,`time`,`twoWay`,`random`].includes(e.effects??`unit`),`effects must be 'unit', 'time', 'twoWay' or 'random'`),U(this.id,e.effects!==`random`,`effects 'random' with independent unit effects needs log|I + (phi^-2 - 1) A A'|, outside this bounded W trace series; use a dense random-effects spatial-error estimator`);let n=H(this.id,e.weights);x(this.id,`periodCount`,e.periodCount,2,ve),x(this.id,`rows`,n*e.periodCount,1,$),x(this.id,`edge capacity`,e.weights.neighbors.length*e.periodCount,1,4294967295);let r=e.maximumPower??128;x(this.id,`maximumPower`,r,2,256),x(this.id,`traceProbeCount`,e.traceProbeCount??64),U(this.id,e.traceMode===void 0||e.traceMode===`exact`||e.traceMode===`stochastic`,`traceMode must be 'exact' or 'stochastic'`);let i=n*e.periodCount;if(e.traceMode===`exact`&&x(this.id,`exact trace rows`,i,1,B),e.tailExtrapolation&&x(this.id,`maximumPower`,r,3,256),e.tileRowCount!==void 0&&x(this.id,`tileRowCount`,e.tileRowCount),e.eigenvalues&&U(this.id,e.eigenvalues.length===n||e.eigenvalues.length===i,`eigenvalues length ${e.eigenvalues.length} must equal entityCount ${n} or total panel rows ${i}`),R(this.id,e,e.eigenvalues?.length===n?n:i),z(this.id,`traceParameters`,e.traceParameters),this.estimatedCommandNodeCount=m(n*e.periodCount,r,e.traceMode,e.traceProbeCount)+6+15+(e.effects===`twoWay`?4:0)+ +(e.effects===`time`||e.effects===`twoWay`)+O(e.weights)+2+Number(!!e.diagnostics),this.estimatedCommandNodeCount+=e.diagnostics?se(i):0,t){me(this.id,t.axis);let n=e.effects===`time`||e.effects===`twoWay`?e.periodCount-1:0;this.estimatedCommandNodeCount+=1+ge(1+e.predictorCount+n,t.clusterIds!==void 0)}if(C(this.id,this.estimatedCommandNodeCount),x(this.id,`predictorCount`,e.predictorCount,1,15),(e.effects===`time`||e.effects===`twoWay`)&&U(this.id,e.predictorCount+e.periodCount-1<=15,`effects '${e.effects}' require predictorCount + periodCount - 1 <= 15 because period contrasts share the 16-column solve; use computeSpatialPanelErrorMaximumLikelihoodOnCPU for a larger period-effect design`),S(e.predictors,[`float32`],this.id),S(e.response,[`float32`],this.id),e.response.length!==n*e.periodCount||e.predictors.length!==e.response.length*e.predictorCount)throw Error(`${this.id}: balanced period-major panel required`);if(e.diagnostics&&(S(e.diagnostics.tests,[`float32`],this.id),S(e.diagnostics.status,[`uint32`],this.id),e.diagnostics.tests.length!==6||e.diagnostics.status.length!==1))throw Error(`${this.id}: diagnostic shape mismatch`);if(t)for(let[r,i,a,o]of[[`matrix`,t.matrix,`float32`,e.predictorCount**2],[`validity`,t.validity,`uint32`,1],...t.clusterIds===void 0?[]:[[`clusterIds`,t.clusterIds,`uint32`,t.axis===`entity`?n:e.periodCount]]]){let e=`output.clusteredCovariance.${r}`;b(this.id,e,i,o),S(i,[a],`${this.id} ${e}`,this.id)}for(let[t,n,a,o]of[[`output.table`,e.output.table,`float32`,(e.predictorCount+2)*4],[`output.summary`,e.output.summary,`float32`,22],[`output.residuals`,e.output.residuals,`float32`,i],[`output.status.code`,e.output.status.code,`uint32`,1],[`output.status.converged`,e.output.status.converged,`uint32`,1],[`output.powerTraceStandardErrors`,e.output.powerTraceStandardErrors,`float32`,r]])n&&(S(n,[a],`${this.id} ${t}`),U(this.id,n.length>=o,`${t} must hold at least ${o} rows`));let o={table:e.output.table,summary:e.output.summary,residuals:e.output.residuals,code:e.output.status.code,converged:e.output.status.converged,powerTraceStandardErrors:e.output.powerTraceStandardErrors,diagnosticTests:e.diagnostics?.tests,diagnosticStatus:e.diagnostics?.status,"output.clusteredCovariance.matrix":t?.matrix,"output.clusteredCovariance.validity":t?.validity};L(this.id,o,[[`table`,`summary`,`code`,`converged`],[`diagnosticTests`,`diagnosticStatus`],[`output.clusteredCovariance.matrix`,`output.clusteredCovariance.validity`]]),w(this.id,o,{predictors:e.predictors,response:e.response,eigenvalues:e.eigenvalues,traceParameters:e.traceParameters,offsets:e.weights.offsets,neighbors:e.weights.neighbors,weights:e.weights.weights,...Object.fromEntries(k(e.weights).map((e,t)=>[`weights completeness ${t}`,e])),"output.clusteredCovariance.clusterIds":t?.clusterIds})}getCommandNodes(e){let{props:t,id:r}=this;y(r,e,k(t.weights));let a=t.weights.offsets.length-1,o=t.response.length,s=t.weights.neighbors.length,l=t.effects===`time`||t.effects===`twoWay`,u=t.predictorCount+(l?t.periodCount-1:0),f=t.output.clusteredCovariance;f&&(y(r,e,[f.matrix,f.validity,f.clusterIds]),p(e.device,r,he(a,t.periodCount,u+1,t.predictorCount,f.axis))),p(e.device,r,fe(o,t.predictorCount)),V(e,r,{predictors:t.predictors,response:t.response,offsets:t.weights.offsets,neighbors:t.weights.neighbors,weights:t.weights.weights,overflow:t.weights.status?.overflow,candidateOverflow:t.weights.status?.candidateOverflow,...Object.fromEntries(k(t.weights).map((e,t)=>[`completeness ${t}`,e])),eigenvalues:t.eigenvalues,traceParameters:t.traceParameters,table:t.output.table,summary:t.output.summary,residuals:t.output.residuals,code:t.output.status.code,converged:t.output.status.converged,powerTraceStandardErrors:t.output.powerTraceStandardErrors,diagnosticTests:t.diagnostics?.tests,diagnosticStatus:t.diagnostics?.status,"output.clusteredCovariance.matrix":f?.matrix,"output.clusteredCovariance.validity":f?.validity,"output.clusteredCovariance.clusterIds":f?.clusterIds});let m=j(a,t.periodCount,t.predictorCount,t.effects===`time`?`time`:`unit`),b=j(a,t.periodCount,t.predictorCount,`time`);for(let[n,i]of[[`expanded offsets`,o+1],[`expanded neighbors/weights`,s*t.periodCount],[`within predictors`,t.predictors.length],[`within response`,o],[`panel mean partials`,m.partialLength],[`panel means`,m.meanLength],...l?[[`period mean partials`,b.partialLength],[`period means`,b.meanLength],[`period profile predictors`,o*u],[`period profile table`,(u+2)*4]]:[],...t.diagnostics?[[`diagnostic lags`,o*4+1],...Object.entries(G(o,t.predictorCount)),[`diagnostic sum partials`,d(o).tileCount*6],[`diagnostic sums`,6]]:[]])v(e.device,r,n,i*4,`reduce panel dimensions or edge capacity`);p(e.device,r,h({...t,predictorCount:u,rowCount:o,edgeCount:s*t.periodCount})),t.diagnostics&&p(e.device,r,T(o,t.predictorCount));let x=D(e,`${r}-entity`,t.weights),S=i(e,`${r}-offsets`,`uint32`,o+1),C=i(e,`${r}-neighbors`,`uint32`,s*t.periodCount),w=i(e,`${r}-weights`,`float32`,s*t.periodCount),E=i(e,`${r}-within-predictors`,`float32`,t.predictors.length),O=i(e,`${r}-within-response`,`float32`,o),M=t.effects===`twoWay`?i(e,`${r}-unit-predictors`,`float32`,t.predictors.length):E,N=t.effects===`twoWay`?i(e,`${r}-unit-response`,`float32`,o):O,P=l?i(e,`${r}-profile-predictors`,`float32`,o*u):E,F=l?i(e,`${r}-profile-table`,`float32`,(u+2)*4):t.output.table,I=f?i(e,`${r}-clustered-covariance-residuals`,`float32`,o):void 0;return[...x.nodes,...t.diagnostics?ue(e,this,x.loss):[],n(e,{id:`${r}-weights`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`time-block-weights`,invocationCount:o+1,bindings:[{name:`sourceOffsets`,view:t.weights.offsets,type:`u32`,access:`read`},{name:`sourceNeighbors`,view:t.weights.neighbors,type:`u32`,access:`read`},{name:`sourceWeights`,view:t.weights.weights,type:`f32`,access:`read`},{name:`offsets`,view:S,type:`u32`,access:`read_write`},{name:`neighbors`,view:C,type:`u32`,access:`read_write`},{name:`weights`,view:w,type:`f32`,access:`read_write`}],body:`let edges = min(sourceOffsets[sourceOffsetsOffset + ${a}u], ${s}u);
if (index == ${o}u) { offsets[offsetsOffset + index] = ${t.periodCount}u * edges; return; }
let period = index / ${a}u; let entity = index % ${a}u; let begin = min(sourceOffsets[sourceOffsetsOffset + entity], edges); let end = min(sourceOffsets[sourceOffsetsOffset + entity + 1u], edges);
offsets[offsetsOffset + index] = period * edges + begin;
for (var slot = begin; slot < end; slot++) { let destination = period * edges + slot; let neighbor = sourceNeighbors[sourceNeighborsOffset + slot]; neighbors[neighborsOffset + destination] = select(${o}u, period * ${a}u + neighbor, neighbor < ${a}u); weights[weightsOffset + destination] = sourceWeights[sourceWeightsOffset + slot]; }`}),...A(e,{id:r,entityCount:a,periodCount:t.periodCount,predictorCount:t.predictorCount,effects:t.effects===`time`?`time`:`unit`,predictors:t.predictors,response:t.response,overflow:x.loss,output:{predictors:M,response:N}}),...t.effects===`twoWay`?A(e,{id:`${r}-time`,entityCount:a,periodCount:t.periodCount,predictorCount:t.predictorCount,effects:`time`,predictors:M,response:N,output:{predictors:E,response:O}}):[],...l?[n(e,{id:`${r}-period-profile`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`period-profile`,invocationCount:o,bindings:[{name:`source`,view:E,type:`f32`,access:`read`},{name:`design`,view:P,type:`f32`,access:`read_write`}],body:`for (var column = 0u; column < ${u}u; column++) {
  var value = 0.0;
  if (column < ${t.predictorCount}u) { value = source[sourceOffset + index * ${t.predictorCount}u + column]; }
  else { value = select(0.0, 1.0, index / ${a}u == column - ${t.predictorCount}u); }
  design[designOffset + index * ${u}u + column] = value;
}`})]:[],...new _(g({...t,id:`${r}-error`,predictorCount:u,predictors:P,response:O,output:{...t.output,table:F},weights:{offsets:S,neighbors:C,weights:w,status:x.loss?{overflow:x.loss}:void 0}},t.eigenvalues?.length===a?t.periodCount:1,I)).getCommandNodes(e),n(e,{id:`${r}-finish`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,variant:`absorbed-intercept`,invocationCount:(t.predictorCount+2)*4,bindings:[...l?[{name:`profileTable`,view:F,type:`f32`,access:`read`}]:[],{name:`table`,view:t.output.table,type:`f32`,access:`read_write`},{name:`summary`,view:t.output.summary,type:`f32`,access:`read_write`}],declarations:c,body:`if (index < 4u) { table[tableOffset + index] = getNaN(); }
${l?`else {
let source = select(index, ${(u+1)*4}u + index % 4u, index >= ${(t.predictorCount+1)*4}u);
table[tableOffset + index] = profileTable[profileTableOffset + source];
}`:``}
if (index == 0u) { summary[summaryOffset + 4u] = getNaN(); summary[summaryOffset + 5u] = getNaN(); }`}),...Y(e,r,t),...f&&I?_e(e,{...f,id:r,entityCount:a,periodCount:t.periodCount,predictorCount:t.predictorCount,designWidth:u+1,offsets:S,neighbors:C,weights:w,predictors:P,profileResiduals:I,summary:t.output.summary,code:t.output.status.code}):[],...x.loss&&t.diagnostics?[n(e,{id:`${r}-diagnostic-loss-final`,operation:`GPUSpatialPanelErrorMaximumLikelihood`,invocationCount:6,bindings:[{name:`loss`,view:x.loss,type:`u32`,access:`read`},{name:`tests`,view:t.diagnostics.tests,type:`f32`,access:`read_write`},{name:`status`,view:t.diagnostics.status,type:`u32`,access:`read_write`}],declarations:c,body:`if (loss[lossOffset] != 0u) { tests[testsOffset + index] = getNaN(); if (index == 0u) { status[statusOffset] = 1u; } }`})]:[]]}},be=M({parameters:ie,caption:`Panel error model by maximum likelihood: estimates (bars) against the truth (dots).`,process:`error`,addOperation:({builder:e,weights:t,predictors:n,response:r,periodCount:i,residuals:a})=>{let o=e.allocate(`table`,`float32`,16);return e.graph.add(new ye({weights:t,periodCount:i,predictors:n.view,predictorCount:2,response:r.view,maximumPower:24,output:{status:{code:e.allocate(`status`,`uint32`,1).view},table:o.view,summary:e.allocate(`summary`,`float32`,32).view,residuals:a.view}})),{source:o,columnCount:4,truthOf:e=>[...ae,e]}}});export{be as default};