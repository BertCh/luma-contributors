import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./spatial-autocorrelation-construction-DBVeTCDY.js";import{d as n,v as r,y as i}from"./construction-snapshot-DoJVhTks.js";import{s as a,u as o}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as s,_ as c,j as l,w as u,x as d}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as f,t as p}from"./gpu-multiple-testing-adjustment-Bdt7ypnU.js";import{t as m}from"./spatial-statistics-row-dispatch-Dz7Fnm-0.js";import{i as h,s as g}from"./graph-chunk-dispatch-DLy3DHz3.js";import{a as _,c as v,f as y,i as b,l as x,n as S,o as C,s as w,t as T}from"./spatial-autocorrelation-kernels-Ugacgch5.js";import{a as E,t as D}from"./gpu-chunked-spatial-weights-CffV9fvY.js";import{o as O,s as k}from"./spatial-weights-PUAK1p6Y.js";import{n as A,t as j}from"./spatial-autocorrelation-status-DkvvXSem.js";var M=2**-126;function N(t,n){d(t,`selfWeight`,n,0),e(t,n===0||Math.fround(n)>=M,`selfWeight must be 0 (Gi) or round to a finite normal float32 >= ${M} (Gi*)`)}function P(e={},t=new Float32Array(1)){let n=`getGPUHotSpotAnalysisParameterValues`;return c(n,`target.length`,t.length,1),N(n,e.selfWeight??1),t[0]=e.selfWeight??1,t}var F=8,I=`GPUHotSpotAnalysis`,L=class{id;props;multipleTesting;islands;minimumNeighbors;selfWeightValues;constructor(e){let n=`hot-spot-analysis`;e=t(e,{kind:`analytic`,defaultId:n}),this.id=e.id??n,this.props=e;let a=this.id;this.islands=k(a,e.islands),this.minimumNeighbors=_(a,e.minimumNeighbors),this.multipleTesting=f(a,e.multipleTesting);let o=w({...e,id:a,globalCounts:e.output.globalCounts,globalStatistics:e.output.globalStatistics}),s=e.selfWeight??1;typeof s==`number`?(N(a,s),this.selfWeightValues=P({selfWeight:s})):(l(s,[`float32`],`${a} selfWeight`),c(a,`selfWeight.length`,s.length,1)),i(e.output.zScores,[`float32`],`${a} zScores`),e.output.bins&&i(e.output.bins,[`sint32`],`${a} bins`),e.output.pValues&&i(e.output.pValues,[`float32`],`${a} pValues`),e.output.adjustedPValues&&i(e.output.adjustedPValues,[`float32`],`${a} adjustedPValues`),e.output.neighborCounts&&r(e.output.neighborCounts,`${a} neighborCounts`);for(let[t,n]of[[`zScores`,e.output.zScores],[`bins`,e.output.bins],[`pValues`,e.output.pValues],[`adjustedPValues`,e.output.adjustedPValues],[`neighborCounts`,e.output.neighborCounts]])if(n&&n.length!==o)throw Error(`${a} ${t} length must equal the weights row count`);A(a,e.output.status,[e.output.zScores,e.output.pValues,e.output.adjustedPValues,e.output.neighborCounts,e.output.globalStatistics,e.output.globalCounts,e.output.bins]),u(a,[e.output.zScores,e.output.bins,e.output.pValues,e.output.adjustedPValues,e.output.neighborCounts,e.output.globalStatistics,e.output.globalCounts,...Object.values(e.output.status??{})],[...E(e.weights),e.weights.status?.overflow,e.weights.status?.candidateOverflow,e.values,e.parameters,typeof e.selfWeight==`object`?e.selfWeight:void 0,e.mask]),h(a,{zScores:e.output.zScores,bins:e.output.bins,pValues:e.output.pValues,adjustedPValues:e.output.adjustedPValues,neighborCounts:e.output.neighborCounts,globalCounts:e.output.globalCounts,globalStatistics:e.output.globalStatistics,...Object.fromEntries(Object.entries(e.output.status??{}).map(([e,t])=>[`status.${e}`,t])),status:void 0})}getInferenceMetadata(e={}){return y(e),{alternative:`two-sided`,permutationCount:0,multipleTesting:this.multipleTesting,testedRowsDefinition:`included rows with at least ${this.minimumNeighbors} active neighbor${this.minimumNeighbors===1?``:`s`}${this.islands===`exclude`?` (islands excluded)`:``} and a defined z-score`}}getCommandNodes(e){let{id:t,props:r}=this,{weights:i,parameters:c}=r,{zScores:l}=r.output,u=D(i);s(t,e,[...E(i),i.status?.overflow,i.status?.candidateOverflow,r.values,c,typeof r.selfWeight==`object`?r.selfWeight:void 0,r.mask,l,r.output.bins,r.output.pValues,r.output.adjustedPValues,r.output.neighborCounts,r.output.globalStatistics,r.output.globalCounts,...Object.values(r.output.status??{})]),C(e,{...r,id:t},[r.output.zScores,r.output.pValues,r.output.adjustedPValues,r.output.neighborCounts,r.output.globalStatistics,r.output.globalCounts,r.output.bins,...Object.values(r.output.status??{}),typeof r.selfWeight==`object`?r.selfWeight:void 0]);let d=j(e,t,I,r),f=g(e,`${t}-self-weight-parameters`,this.selfWeightValues??r.selfWeight),h=r.values.length,_=S(e,{...r,globalCounts:r.output.globalCounts,globalStatistics:r.output.globalStatistics,id:t,islands:this.islands,operation:I}),y=[...d,..._.nodes,...f.nodes],w=T,k=[{name:`selfWeightParameters`,view:f.parameters,type:`f32`,access:`read`},{name:`statistics`,view:_.statistics,type:`f32`,access:`read`},{name:`counts`,view:_.counts,type:`u32`,access:`read`},{name:`zScores`,view:l,type:`f32`,access:`read_write`}];r.output.neighborCounts&&k.push({name:`neighborCounts`,view:r.output.neighborCounts,type:`u32`,access:`read_write`});let A=this.multipleTesting!==`none`,M=!!(r.output.bins||r.output.pValues||r.output.adjustedPValues),N=A&&!!(r.output.bins||r.output.adjustedPValues),P=Number(!!r.output.bins)+Number(!!r.output.pValues)+Number(!!r.output.adjustedPValues),L=M&&!N&&k.length+3+P<=F,R=N?r.output.pValues??n(e,`${t}-p-values`,`float32`,h):void 0,z=N?r.output.adjustedPValues??n(e,`${t}-adjusted-p-values`,`float32`,h):void 0,[B,V,H]=v.map(o),[U,W,G]=x.map(o),K=[];r.output.bins&&K.push({name:`bins`,view:r.output.bins,type:`i32`,access:`read_write`}),r.output.pValues&&K.push({name:`pValues`,view:r.output.pValues,type:`f32`,access:`read_write`}),r.output.adjustedPValues&&K.push({name:`adjustedPValues`,view:r.output.adjustedPValues,type:`f32`,access:`read_write`});let q=`let finite = isFiniteFloat(zScore);
  var level = 0;
  if (finite) {
    let absoluteZ = abs(zScore);
    level = select(select(select(0, 1, absoluteZ >= ${B}), 2, absoluteZ >= ${V}), 3, absoluteZ >= ${H});
  }
  ${r.output.bins?`bins[binsOffset + index] = select(level, -level, zScore < 0.0);`:``}
  ${r.output.pValues||r.output.adjustedPValues?`let pValue = select(getQuietNaN(index), getTwoSidedPValue(zScore), finite);
  ${r.output.pValues?`pValues[pValuesOffset + index] = pValue;`:``}
  ${r.output.adjustedPValues?`adjustedPValues[adjustedPValuesOffset + index] = pValue;`:``}`:``}`;return L&&k.push(...K),y.push(...u.map(n=>m(e,{rowBase:n.rowStart,id:`${t}-neighbors${n.idSuffix}`,operation:I,variant:`gi${L?`-classify`:``}${N?`-p-value`:``}`,bindings:[{name:`offsets`,view:n.weights.offsets,type:`u32`,access:`read`},{name:`neighbors`,view:n.weights.neighbors,type:`u32`,access:`read`},{name:`weights`,view:n.weights.weights,type:`f32`,access:`read`},...k],invocationCount:n.rowCount,declarations:`${w}
const MOMENTS: u32 = ${h}u;
const ROWS: u32 = ${h}u;
const MINIMUM_NEIGHBORS: u32 = ${this.minimumNeighbors}u;
const STANDARDIZE: bool = ${O(i)};`,body:`let centered = statistics[statisticsOffset + index];
  var zScore = getQuietNaN(index);
  var neighborCount = 0u;
  if (isFiniteFloat(centered)) {
    var weightedSum = 0.0;
    var weightSum = 0.0;
    var squareSum = 0.0;
    var minimumWeight = 3.402823466e38; var maximumWeight = 0.0;
    ${b(`weightedSum += weight * statistics[statisticsOffset + neighbor];
      minimumWeight = min(minimumWeight, weight); maximumWeight = max(maximumWeight, weight);
      weightSum += weight;
      squareSum += weight * weight;
      neighborCount++;`,`WEIGHTS_ROW_START`)}
    if (STANDARDIZE && weightSum > 0.0) {
      // Row-standardized weights are divided by what remains of their row sum.
      weightedSum = weightedSum / weightSum;
      squareSum = squareSum / (weightSum * weightSum);
      weightSum = 1.0;
    }
    let exactCount = counts[countsOffset];
    let count = f32(exactCount);
    let variance = statistics[statisticsOffset + MOMENTS + 2u];
    if (neighborCount >= MINIMUM_NEIGHBORS) {
      let selfWeight = selfWeightParameters[selfWeightParametersOffset];
      if (selfWeight == 0.0) {
      // Ord-Getis Gi: standardize with the n - 1 other observations. The centered values of the
      // population sum to zero, so the others sum to -centered.
      let othersCount = max(exactCount, 1u) - 1u;
      let constantWeightPopulation = neighborCount == othersCount && minimumWeight == maximumWeight;
      let others = f32(othersCount);
      let sumOfSquares = statistics[statisticsOffset + MOMENTS + 3u];
      let otherMean = divideBySpatialCount(-centered, othersCount);
      let otherVariance = divideBySpatialCount(sumOfSquares - centered * centered, othersCount) - otherMean * otherMean;
      let constantOthers = (statistics[statisticsOffset + MOMENTS + 8u] != 0.0 && centered == statistics[statisticsOffset + MOMENTS + 7u]) || (statistics[statisticsOffset + MOMENTS + 9u] != 0.0 && centered == statistics[statisticsOffset + MOMENTS + 6u]);
      let spread = divideBySpatialCount(multiplyBySpatialCount(squareSum, othersCount) - weightSum * weightSum, max(othersCount, 1u) - 1u);
      if (others >= 2.0 && !constantOthers && !constantWeightPopulation && otherVariance > 0.0 && spread > 0.0 && isFiniteFloat(spread)) {
        zScore = (weightedSum - weightSum * otherMean) / (sqrt(otherVariance) * sqrt(spread));
      }
      } else {
      weightedSum += selfWeight * centered;
      weightSum += selfWeight;
      squareSum += selfWeight * selfWeight;
      let spread = divideBySpatialCount(multiplyBySpatialCount(squareSum, exactCount) - weightSum * weightSum, max(exactCount, 1u) - 1u);
      if (count >= 2.0 && variance > 0.0 && spread > 0.0 && isFiniteFloat(spread)) {
        zScore = weightedSum / (sqrt(variance) * sqrt(spread));
      }
      }
    }
  }
  zScores[zScoresOffset + index] = zScore;
  ${r.output.neighborCounts?`neighborCounts[neighborCountsOffset + index] = neighborCount;`:``}
  
  ${L?q:``}`}))),M&&!N&&!L&&y.push(a(e,{id:`${t}-classify`,operation:I,variant:`classify`,bindings:[{name:`zScores`,view:l,type:`f32`,access:`read`},...K],invocationCount:h,declarations:w,body:`let zScore = zScores[zScoresOffset + index];
  ${q}`})),R&&y.push(a(e,{id:`${t}-analytic-p-values`,operation:I,invocationCount:h,bindings:[{name:`zScores`,view:l,type:`f32`,access:`read`},{name:`pValues`,view:R,type:`f32`,access:`read_write`}],declarations:T,body:`let score = zScores[zScoresOffset + index];
  pValues[pValuesOffset + index] = select(getQuietNaN(index), getTwoSidedPValue(score), isFiniteFloat(score));`})),N&&y.push(...new p({id:`${t}-multiple-testing`,pValues:R,method:this.multipleTesting,output:{adjustedPValues:z}}).getCommandNodes(e)),!N||!r.output.bins||y.push(a(e,{id:`${t}-classify`,operation:I,variant:`classify-adjusted`,bindings:[{name:`zScores`,view:l,type:`f32`,access:`read`},{name:`adjustedPValues`,view:z,type:`f32`,access:`read`},{name:`bins`,view:r.output.bins,type:`i32`,access:`read_write`}],invocationCount:h,declarations:T,body:`let zScore = zScores[zScoresOffset + index];
  let adjusted = adjustedPValues[adjustedPValuesOffset + index];
  var level = 0;
  if (isFiniteFloat(zScore) && isFiniteFloat(adjusted)) {
    level = select(select(select(0, 1, adjusted <= ${U}), 2, adjusted <= ${W}), 3, adjusted <= ${G});
  }
  bins[binsOffset + index] = select(level, -level, zScore < 0.0);`})),y}};export{L as t};