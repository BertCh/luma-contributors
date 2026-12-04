import{i as e}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as t,n,r,v as i}from"./construction-snapshot-DoJVhTks.js";import{n as a}from"./wgsl-common-BKrfDSni.js";import{f as o,l as s}from"./analysis-validation-error-CvcPbFHS.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as l,_ as u,j as d,u as f,w as p}from"./gpu-contributor-utils-OuVhDNj4.js";import{i as m,n as h,r as g}from"./pair-histogram-BBoOYX8Q.js";import{n as _,t as v}from"./pair-statistics-fixed-point-unit-NgH0Lkr_.js";import{t as y}from"./pair-statistics-preflight-CnjLdCbY.js";import{c as b,i as x,l as S,s as ee,t as C,u as w}from"./pair-statistics-grid-CQCoViRy.js";import{n as T}from"./pair-statistics-parameters-DcwX4ITx.js";import{b as E,s as D}from"./spatial-context-DmS4L1rK.js";import{n as O}from"./status-MPS6789t.js";import{n as k}from"./study-window-BV5H7ru0.js";import{n as A}from"./define-run-CmSjKmXo.js";import{c as j,i as M,l as N,n as P,o as F,s as I,t as L}from"./distance-probe-BWvFM22x.js";import{a as R,h as z}from"./helpers-Drz5mMx0.js";import{Vm as B}from"./entry-preview-BpX85BBF.js";var V=4294967295;function H(e,t=new Float32Array(8)){if(t.length<8)throw Error(`GPUSpatialCorrelogram target must hold 8 elements`);T(`GPUSpatialCorrelogram`,e.bounds,e.maximumDistance);let n=e.varianceAssumption??`randomization`;if(n!==`normality`&&n!==`randomization`)throw Error(`GPUSpatialCorrelogram varianceAssumption must be normality or randomization`);return t.set([...e.bounds===`study-window`?[NaN,NaN,NaN,NaN]:e.bounds,e.maximumDistance,+(n===`randomization`),0,0]),t}var U=`GPUSpatialCorrelogram`,W=Object.freeze({...D,measure:`distance`}),G=64,K=16777216,q=8,te=1e-4,J=4,ne=class{id;props;spatialContext;studyWindow;bandMode;constructor(t){let a=n(t,[`id`,`spatialContext`,`studyWindow`,`positions`,`values`,`parameters`,`gridSize`,`bandCount`,`bandMode`,`mask`,`output`]),c=a.id??`spatial-correlogram`,l=n(a.output,[`moransI`,`zScores`,`pValues`,`expectedI`,`varianceI`,`pairCounts`,`peakBands`,`statistics`,`status`]),h={...a,gridSize:Object.freeze([...a.gridSize]),output:Object.freeze({...l,...l.status&&{status:r(c,l.status,[`overflow`])}})};this.id=c,this.spatialContext=E(c,h.spatialContext,W),this.props=Object.freeze({...h,...h.spatialContext?{spatialContext:this.spatialContext}:{}}),this.studyWindow=k(c,h.studyWindow,this.spatialContext),S(c,{...h,parameterLength:8});let g=h.bandMode??`cumulative`;if(g!==`cumulative`&&g!==`annulus`)throw Error(`${c} bandMode must be cumulative or annulus`);this.bandMode=g;let{bandCount:_,output:v}=h;u(c,`bandCount`,_,1,G),m(c,_,q),v.status?.overflow&&O(c,{overflow:v.status?.overflow});for(let[e,t]of[[`output.moransI`,v.moransI],[`output.zScores`,v.zScores],[`output.pValues`,v.pValues],[`output.expectedI`,v.expectedI],[`output.varianceI`,v.varianceI]])if(t&&(d(t,[`float32`],`${c} ${e}`),t.length<_))throw Error(`${c} ${e} must hold bandCount rows`);if(v.pairCounts&&(i(v.pairCounts,`${c} output.pairCounts`),v.pairCounts.length<_))throw Error(`${c} output.pairCounts must hold bandCount rows`);if(v.peakBands&&(i(v.peakBands,`${c} output.peakBands`),v.peakBands.length<2))throw Error(`${c} output.peakBands must hold 2 rows`);if(v.statistics&&(d(v.statistics,[`float32`],`${c} output.statistics`),v.statistics.length<5))throw Error(`${c} output.statistics must hold 5 rows`);{let t={moransI:v.moransI,zScores:v.zScores,pValues:v.pValues,expectedI:v.expectedI,varianceI:v.varianceI,pairCounts:v.pairCounts,peakBands:v.peakBands,statistics:v.statistics,overflow:v.status?.overflow},n=[[v.moransI,v.zScores,v.pValues,v.expectedI,v.varianceI,v.pairCounts]],r=Object.values(t).flatMap(e=>e?f(e):[]).map(e=>new s(e.buffer,{format:`uint32`,length:e.length*e.rowByteLength/4,byteOffset:e.byteOffset,byteStride:4,rowByteLength:4})),i=r.reduce((e,t)=>e+t.length,0);e(c,{outputs:new o({id:`${c}-writable-ranges`,name:`outputs`,format:`uint32`,length:i,valueLength:i,stride:1,byteStride:4,rowByteLength:4,data:r})});for(let t of n)e(c,Object.fromEntries(t.map((e,t)=>[String(t),e])))}p(c,[v.moransI,v.zScores,v.pValues,v.expectedI,v.varianceI,v.pairCounts,v.peakBands,v.statistics,v.status?.overflow],[h.positions,h.values,h.parameters,h.mask])}getCommandNodes(e){let{id:n,props:r,bandMode:i}=this,{positions:a,parameters:o,gridSize:s,bandCount:u,output:d}=r;w(n,e.device,a.length),l(n,e,[a,r.values,o,r.mask,d.moransI,d.zScores,d.pValues,d.expectedI,d.varianceI,d.pairCounts,d.peakBands,d.statistics,d.status?.overflow]);let f=a.length,p=i===`cumulative`,m=this.studyWindow===`rectangle`?void 0:this.studyWindow.getViews(e);m&&l(n,e,[m.edges,m.summary,m.slabs.params,m.slabs.slabOffsets,m.slabs.slabEntries,m.sampleCells,m.sampleCellCount,m.packed]),y(e,n,{views:{positions:a,values:r.values,mask:r.mask,parameters:o,moransI:d.moransI,zScores:d.zScores,pValues:d.pValues,expectedI:d.expectedI,varianceI:d.varianceI,pairCounts:d.pairCounts,peakBands:d.peakBands,statistics:d.statistics,overflow:d.status?.overflow,studyWindow:m?.packed},rows:f,gridSize:s,slots:u,channels:q,moments:!0,unitVariance:!0,additionalScratch:{bandResults:u*J}});let S=m?b(e,{id:n,operation:U,parameters:o,parameterLength:o.length,window:m}):void 0,T=S?.parameters??o,E=x(e,{id:n,operation:U,positions:a,parameters:T,gridSize:s,values:r.values,statisticsScratch:{ownerId:n,recordedGraphId:n===`spatial-correlogram`?`gpu-dataframe.spatial-correlogram`:void 0},mask:r.mask,studyWindow:m}),D=E.statistics,O=[...S?.nodes??[],...E.nodes],k=_(e,{id:n,operation:U,values:r.values,mask:r.mask,population:{cellKeys:E.cellKeys,cellCount:s[0]*s[1]},statistics:D});O.push(...k.nodes);let A=k.unitVariance,j=`
fn getCorrelogramMomentPower(sumOfSquares: f32) -> i32 {
  // Preserve ordinary arithmetic; at extreme magnitudes scale both M2 and
  // each centered value by the same exact binary power before forming M4/M2^2.
  if (sumOfSquares > 0.0 && (sumOfSquares < ${2**-32} || sumOfSquares > ${2**32})) {
    return frexp(sumOfSquares).exp / 2;
  }
  return 0;
}`,M=`${v}
${j}
const MOMENTS: u32 = ${f}u;
const BAND_COUNT: u32 = ${u}u;
const PRODUCT_UNITS_PER_VARIANCE: f32 = ${K}.0;
const LARGE_TERM_UNIT: f32 = 4096.0;

// Fixed-point units per unit of product, from the typical magnitude (the variance), not the maximum.
fn getProductScale() -> f32 {
  let unitVariance = unitVarianceView[unitVarianceViewOffset];
  return getPairStatisticsFixedPointScale(unitVariance, i32(unitVarianceView[unitVarianceViewOffset + 1u]));
}`,N=t(e,`${n}-fourth-terms`,`float32`,f),P=t(e,`${n}-fourth-total`,`float32`,1);O.push(c(e,{id:`${n}-fourth-terms`,operation:U,variant:`fourth-terms`,bindings:[{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`fourthTerms`,view:N,type:`f32`,access:`read_write`}],invocationCount:f,declarations:`${C}
${j}`,body:`let momentPower = getCorrelogramMomentPower(statistics[statisticsOffset + ${f}u + 2u]);
  let centered = ldexp(statistics[statisticsOffset + index], -momentPower);
  let square = centered * centered;
  fourthTerms[fourthTermsOffset + index] = select(0.0, square * square, isFiniteValue(centered));`}),...ee(e,{id:`${n}-fourth-sum`,operation:U,input:N,output:P}));let F=h(e,{id:`${n}-histogram`,operation:U,positions:a,parameters:T,gridSize:s,sortedRows:E.sortedRows,cellOffsets:E.cellOffsets,slotCount:u,channelCount:q,pairOrder:`ordered`,extraBindings:[{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`unitVarianceView`,view:A,type:`f32`,access:`read`}],declarations:M,focusPrologue:`let productScale = getProductScale();
    let focusValue = statistics[statisticsOffset + focus];
    var degree: array<u32, ${u}>;`,pairAction:`let band = min(u32(pairDistance / lattice.maximumDistance * f32(BAND_COUNT)), BAND_COUNT - 1u);
            degree[band] += 1u;
            let product = focusValue * statistics[statisticsOffset + neighbor];
            accumulate(band, 0u, 1u);
            let positive = product >= 0.0;
            accumulateScaled(band, select(2u, 1u, positive), select(7u, 6u, positive), scalePairStatisticsAmount(abs(product), unitVarianceView[unitVarianceViewOffset], i32(unitVarianceView[unitVarianceViewOffset + 1u]), productScale));`,focusEpilogue:`var runningDegree = 0u;
    for (var band = 0u; band < BAND_COUNT; band++) {
      ${p?`runningDegree += degree[band];`:`runningDegree = degree[band];`}
      let high = runningDegree >> 12u;
      let low = runningDegree & 0xfffu;
      accumulate(band, 3u, high * high);
      accumulate(band, 4u, 2u * high * low);
      accumulate(band, 5u, low * low);
    }`});O.push(...F.nodes);let I=t(e,`${n}-band-results`,`float32`,u*J),L=t(e,`${n}-band-counts`,`uint32`,u);O.push(c(e,{id:`${n}-finish`,operation:U,variant:p?`finish-cumulative`:`finish-annulus`,bindings:[{name:`accumulators`,view:F.accumulators,type:`u32`,access:`read`},{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`unitVarianceView`,view:A,type:`f32`,access:`read`},{name:`parameters`,view:T,type:`f32`,access:`read`},{name:`fourthTotal`,view:P,type:`f32`,access:`read`},{name:`bandResults`,view:I,type:`f32`,access:`read_write`},{name:`bandCounts`,view:L,type:`u32`,access:`read_write`}],invocationCount:u,declarations:`${C}
${M}
const CHANNEL_COUNT: u32 = ${q}u;
const VARIANCE_CANCELLATION: f32 = ${te};
const FIRST_BAND_OFFSET: u32 = ${+!p}u;

// Exact 64-bit sum of one channel over annuli [first, last], as (low, high) words.
fn sumChannel(first: u32, last: u32, channel: u32) -> vec2<u32> {
  var low = 0u;
  var high = 0u;
  for (var band = first; band <= last; band++) {
    let word = (band * CHANNEL_COUNT + channel) * 2u;
    let addend = accumulators[accumulatorsOffset + word];
    let previous = low;
    low += addend;
    high += accumulators[accumulatorsOffset + word + 1u] + select(0u, 1u, low < previous);
  }
  return vec2<u32>(low, high);
}

fn toFloat(sum: vec2<u32>) -> f32 {
  return f32(sum.y) * 4294967296.0 + f32(sum.x);
}`,body:`let firstBand = select(0u, index, FIRST_BAND_OFFSET == 1u);
  let count = f32(statistics[statisticsOffset + MOMENTS]);
  let sumOfSquares = statistics[statisticsOffset + MOMENTS + 2u];
  let productScale = getProductScale();
  let orderedPairs = sumChannel(firstBand, index, 0u);
  // Unordered pairs = ordered / 2, saturated to 32 bits.
  bandCounts[bandCountsOffset + index] =
    select(0xffffffffu, (orderedPairs.y << 31u) | (orderedPairs.x >> 1u), orderedPairs.y < 2u);
  let weightSum = toFloat(orderedPairs);
  // The large channels hold products in units of LARGE_TERM_UNIT fixed-point units.
  let positiveSum = toFloat(sumChannel(firstBand, index, 1u)) + toFloat(sumChannel(firstBand, index, 6u)) * LARGE_TERM_UNIT;
  let negativeSum = toFloat(sumChannel(firstBand, index, 2u)) + toFloat(sumChannel(firstBand, index, 7u)) * LARGE_TERM_UNIT;
  let productSum = decodePairStatisticsAmount(positiveSum - negativeSum, unitVarianceView[unitVarianceViewOffset], i32(unitVarianceView[unitVarianceViewOffset + 1u]), productScale);
  // Squared neighbor counts are per band (already cumulative when the bands are).
  let degreeSquares = toFloat(sumChannel(index, index, 3u)) * 16777216.0 +
    toFloat(sumChannel(index, index, 4u)) * 4096.0 + toFloat(sumChannel(index, index, 5u));
  let nan = getQuietNaN(index);
  var moransI = nan;
  var expected = nan;
  var variance = nan;
  var zScore = nan;
  let randomization = parameters[parametersOffset + 5u] != 0.0;
  if (count >= 2.0) {
    expected = -1.0 / (count - 1.0);
  }
  if (weightSum > 0.0 && count >= 3.0 && sumOfSquares > 0.0) {
    moransI = count / weightSum * productSum / sumOfSquares;
    let s1 = 2.0 * weightSum;
    let s2 = 4.0 * degreeSquares;
    let weightSquare = weightSum * weightSum;
    let countSquare = count * count;
    // Magnitude of the summed terms: a variance below VARIANCE_CANCELLATION of it is f32
    // cancellation noise (for example a band holding every pair, whose true variance is 0).
    var magnitude = 0.0;
    if (!randomization) {
      let firstTerm = countSquare / (countSquare - 1.0) * (s1 / weightSquare);
      let secondTerm = count / (countSquare - 1.0) * (s2 / weightSquare);
      let thirdTerm = 3.0 / (countSquare - 1.0);
      variance = firstTerm - secondTerm + thirdTerm - expected * expected;
      magnitude = firstTerm + secondTerm + thirdTerm + expected * expected;
    } else if (count >= 4.0) {
      let normalizedSumOfSquares = ldexp(sumOfSquares, -2 * getCorrelogramMomentPower(sumOfSquares));
      let kurtosis = count * fourthTotal[fourthTotalOffset] / (normalizedSumOfSquares * normalizedSumOfSquares);
      let denominator = (count - 1.0) * (count - 2.0) * (count - 3.0);
      let firstTerm = count * ((countSquare - 3.0 * count + 3.0) * (s1 / weightSquare) -
        count * (s2 / weightSquare) + 3.0);
      let secondTerm = kurtosis * ((countSquare - count) * (s1 / weightSquare) -
        2.0 * count * (s2 / weightSquare) + 6.0);
      variance = (firstTerm - secondTerm) / denominator - expected * expected;
      magnitude = (abs(firstTerm) + abs(secondTerm)) / denominator + expected * expected;
    }
    if (isFiniteValue(variance) && variance > VARIANCE_CANCELLATION * magnitude) {
      zScore = (moransI - expected) / sqrt(variance);
    } else {
      variance = nan;
    }
  }
  let base = index * ${J}u;
  bandResults[bandResultsOffset + base] = moransI;
  bandResults[bandResultsOffset + base + 1u] = expected;
  bandResults[bandResultsOffset + base + 2u] = variance;
  bandResults[bandResultsOffset + base + 3u] = zScore;`}));let R=[{name:`bandResults`,view:I,type:`f32`,access:`read`},{name:`moransI`,view:d.moransI,type:`f32`,access:`read_write`}],z=[`moransI[moransIOffset + index] = bandResults[bandResultsOffset + base];`];for(let[e,t,n]of[[`expectedI`,d.expectedI,1],[`varianceI`,d.varianceI,2],[`zScores`,d.zScores,3]])t&&(R.push({name:e,view:t,type:`f32`,access:`read_write`}),z.push(`${e}[${e}Offset + index] = bandResults[bandResultsOffset + base + ${n}u];`));return d.pValues&&(R.push({name:`pValues`,view:d.pValues,type:`f32`,access:`read_write`}),z.push(`let zScore = bandResults[bandResultsOffset + base + 3u];
  pValues[pValuesOffset + index] = select(getQuietNaN(index), getTwoSidedPValue(zScore), isFiniteValue(zScore));`)),d.pairCounts&&(R.push({name:`bandCounts`,view:L,type:`u32`,access:`read`},{name:`pairCounts`,view:d.pairCounts,type:`u32`,access:`read_write`}),z.push(`pairCounts[pairCountsOffset + index] = bandCounts[bandCountsOffset + index];`)),O.push(c(e,{id:`${n}-publish`,operation:U,variant:`publish`,bindings:R,invocationCount:u,declarations:`${C}
${re}`,body:`let base = index * ${J}u;
  ${z.join(`
  `)}`})),d.status?.overflow&&O.push(c(e,{id:`${n}-overflow`,operation:U,variant:`overflow`,bindings:[{name:`accumulators`,view:F.accumulators,type:`u32`,access:`read`},{name:`bandCounts`,view:L,type:`u32`,access:`read`},{name:`overflow`,view:d.status?.overflow,type:`u32`,access:`read_write`}],invocationCount:1,declarations:g(`accumulators`,q,``,u),body:`var flagged = readPairOverflow();
  for (var band = 0u; band < ${u}u; band++) {
    flagged = flagged || bandCounts[bandCountsOffset + band] == 0xffffffffu;
  }
  ${p?`for (var channelIndex = 0u; channelIndex < 4u; channelIndex++) {
    let channel = select(channelIndex + 4u, channelIndex + 1u, channelIndex < 2u);
    var low = 0u;
    var high = 0u;
    for (var band = 0u; band < ${u}u; band++) {
      let word = (band * ${q}u + channel) * 2u;
      let previousLow = low;
      low += accumulators[accumulatorsOffset + word];
      let withLow = high + select(0u, 1u, low < previousLow);
      flagged = flagged || withLow < high;
      let nextHigh = withLow + accumulators[accumulatorsOffset + word + 1u];
      flagged = flagged || nextHigh < withLow;
      high = nextHigh;
    }
  }`:``}
  overflow[overflowOffset] = select(0u, 1u, flagged);`})),d.peakBands&&O.push(c(e,{id:`${n}-peaks`,operation:U,variant:`peaks`,bindings:[{name:`bandResults`,view:I,type:`f32`,access:`read`},{name:`peakBands`,view:d.peakBands,type:`u32`,access:`read_write`}],invocationCount:1,declarations:`${C}
const BAND_COUNT: u32 = ${u}u;
const NO_BAND: u32 = ${V}u;

fn readZ(band: u32) -> f32 {
  return bandResults[bandResultsOffset + band * ${J}u + 3u];
}`,body:`var firstPeak = NO_BAND;
  var maximumBand = NO_BAND;
  var maximumZ = 0.0;
  for (var band = 0u; band < BAND_COUNT; band++) {
    let z = readZ(band);
    if (!isFiniteValue(z)) {
      continue;
    }
    if (maximumBand == NO_BAND || z > maximumZ) {
      maximumBand = band;
      maximumZ = z;
    }
    if (firstPeak == NO_BAND && band > 0u && band + 1u < BAND_COUNT) {
      let previous = readZ(band - 1u);
      let next = readZ(band + 1u);
      if (isFiniteValue(previous) && isFiniteValue(next) && z > previous && z > next) {
        firstPeak = band;
      }
    }
  }
  peakBands[peakBandsOffset] = firstPeak;
  peakBands[peakBandsOffset + 1u] = maximumBand;`})),d.statistics&&O.push(c(e,{id:`${n}-statistics`,operation:U,variant:`statistics`,bindings:[{name:`statistics`,view:D,type:`f32`,access:`read`},{name:`fourthTotal`,view:P,type:`f32`,access:`read`},{name:`statisticsOut`,view:d.statistics,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${j}
const MOMENTS: u32 = ${f}u;`,body:`let count = statistics[statisticsOffset + MOMENTS];
  let sumOfSquares = statistics[statisticsOffset + MOMENTS + 2u];
  statisticsOut[statisticsOutOffset] = count;
  statisticsOut[statisticsOutOffset + 1u] = statistics[statisticsOffset + MOMENTS + 1u];
  statisticsOut[statisticsOutOffset + 2u] = sumOfSquares / count;
  statisticsOut[statisticsOutOffset + 3u] = sumOfSquares;
  let normalizedSumOfSquares = ldexp(sumOfSquares, -2 * getCorrelogramMomentPower(sumOfSquares));
  statisticsOut[statisticsOutOffset + 4u] = count * fourthTotal[fourthTotalOffset] / (normalizedSumOfSquares * normalizedSumOfSquares);`})),O}},re=`
${a}
const ANALYTIC_P_VALUE_FLOOR: f32 = 1.17549435e-38;

fn getTwoSidedPValue(z: f32) -> f32 {
  return clamp(erfcValue(abs(z) * 0.70710678118654752), ANALYTIC_P_VALUE_FLOOR, 1.0);
}
`,Y=600,X=L,Z=[-.1,.4],Q=[-2,12],$=300,ie=A({parameters:B,caption:`Moran’s I (bars) and z-score (line) of log flash energy by distance band.`,createInputs:({random:e,world:t})=>({...R(e,t.width*.5,Y),world:t,anchor:{row:0}}),build(e,t,n){let r=e.upload(`positions`,`float32x2`,t.positions),i=e.allocate(`values`,`float32`,Y),a=e.allocate(`parameters`,`float32`,8),o=e.allocate(`morans-i`,`float32`,n.bandCount),s=e.allocate(`z-scores`,`float32`,n.bandCount);return e.graph.add(new ne({positions:r.view,values:i.view,parameters:a.view,gridSize:[32,32],bandCount:n.bandCount,bandMode:n.bandMode===0?`cumulative`:`annulus`,output:{moransI:o.view,zScores:s.view}})),{outputs:{positions:r,observed:i,moransI:o,zScores:s,highlight:e.allocate(`highlight`,`float32x2`,$),zeroRule:e.upload(`zero-rule`,`float32x4`,M(X,t.world,Z,[0])),significanceRule:e.upload(`significance-rule`,`float32x4`,M(X,t.world,Q,[1.96]))},update:e=>{i.write(z(t,e.noise)),a.write(H({bounds:[0,0,t.windowWidth,1],maximumDistance:e.maximumDistance}))}}},rebuildOn:[`bandCount`,`bandMode`],interaction:{kind:`probe`,hint:`hover a distance band`,rest:[I(.3),.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=r.bandCount,o=N(F(e.unitX),a),s=r.maximumDistance/a,c=(o+1)*s,l=r.bandMode===1?o*s:0,u=t.anchor.row,d=Math.abs(t.positions[u*2+1]-e.y)*1.15;for(let n=0;n<t.count;n++){let r=Math.abs(t.positions[n*2+1]-e.y);r<d&&(u=n,d=r)}t.anchor.row=u;let f=[t.positions[u*2],t.positions[u*2+1]],p=new Float32Array($*2).fill(-10),m=P(t.positions,[u],c,p,l);n.highlight.write(p);let h=i(n.moransI)?.[o],g=i(n.zScores)?.[o];return{spotlight:null,focus:m,glyphs:[j(X,t.world,o,a),{shape:`ring`,at:f,radius:c},...l>0?[{shape:`ring`,at:f,radius:l}]:[]],readout:`band ${l.toFixed(2)}-${c.toFixed(2)} · I ${h===void 0?`…`:h.toFixed(2)} · z ${g===void 0?`…`:g.toFixed(1)}`}}},draw:({outputs:e,interaction:t})=>[{layer:`dots`,context:!0,positions:e.positions,values:e.observed,range:[0,10],radius:2.8},{layer:`dots`,positions:e.highlight,count:Math.max(1,typeof t.focus==`number`?t.focus:0),radius:3.6,color:[1,.75,.2,1]},{layer:`lines`,context:!0,segments:e.zeroRule,count:1,color:[.3,.75,1,.7]},{layer:`lines`,context:!0,segments:e.significanceRule,count:1,color:[1,.6,.2,.7]},{layer:`chart`,kind:`bars`,values:e.moransI,range:Z,rectangle:X,color:[.3,.75,1,.8]},{layer:`chart`,kind:`line`,values:e.zScores,range:Q,rectangle:X,radius:2,color:[1,.6,.2,1]}]});export{ie as default};