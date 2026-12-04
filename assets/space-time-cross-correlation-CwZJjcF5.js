import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{a as r,n as i,r as a}from"./trajectory-binding-validation-wnXxmVgH.js";import{n as o,p as s,r as c}from"./wgsl-common-BKrfDSni.js";import{s as l,t as u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as d}from"./scaled-quotient-wgsl-UDyhQag6.js";import{D as f,N as p,_ as m,j as h,w as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{r as _,t as v}from"./gpu-multiple-testing-adjustment-Bdt7ypnU.js";import{n as y}from"./define-run-CmSjKmXo.js";import{n as b,o as x,r as S,t as C}from"./flash-cube-nrtUIS9Z.js";import{n as w,r as T,t as E}from"./inset-qchViLmB.js";import{ei as D}from"./entry-preview-BpX85BBF.js";var O=`GPUSpaceTimeCrossCorrelation`,k=2147483647,A=class{id;props;rowCount;constructor(t){let i=n(t,[`id`,`first`,`second`,`layout`,`cellCount`,`periodCount`,`lags`,`multipleTesting`,`output`]),o=Object.freeze({...i,lags:Object.freeze([...i.lags]),output:n(i.output,[`correlations`,`pValues`,`adjustedPValues`,`pairCounts`,`testedCount`])});this.id=o.id??`space-time-cross-correlation`,this.props=o;let s=this.id,{cellCount:c,periodCount:l,lags:u,output:d}=o;m(s,`cellCount`,c),m(s,`periodCount`,l),m(s,`lags length`,u.length,1,64),e(s,o.layout===`period-major`||o.layout===`cell-major`,`layout must be 'period-major' or 'cell-major'`);for(let e of u)m(s,`lag`,Math.abs(e),0,l-4);e(s,new Set(u).size===u.length,`lags must be distinct`),this.rowCount=c*u.length,m(s,`cube rows`,c*l),m(s,`correlation rows`,this.rowCount),m(s,`periodCount`,l,1,k);for(let[e,t]of[[`first`,o.first],[`second`,o.second]])h(t,[`float32`],`${s} ${e}`),p(s,e,t,c*l);h(d.correlations,[`float32`],`${s} correlations`),p(s,`correlations`,d.correlations,this.rowCount),h(d.pValues,[`float32`],`${s} pValues`),p(s,`pValues`,d.pValues,this.rowCount),d.adjustedPValues&&(h(d.adjustedPValues,[`float32`],`${s} adjustedPValues`),p(s,`adjustedPValues`,d.adjustedPValues,this.rowCount)),d.pairCounts&&(h(d.pairCounts,[`uint32`],`${s} pairCounts`),p(s,`pairCounts`,d.pairCounts,this.rowCount)),d.testedCount&&(h(d.testedCount,[`uint32`],`${s} output.testedCount`),p(s,`output.testedCount`,d.testedCount,1)),_(s,o.multipleTesting),a(this.id,d),r(this.id,[{correlations:d.correlations,pValues:d.pValues,pairCounts:d.pairCounts}]),g(s,[d.correlations,d.pValues,d.adjustedPValues,d.pairCounts,d.testedCount],[o.first,o.second])}getCommandNodes(e){i(e,this.id,this.props);let{props:n,id:r,rowCount:a}=this,{first:p,second:m,layout:h,cellCount:g,periodCount:_,lags:y,output:b}=n;f(r,e,[p,m,b.correlations,b.pValues,b.adjustedPValues,b.pairCounts,b.testedCount]);let x=(e,t)=>h===`period-major`?`(${t}) * CELLS + ${e}`:`${e} * PERIODS + (${t})`,S=[{name:`first`,view:p,type:`f32`,access:`read`},{name:`second`,view:m,type:`f32`,access:`read`},{name:`correlations`,view:b.correlations,type:`f32`,access:`read_write`},{name:`pValues`,view:b.pValues,type:`f32`,access:`read_write`},...b.pairCounts?[{name:`pairCounts`,view:b.pairCounts,type:`u32`,access:`read_write`}]:[]],C=[l(e,{id:`${r}-correlate`,operation:O,variant:`correlate`,bindings:S,invocationCount:a,declarations:`const CELLS: u32 = ${g}u;
const PERIODS: u32 = ${_}u;
const LAG_COUNT: u32 = ${y.length}u;
const MINIMUM_PAIRS: u32 = 4u;
const MAXIMUM_FINITE_VALUE: f32 = 3.4028234663852886e38;
${c}
${s}
${d}
${o}

fn hasNarrowSpread(minimum: f32, maximum: f32, magnitude: f32) -> bool {
  // On one side of zero, a range within 2^-14 of its magnitude can lose spacing
  // when the values are rounded by division before subtracting the anchor.
  return (minimum > 0.0 || maximum < 0.0) &&
    min(abs(minimum), abs(maximum)) >= magnitude * 0.99993896484375;
}

fn getNarrowSeriesShift(narrow: bool, minimum: f32, maximum: f32) -> i32 {
  // Below 2^-103, adjacent normal float32 values can have subnormal spacing.
  // A 24-bit shift makes every representable spacing normal before subtraction.
  return select(0i, 24i, narrow && min(abs(minimum), abs(maximum)) < 9.860761315262648e-32);
}

fn shiftNarrowSample(value: f32, shift: i32) -> f32 {
  if (shift == 0i) { return value; }
  return ldexp(value, shift);
}`,body:`let cell = index / LAG_COUNT;
  let lagIndex = index % LAG_COUNT;
  var lagTable = array<i32, ${y.length}>(${y.map(e=>`${e}`).join(`, `)});
  let lag = lagTable[lagIndex];
  let start = max(0, -lag);
  let stop = i32(PERIODS) - max(lag, 0);
  let pairs = u32(max(stop - start, 0));
  ${b.pairCounts?`pairCounts[pairCountsOffset + index] = pairs;`:``}
  correlations[correlationsOffset + index] = getNaN();
  pValues[pValuesOffset + index] = getNaN();
  if (pairs < MINIMUM_PAIRS) {
    return;
  }
  var firstSum = 0.0;
  var secondSum = 0.0;
  var firstMinimum = MAXIMUM_FINITE_VALUE;
  var firstMaximum = -MAXIMUM_FINITE_VALUE;
  var secondMinimum = MAXIMUM_FINITE_VALUE;
  var secondMaximum = -MAXIMUM_FINITE_VALUE;
  for (var period = start; period < stop; period++) {
    let a = first[firstOffset + ${x(`cell`,`u32(period)`)}];
    let b = second[secondOffset + ${x(`cell`,`u32(period + lag)`)}];
    if (!isFiniteValue(a) || !isFiniteValue(b)) {
      return;
    }
    firstMinimum = min(firstMinimum, a);
    firstMaximum = max(firstMaximum, a);
    secondMinimum = min(secondMinimum, b);
    secondMaximum = max(secondMaximum, b);
  }
  // A constant series has no correlation; testing the range avoids a rounding residue in the mean.
  if (firstMinimum == firstMaximum || secondMinimum == secondMaximum) {
    return;
  }
  // Normalize before summing or squaring: finite observations can otherwise overflow the
  // mean, covariance or variance product even for a perfectly correlated series.
  // Narrow series (one side of zero, spread within 2^-14 of the magnitude) subtract their
  // minimum before normalizing: the difference is exact (Sterbenz). When either series is narrow,
  // both are then scaled by powers of two only (the narrow one by its range, the other by its
  // magnitude), so every normalized value is exact and a common offset cannot change the
  // correlation. Pairs without a narrow series keep the original normalization and words.
  let firstMagnitude = max(abs(firstMinimum), abs(firstMaximum));
  let secondMagnitude = max(abs(secondMinimum), abs(secondMaximum));
  let firstNarrow = hasNarrowSpread(firstMinimum, firstMaximum, firstMagnitude);
  let secondNarrow = hasNarrowSpread(secondMinimum, secondMaximum, secondMagnitude);
  let firstShift = getNarrowSeriesShift(firstNarrow, firstMinimum, firstMaximum);
  let secondShift = getNarrowSeriesShift(secondNarrow, secondMinimum, secondMaximum);
  firstMinimum = shiftNarrowSample(firstMinimum, firstShift);
  firstMaximum = shiftNarrowSample(firstMaximum, firstShift);
  secondMinimum = shiftNarrowSample(secondMinimum, secondShift);
  secondMaximum = shiftNarrowSample(secondMaximum, secondShift);
  let exactScaling = firstNarrow || secondNarrow;
  let firstOrigin = select(0.0, firstMinimum, firstNarrow);
  let secondOrigin = select(0.0, secondMinimum, secondNarrow);
  let firstScale = select(firstMagnitude, 1.0, exactScaling);
  let secondScale = select(secondMagnitude, 1.0, exactScaling);
  let firstPower = select(0i, -frexp(select(firstMagnitude, firstMaximum - firstMinimum, firstNarrow)).exp, exactScaling);
  let secondPower = select(0i, -frexp(select(secondMagnitude, secondMaximum - secondMinimum, secondNarrow)).exp, exactScaling);
  let firstAnchor = getScaledQuotient(firstMinimum - firstOrigin, firstScale, 1.0, firstPower);
  let secondAnchor = getScaledQuotient(secondMinimum - secondOrigin, secondScale, 1.0, secondPower);
  for (var period = start; period < stop; period++) {
    let firstSample = shiftNarrowSample(first[firstOffset + ${x(`cell`,`u32(period)`)}], firstShift);
    let secondSample = shiftNarrowSample(second[secondOffset + ${x(`cell`,`u32(period + lag)`)}], secondShift);
    firstSum += getScaledQuotient(firstSample - firstOrigin, firstScale, 1.0, firstPower) - firstAnchor;
    secondSum += getScaledQuotient(secondSample - secondOrigin, secondScale, 1.0, secondPower) - secondAnchor;
  }
  let firstMean = firstSum / f32(pairs);
  let secondMean = secondSum / f32(pairs);
  var firstSquares = 0.0;
  var secondSquares = 0.0;
  var products = 0.0;
  for (var period = start; period < stop; period++) {
    let firstSample = shiftNarrowSample(first[firstOffset + ${x(`cell`,`u32(period)`)}], firstShift);
    let secondSample = shiftNarrowSample(second[secondOffset + ${x(`cell`,`u32(period + lag)`)}], secondShift);
    let firstDeviation = getScaledQuotient(firstSample - firstOrigin, firstScale, 1.0, firstPower) - firstAnchor - firstMean;
    let secondDeviation = getScaledQuotient(secondSample - secondOrigin, secondScale, 1.0, secondPower) - secondAnchor - secondMean;
    firstSquares += firstDeviation * firstDeviation;
    secondSquares += secondDeviation * secondDeviation;
    products += firstDeviation * secondDeviation;
  }
  let denominator = sqrt(firstSquares * secondSquares);
  if (!(denominator > 0.0)) {
    return;
  }
  let correlation = clamp(products / denominator, -1.0, 1.0);
  correlations[correlationsOffset + index] = correlation;
  if (abs(correlation) >= 1.0) {
    pValues[pValuesOffset + index] = 0.0;
    return;
  }
  let z = abs(0.5 * log((1.0 + correlation) / (1.0 - correlation))) * sqrt(f32(pairs) - 3.0);
  pValues[pValuesOffset + index] = clamp(erfcValue(z * 0.70710678), 0.0, 1.0);`})],w=b.testedCount?t(e,`${r}-internal-tested-count`,`uint32`,1):void 0;return b.adjustedPValues?C.push(...new v({id:`${r}-adjust`,pValues:b.pValues,method:n.multipleTesting??`benjamini-hochberg`,output:{adjustedPValues:b.adjustedPValues,effectiveFamilySize:w}}).getCommandNodes(e)):w&&C.push(u(e,{id:`${r}-clear-tested-count`,operation:O,view:w,type:`u32`,value:`0u`}),l(e,{id:`${r}-tested-count`,operation:O,variant:`tested-count`,bindings:[{name:`pValues`,view:b.pValues,type:`f32`,access:`read`},{name:`testedCount`,view:w,type:`atomic<u32>`,access:`read_write`}],invocationCount:a,declarations:s,body:`if (isFiniteValue(pValues[pValuesOffset + index])) {
  atomicAdd(&testedCount[testedCountOffset], 1u);
}`})),w&&b.testedCount&&C.push(l(e,{id:`${r}-publish-tested-count`,operation:O,variant:`publish-tested-count`,bindings:[{name:`count`,view:w,type:`u32`,access:`read`},{name:`testedCount`,view:b.testedCount,type:`u32`,access:`read_write`}],invocationCount:1,body:`testedCount[testedCountOffset] = count[countOffset];`})),C}},j=6,M=9,N=[`none`,`bonferroni`,`holm`,`benjamini-hochberg`,`benjamini-yekutieli`],P=[.04,.06,.46,.34],F=[.54,.06,.96,.34];function I(e){return Array.from({length:2*e+1},(t,n)=>n-e)}function L(e,t,n){let r=-1,i=-1;for(let a=0;a<n;a++){let o=e[t*n+a];Number.isFinite(o)&&Math.abs(o)>i&&(i=Math.abs(o),r=a)}return r}function R(e,t){let n=t?F:P;return{x0:n[0]*e.width,y0:n[1]*e.height,x1:n[2]*e.width,y1:n[3]*e.height}}var z=y({parameters:D,caption:`GOES lightning, May 21–22 2024, in coarse lattice cells and 9 periods: flash count against mean flash area (empty periods take the cell mean); best lag where significant.`,createInputs:({world:e})=>{let t=C(e,j,M),n=new Float32Array(t.cellCount);for(let e=0;e<t.periodCount;e++)for(let r=0;r<t.cellCount;r++)n[r]+=t.counts[e*t.cellCount+r];return{cube:t,totals:n,focus:-1}},build(e,{cube:t,totals:n},r){let i=I(r.lags),a=t.cellCount*i.length,o={totals:e.upload(`totals`,`float32`,n),correlations:e.allocate(`correlations`,`float32`,a),adjustedPValues:e.allocate(`adjusted-p-values`,`float32`,a),pairCounts:e.allocate(`pair-counts`,`uint32`,a),backing:E(e,`inset`,R({width:t.width,height:1},!1))};return e.graph.add(new A({first:e.upload(`first`,`float32`,t.counts).view,second:e.upload(`second`,`float32`,t.meanArea).view,layout:`period-major`,cellCount:t.cellCount,periodCount:t.periodCount,lags:i,multipleTesting:N[r.multipleTesting],output:{correlations:o.correlations.view,pValues:e.allocate(`p-values`,`float32`,a).view,adjustedPValues:o.adjustedPValues.view,pairCounts:o.pairCounts.view}})),{outputs:o}},rebuildOn:[`lags`,`multipleTesting`],async afterRun({inputs:e,outputs:t,values:n,upload:r}){let{cube:i}=e,a=I(n.lags),o=await x(t.correlations),s=await x(t.adjustedPValues),c=new Float32Array(i.cellCount);for(let e=0;e<i.cellCount;e++){let t=L(o,e,a.length);c[e]=t>=0&&s[e*a.length+t]<n.significanceLevel?a[t]:NaN}return{mapped:r(`mapped`,`float32`,c)}},interaction:{kind:`probe`,hint:`hover a cell`,rest:[.41,.33],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let{cube:o}=t,s=I(r.lags),c=b(o,e.x,e.y).index;t.focus=c;let l=R(i,e.unitX<.4&&e.unitY>.6);n.backing.positions.write(T(l));let u=[{shape:`box`,...S(o,c)},{shape:`box`,minimum:[l.x0,l.y0],maximum:[l.x1,l.y1]}],d=.025,f=l.x1-l.x0-2*d,p=l.y1-l.y0-2*d,m=f/s.length,h=e=>l.x0+d+(e+.5)*m,g=l.y0+d+p/2,_=(e,t)=>[h(e),g+t*p/2];u.push({shape:`line`,from:[l.x0+d,g],to:[l.x1-d,g],dashed:!0});let v=a(n.correlations),y=a(n.adjustedPValues),x=a(n.pairCounts);if(!v||!y||!x)return{glyphs:u,spotlight:null,readout:`…`};let C=s.indexOf(0);u.push({shape:`line`,from:_(C,-1),to:_(C,-.82),dashed:!0});for(let e=0;e<s.length;e++){let t=v[c*s.length+e];Number.isFinite(t)&&u.push({shape:`line`,from:_(e,0),to:_(e,t)})}let w=L(v,c,s.length);if(w<0)return{glyphs:u,spotlight:null,readout:`untestable · flat series`};let E=c*s.length+w;u.push({shape:`ring`,at:_(w,v[E]),radius:.018});let D=s[w];return{glyphs:u,spotlight:null,readout:`best lag ${D>0?`+`:``}${D} · r ${v[E].toFixed(2)} · adj p ${y[E].toFixed(2)}`}}},draw:({inputs:e,outputs:t,extra:n,theme:r})=>[{layer:`raster`,context:!0,values:t.totals,columns:e.cube.columns,rows:e.cube.rows,ramp:`grey`,range:[0,12]},...n?[{layer:`raster`,values:n.mapped,columns:e.cube.columns,rows:e.cube.rows,ramp:`diverging`,range:[-5,5]}]:[],w(t.backing,r)]});export{z as default};