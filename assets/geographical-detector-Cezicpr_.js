import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{s as r}from"./wgsl-kernel-nodes-fscJqtt3.js";import{D as i,O as a,_ as o,j as s,w as c}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as l,r as u}from"./wgsl-common-BKrfDSni.js";import{a as d}from"./regression-row-tiles-DVPh92kO.js";import{t as f}from"./gpu-reduction-3lRYdrui.js";import{n as p,r as m,t as h}from"./gpu-region-partition-evaluation-Bsy4Tdg3.js";import{t as g}from"./spatial-statistics-bindings-Du05cp3H.js";import{n as _}from"./define-run-CmSjKmXo.js";import{t as v}from"./readback-cfnHpL6G.js";import{a as y,i as b,n as x,o as S,r as C,s as w}from"./tract-map-k_1VjxNf.js";import{r as T,t as E}from"./grid-panel-BAu57jYA.js";import{g_ as D}from"./entry-preview-BpX85BBF.js";var O=`
fn detectorNormalizationShift(maximum:u32)->i32 {
  if(maximum==0u || maximum>=0x2f800000u){return 0i;}
  let exponent=(maximum>>23u)&255u;
  if(exponent!=0u){return 127i-i32(exponent);}
  return 149i-i32(31u-countLeadingZeros(maximum));
}
fn normalizeDetectorValue(value:f32,shift:i32)->f32 {
  let bits=bitcast<u32>(value);let magnitude=bits&0x7fffffffu;
  let exponent=magnitude>>23u;let fraction=magnitude&0x7fffffu;
  if(shift==0i || magnitude==0u || exponent==255u){return value;}
  if(exponent==0u){
    let scaled=f32(fraction)*bitcast<f32>(u32(127i+shift-149i)<<23u);
    return bitcast<f32>(bitcast<u32>(scaled)|(bits&0x80000000u));
  }
  return bitcast<f32>((bits&0x807fffffu)|(u32(i32(exponent)+shift)<<23u));
}
fn restoreDetectorSumOfSquares(value:f32,shift:i32)->f32 {
  let bits=bitcast<u32>(value);let exponent=(bits>>23u)&255u;
  if(shift==0i || exponent==255u || (bits&0x7fffffffu)==0u){return value;}
  let targetExponent=i32(exponent)-2i*shift;
  if(targetExponent>0i){return bitcast<f32>((bits&0x807fffffu)|(u32(targetExponent)<<23u));}
  if(targetExponent< -23i){return 0.0;}
  let discarded=u32(1i-targetExponent);let significand=(bits&0x7fffffu)|0x800000u;
  let quotient=significand>>discarded;
  let remainder=significand&((1u<<discarded)-1u);let halfway=1u<<(discarded-1u);
  let rounded=quotient+u32(remainder>halfway || (remainder==halfway && (quotient&1u)!=0u));
  return bitcast<f32>(rounded);
}
`;function k(e,n,i,a,o){let s=t(e,`${n}-magnitude-rows`,`uint32`,i.length),c=t(e,`${n}-magnitude`,`uint32`,1),l=t(e,`${n}-normalized`,`float32`,i.length);return{magnitude:c,normalized:l,nodes:[r(e,{id:`${n}-magnitude-rows`,operation:`GPUGeographicalDetector`,invocationCount:i.length,bindings:[{name:`values`,view:i,type:`f32`,access:`read`},{name:`labels`,view:a,type:`u32`,access:`read`},{name:`magnitudeRows`,view:s,type:`u32`,access:`read_write`}],body:`let bits=bitcast<u32>(values[valuesOffset+index])&0x7fffffffu;
magnitudeRows[magnitudeRowsOffset+index]=select(0u,bits,bits<0x7f800000u && labels[labelsOffset+index]<${o}u);`}),...new f({id:`${n}-magnitude`,input:s,output:c,operation:`max`}).getCommandNodes(e),r(e,{id:`${n}-normalize-values`,operation:`GPUGeographicalDetector`,invocationCount:i.length,bindings:[{name:`values`,view:i,type:`f32`,access:`read`},{name:`magnitude`,view:c,type:`u32`,access:`read`},{name:`normalized`,view:l,type:`f32`,access:`read_write`}],declarations:O,body:`normalized[normalizedOffset+index]=normalizeDetectorValue(values[valuesOffset+index],detectorNormalizationShift(magnitude[magnitudeOffset]));`})]}}var A=`GPUGeographicalDetector`,j=256,M={q:0,fStatistic:1,nonCentrality:2,strataCount:3,observationCount:4,numeratorDegreesOfFreedom:5,denominatorDegreesOfFreedom:6,totalSumOfSquares:7,length:8};function N(e){let t=n(e,[`id`,`values`,`labels`,`labelsComplete`,`labelCapacity`,`output`]);return Object.freeze({...t,output:n(t.output,[`summary`,`labelsComplete`])})}var P=class{id;props;constructor(t){let n=N(t),r=n.id??`geographical-detector`;this.id=r,this.props=n,o(r,`labelCapacity`,n.labelCapacity??n.labels.length),c(r,[n.output.summary,n.output.labelsComplete],[n.values,n.labels,n.labelsComplete]),e(r,!!n.labelsComplete==!!n.output.labelsComplete,`labelsComplete input and output.labelsComplete must both be supplied to retain partition provenance`);for(let[e,t]of[[`labelsComplete`,n.labelsComplete],[`output.labelsComplete`,n.output.labelsComplete]])t&&(s(t,[`uint32`],`${r} ${e}`),o(r,`${e} length`,t.length,1,1));e(r,!n.output.labelsComplete||n.output.labelsComplete.buffer!==n.output.summary.buffer,`output.labelsComplete and output.summary must use separate buffers`),s(n.values,[`float32`],`${r} values`),s(n.labels,[`uint32`],`${r} labels`),e(r,n.values.length===n.labels.length&&n.labels.length>0,`values and labels must have the same positive length`),s(n.output.summary,[`float32`],`${r} output.summary`),e(r,n.output.summary.length>=M.length,`output.summary must hold ${M.length} words`)}getCommandNodes(e){let{id:n,props:o}=this;g(e,n,o,{"label offsets scratch":((o.labelCapacity??o.labels.length)+1)*4,"partition summary":p.length*4,"analysis labels":o.labels.length*4,"normalization magnitudes":o.labels.length*4,"normalized responses":o.labels.length*4,"mean tiles":Math.ceil((o.labelCapacity??o.labels.length)/j)*8}),a(n,`labels rows`,o.labels.length,m(e.device)),i(n,e,[o.values,o.labels,o.labelsComplete,o.output.summary,o.output.labelsComplete]);let s=o.labelCapacity??o.labels.length,c=Math.ceil(s/j),f=t(e,`${n}-evaluation-summary`,`float32`,p.length),_=t(e,`${n}-sizes`,`uint32`,s),v=t(e,`${n}-means`,`float32`,s),y=t(e,`${n}-tiles`,`float32`,c*2),b=t(e,`${n}-analysis-labels`,`uint32`,o.labels.length),x=`const LABELS: u32 = ${s}u;
const TILES: u32 = ${c}u;
const LABEL_TILE: u32 = ${j}u;`,S=k(e,n,o.values,o.labels,s);return[...S.nodes,...o.labelsComplete&&o.output.labelsComplete?[r(e,{id:`${n}-partition-provenance`,operation:A,variant:`partition-provenance`,invocationCount:1,bindings:[{name:`labelsComplete`,view:o.labelsComplete,type:`u32`,access:`read`},{name:`complete`,view:o.output.labelsComplete,type:`u32`,access:`read_write`}],body:`complete[completeOffset] = u32(labelsComplete[labelsCompleteOffset] != 0u);`})]:[],r(e,{id:`${n}-analysis-labels`,operation:A,variant:`analysis-labels`,bindings:[{name:`values`,view:o.values,type:`f32`,access:`read`},{name:`labels`,view:o.labels,type:`u32`,access:`read`},{name:`analysisLabels`,view:b,type:`u32`,access:`read_write`}],invocationCount:o.labels.length,declarations:l,body:`analysisLabels[analysisLabelsOffset + index] = select(
    0xffffffffu,
    labels[labelsOffset + index],
    isFiniteFloat(values[valuesOffset + index])
  );`}),...new h({id:`${n}-evaluation`,values:S.normalized,labels:b,labelCapacity:s,output:{summary:f,regionSizes:_,regionMeans:v}}).getCommandNodes(e),r(e,{id:`${n}-mean-tiles`,operation:A,variant:`mean-tiles`,bindings:[{name:`sizes`,view:_,type:`u32`,access:`read`},{name:`means`,view:v,type:`f32`,access:`read`},{name:`tiles`,view:y,type:`f32`,access:`read_write`}],invocationCount:c,declarations:x,body:`var squares = 0.0;
  var roots = 0.0;
  let first = index * LABEL_TILE;
  for (var label = first; label < min(first + LABEL_TILE, LABELS); label++) {
    let size = sizes[sizesOffset + label];
    if (size > 0u) {
      let mean = means[meansOffset + label];
      squares += mean * mean;
      roots += sqrt(f32(size)) * mean;
    }
  }
  tiles[tilesOffset + 2u * index] = squares;
  tiles[tilesOffset + 2u * index + 1u] = roots;`}),...d(e,{id:`${n}-summary`,operation:A,variant:`summary`,bindings:[{name:`evaluation`,view:f,type:`f32`,access:`read`},{name:`magnitude`,view:S.magnitude,type:`u32`,access:`read`},{name:`tiles`,view:y,type:`f32`,access:`read`},{name:`summary`,view:o.output.summary,type:`f32`,access:`read_write`}],invocationCount:1,declarations:`${x}
const ROWS: u32 = ${o.labels.length}u;
${u}
${l}
${O}`,body:`var squares = 0.0;
  var roots = 0.0;
  for (var tile = 0u; tile < TILES; tile++) {
    squares += tiles[tilesOffset + 2u * tile];
    roots += tiles[tilesOffset + 2u * tile + 1u];
  }
  let strata = evaluation[evaluationOffset + ${p.regionCount}u];
  let within = evaluation[evaluationOffset + ${p.withinSumOfSquares}u];
  let total = evaluation[evaluationOffset + ${p.totalSumOfSquares}u];
  let between = evaluation[evaluationOffset + ${p.betweenSumOfSquares}u];
  let observations = f32(ROWS) - evaluation[evaluationOffset + ${p.ignoredRows}u];
  let nan = getNaN();
  let defined = observations > 0.0 && total > 0.0;
  let perfect = (bitcast<u32>(within) & 0x7fffffffu) == 0u && between > 0.0;
  let q = select(nan, select(clamp(between / total, 0.0, 1.0), 1.0, perfect), defined);
  let degreesNumerator = strata - 1.0;
  let degreesDenominator = observations - strata;
  let fDefined = defined && strata >= 2.0 && degreesDenominator > 0.0;
  var infinityBits = 0x7f800000u;
  let infinity = bitcast<f32>(infinityBits);
  let ratio = evaluation[evaluationOffset + ${p.pseudoF}u];
  let finiteRatio = select(nan, ratio, isFiniteFloat(ratio));
  let fStatistic = select(nan, select(finiteRatio, infinity, perfect), fDefined);
  let variance = total / max(observations, 1.0);
  var nonCentrality = nan;
  if (defined) {
    // Squaring is finite below 2^64 (biased f32 exponent 191). For larger
    // finite roots scale one factor and the divisor by the same 2^-64.
    // Rebias the factor in integer bits so reassociation cannot square roots.
    let rootsBits = bitcast<u32>(roots);
    let rootsExponent = (rootsBits >> 23u) & 255u;
    var meanCorrection = 0.0;
    if (rootsExponent >= 191u && rootsExponent < 255u) {
      let scaledRoots = bitcast<f32>(rootsBits - (64u << 23u));
      let scaledObservations = observations * bitcast<f32>(0x1f800000u);
      meanCorrection = roots * scaledRoots / scaledObservations;
    } else {
      meanCorrection = roots * roots / observations;
    }
    nonCentrality = (squares - meanCorrection) / variance;
  }
  summary[summaryOffset + ${M.q}u] = q;
  summary[summaryOffset + ${M.fStatistic}u] = fStatistic;
  summary[summaryOffset + ${M.nonCentrality}u] = nonCentrality;
  summary[summaryOffset + ${M.strataCount}u] = strata;
  summary[summaryOffset + ${M.observationCount}u] = observations;
  summary[summaryOffset + ${M.numeratorDegreesOfFreedom}u] = degreesNumerator;
  summary[summaryOffset + ${M.denominatorDegreesOfFreedom}u] = degreesDenominator;
  summary[summaryOffset + ${M.totalSumOfSquares}u] = restoreDetectorSumOfSquares(total, detectorNormalizationShift(magnitude[magnitudeOffset]));`},{tileCount:c,partials:[{name:`tiles`,termCount:2,countConstant:`TILES`}]})]}},F=1e5,I=1e-15,L=1e4;function R(e){let t=1/e,n=t*t;return t*(1/12-n*(1/360-n*(1/1260-n*(1/1680-n/1188))))}function z(e){let t=[.9999999999998099,676.5203681218851,-1259.1392167224028,771.3234287776531,-176.6150291621406,12.507343278686905,-.13857109526572012,9984369578019572e-21,1.5056327351493116e-7];if(e<.5)return Math.log(Math.PI/Math.sin(Math.PI*e))-z(1-e);let n=e-1,r=t[0];for(let e=1;e<9;e++)r+=t[e]/(n+e);let i=n+7.5;return .5*Math.log(2*Math.PI)+(n+.5)*Math.log(i)-i+Math.log(r)}function B(e,t){let n=Math.min(e,t),r=Math.max(e,t);if(r<16)return z(n)+z(r)-z(n+r);let i=Math.log1p(n/r);return n<16?z(n)-n*Math.log(r)+n-(r+n-.5)*i+R(r)-R(r+n):.5*Math.log(2*Math.PI)-.5*(Math.log(r)+i)+(n-.5)*(Math.log(n)-Math.log(r)-i)-(r-.5)*i+R(n)+R(r)-R(r+n)}function V(e,t,n){let r=1e-300,i=1,a=1-(e+t)*n/(e+1);a=1/(Math.abs(a)<r?r:a);let o=a;for(let s=1;s<=F;s++){let c=s*(t-s)*n/((e+2*s-1)*(e+2*s));a=1+c*a,a=1/(Math.abs(a)<r?r:a),i=1+c/i,Math.abs(i)<r&&(i=r),o*=a*i;let l=-(e+s)*(e+t+s)*n/((e+2*s)*(e+2*s+1));a=1+l*a,a=1/(Math.abs(a)<r?r:a),i=1+l/i,Math.abs(i)<r&&(i=r);let u=a*i;if(o*=u,Math.abs(u-1)<I)return o}throw Error(`getNonCentralFUpperTail beta continued fraction did not converge`)}function H(e,t,n,r){if(n<=0)return-1/0;if(r<=0)return 0;let i=n<.5?Math.log(n):Math.log1p(-r),a=r<.5?Math.log(r):Math.log1p(-n);if(t===1)return e*i;if(e===1)return Math.log(-Math.expm1(t*a));let o=-B(e,t)+e*i+t*a;if(n<1/(1+(t+1)/(e+1)))return Math.min(0,o+Math.log(V(e,t,n))-Math.log(e));let s=o+Math.log(V(t,e,r))-Math.log(t);return Math.log(-Math.expm1(Math.min(0,s)))}function U(e,t){if(e===-1/0)return t;if(t===-1/0)return e;let n=Math.max(e,t);return n+Math.log1p(Math.exp(Math.min(e,t)-n))}function W(e,t,n,r){if(Number.isNaN(e)||Number.isNaN(r)||!Number.isFinite(t)||t<=0||!Number.isFinite(n)||n<=0)return NaN;if(Number.isFinite(r)){if(e===1/0)return 0;if(e<=0)return 1}if(!Number.isFinite(r)||r>L)throw Error(`getNonCentralFUpperTail nonCentrality must be finite and at most 10000`);let i=t/2,a=n/2,o=n/t,s=e>o?o/e:e/o,c=s/(1+s),l=1/(1+s),u=e>o?c:l,d=e>o?l:c,f=Math.max(r,0)/2,p=e=>H(a,i+e,u,d);if(f===0)return Math.exp(p(0));let m=Math.floor(f),h=Math.log(f),g=-f+m*h-z(m+1),_=g+p(m),v=g,y=!1;for(let e=1;e<=F;e++){let t=m+e;v+=h-Math.log(t),_=U(_,v+p(t));let n=f/(t+1);if(v+Math.log(n)-Math.log1p(-n)<=Math.log(I)+_){y=!0;break}}if(!y)throw Error(`getNonCentralFUpperTail upper mixture did not converge`);v=g;for(let e=1;e<=Math.min(m,F);e++){let t=m-e;v+=Math.log(t+1)-h;let n=p(t);_=U(_,v+n);let r=t/f;if(v+n+Math.log(r)-Math.log1p(-r)<=Math.log(I)+_)break}return Math.exp(Math.min(0,_))}function G(e){let t=M;return W(e[t.fStatistic],e[t.numeratorDegreesOfFreedom],e[t.denominatorDegreesOfFreedom],e[t.nonCentrality])}function K(e){try{let t=G(e);return Number.isFinite(t)?{pValue:t,unavailableReason:null}:{pValue:null,unavailableReason:`Geographical detector summary has undefined statistics`}}catch(e){if(!(e instanceof Error)||!e.message.startsWith(`getNonCentralFUpperTail `))throw e;return{pValue:null,unavailableReason:e.message}}}var q=M,J=4294967295,Y=5,X=[.64,.2,.86,.84],Z=[.9,.2,.97,.84],Q=_({parameters:D,caption:`Chicago tract variables stratified by a cross you place; the bar on the right is q.`,createInputs:({random:e,world:t})=>({...C(e,t),world:t,cut:[t.width*x/2,.5]}),build(e,t,n){let r=e.allocate(`responses`,`float32`,t.count),i=e.allocate(`labels`,`uint32`,t.count),a=e.allocate(`summary`,`float32`,q.length);e.graph.add(new P({values:r.view,labels:i.view,labelCapacity:n.labelCapacity,output:{summary:a.view}}));let o=e.allocate(`strata`,`uint32`,t.count),s=E(e,`means`,Y);return{outputs:{summary:a,strata:o,bars:s,map:w(e,t)},update:e=>{let n=[t.povertyShare,t.unemploymentShare,Float32Array.from(t.age65,(e,n)=>e/t.population[n])][e.variable],a=e.stratifier===0?Uint32Array.from({length:t.count},(e,n)=>+(t.centers[n*2]>t.cut[0])+(t.centers[n*2+1]>t.cut[1]?2:0)):S(e.stratifier===1?Float32Array.from(t.age65,(e,n)=>e/t.population[n]):t.unemploymentShare,Y);r.write(n),i.write(a),o.write(Uint32Array.from(a,t=>t<e.labelCapacity?t:J));let c=new Float32Array(Y),l=new Float32Array(Y);a.forEach((t,r)=>{t>=e.labelCapacity||(c[t]+=n[r],l[t]++)}),s.positions.write(T(Y,c.map((e,t)=>l[t]?e/l[t]/.6:0),X,t.world))}}},rebuildOn:[`labelCapacity`],buildCache:3,async afterRun({outputs:e,upload:t}){let n=await v(e.summary),r=Number.isFinite(n[q.q])?n[q.q]:0;return{q:t(`q`,`float32`,Float32Array.of(r)),summary:n}},interaction:{kind:`place`,hint:`place the cross`,rest:[x/2,.5],resolve(e,{inputs:t,outputs:n,values:r,world:i,peek:a}){let o=Math.min(e.x,i.width*x);t.cut=[o,e.y];let s=a(n.summary),c=s?K(s):void 0;return{rerun:r.stratifier===0,glyphs:r.stratifier===0?[{shape:`line`,from:[o,0],to:[o,i.height],dashed:!0},{shape:`line`,from:[0,e.y],to:[i.width*x,e.y],dashed:!0},{shape:`crosshair`,at:[o,e.y],size:7}]:[],readout:s?`${r.stratifier+r.variable===3&&r.stratifier*r.variable===2?`circular (same variable) · `:``}${[`cross`,`age 65+ quintiles`,`unemployment quintiles`][r.stratifier]} · q ${s[q.q].toFixed(2)} · F ${s[q.fStatistic].toFixed(1)} · p ${c?.pValue?.toPrecision(2)??`unavailable (${c?.unavailableReason})`}`:`q …`}}},draw:({inputs:e,outputs:t,extra:n})=>[y(t.map,e,t.strata),b(t.map,e),{layer:`polygons`,positions:t.bars.positions,indices:t.bars.indices,owners:t.bars.owners,values:t.bars.classes,triangleCount:10},{layer:`chart`,kind:`bars`,values:n.q,ramp:`sequential`,range:[0,1],rectangle:Z}]});export{Q as default};