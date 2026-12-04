import{C as e,_ as t,a as n,c as r,d as i,f as a,g as o,h as s,i as c,l,m as u,n as d,o as f,p,r as m,s as h,t as g,u as _,v,y}from"./variance-products-kernels-BuWpVTxt.js";import{n as b}from"./vertical-datum-CNu7jLiK.js";import{n as x}from"./construction-snapshot-DoJVhTks.js";import{r as S}from"./analysis-validation-error-CvcPbFHS.js";import{s as C}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as w}from"./raster-band-CkYV6eRc.js";import{t as T}from"./gpu-raster-grid-Czdi1kaA.js";import{n as E}from"./define-run-CmSjKmXo.js";import{a as D}from"./pointer-overlay-BrluZLp7.js";import{_l as O}from"./entry-preview-BpX85BBF.js";var k=class{id;cellCount;before;after;covariance;covarianceCalibration;output;constructor(e){let n=x(e,[`id`,`grid`,`before`,`after`,`dependence`,`output`]),r=n.id??`gpu-raster-change-significance`;this.id=r;let{grid:i,cellCount:a}=_(r,n.grid);this.cellCount=a,this.before=u(r,`before`,n.before,i,this.cellCount),this.after=u(r,`after`,n.after,i,this.cellCount),`bands`in this.before&&`bands`in this.after&&b(r,this.before.bands.mean.verticalDatum,this.after.bands.mean.verticalDatum,`before.mean.verticalDatum`);let s=this.before.sampling,c=this.after.sampling;s&&c&&S(r,s.cameraParameters===c.cameraParameters&&s.cameraKind===c.cameraKind&&s.depthKind===c.depthKind&&s.splatDepth===c.splatDepth,`before and after splat-depth estimates must share cameraParameters, cameraKind, depthKind and splatDepth`),S(r,n.dependence!=null,`dependence must explicitly specify independence or covariance`);let l=x(n.dependence,[`kind`,`covariance`,`calibration`]);S(r,l.kind===`independent`||l.kind===`covariance`,`dependence.kind must be 'independent' or 'covariance'`),l.kind===`covariance`?(S(r,l.covariance!=null,`dependence.covariance must be given`),this.covariance=p(r,`dependence.covariance`,l.covariance,this.cellCount),l.calibration!==void 0&&(t(r,`dependence.calibration`,l.calibration,1),this.covarianceCalibration=l.calibration)):(S(r,l.covariance===void 0,`dependence.covariance must be absent when independent`),S(r,l.calibration===void 0,`dependence.calibration must be absent when independent`)),S(r,n.output!=null,`output must be given`);let d=x(n.output,[`difference`,`variance`,`pValue`,`validity`,`status`]),f=o(r,d.status);for(let e of[`difference`,`variance`,`pValue`])y(r,`output.${e}`,d[e],`float32`,this.cellCount);y(r,`output.validity`,d.validity,`uint32`,this.cellCount),this.output={...d,status:f},v(r,this.getInputViews(),this.getOutputViews(),{"before.mean.cameraParameters":s?.cameraParameters,"after.mean.cameraParameters":c?.cameraParameters})}getInputViews(){return{...this.before.views,...this.after.views,"dependence.covariance.storage.values":this.covariance?.values,"dependence.covariance.validity":this.covariance?.validity,"dependence.calibration":this.covarianceCalibration}}getOutputViews(){let{difference:e,variance:t,pValue:n,validity:r,status:i}=this.output;return{"output.difference":e,"output.variance":t,"output.pValue":n,"output.validity":r,"output.status.approximation":i.approximation,"output.status.inputIncomplete":i.inputIncomplete}}getCommandNodes(e){let{id:t,cellCount:o,before:u,after:p,covariance:_,covarianceCalibration:v,output:y}=this,b=`GPURasterChangeSignificance`,x=a(u),S=a(p),w=_&&i(`covarianceValues`,_,v?0:void 0),T=[...u.losses,...p.losses],E=l(o,!!w);s(e,t,{...this.getInputViews(),...this.getOutputViews()},E.beforeLength,E.allocationLength,Math.max(x.bindings.length+2,S.bindings.length+2,6+Number(!!w),T.length+2));let D=h(e,t,E.allocationLength),O=(t,n)=>e.createDataView(D.buffer,{format:`float32`,length:t,byteOffset:n*Float32Array.BYTES_PER_ELEMENT}),k=O(E.beforeLength,0),A=O(E.afterLength,E.afterOffset),j=w&&O(o,E.covarianceOffset);return[r(e,t,b,y.status,T),f(e,t,b,`before`,o,x,k,y.status.inputIncomplete,!!w),f(e,t,b,`after`,o,S,A,y.status.inputIncomplete),...w&&j?[n(e,t,b,o,w,j,v)]:[],C(e,{id:t,operation:b,invocationCount:o,bindings:[{name:`beforeEstimate`,view:k,access:`read`,type:`f32`},{name:`afterEstimate`,view:A,access:`read`,type:`f32`},...j?[{name:`packedCovariance`,view:j,access:`read`,type:`f32`}]:[],{name:`difference`,view:y.difference,access:`read_write`,type:`f32`},{name:`variance`,view:y.variance,access:`read_write`,type:`f32`},{name:`pValue`,view:y.pValue,access:`read_write`,type:`f32`},{name:`validity`,view:y.validity,access:`read_write`,type:`u32`}],declarations:m+c+g+(w?d:``),body:`
let beforeIndex = beforeEstimateOffset + index * 2u;
let afterIndex = afterEstimateOffset + index * 2u;
let beforeMean = beforeEstimate[beforeIndex];
let afterMean = afterEstimate[afterIndex];
let beforeVariance = beforeEstimate[beforeIndex + 1u];
let afterVariance = afterEstimate[afterIndex + 1u];
var cellDifference = getNaN();
var cellVariance = getNaN();
var cellProbability = getNaN();
var usable = false;
if (isFiniteValue(beforeMean) && isFiniteValue(afterMean)) {
  let candidateDifference = afterMean - beforeMean;
  ${w?`
  let covarianceValue = packedCovariance[packedCovarianceOffset + index];
  var candidateVariance = getNaN();
  if (isFiniteValue(covarianceValue) &&
      (covarianceValue > 0.0 || hasChangeVarianceHeadroom(beforeVariance, afterVariance)) &&
      isVarianceCovarianceFeasible(beforeVariance, afterVariance, covarianceValue)) {
    let runtimeZero = bitcast<u32>(beforeEstimate[beforeEstimateOffset + 2u * INVOCATION_COUNT]);
    candidateVariance = getVarianceOfDifference(beforeVariance, afterVariance, covarianceValue, runtimeZero);
  }
  `:`
  var candidateVariance = getNaN();
  if (hasChangeVarianceHeadroom(beforeVariance, afterVariance)) {
    candidateVariance = beforeVariance + afterVariance;
  }
  `}
  if (isFiniteValue(candidateDifference) && isUsableChangeVariance(candidateVariance)) {
    cellDifference = candidateDifference;
    cellVariance = candidateVariance;
    if (candidateVariance == 0.0) {
      cellProbability = select(0.0, 1.0, candidateDifference == 0.0);
    } else {
      cellProbability = getVarianceTwoSidedNormalTail(abs(candidateDifference) / sqrt(candidateVariance));
    }
    usable = true;
  }
}
difference[differenceOffset + index] = cellDifference;
variance[varianceOffset + index] = cellVariance;
pValue[pValueOffset + index] = cellProbability;
validity[validityOffset + index] = select(0u, 1u, usable);`})]}},A=E({parameters:O,caption:`Two-sided p-values for two synthetic epochs with supplied covariance.`,createInputs(){let e=new Float32Array(3456),t=new Float32Array(e.length),n=new Float32Array(e.length);for(let r=0;r<e.length;r++){let i=(r%72+.5)/72,a=(Math.floor(r/72)+.5)/48;e[r]=Math.sin(7*i+4*a)+.6*Math.cos(8*a-2*i);let o=3*Math.exp(-26*((i-.29)**2+(a-.36)**2)),s=2.5*Math.exp(-30*((i-.68)**2+(a-.64)**2));t[r]=e[r]+o-s+.2*Math.sin(11*i+6*a),n[r]=1+Math.max(0,.5*Math.sin(5*i-6*a))}return{columns:72,rows:48,before:e,after:t,variances:n}},build(t,{columns:n,rows:r,before:i,after:a,variances:o}){let s=T({width:n,height:r}),c=i.length,l=t.upload(`before-mean`,`float32`,i),u=t.upload(`after-mean`,`float32`,a),d=w(t.upload(`variance`,`float32`,o).view,s),f=t.allocate(`after-calibration`,`float32`,6),p=t.allocate(`covariance`,`float32`,c),m=new Float32Array(c),h=t.allocate(`difference`,`float32`,c),g=t.allocate(`change-variance`,`float32`,c),_=t.allocate(`p-value`,`float32`,c),v=t.allocate(`validity`,`uint32`,c),y=t.allocate(`approximation`,`uint32`,1),b=t.allocate(`input-incomplete`,`uint32`,1);return t.graph.add(new k({grid:s,before:{kind:`bands`,mean:w(l.view,s),variance:d},after:{kind:`bands`,mean:w(u.view,s),variance:d,calibration:f.view},dependence:{kind:`covariance`,covariance:w(p.view,s)},output:{difference:h.view,variance:g.view,pValue:_.view,validity:v.view,status:{approximation:y.view,inputIncomplete:b.view}}})),{outputs:{beforeMean:l,pValue:_},update:t=>{p.write(m.fill(t.covariance)),f.write(e({offset:t.offset},{}))}}},interaction:D(O,{kind:`pad`,hint:`steer covariance and offset`,x:`covariance`,y:`offset`,decorate:(e,t)=>({glyphs:[{shape:`crosshair`,at:[t.x,t.y]}]})}),draw:({inputs:{columns:e,rows:t},outputs:n})=>[{layer:`raster`,values:n.beforeMean,columns:e,rows:t,range:[-1.6,1.6],context:!0},{layer:`raster`,values:n.pValue,columns:e,rows:t,range:[0,1]}]});export{A as default};