import{n as e}from"./analysis-validation-error-CvcPbFHS.js";import{u as t}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as n}from"./geometry-equality-distance-wgsl-BbX3jsuH.js";function r(t,n){e(t,`toleranceMetric`,n===void 0?`per-coordinate`:n,[`per-coordinate`,`euclidean`])}function i(e,r){return`${n}
fn withinTolerance(left:vec2f,right:vec2f)->bool {
  let tolerance=${t(e)};
  ${r===`euclidean`?`return geometryWithinTolerance(left,right,tolerance);`:`let delta=abs(left-right);let magnitude=max(delta.x,delta.y);
  if(magnitude>tolerance) {return false;}
  return true;`}
}`}export{r as n,i as t};