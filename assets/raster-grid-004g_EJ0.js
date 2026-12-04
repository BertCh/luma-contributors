import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{i as t,r as n}from"./earth-DODowzP2.js";import{t as r}from"./web-mercator-B0kaE2A1.js";import{_ as i}from"./gpu-contributor-utils-OuVhDNj4.js";import{u as a}from"./wgsl-kernel-nodes-fscJqtt3.js";import{n as o}from"./construction-snapshot-DoJVhTks.js";var s=n*(2-n),c=t*Math.PI/180,l=.017453292519943295,u=`const DEGREES_TO_RADIANS: f32 = ${l};`;function d(e){let[t,n,,r,i,a]=e.affine,o=e.pixelInterpretation===`point`?-.5:0;return{cellSize:[Math.hypot(t,r),Math.hypot(n,i)],northEdge:i*o+a,southEdge:i*(e.height+o)+a}}function f(e,t,n){let{cellSize:r,northEdge:i,southEdge:a}=d(t);e[n.cellSizeIndex]=r[0],e[n.cellSizeIndex+1]=r[1],e[n.northEdgeIndex]=i,e[n.northEdgeIndex+1]=a}function p(e,t){if(e===`uniform`)return[1,1];if(e===`web-mercator`){let e=t/r,n=Math.tanh(e),i=1-s*n*n,a=1/Math.sqrt(i),o=1/Math.cosh(e);return[a*o,a*(1-s)/i*o]}let n=t*Math.PI/180,i=Math.sin(n),a=1-s*i*i,o=c/Math.sqrt(a);return[o*Math.cos(n),o*(1-s)/a]}function m(e){let t=a(s),n=a(1-s);return e===`web-mercator`?`// WGS84 ground meters per EPSG:3857 meter at the row latitude atan(sinh(y / a)):
  // x = N cos(lat) / a, y = M cos(lat) / a, with cos(lat) = 1 / cosh(y / a).
  let mercatorY = edge * ${a(1/r)};
  let sinLatitude = tanh(mercatorY);
  let curvature = 1.0 - ${t} * sinLatitude * sinLatitude;
  let primeVertical = 1.0 / sqrt(curvature);
  let groundScale = vec2<f32>(primeVertical, primeVertical * ${n} / curvature) / cosh(mercatorY);`:`// WGS84 meters per degree at the row latitude: x = N cos(lat) PI / 180, y = M PI / 180.
  let latitude = edge * ${a(l)};
  let sinLatitude = sin(latitude);
  let curvature = 1.0 - ${t} * sinLatitude * sinLatitude;
  let primeVertical = ${a(c)} / sqrt(curvature);
  let groundScale = vec2<f32>(primeVertical * cos(latitude), primeVertical * ${n} / curvature);`}function h(e,t=`f32`){let n=e===`south`?-1:1;return`const ROW_NORTH_SIGN: ${t} = ${t===`f32`?`${n}.0`:n};`}function g(e,t){let n=t.settingsName??`settings`,r=`${n}Offset`,i=`vec2<f32>(${n}[${r} + ${t.cellSizeIndex}u], ${n}[${r} + ${t.cellSizeIndex+1}u])`;return e===`uniform`?`fn getGroundCellSize(row: u32) -> vec2<f32> {
  let cellSize = ${i};
  return cellSize;
}`:`fn getGroundCellSize(row: u32) -> vec2<f32> {
  let cellSize = ${i};
  let rowFraction = (f32(row) + 0.5) / f32(HEIGHT);
  let edge = ${`mix(${n}[${r} + ${t.northEdgeIndex}u], ${n}[${r} + ${t.northEdgeIndex+1}u], rowFraction)`};
  ${m(e)}
  return cellSize * groundScale;
}`}function _(e,t,n,r){let[i,a]=t.cellSize;if(e===`uniform`)return[i,a];let o=t.northEdge??0,[s,c]=p(e,o+((t.southEdge??0)-o)*(n/r));return[i*s,a*c]}var v=`
// Unit pixel step along a ground-space unit direction on cells of groundCell meters.
fn getPixelDirection(groundDirection: vec2<f32>, groundCell: vec2<f32>) -> vec2<f32> {
  if (groundCell.x == groundCell.y) { return groundDirection; }
  return normalize(groundDirection / groundCell);
}`;function y(e,t){if(![`uniform`,`web-mercator`,`geographic`].includes(t??`uniform`))throw Error(`${e} cellSizeMode must be uniform, web-mercator, or geographic`)}function b(e,t){if(![`south`,`north`].includes(t??`south`))throw Error(`${e} rowDirection must be south or north`)}function x(t,n){let r=o(n,[`grid`,`cellSizeMode`,`localOrigin`]),a=o(r.grid,[`width`,`height`,`affine`,`pixelInterpretation`]),s={...a,affine:Object.freeze([...a.affine])};i(t,`grid.width`,s.width,1),i(t,`grid.height`,s.height,1),i(t,`grid cells`,s.width*s.height,1),e(t,s.affine.length===6&&s.affine.every(Number.isFinite),`grid.affine must contain six finite values`),e(t,[`area`,`point`].includes(s.pixelInterpretation),`grid.pixelInterpretation must be area or point`),y(t,r.cellSizeMode);let c=r.cellSizeMode??`uniform`,[l,u,f,p,m,h]=s.affine,g=l*m-u*p;e(t,Number.isFinite(g)&&g!==0,`grid.affine must be invertible (finite nonzero determinant), received determinant ${g}`,{code:`REQUIREMENT`,path:`grid.affine`,received:s.affine,expected:`finite nonzero determinant`}),e(t,c===`uniform`||u===0&&p===0,`grid.affine must be axis-aligned for geographic or web-mercator cellSizeMode`);let _=Object.freeze([...r.localOrigin??[0,0]]);e(t,_.length===2&&_.every(Number.isFinite),`localOrigin must contain two finite coordinates`);let v=Float32Array.of(f-_[0],h-_[1],l,u,p,m,g,0),b=v[2]*v[5]-v[3]*v[4];return v[6]=b,e(t,v.every(Number.isFinite)&&v[6]!==0&&b!==0,`grid.affine relative to localOrigin must be finite and invertible in float32`),{cellCount:s.width*s.height,cellSizeMode:c,localOrigin:_,georeference:d(s),affineDeterminant:g,parameterValues:v}}export{g as a,h as c,b as d,f,_ as i,x as l,v as n,p as o,d as r,m as s,u as t,y as u};