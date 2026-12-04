import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{C as t,D as n,N as r,_ as i,j as a,n as o,v as s,w as c,x as l}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as u}from"./spatial-context-DmS4L1rK.js";import{d,n as f}from"./construction-snapshot-DoJVhTks.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{a as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{s as h,t as g,u as _}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as v}from"./gpu-splat-transform-validity-BHWUPHmM.js";import{r as y}from"./splat-scene-BBLMb_cA.js";import{p as b,r as x}from"./wgsl-common-BKrfDSni.js";import{n as S,t as C}from"./splat-sh-numerics-wgsl-CBMfi28X.js";import{n as w}from"./define-run-CmSjKmXo.js";import{o as T,s as E}from"./pointer-overlay-BrluZLp7.js";import{a as D}from"./scene-B2czsKer.js";import{hn as O}from"./entry-preview-BpX85BBF.js";var k=[`invalidCount`],A=3,j=12;function M(e,t,n){i(e,`degree`,t.degree,0,A,`SPLAT_SH_MAXIMUM_DEGREE`),a(t.coefficients,[`float32x3`],`${e} coefficients`,e);let s=(t.degree+1)**2,c=t.coefficients.length/s,l=Math.floor(o/(s*j));return i(e,`coefficients.length / ${s} (Gaussian rows)`,c,0,l,`degree-dependent packed storage binding row limit`),a(t.parameters,[`float32`],`${e} parameters`,e),r(e,`parameters`,t.parameters,n),t.mask!==void 0&&(a(t.mask,[`uint32`],`${e} mask`,e),r(e,`mask`,t.mask,c)),{coefficientCount:s,rowCount:c}}function N(e,t){return y(e,t,k),f(t,k)}function P(e,t,n,i,o){let s=n.status.invalidCount;a(n.validity,[`uint32`],`${e} output.validity`,e),r(e,`output.validity`,n.validity,t),a(s,[`uint32`],`${e} output.status.invalidCount`,e),r(e,`output.status.invalidCount`,s,1),c(e,{...i,"output.validity":n.validity,"output.status.invalidCount":s},o),c(e,i,{"output.validity":n.validity,"output.status.invalidCount":s}),c(e,{"output.validity":n.validity},{"output.status.invalidCount":s})}function F(e,t){return e===0?1:t+v(e)}function I(e,r,i,a,o,s,c){if(a===0)return n(r,e,Object.values(s)),m(e,r,{"output.status.invalidCount":o}),[g(e,{id:`${r}-clear-invalid`,operation:i,view:o,type:`u32`,value:`0u`})];m(e,r,{...s,"output.status.invalidCount":o}),t(e.device,r,`invalidRows`,a*4,`reduce the Gaussian row count`);let l=d(e,`${r}-invalid-rows`,`uint32`,a);return[...c(l),...new p({id:`${r}-invalid-count`,input:l,output:o,operation:`sum`}).getCommandNodes(e)]}function L(e,t){return _(Math.sqrt(e/(t*Math.PI)))}var R=`
fn getSplatSHBasis(basisIndex: u32, direction: vec3f) -> f32 {
  let horizontalSquared = direction.xy * direction.xy;
  let radiusSquared = horizontalSquared.x + horizontalSquared.y;
  let heightSquared = direction.z * direction.z;
  let azimuthDifference = horizontalSquared.x - horizontalSquared.y;
  switch basisIndex {
    case 0u: { return ${L(1,4)}; }
    case 1u: { return -${L(3,4)} * direction.y; }
    case 2u: { return ${L(3,4)} * direction.z; }
    case 3u: { return -${L(3,4)} * direction.x; }
    case 4u: { return ${L(15,4)} * direction.x * direction.y; }
    case 5u: { return -${L(15,4)} * direction.y * direction.z; }
    case 6u: { return ${L(5,16)} * (2.0 * heightSquared - radiusSquared); }
    case 7u: { return -${L(15,4)} * direction.x * direction.z; }
    case 8u: { return ${L(15,16)} * azimuthDifference; }
    case 9u: { return -${L(35,32)} * direction.y * (3.0 * horizontalSquared.x - horizontalSquared.y); }
    case 10u: { return ${L(105,4)} * direction.x * direction.y * direction.z; }
    case 11u: { return -${L(21,32)} * direction.y * (4.0 * heightSquared - radiusSquared); }
    case 12u: { return ${L(7,16)} * direction.z * (2.0 * heightSquared - 3.0 * radiusSquared); }
    case 13u: { return -${L(21,32)} * direction.x * (4.0 * heightSquared - radiusSquared); }
    case 14u: { return ${L(105,16)} * azimuthDifference * direction.z; }
    case 15u: { return ${L(35,32)} * direction.x * (3.0 * horizontalSquared.y - horizontalSquared.x); }
    default: { return 0.0; }
  }
}
`,z=`
${b}
${x}

fn isSplatSHVectorFinite(value: vec3f) -> bool {
  return isFiniteValue(value.x) && isFiniteValue(value.y) && isFiniteValue(value.z);
}
`;function B(e,t){let{id:n,operation:r,degree:i,rowCount:a,coefficientCount:o,positions:s,coefficients:c,parameters:l,mask:u,output:d,invalidRows:f}=t;return h(e,{id:n,operation:r,invocationCount:a,bindings:[{name:`positions`,view:s,type:`u32`,access:`read`},{name:`coefficients`,view:c,type:`f32`,access:`read`},{name:`parameters`,view:l,type:`u32`,access:`read`},...u?[{name:`rowMask`,view:u,type:`u32`,access:`read`}]:[],{name:`outputColors`,view:d.colors,type:`f32`,access:`read_write`},{name:`validity`,view:d.validity,type:`u32`,access:`read_write`},{name:`invalidRows`,view:f,type:`u32`,access:`read_write`}],declarations:`
${i>0?S:``}
${R}
${z}
${C}

const COEFFICIENT_COUNT: u32 = ${o}u;

fn evaluateSplatColor(rowIndex: u32) -> SplatSHResult {
  let positionWord = positionsOffset + rowIndex * 3u;
  let position = vec3u(positions[positionWord], positions[positionWord + 1u], positions[positionWord + 2u]);
  let cameraPosition = vec3u(parameters[parametersOffset], parameters[parametersOffset + 1u],
    parameters[parametersOffset + 2u]);
  let exponentMask = vec3u(0x7f800000u);
  if (any((position & exponentMask) == exponentMask) || any((cameraPosition & exponentMask) == exponentMask)) {
    return SPLAT_SH_INVALID_RESULT;
  }
  ${i>0?`
  let direction = getSplatSHViewDirection(position, cameraPosition);
  if (all(direction == vec3f(0.0))) { return SPLAT_SH_INVALID_RESULT; }
  `:`let direction = vec3f(0.0);`}
  let firstWord = coefficientsOffset + rowIndex * 3u * COEFFICIENT_COUNT;
  var redBins: SplatSHColorBins;
  var greenBins: SplatSHColorBins;
  var blueBins: SplatSHColorBins;
  for (var basisIndex = 0u; basisIndex < COEFFICIENT_COUNT; basisIndex++) {
    let word = firstWord + basisIndex * 3u;
    let coefficient = vec3f(coefficients[word], coefficients[word + 1u], coefficients[word + 2u]);
    if (!isSplatSHVectorFinite(coefficient)) { return SPLAT_SH_INVALID_RESULT; }
    // The normalized degree-0 through degree-3 basis weights have magnitude below one.
    let product = getSplatSHBasis(basisIndex, direction) * coefficient;
    addSplatSHColorTerm(&redBins, product.r);
    addSplatSHColorTerm(&greenBins, product.g);
    addSplatSHColorTerm(&blueBins, product.b);
  }
  addSplatSHColorTerm(&redBins, 0.5);
  addSplatSHColorTerm(&greenBins, 0.5);
  addSplatSHColorTerm(&blueBins, 0.5);
  return finishSplatSHColor(finishSplatSHColorChannel(&redBins),
    finishSplatSHColorChannel(&greenBins), finishSplatSHColorChannel(&blueBins));
}
`,body:`
let kept = ${u?`rowMask[rowMaskOffset + index] != 0u`:`true`};
var rgb = vec3f(getNaN());
var valid = false;
if (kept) {
  let evaluated = evaluateSplatColor(index);
  valid = evaluated.valid;
  if (valid) { rgb = evaluated.value; }
}
let colorWord = outputColorsOffset + index * 4u;
outputColors[colorWord] = rgb.x;
outputColors[colorWord + 1u] = rgb.y;
outputColors[colorWord + 2u] = rgb.z;
outputColors[colorWord + 3u] = f32(valid);
validity[validityOffset + index] = u32(valid);
invalidRows[invalidRowsOffset + index] = u32(kept && !valid);
`})}function V(e){return H(`gpu-splat-view-color`,`cameraPosition`,e.cameraPosition,3)}function H(t,n,r,i){e(t,r?.length===i,`${n} must have ${i} components`);let a=new Float32Array(i);for(let e=0;e<i;e++){let i=r[e];l(t,`${n}[${e}]`,i),a[e]=i}return a}var U=`gpu-splat-view-color`,W=class{id;props;estimatedCommandNodeCount;rowCount;coefficientCount;constructor(t){let n=f(t,[`id`,`positions`,`degree`,`coefficients`,`mask`,`parameters`,`spatialContext`,`output`]);this.id=n.id??U;let i=this.id,{rowCount:o,coefficientCount:c}=M(i,n,3);a(n.positions,[`float32x3`],`${i} positions`,i),r(i,`positions`,n.positions,o);let l=u(i,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]});e(i,n.output!=null,`output must be given`);let d=f(n.output,[`colors`,`validity`,`status`]),p=N(i,d.status),m=Object.freeze({...d,status:p});a(d.colors,[`float32x4`],`${i} output.colors`,i),r(i,`output.colors`,d.colors,o),P(i,o,m,{"output.colors":d.colors},{positions:n.positions,coefficients:n.coefficients,parameters:n.parameters,mask:n.mask}),this.rowCount=o,this.coefficientCount=c,this.estimatedCommandNodeCount=F(o,1),s(i,this.estimatedCommandNodeCount),this.props=Object.freeze({...n,spatialContext:l,output:m})}getCommandNodes(e){let{degree:t,positions:n,coefficients:r,parameters:i,mask:a,output:o}=this.props,s=`GPUSplatViewColor`;return I(e,this.id,s,this.rowCount,o.status.invalidCount,{positions:n,coefficients:r,parameters:i,mask:a,"output.colors":o.colors,"output.validity":o.validity},c=>[B(e,{id:`${this.id}-evaluate`,operation:s,degree:t,rowCount:this.rowCount,coefficientCount:this.coefficientCount,positions:n,coefficients:r,parameters:i,mask:a,output:o,invalidRows:c})])}},G=80,K=960,q=740,J=1,Y=12,X=1/Math.sqrt(4*Math.PI),Z=E(O,`cameraPosition[0]`),Q=E(O,`cameraPosition[1]`);function $(e,t,n){return[n.width/2+e/K,n.height/2+t/K]}var ee=w({parameters:O,caption:`Synthetic mountain with one Gaussian color per map cell. Camera height stays at 740 m.`,createInputs:({aspect:e})=>{let t=T(Math.round(G*e),8,192),n=t*G,r=new Float32Array(n*3),i=new Float32Array(n),a=new Float32Array(n*Y);for(let o=0;o<n;o++){let n=((o%t+.5)/t-.5)*K*e,s=(.5-(Math.floor(o/t)+.5)/G)*K,c=D(n,s);r.set([n,s,c],o*3),i[o]=c;let l=D(n+1,s)-c,u=D(n,s+1)-c,d=Math.hypot(l,u,1),f=T((c-30)/320,0,1),p=[.17+.37*f,.29+.25*f,.25+.32*f],m=o*Y;a.set(p.map(e=>(e-.5)/X),m);let h=-.66*u/d,g=-.66/d,_=-.66*l/d;a.set([h-.28,h,h+.3,g,g,g,_+.33,_-.2,_-.18],m+3)}return{columns:t,positions:r,elevations:i,coefficients:a}},build(e,t){let n=t.elevations.length,r=e.upload(`centers`,`float32x3`,t.positions),i=e.upload(`coefficients`,`float32x3`,t.coefficients),a=e.upload(`elevations`,`float32`,t.elevations),o=e.allocate(`camera`,`float32`,3),s=e.allocate(`colors`,`float32x4`,n),c=e.allocate(`validity`,`uint32`,n),l=e.allocate(`invalid-count`,`uint32`,1);return e.graph.add(new W({degree:J,positions:r.view,coefficients:i.view,parameters:o.view,output:{colors:s.view,validity:c.view,status:{invalidCount:l.view}}})),{outputs:{colors:s,elevations:a},update:e=>o.write(V({cameraPosition:[e[Z.id],e[Q.id],q]}))}},interaction:{kind:`place`,hint:`move the camera`,rest:({world:e,toUnit:t})=>t($(Z.default,Q.default,e)),resolve(e,{world:t}){let n=Math.fround(T((T(e.x,0,t.width)-t.width/2)*K,Z.min,Z.max)),r=Math.fround(T((T(e.y,0,t.height)-t.height/2)*K,Q.min,Q.max));return{values:{[Z.id]:n,[Q.id]:r},glyphs:[{shape:`crosshair`,at:$(n,r,t)}],readout:`Camera E ${n.toFixed(0)} · N ${r.toFixed(0)} m`}}},draw:({inputs:e,outputs:t})=>[{layer:`raster`,context:!0,values:t.elevations,columns:e.columns,rows:G,ramp:`grey`,range:[0,380]},{layer:`image`,colors:t.colors,columns:e.columns,rows:G,smoothing:!0}]});export{ee as default};