import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,n}from"./construction-snapshot-DoJVhTks.js";import{a as r}from"./graph-chunk-dispatch-DLy3DHz3.js";import{N as i,_ as a,j as o,w as s}from"./gpu-contributor-utils-OuVhDNj4.js";import{s as c}from"./wgsl-kernel-nodes-fscJqtt3.js";import{b as l}from"./spatial-context-DmS4L1rK.js";import{n as u,s as d}from"./spherical-limits-D3n_fm7G.js";import{n as f}from"./define-run-CmSjKmXo.js";import{B as p,V as m}from"./pointer-overlay-BrluZLp7.js";import{r as h}from"./text-fVlFSh6m.js";import{n as g}from"./convert-CetlEYhY.js";import{Zg as _}from"./entry-preview-BpX85BBF.js";import{n as v}from"./polygons--0zAAHu9.js";var y=262144,b=2**-17;function x(n,r,i,o,s=u){a(n,`rowCount`,r,1,y),e(n,i===`orientation`||i===`crossing`,`predicate must be 'orientation' or 'crossing'`),e(n,o===(i===`crossing`),`fourth is required only for crossing`),e(n,typeof s==`object`&&!!s,`spatialContext must be a longitude-latitude context with great-circle edges`);let c=t(s);return e(n,c.coordinateSpace===`longitude-latitude`,`spatialContext.coordinateSpace must be 'longitude-latitude'`),e(n,c.metric===`none`||c.metric===`great-circle`,`spatialContext.metric must be 'none' or 'great-circle'`),e(n,c.edgeModel===`great-circle`,`spatialContext.edgeModel must be 'great-circle'`),l(n,c,d)}var S=`
const S2_PREDICATE_ERROR_BAND: f32 = ${b};
const S2_PREDICATE_UNCERTAIN: i32 = 2i;
const S2_PREDICATE_INVALID: i32 = 3i;

fn isS2Direction(words: vec3u) -> bool {
  // Test the original IEEE words, including subnormals and nonfinite encodings.
  let magnitude = words & vec3u(0x7fffffffu);
  return all(magnitude <= vec3u(0x3f800000u)) && any(magnitude != vec3u(0u));
}

fn getS2OrientationBand(first: vec3f, second: vec3f, third: vec3f) -> i32 {
  let determinant =
    (first.y * second.z - first.z * second.y) * third.x +
    (first.z * second.x - first.x * second.z) * third.y +
    (first.x * second.y - first.y * second.x) * third.z;
  if (abs(determinant) <= S2_PREDICATE_ERROR_BAND) {
    return S2_PREDICATE_UNCERTAIN;
  }
  return select(-1i, 1i, determinant > 0.0);
}
`;function C(e){let t=e===`crossing`?[`first`,`second`,`third`,`fourth`]:[`first`,`second`,`third`],n=t.map(e=>`let ${e}Words = vec3u(
    ${e}[${e}Offset + word], ${e}[${e}Offset + word + 1u],
    ${e}[${e}Offset + word + 2u]);`),r=t.map(e=>`!isS2Direction(${e}Words)`).join(` || `),i=t.map(e=>`let ${e}Direction = bitcast<vec3f>(${e}Words);`);return`
  let word = index * 3u;
  ${n.join(`
  `)}
  if (${r}) {
    band[bandOffset + index] = S2_PREDICATE_INVALID;
    return;
  }
  ${i.join(`
  `)}
  let firstSide = getS2OrientationBand(firstDirection, secondDirection, thirdDirection);
  ${e===`orientation`?`band[bandOffset + index] = firstSide;`:`
  let secondSide = getS2OrientationBand(firstDirection, secondDirection, fourthDirection);
  let thirdSide = getS2OrientationBand(thirdDirection, fourthDirection, firstDirection);
  let fourthSide = getS2OrientationBand(thirdDirection, fourthDirection, secondDirection);
  // Both straddles must select the same antipode. Certified conflicts take precedence.
  let sides = vec4i(firstSide, -secondSide, -thirdSide, fourthSide);
  if (any(sides == vec4i(1i)) && any(sides == vec4i(-1i))) {
    band[bandOffset + index] = 0i;
    return;
  }
  band[bandOffset + index] = select(
    1i, S2_PREDICATE_UNCERTAIN, any(abs(sides) == vec4i(S2_PREDICATE_UNCERTAIN)));`}`}var w=`GPUAdaptiveS2PredicateFilter`,T=class{id;estimatedCommandNodeCount=1;props;constructor(e){let{id:t=`adaptive-s2-predicate-filter`,predicate:r,spatialContext:a,output:c,...l}=n(e,[`id`,`predicate`,`spatialContext`,`first`,`second`,`third`,`fourth`,`output`]);this.id=t;let u={id:t,contributor:w};o(l.first,[`float32x3`],u,`first`),x(t,l.first.length,r,l.fourth!==void 0,a);let d=(e,n)=>{o(n,[`float32x3`],u,e),i(t,e,n,l.first.length)};d(`second`,l.second),d(`third`,l.third),r===`crossing`&&d(`fourth`,l.fourth),o(c,[`sint32`],u,`output`),i(t,`output`,c,l.first.length),s(t,{output:c},l),this.props=Object.freeze({id:t,predicate:r,...l,output:c})}getCommandNodes(e){let{predicate:t,first:n,second:i,third:a,fourth:o,output:s}=this.props;return r(e,this.id,{first:n,second:i,third:a,fourth:o,output:s}),[c(e,{id:this.id,operation:w,variant:t,invocationCount:n.length,bindings:[{name:`first`,view:n,type:`u32`,access:`read`},{name:`second`,view:i,type:`u32`,access:`read`},{name:`third`,view:a,type:`u32`,access:`read`},...o?[{name:`fourth`,view:o,type:`u32`,access:`read`}]:[],{name:`band`,view:s,type:`i32`,access:`read_write`}],declarations:S,body:C(t)})]}},E=96,D=64,O=6144,k=[[`Negative`,`Positive`,`CPU recheck`,`Invalid direction`],[`Disjoint`,`Crosses`,`CPU recheck`,`Invalid direction`]];function A(e){let t=new Float32Array(3*O);for(let n=0;n<O;n++)t.set(e,3*n);return t}var j=f({parameters:_,caption:`Synthetic directions near the equator, with latitude magnified to show the recheck band.`,createInputs:({world:e})=>({first:A([1,0,0]),second:A([0,1,0]),fourth:A(v(45,.004)),query:new Float32Array(3*O),bounds:[0,0,e.width,e.height]}),build(e,t,n){let r=n.predicate===0?`orientation`:`crossing`,i=e.allocate(`third`,`float32x3`,O),a=e.allocate(`band`,`sint32`,O),o=t.bounds[3]/2,s=e.upload(`equator`,`float32x4`,Float32Array.of(0,o,t.bounds[2],o));return e.graph.add(new T({predicate:r,first:e.upload(`first`,`float32x3`,t.first).view,second:e.upload(`second`,`float32x3`,t.second).view,third:i.view,...r===`crossing`?{fourth:e.upload(`fourth`,`float32x3`,t.fourth).view}:{},output:a.view})),{outputs:{band:a,equator:s,classes:g(e,`draw-band`,a)},update:e=>{for(let n=0;n<D;n++){let r=(.5-(n+.5)/D)*e.third*1e-6;for(let e=0;e<E;e++){let i=-45+180*(e+.5)/E;t.query.set(v(i,r),3*(n*E+e))}}i.write(t.query)}}},rebuildOn:[`predicate`],interaction:{kind:`probe`,hint:`probe a direction`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r,values:i}){let{column:a,row:o,index:s}=p(E,D,t.bounds,e.x,e.y),c=r(n.band)?.[s],l=Math.round((.5-(o+.5)/D)*i.third),u=c===void 0?`Reading filter…`:k[i.predicate][Math.max(0,c)];return{glyphs:[{shape:`crosshair`,at:m(E,D,t.bounds,a,o)}],readout:`${u} · ${l} µ°`}}},draw:({outputs:e,values:t})=>[{layer:`lines`,context:!0,segments:e.equator},{layer:`raster`,values:e.classes,columns:E,rows:D,ramp:`categorical`,range:[0,2],alpha:.88},{layer:`text`,...h({entries:k[t.predicate].slice(0,3).map((e,t)=>({label:e,swatch:t}))})}]});export{j as default};