import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{b as i}from"./spatial-context-DmS4L1rK.js";import{a,i as o,s}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as c,D as l,N as u,_ as d,j as f,v as p,w as m,x as h}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as g,s as _,t as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as b,n as x,r as S,t as C}from"./splat-scene-BBLMb_cA.js";import{n as w,r as T,t as E}from"./gpu-splat-shape-statistics-numerics-C43e4R9A.js";import{n as D}from"./define-run-CmSjKmXo.js";import{M as O,N as k}from"./pointer-overlay-BrluZLp7.js";import{r as A}from"./text-fVlFSh6m.js";import{n as j,r as M}from"./display-DupAEhRQ.js";import{l as N,r as P}from"./graph-k_NDdRny.js";import{c as F,i as I}from"./scene-B2czsKer.js";import{An as ee,jn as L}from"./entry-preview-BpX85BBF.js";var R=`gpu-splat-shape-statistics`,z=34028234663852886e22,B=4,V=8388608;function H(e={}){return U(R,e)}function U(t,n){let{needleThreshold:r=.1,oversizedThreshold:i=z,nearTransparentThreshold:a=1/255,ambiguousNormalThreshold:o=.01,orientation:s=`none`,viewpoint:c}=n;h(t,`needleThreshold`,r,0,1),h(t,`oversizedThreshold`,i,0,z),h(t,`nearTransparentThreshold`,a,0,1),h(t,`ambiguousNormalThreshold`,o,0,1),e(t,s===`none`||s===`viewpoint`||s===`up`,`orientation must be 'none', 'viewpoint' or 'up'`),e(t,c===void 0?s!==`viewpoint`:c?.length===3,`viewpoint must have three coordinates when supplied and is required for viewpoint orientation`);let[l,u,d]=c??[0,0,0];return h(t,`viewpoint[0]`,l),h(t,`viewpoint[1]`,u),h(t,`viewpoint[2]`,d),new Float32Array([r,i,a,o,s===`viewpoint`?1:s===`up`?2:0,l,u,d])}var W=[`flaggedCount`,`invalidCount`],G=`
  let scale = vec3f(scales[scalesOffset + 3u * index],
    scales[scalesOffset + 3u * index + 1u], scales[scalesOffset + 3u * index + 2u]);`,K=`
  let position = vec3f(positions[positionsOffset + 3u * index],
    positions[positionsOffset + 3u * index + 1u], positions[positionsOffset + 3u * index + 2u]);`,q=`
  let rotation = vec4f(rotations[rotationsOffset + 4u * index],
    rotations[rotationsOffset + 4u * index + 1u], rotations[rotationsOffset + 4u * index + 2u],
    rotations[rotationsOffset + 4u * index + 3u]);`,J=`
  let scaleWords = bitcast<vec3u>(scale);
  let firstPairMaximum = max(scaleWords.x, scaleWords.y);
  let firstPairMinimum = min(scaleWords.x, scaleWords.y);
  let largest = max(firstPairMaximum, scaleWords.z);
  let smallest = min(firstPairMinimum, scaleWords.z);
  let middle = max(firstPairMinimum, min(firstPairMaximum, scaleWords.z));`,Y=33,te=`
// Multiply bounded mantissas, then restore the scale from their combined exponent.
fn getSplatShapeMeasure(scaleWords: vec3u, opacityWord: u32, coefficient: f32) -> f32 {
  if (opacityWord == 0u) { return 0.0; }
  let first = getSplatShapeWordParts(scaleWords.x);
  let second = getSplatShapeWordParts(scaleWords.y);
  let third = getSplatShapeWordParts(scaleWords.z);
  let opacity = getSplatShapeWordParts(opacityWord);
  let firstParts = frexp(f32(first.x));
  let secondParts = frexp(f32(second.x));
  let thirdParts = frexp(f32(third.x));
  let opacityParts = frexp(f32(opacity.x));
  let product = frexp(firstParts.fract * secondParts.fract * thirdParts.fract * opacityParts.fract * coefficient);
  let exponent = firstParts.exp + secondParts.exp + thirdParts.exp + opacityParts.exp + product.exp
    + i32(first.y + second.y + third.y + opacity.y) - 596;
  if (exponent > 128) { return bitcast<f32>(0x7f7fffffu); }
  return ldexp(product.fract, exponent);
}`;function X(e,t){return`
    let ${e}Value = ${t};
    ${e}[${e}Offset + 3u * index] = ${e}Value.x;
    ${e}[${e}Offset + 3u * index + 1u] = ${e}Value.y;
    ${e}[${e}Offset + 3u * index + 2u] = ${e}Value.z;`}var ne=class{id;estimatedCommandNodeCount;spatialContext;rowCount;scene;output;parameters;literalParameters;constructor(t){let r=n(t,[`id`,`scene`,`output`,`spatialContext`,`parameters`,`needleThreshold`,`oversizedThreshold`,`nearTransparentThreshold`,`ambiguousNormalThreshold`,`orientation`,`viewpoint`]);this.id=r.id??R,this.spatialContext=i(this.id,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(this.id,r.scene!=null,`scene must be given`),this.scene=C(r.scene),d(this.id,`scene.positions.length`,this.scene.positions?.length,0,V,`GPU_SPLAT_SHAPE_STATISTICS_MAXIMUM_ROWS`),this.rowCount=x(this.id,this.scene),e(this.id,r.output!=null,`output must be given`);let a=n(r.output,[`normals`,`sortedScales`,`shapes`,`measures`,`rowStatus`,`status`]),s=a.status;s!==void 0&&S(this.id,s,W),this.output=Object.freeze({...a,status:s?Object.freeze(n(s,W)):void 0}),this.parameters=r.parameters,this.parameters?(f(this.parameters,[`float32`],`${this.id} parameters`),u(this.id,`parameters`,this.parameters,8)):this.literalParameters=U(this.id,r),e(this.id,a.rowStatus!=null,`output.rowStatus must be given`);let{normals:c,sortedScales:l,shapes:h,measures:g,rowStatus:_,status:v}=this.output;for(let[e,t,n,r]of[[`output.rowStatus`,_,`uint32`,this.rowCount],[`output.normals`,c,`float32x3`,this.rowCount],[`output.sortedScales`,l,`float32x3`,this.rowCount],[`output.shapes`,h,`float32x3`,this.rowCount],[`output.measures`,g,`float32x3`,this.rowCount],[`output.status.flaggedCount`,v?.flaggedCount,`uint32`,1],[`output.status.invalidCount`,v?.invalidCount,`uint32`,1]])t!==void 0&&(f(t,[n],`${this.id} ${e}`),u(this.id,e,t,r));let y={"output.normals":c,"output.sortedScales":l,"output.shapes":h,"output.measures":g,"output.status.flaggedCount":v?.flaggedCount,"output.status.invalidCount":v?.invalidCount},b={...y,"output.rowStatus":_};m(this.id,b,{"scene.positions":this.scene.positions,"scene.scales":this.scene.scales,"scene.rotations":this.scene.rotations,"scene.opacities":this.scene.opacities,"scene.mask":this.scene.mask,"scene.colors":this.scene.colors,"scene.semanticIds":this.scene.semanticIds,parameters:this.parameters}),m(this.id,y,{"output.rowStatus":_}),o(this.id,b,{separateDispatches:!0}),this.rowCount>0&&o(this.id,{"output.sortedScales":l,"output.shapes":h,"output.measures":g},{strictAlignedBindings:!0});let w=Number(!!v?.flaggedCount)+Number(!!v?.invalidCount);this.estimatedCommandNodeCount=this.rowCount===0?w:1+Number(this.literalParameters!==void 0)+Number(!!c)+Number(!!(l||h||g))+Number(w>0)+w*B,p(this.id,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,output:i,rowCount:o,parameters:u}=this,{positions:d,scales:f,rotations:p,opacities:m,mask:h,colors:x,semanticIds:S}=this.scene,{normals:C,sortedScales:D,shapes:O,measures:k,rowStatus:A,status:j}=i,M={"scene.positions":d,"scene.scales":f,"scene.rotations":p,"scene.opacities":m,"scene.mask":h,parameters:u,"output.rowStatus":A,"output.normals":C,"output.sortedScales":D,"output.shapes":O,"output.measures":k};l(n,e,[x,S,...o?[]:Object.values(M)]),a(e,n,{...o?M:{},"output.status.flaggedCount":j?.flaggedCount,"output.status.invalidCount":j?.invalidCount});let N=W.flatMap(e=>{let t=j?.[e];return t?[{name:e,view:t}]:[]});if(!o)return N.map(({name:t,view:r})=>v(e,{id:`${n}-clear-${t}`,operation:n,view:r,type:`u32`,value:`0u`}));N.length&&c(e.device,n,`status flag scratch`,o*4,`use a smaller packed scene`);let P=s(e,`${n}-parameters`,u??this.literalParameters),F=g(`parameters`,P.parameters),I=[...P.nodes,_(e,{id:`${n}-classify`,operation:n,invocationCount:o,bindings:[g(`positions`,d),g(`scales`,f),g(`rotations`,p),g(`opacities`,m),F,...h?[g(`mask`,h)]:[],g(`rowStatus`,A,`read_write`)],declarations:b+w,body:`
          let statusIndex = rowStatusOffset + index;
          ${h?`if (mask[maskOffset + index] == 0u) {
            rowStatus[statusIndex] = 32u;
            return;
          }`:``}
          ${K}
          ${G}
          ${q}
          let opacity = opacities[opacitiesOffset + index];
          if (!isSplatRowValid(position, scale, rotation, opacity)) {
            rowStatus[statusIndex] = 1u;
            return;
          }
          ${J}
          let needle = isSplatNeedle(middle, largest, parameters[parametersOffset]);
          let oversized = largest > (bitcast<u32>(parameters[parametersOffset + 1u]) & 0x7fffffffu);
          let nearTransparent = (bitcast<u32>(opacity) & 0x7fffffffu) < (bitcast<u32>(parameters[parametersOffset + 2u]) & 0x7fffffffu);
          let ambiguous = middle == smallest ||
            isSplatShapeGapBelow(middle, smallest, largest, bitcast<u32>(parameters[parametersOffset + 3u]) & 0x7fffffffu);
          rowStatus[statusIndex] = select(0u, 2u, needle)
            | select(0u, 4u, oversized)
            | select(0u, 8u, nearTransparent)
            | select(0u, 16u, ambiguous);`})];if(D||O||k){let t=Object.entries({sortedScales:D,shapes:O,measures:k});I.push(_(e,{id:`${n}-descriptors`,operation:n,invocationCount:o,bindings:[g(`scales`,f),g(`rowStatus`,A),...k?[g(`opacities`,m)]:[],...t.flatMap(([e,t])=>t?[g(e,t,`read_write`)]:[])],declarations:(O||k?T:``)+(k?te:``),body:`
          if ((rowStatus[rowStatusOffset + index] & ${Y}u) != 0u) {
            ${t.map(([e,t])=>t?X(e,`vec3f(0.0)`):``).join(``)}
            return;
          }
          ${G}
          ${J}
          ${D?X(`sortedScales`,`bitcast<vec3f>(vec3u(largest, middle, smallest))`):``}
          ${O?X(`shapes`,`vec3f(
            getSplatShapeGapRatio(largest, middle, largest),
            getSplatShapeGapRatio(middle, smallest, largest),
            getSplatShapeGapRatio(smallest, 0u, largest))`):``}
          ${k?X(`measures`,`vec3f(
            getSplatShapeMeasure(vec3u(largest, middle, smallest), 0x3f800000u, ${y(4*Math.PI/3)}),
            getSplatShapeMeasure(vec3u(largest, middle, 0x3f800000u), 0x3f800000u, ${y(Math.PI)}),
            getSplatShapeMeasure(vec3u(largest, middle, smallest),
              bitcast<u32>(opacities[opacitiesOffset + index]) & 0x7fffffffu, ${y((2*Math.PI)**1.5)}))`):``}`}))}if(C&&I.push(_(e,{id:`${n}-normals`,operation:n,invocationCount:o,bindings:[g(`scales`,f),g(`rotations`,p),g(`positions`,d),F,g(`rowStatus`,A),g(`normals`,C,`read_write`)],declarations:b+E,body:`
          if ((rowStatus[rowStatusOffset + index] & ${Y}u) != 0u) {
            ${X(`normals`,`vec3f(0.0)`)}
            return;
          }
          ${G}
          ${q}
          var normal = getSplatShortestAxis(scale, rotation);
          let orientation = parameters[parametersOffset + 4u];
          if (orientation == 1.0) {
            ${K}
            let viewpoint = vec3f(parameters[parametersOffset + 5u], parameters[parametersOffset + 6u], parameters[parametersOffset + 7u]);
            if (isSplatShapeFacingAway(normal, scale, rotation, position, viewpoint)) { normal = -normal; }
          } else if (orientation == 2.0 && normal.z < 0.0) {
            normal = -normal;
          }
          ${X(`normals`,`normal`)}`})),N.length){let i=N.map(({name:r,view:i})=>({name:r,view:i,scratch:t(e,`${n}-${r}-flags`,`uint32`,o)}));I.push(_(e,{id:`${n}-summary-flags`,operation:n,invocationCount:o,bindings:[g(`rowStatus`,A),...i.map(({name:e,scratch:t})=>g(e,t,`read_write`))],body:`
          let flags = rowStatus[rowStatusOffset + index];
          ${i.map(({name:e})=>`${e}[${e}Offset + index] = u32(${e===`flaggedCount`?`flags != 0u`:`(flags & 1u) != 0u`});`).join(`
`)}`}));for(let{name:t,view:a,scratch:o}of i)I.push(...new r({id:`${n}-${t}`,input:o,output:a,operation:`sum`}).getCommandNodes(e))}return I}},Z=[`linearity`,`planarity`,`sphericity`],Q=33,$=[0,1],re=D({parameters:L,caption:`Shape scores for ground discs, cliff needles and crowns in a synthetic mountain survey. An ink rim marks splats below nearTransparentThreshold.`,createInputs({aspect:e}){let t=I(e),n=new Float32Array(2*t.count);for(let e=0;e<t.count;e++)n.set(F(t,t.positions[3*e],t.positions[3*e+1]),2*e);return{data:t,centres:n,pointIndex:k(n),previousRow:-1}},build(e,{data:t}){let{scene:n,positions:r}=N(e,t),i=e.upload(`shape-settings`,`float32`,H()),a=e.allocate(`shapes`,`float32x3`,t.count),o=e.allocate(`row-status`,`uint32`,t.count),s=P(e,`shape`,[`invalidCount`]);e.graph.add(new ne({scene:n,parameters:i.view,output:{shapes:a.view,rowStatus:o.view,status:s.views}}));let c=M(e,`shape-map`,t,r),l=e.upload(`shape-component`,`uint32`,Uint32Array.of(1)),u=e.allocate(`valid-centres`,`float32x2`,t.count),d=e.allocate(`transparent-centres`,`float32x2`,t.count),f=e.allocate(`shape-scores`,`float32`,t.count),p=e.allocate(`probe-centre`,`float32x2`,1),m=e.allocate(`probe-score`,`float32`,1);return j(e,{id:`display-shapes`,count:t.count,bindings:{mapCentres:{buffer:c.positions,type:`f32`,access:`read`},shapes:{buffer:a,type:`f32`,access:`read`},rowStatus:{buffer:o,type:`u32`,access:`read`},component:{buffer:l,type:`u32`,access:`read`},centres:{buffer:u,type:`f32`,access:`read_write`},flagged:{buffer:d,type:`f32`,access:`read_write`},scores:{buffer:f,type:`f32`,access:`read_write`}},body:`let flags = rowStatus[rowStatusOffset + index];
let usable = (flags & ${Q}u) == 0u;
let transparent = (flags & 8u) != 0u;
let coordinate = 2u * index;
for (var axis = 0u; axis < 2u; axis++) {
  let value = mapCentres[mapCentresOffset + coordinate + axis];
  centres[centresOffset + coordinate + axis] = select(-10.0, value, usable);
  flagged[flaggedOffset + coordinate + axis] = select(-10.0, value, usable && transparent);
}
scores[scoresOffset + index] = shapes[shapesOffset + 3u * index + component[componentOffset]];`}),{outputs:{centres:u,flagged:d,scores:f,shapes:a,rowStatus:o,probeCentre:p,probeScore:m,invalidCount:s.buffers.invalidCount},update:e=>{i.write(H({nearTransparentThreshold:ee[e.nearTransparentThreshold]})),l.write(Uint32Array.of(e.output))}}},interaction:{kind:`probe`,hint:`probe a splat`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=e.unitX===.5&&e.unitY===.5,o=i(n.rowStatus),s=e=>e>=0&&((o?.[e]??0)&Q)===0,c=O(t.pointIndex,e.x,e.y,!a&&s(t.previousRow)?t.previousRow:-1),l=s(c)?c:t.pointIndex.within(e.x,e.y,.03).find(s)??-1;t.previousRow=l;let u=i(n.invalidCount)?.[0],d=u?`invalidCount ${u} · `:``;if(l<0)return{readout:`${d}No usable splat here`};let f=i(n.shapes),p=[t.centres[2*l],t.centres[2*l+1]],m=f?.[3*l+r.output];m!==void 0&&(n.probeCentre.write(Float32Array.from(p)),n.probeScore.write(Float32Array.of(m)));let h=[r.output,(r.output+1)%3,(r.output+2)%3].map(e=>`${Z[e]} ${f?.[3*l+e].toFixed(2)??`…`}`).join(` · `),g=(o?.[l]??0)&8?`near-transparent · `:``;return{focus:m===void 0?void 0:l,glyphs:[{shape:`crosshair`,at:p}],spotlight:{at:p,radius:.12},readout:`${d}${g}${h}`}}},draw:({outputs:e,theme:t,values:n,interaction:r})=>[{layer:`dots`,positions:e.flagged,radius:4,color:[...t.ink,.85]},{layer:`dots`,positions:e.centres,values:e.scores,radius:2.4,ramp:`diverging`,range:$},{layer:`dots`,positions:e.probeCentre,values:e.probeScore,count:r.focus===void 0?0:1,radius:3.4,ramp:`diverging`,range:$},{layer:`text`,...A({title:Z[n.output],entries:[{label:`0`,swatch:t.diverging[0]},{label:`0.5`,swatch:t.diverging[2]},{label:`1`,swatch:t.diverging[5]}]})}]});export{re as default};