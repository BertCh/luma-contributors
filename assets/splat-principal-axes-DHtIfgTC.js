import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{t}from"./splat-camera-BetDbJH-.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{t as i}from"./gpu-reduction-3lRYdrui.js";import{b as a}from"./spatial-context-DmS4L1rK.js";import{a as o,i as s,s as c}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as l,D as u,N as d,_ as f,j as p,v as m,w as h,x as g}from"./gpu-contributor-utils-OuVhDNj4.js";import{d as _,s as v,t as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as b}from"./gpu-splat-principal-axes-dominant-component-wgsl-CGr1o0so.js";import{i as x,n as S,r as C,t as w}from"./splat-scene-BBLMb_cA.js";import{n as T}from"./define-run-CmSjKmXo.js";import{M as E,N as D}from"./pointer-overlay-BrluZLp7.js";import{r as O}from"./text-fVlFSh6m.js";import{a as k,l as A,n as j,o as M}from"./display-DupAEhRQ.js";import{i as N,l as P,r as F,s as I}from"./graph-k_NDdRny.js";import{i as L}from"./scene-B2czsKer.js";import{Rn as R,zn as z}from"./entry-preview-BpX85BBF.js";var B=`gpu-splat-principal-axes`,ee=1e-5,V=[`invalidCount`],te=5592405,ne=11;function H(e,{degeneracyTolerance:t=ee}){return g(e,`degeneracyTolerance`,t,0,1),new Float32Array([t])}function U(e={}){return H(B,e)}var W=`
  let scaleIndex = scalesOffset + 3u * index;
  let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
  let scaleWords = bitcast<vec3u>(scale);`,G=`
  let rotationIndex = rotationsOffset + 4u * index;
  let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
    rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);`,K=`
// Positive float encodings sort as unsigned integers, even if subnormals flush in arithmetic.
// Adjacent strict exchanges preserve the original axis order on exact ties.
fn getSplatPrincipalOrder(scales: vec3u) -> vec3u {
  var order = vec3u(0u, 1u, 2u);
  if (scales[order.x] < scales[order.y]) { order = order.yxz; }
  if (scales[order.y] < scales[order.z]) { order = order.xzy; }
  if (scales[order.x] < scales[order.y]) { order = order.yxz; }
  return order;
}

fn getSplatPrincipalScaleParts(words: vec2u) -> vec4u {
  let exponents = words >> vec2u(23u);
  let significands = (words & vec2u(0x007fffffu)) |
    select(vec2u(0u), vec2u(0x00800000u), exponents != vec2u(0u));
  return vec4u(significands, max(exponents, vec2u(1u)));
}

fn getSplatPrincipalScaleFraction(smaller: u32, larger: u32) -> f32 {
  let parts = getSplatPrincipalScaleParts(vec2u(smaller, larger));
  // Both input scales are positive, so the divisor significand is in [1, 16777215].
  return ldexp(f32(parts.x) / f32(parts.y), i32(parts.z) - i32(parts.w));
}

fn isSplatPrincipalPairDegenerate(smaller: u32, larger: u32, tolerance: f32) -> bool {
  let parts = getSplatPrincipalScaleParts(vec2u(smaller, larger));
  let exponentGap = parts.w - parts.z;
  let fraction = ldexp(f32(parts.x) / f32(parts.y), -i32(exponentGap));
  var difference = 1.0 - fraction;
  if (exponentGap <= 1u) {
    // Align the significands before subtracting, keeping the near-tie gap exact
    // and preventing reassociation into a rounded quotient subtracted from one.
    let largerAligned = parts.y << exponentGap;
    difference = f32(largerAligned - parts.x) / f32(largerAligned);
  }
  return difference * (1.0 + fraction) <= tolerance;
}
`,re=`
fn getSplatPrincipalCappedRatio(fraction: f32) -> f32 {
  // Fixed output convention (GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_RATIO).
  let maximumRatio = 1000000.0;
  if (fraction <= 1.0 / maximumRatio) { return maximumRatio; }
  return min(maximumRatio, 1.0 / fraction);
}
`,ie=`
fn orientSplatPrincipalAxis(axis: vec3f, rotation: vec4u, localAxis: u32) -> vec3f {
  let dominant = getSplatAxisDominantComponent(axis, rotation, localAxis);
  return select(axis, -axis, axis[dominant] < 0.0);
}
`,q=[`covariances`,`majorAxes`,`middleAxes`,`minorAxes`,`anisotropy`];function J(e,t){return`
    let ${e}Value = ${t};
    ${e}[${e}Offset + 3u * index] = ${e}Value.x;
    ${e}[${e}Offset + 3u * index + 1u] = ${e}Value.y;
    ${e}[${e}Offset + 3u * index + 2u] = ${e}Value.z;
  `}function Y(e){return[`[0][0]`,`[1][0]`,`[2][0]`,`[1][1]`,`[2][1]`,`[2][2]`].map((t,n)=>`covariances[covariancesOffset + 6u * index + ${n}u] = ${e}${t};`).join(`
`)}var ae=`
fn getSplatPrincipalCovariance(scale: vec3f, rotation: vec4f) -> mat3x3f {
  let largest = max(max(scale.x, scale.y), scale.z);
  if (largest < 0x1p63f) { return getSplatCovariance(scale, rotation); }
  // Near the float32 ceiling, rotation rounding can push an entry over range. Compute
  // at quarter variance and clamp the restored entries to the finite range.
  let quarterCovariance = getSplatCovariance(0.5 * scale, rotation);
  let quarterMaximum = vec3f(bitcast<f32>(0x7e7fffffu));
  return 4.0 * mat3x3f(
    clamp(quarterCovariance[0], -quarterMaximum, quarterMaximum),
    clamp(quarterCovariance[1], -quarterMaximum, quarterMaximum),
    clamp(quarterCovariance[2], -quarterMaximum, quarterMaximum)
  );
}
`,oe=class{id;estimatedCommandNodeCount;spatialContext;rowCount;scene;output;parameters;literalParameters;constructor(t){let n=r(t,[`id`,`scene`,`spatialContext`,`parameters`,`degeneracyTolerance`,`output`]),i=n.id??B;this.id=i,this.spatialContext=a(i,n.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(i,n.scene!=null,`scene must be given`),this.scene=w(n.scene),this.rowCount=S(i,this.scene),f(i,`scene.positions.length`,this.rowCount,0,te,`GPU_SPLAT_PRINCIPAL_AXES_MAXIMUM_ROWS`),this.parameters=n.parameters,this.parameters?(p(this.parameters,[`float32`],`${i} parameters`),d(i,`parameters`,this.parameters,1)):this.literalParameters=H(i,n),e(i,n.output!=null,`output must be given`);let o=n.output.status;o!==void 0&&C(i,o,V);let c=r(n.output,[...q,`eigenvalues`,`rowStatus`]);for(let t of[`eigenvalues`,`covariances`,`rowStatus`])e(i,c[t]!=null,`output.${t} must be given`);let l=o?r(o,V):void 0;l&&e(i,l.invalidCount!=null,`output.status.invalidCount must be given`),this.output=Object.freeze({...c,status:l});let{eigenvalues:u,majorAxes:g,middleAxes:_,minorAxes:v,covariances:y,anisotropy:b,rowStatus:x}=this.output;for(let[e,t,n,r]of[[`output.eigenvalues`,u,`float32x3`,this.rowCount],[`output.majorAxes`,g,`float32x3`,this.rowCount],[`output.middleAxes`,_,`float32x3`,this.rowCount],[`output.minorAxes`,v,`float32x3`,this.rowCount],[`output.anisotropy`,b,`float32x3`,this.rowCount],[`output.covariances`,y,`float32`,this.rowCount*6],[`output.rowStatus`,x,`uint32`,this.rowCount],[`output.status.invalidCount`,l?.invalidCount,`uint32`,1]])t!==void 0&&(p(t,[n],`${i} ${e}`),d(i,e,t,r));let T={"output.majorAxes":g,"output.middleAxes":_,"output.minorAxes":v,"output.covariances":y,"output.anisotropy":b},E={"output.eigenvalues":u,"output.rowStatus":x},D={...T,...E,"output.status.invalidCount":l?.invalidCount},{positions:O,scales:k,rotations:A,opacities:j,mask:M,colors:N,semanticIds:P}=this.scene;h(i,D,{"scene.positions":O,"scene.scales":k,"scene.rotations":A,"scene.opacities":j,"scene.mask":M,"scene.colors":N,"scene.semanticIds":P,parameters:this.parameters}),s(i,D,{separateDispatches:!0}),this.rowCount>0&&(s(i,E,{strictAlignedBindings:!0}),s(i,T,{strictAlignedBindings:!0}),h(i,T,{"output.rowStatus":x})),this.estimatedCommandNodeCount=this.rowCount?2+Number(!this.parameters)+(l?5:0):Number(!!l),m(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,rowCount:r,output:a,parameters:s}=this,{positions:d,scales:f,rotations:p,opacities:m,mask:h,colors:g,semanticIds:S}=this.scene,{eigenvalues:C,majorAxes:w,middleAxes:T,minorAxes:E,covariances:D,anisotropy:O,rowStatus:k,status:A}=a,j=A?.invalidCount,M={"scene.positions":d,"scene.scales":f,"scene.rotations":p,"scene.opacities":m,"scene.mask":h,parameters:s,"output.eigenvalues":C,"output.majorAxes":w,"output.middleAxes":T,"output.minorAxes":E,"output.covariances":D,"output.anisotropy":O,"output.rowStatus":k};if(u(t,e,[...Object.values(M),g,S]),o(e,t,{...r>0?M:{},"output.status.invalidCount":j}),r===0)return j?[y(e,{id:`${t}-clear-invalid-count`,operation:t,view:j,type:`u32`,value:`0u`})]:[];j&&l(e.device,t,`invalid flags`,r*4,`use a smaller packed scene`);let N=c(e,`${t}-parameters`,s??this.literalParameters),P=w||T||E,F=!!(w&&T&&E),I=[...N.nodes,v(e,{id:`${t}-classify`,operation:t,invocationCount:r,bindings:[_(`positions`,d),_(`scales`,f),_(`rotations`,p),_(`opacities`,m),...h?[_(`mask`,h)]:[],_(`parameters`,N.parameters),_(`eigenvalues`,C,`read_write`),_(`rowStatus`,k,`read_write`)],declarations:x+K,body:`
          let statusIndex = rowStatusOffset + index;
          ${h?`if (mask[maskOffset + index] == 0u) {
                  rowStatus[statusIndex] = 2u;
                  ${J(`eigenvalues`,`vec3f(0.0)`)}
                  return;
                }`:``}
          let positionIndex = positionsOffset + 3u * index;
          let position = vec3f(positions[positionIndex], positions[positionIndex + 1u],
            positions[positionIndex + 2u]);
          ${W}
          ${G}
          if (!isSplatRowValid(position, scale, rotation, opacities[opacitiesOffset + index])) {
            rowStatus[statusIndex] = 1u;
            ${J(`eigenvalues`,`vec3f(0.0)`)}
            return;
          }
          if (any(scaleWords >= vec3u(bitcast<u32>(0x1p64f)))) {
            rowStatus[statusIndex] = 8u;
            ${J(`eigenvalues`,`vec3f(0.0)`)}
            return;
          }
          let order = getSplatPrincipalOrder(scaleWords);
          let sorted = vec3f(scale[order.x], scale[order.y], scale[order.z]);
          ${J(`eigenvalues`,`sorted * sorted`)}
          let tolerance = parameters[parametersOffset];
          let nearTie = isSplatPrincipalPairDegenerate(scaleWords[order.y], scaleWords[order.x], tolerance)
            || isSplatPrincipalPairDegenerate(scaleWords[order.z], scaleWords[order.y], tolerance);
          rowStatus[statusIndex] = select(0u, 4u, nearTie);
        `}),v(e,{id:`${t}-describe`,operation:t,invocationCount:r,bindings:[_(`scales`,f),_(`rotations`,p),_(`rowStatus`,k),...q.flatMap(e=>{let t=a[e];return t?[_(e,t,`read_write`)]:[]})],declarations:x+ae+(P||O?K:``)+(P?b+ie:``)+(O?re:``),body:`
          if ((rowStatus[rowStatusOffset + index] & ${ne}u) != 0u) {
            let missingCovariance = mat3x3f();
            ${Y(`missingCovariance`)}
            ${q.slice(1).map(e=>a[e]?J(e,`vec3f(0.0)`):``).join(``)}
            return;
          }
          ${W}
          ${G}
          let covariance = getSplatPrincipalCovariance(scale, rotation);
          ${Y(`covariance`)}
          ${P||O?`let order = getSplatPrincipalOrder(scaleWords);`:``}
          ${P?`let axes = getSplatRotationMatrix(rotation); let rotationWords = bitcast<vec4u>(rotation);`:``}
          ${w?`let major = orientSplatPrincipalAxis(axes[order.x], rotationWords, order.x);`:``}
          ${T?`let middle = orientSplatPrincipalAxis(axes[order.y], rotationWords, order.y);`:``}
          ${E?`var minor = orientSplatPrincipalAxis(axes[order.z], rotationWords, order.z);`:``}
          ${F?`if (dot(cross(major, middle), minor) < 0.0) { minor = -minor; }`:``}
          ${w?J(`majorAxes`,`major`):``}
          ${T?J(`middleAxes`,`middle`):``}
          ${E?J(`minorAxes`,`minor`):``}
          ${O?`
                let middleFraction = getSplatPrincipalScaleFraction(scaleWords[order.y], scaleWords[order.x]);
                let smallestFraction = getSplatPrincipalScaleFraction(scaleWords[order.z], scaleWords[order.x]);
                let flatteningFraction = getSplatPrincipalScaleFraction(scaleWords[order.z], scaleWords[order.y]);
                // Normalize eigenvalues by the largest before squaring, so the norm is in [1, sqrt(3)].
                let variances = vec3f(1.0, middleFraction * middleFraction, smallestFraction * smallestFraction);
                let deviations = variances - vec3f((variances.x + variances.y + variances.z) / 3.0);
                let fractionalAnisotropy = sqrt(1.5 * dot(deviations, deviations) / dot(variances, variances));
                ${J(`anisotropy`,`vec3f(min(1.0, fractionalAnisotropy),
                    getSplatPrincipalCappedRatio(middleFraction),
                    getSplatPrincipalCappedRatio(flatteningFraction))`)}
              `:``}
        `})];if(j){let a=n(e,`${t}-invalid-flags`,`uint32`,r);I.push(v(e,{id:`${t}-collect-invalid`,operation:t,invocationCount:r,bindings:[_(`rowStatus`,k),_(`invalidFlags`,a,`read_write`)],body:`
            invalidFlags[invalidFlagsOffset + index] =
              u32((rowStatus[rowStatusOffset + index] & 1u) != 0u);
          `}),...new i({id:`${t}-invalid-count`,input:a,output:j,operation:`sum`}).getCommandNodes(e))}return I}},X=26,se=11;function ce(e,t,n,r){let i=Math.max(1,Math.round(X*r.width/r.height)),a=new Map;for(let o=0;o<e.length/3;o++){let s=3*o,c=A(t,n,r,[e[s],e[s+1],e[s+2]]);if(!c)continue;let l=c[0]/r.width*i,u=c[1]/r.height*X;if(l<0||l>=i||u<0||u>=X)continue;let d=Math.floor(l),f=Math.floor(u),p=f*i+d,m=Math.hypot(l-d-.5,u-f-.5),h=a.get(p);(!h||h.distance>m)&&a.set(p,{row:o,centre:c,distance:m})}let o=[...a.values()];return{rows:Uint32Array.from(o,e=>e.row),centres:Float32Array.from(o.flatMap(e=>e.centre)),pickRadius:r.height/X}}function le(e,t,n){let{sampleRows:r,positions:i,camera:a,image:o,world:s,axes:c,eigenvalues:l,rowStatus:u}=n,d=e.allocate(`${t}-separated`,`float32x4`,r.length),f=e.allocate(`${t}-near-tie`,`float32x4`,r.length);return j(e,{id:`${t}-segments`,count:r.length,bindings:{sampleRows:{buffer:r,type:`u32`,access:`read`},positions:{buffer:i,type:`f32`,access:`read`},camera:{buffer:a,type:`f32`,access:`read`},axes:{buffer:c,type:`f32`,access:`read`},eigenvalues:{buffer:l,type:`f32`,access:`read`},rowStatus:{buffer:u,type:`u32`,access:`read`},separated:{buffer:d,type:`f32`,access:`read_write`},nearTie:{buffer:f,type:`f32`,access:`read_write`}},declarations:`fn projectPoint(point: vec3f) -> vec2f {
  let east = vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]);
  let north = vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u],
    camera[cameraOffset + 6u]);
  let up = vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u],
    camera[cameraOffset + 10u]);
  let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u],
    camera[cameraOffset + 14u]);
  let view = east * point.x + north * point.y + up * point.z + translation;
  let focalLength = vec2f(camera[cameraOffset + 16u], camera[cameraOffset + 17u]);
  let principalPoint = vec2f(camera[cameraOffset + 18u], camera[cameraOffset + 19u]);
  let pixel = focalLength * view.xy / view.z + principalPoint;
  let fraction = pixel / vec2f(${M(o.width)}, ${M(o.height)});
  return vec2f(fraction.x, 1.0 - fraction.y) *
    vec2f(${M(s.width)}, ${M(s.height)});
}`,body:`let row = sampleRows[sampleRowsOffset + index];
let flags = rowStatus[rowStatusOffset + row];
var segment = vec4f(-10.0);
if ((flags & ${se}u) == 0u) {
  let axisOffset = axesOffset + 3u * row;
  let centreOffset = positionsOffset + 3u * row;
  let axis = vec3f(axes[axisOffset], axes[axisOffset + 1u], axes[axisOffset + 2u]);
  let centre = vec3f(positions[centreOffset], positions[centreOffset + 1u],
    positions[centreOffset + 2u]);
  let variance = eigenvalues[eigenvaluesOffset + 3u * row + ${n.component}u];
  let reach = axis * (2.0 * sqrt(variance));
  segment = vec4f(projectPoint(centre - reach), projectPoint(centre + reach));
}
let isNearTie = (flags & 4u) != 0u;
for (var coordinate = 0u; coordinate < 4u; coordinate++) {
  separated[separatedOffset + 4u * index + coordinate] =
    select(segment[coordinate], -10.0, isNearTie);
  nearTie[nearTieOffset + 4u * index + coordinate] =
    select(-10.0, segment[coordinate], isNearTie);
}`}),{separated:d,nearTie:f}}var Z=[`majorAxes`,`middleAxes`,`minorAxes`],Q=0,$=1,ue=T({parameters:z,caption:`Principal directions at sampled centres in a synthetic mountain survey. Segments span ±2 standard deviations. Color marks rows with a near-tied eigenvalue pair.`,createInputs({aspect:e,world:t}){let n=L(e),r=N(e),i=I(n,r,{bearing:205,elevation:22,distance:950}),a=ce(n.positions,i,r,t),o=D(a.centres);return{data:n,world:t,image:r,camera:i,sample:a,pointIndex:{...o,nearest:(e,t)=>o.nearest(e,t,a.pickRadius)},previousSample:-1}},build(e,{data:n,world:r,image:i,camera:a,sample:o}){let{scene:s,positions:c}=P(e,n),l=e.upload(`axes-settings`,`float32`,U()),u=e.allocate(`eigenvalues`,`float32x3`,n.count),d=e.allocate(`covariances`,`float32`,n.count*6),f=e.allocate(`major-axes`,`float32x3`,n.count),p=e.allocate(`middle-axes`,`float32x3`,n.count),m=e.allocate(`minor-axes`,`float32x3`,n.count),h=e.allocate(`row-status`,`uint32`,n.count),g=F(e,`axes`,[`invalidCount`]);e.graph.add(new oe({scene:s,parameters:l.view,output:{eigenvalues:u.view,majorAxes:f.view,middleAxes:p.view,minorAxes:m.view,covariances:d.view,rowStatus:h.view,status:g.views}}));let _=e.upload(`camera`,`float32`,t(a)),v=e.upload(`sample-rows`,`uint32`,o.rows),y=k(e,`axes-centres`,c,_,i,r),b=[f,p,m].map((t,n)=>le(e,Z[n],{sampleRows:v,positions:c,camera:_,image:i,world:r,axes:t,eigenvalues:u,rowStatus:h,component:n}));return{outputs:{centres:y.positions,segments:b,eigenvalues:u,rowStatus:h,invalidCount:g.buffers.invalidCount},update:e=>l.write(U({degeneracyTolerance:R[e.degeneracyTolerance]}))}},interaction:{kind:`probe`,hint:`probe an axis`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,values:r,peek:i}){let a=e.unitX===.5&&e.unitY===.5,o=t.previousSample,s=!a&&o>=0&&t.pointIndex.distanceTo(o,e.x,e.y)<=t.sample.pickRadius,c=E(t.pointIndex,e.x,e.y,s?o:-1);t.previousSample=c;let l=i(n.invalidCount)?.[0],u=l?`invalidCount ${l} · `:``;if(c<0)return{readout:`${u}No sampled axis here`,spotlight:null};let d=t.sample.rows[c],f=r.output,p=i(n.eigenvalues)?.[3*d+f],m=i(n.rowStatus)?.[d]??0,h=[t.sample.centres[2*c],t.sample.centres[2*c+1]],g=m&8?`variance overflow`:m&1?`invalid`:m&2?`masked`:p===void 0?`…`:`${p.toPrecision(3)} m² variance`,_=m&4?`Row has near tie · `:``;return{glyphs:[{shape:`crosshair`,at:h}],spotlight:{at:h,radius:.19},readout:`${u}${_}${Z[f]} ${g}`}}},draw:({outputs:e,values:t,theme:n})=>{let{separated:r,nearTie:i}=e.segments[t.output];return[{layer:`dots`,context:!0,positions:e.centres,radius:1.1,alpha:.45},{layer:`lines`,segments:r,color:[...n.categories[Q],1],radius:1.7},{layer:`lines`,segments:i,color:[...n.categories[$],1],radius:1.7},{layer:`text`,...O({title:`Eigenvalue pairs`,entries:[{label:`All separated`,swatch:Q},{label:`Any near tie`,swatch:$}]})}]}});export{ue as default};