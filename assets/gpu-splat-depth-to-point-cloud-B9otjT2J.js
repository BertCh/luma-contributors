import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as o,D as s,N as c,_ as l,j as u,v as d,w as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as p}from"./gpu-reduction-3lRYdrui.js";import{t as m}from"./gpu-scan-DYqXBYCv.js";import{d as h,s as g}from"./wgsl-kernel-nodes-fscJqtt3.js";import{l as _,s as v}from"./splat-camera-BetDbJH-.js";import{i as y,r as b}from"./splat-scene-BBLMb_cA.js";import{o as x,t as S,u as C}from"./splat-frame-port-TZgT9z1c.js";import{o as w}from"./splat-limits-CvlJG0xx.js";var T=`
fn missingPoint(index: u32) -> vec3f {
  return vec3f(bitcast<f32>(0x7fc00000u | (index & 0u)));
}`,E=`
fn readSceneRotation() -> mat3x3f {
  let column0 = vec3f(camera[cameraOffset], camera[cameraOffset + 1u], camera[cameraOffset + 2u]);
  let column1 = vec3f(camera[cameraOffset + 4u], camera[cameraOffset + 5u], camera[cameraOffset + 6u]);
  let column2 = vec3f(camera[cameraOffset + 8u], camera[cameraOffset + 9u], camera[cameraOffset + 10u]);
  return transpose(mat3x3f(column0, column1, column2));
}`,D=`
${y}
${C}
${E}
${T}
struct FloatParts {
  mantissa: f32,
  exponent: i32,
}
struct CameraAxis {
  coordinate: f32,
  usable: bool,
}
struct ProjectedPoint {
  position: vec3f,
  usable: bool,
}
fn getPositiveFloatParts(value: f32, word: u32) -> FloatParts {
  // Decode a positive subnormal before arithmetic can flush it to zero.
  if (word < 0x00800000u) {
    let parts = frexp(f32(word));
    return FloatParts(parts.fract, parts.exp - 149);
  }
  let parts = frexp(value);
  return FloatParts(parts.fract, parts.exp);
}
fn getCameraAxis(pixelDelta: f32, depthWeight: f32, scale: f32, scaleWord: u32) -> CameraAxis {
  if (pixelDelta == 0.0) { return CameraAxis(pixelDelta, true); }
  let depthWord = bitcast<u32>(depthWeight);
  let offsetExponent = i32((bitcast<u32>(pixelDelta) >> 23u) & 255u);
  let depthExponent = i32(depthWord >> 23u);
  let scaleExponent = i32(scaleWord >> 23u);
  // For normal operands with biased exponents A, B and C, the quotient's magnitude
  // is below 2^(A+B-C-125). Leave one exponent of headroom for final rounding.
  if (depthExponent > 0 && scaleExponent > 0 && offsetExponent + depthExponent - scaleExponent <= 252) {
    return CameraAxis(getSplatPerspectivePixelCoordinate(pixelDelta, depthWeight, scale), true);
  }
  // Decode subnormal divisors and weights and guard ldexp at the upper float32 boundary.
  let offsetParts = frexp(pixelDelta);
  let depthParts = getPositiveFloatParts(depthWeight, depthWord);
  let scaleParts = getPositiveFloatParts(scale, scaleWord);
  let quotient = frexp(offsetParts.fract * depthParts.mantissa / scaleParts.mantissa);
  let exponent = offsetParts.exp + depthParts.exponent - scaleParts.exponent + quotient.exp;
  if (exponent > 128) { return CameraAxis(0.0, false); }
  return CameraAxis(ldexp(quotient.fract, exponent), true);
}
fn unprojectDepth(pixelCentre: vec2f, depth: f32, depthWeight: f32) -> ProjectedPoint {
  let scale = vec2f(camera[cameraOffset + ${_.scaleX}u], camera[cameraOffset + ${_.scaleY}u]);
  let scaleWords = bitcast<vec2u>(scale);
  let principalPoint = vec2f(camera[cameraOffset + ${_.principalPointX}u], camera[cameraOffset + ${_.principalPointY}u]);
  let delta = pixelCentre - principalPoint;
  if (any(scaleWords == vec2u(0u)) || any(scaleWords >= vec2u(0x7f800000u)) ||
      !isSplatFinite(delta.x) || !isSplatFinite(delta.y)) {
    return ProjectedPoint(vec3f(0.0), false);
  }
  let horizontal = getCameraAxis(delta.x, depthWeight, scale.x, scaleWords.x);
  let vertical = getCameraAxis(delta.y, depthWeight, scale.y, scaleWords.y);
  if (!horizontal.usable || !vertical.usable) { return ProjectedPoint(vec3f(0.0), false); }
  let cameraPoint = vec3f(horizontal.coordinate, vertical.coordinate, depth);
  let translation = vec3f(camera[cameraOffset + 12u], camera[cameraOffset + 13u], camera[cameraOffset + 14u]);
  let shifted = cameraPoint - translation;
  if (!isSplatFinite(shifted.x) || !isSplatFinite(shifted.y) || !isSplatFinite(shifted.z)) {
    return ProjectedPoint(vec3f(0.0), false);
  }
  let point = getSplatCameraSpacePoint(shifted, readSceneRotation(), vec3f(0.0));
  let usable = isSplatFinite(point.x) && isSplatFinite(point.y) && isSplatFinite(point.z);
  return ProjectedPoint(select(vec3f(0.0), point, usable), usable);
}`;function O(e,t,n){return`
    let column = (index % ${e}u) * ${n}u;
    let row = (index / ${e}u) * ${n}u;
    let sourcePixel = row * ${t}u + column;`}function k(e,t,n,r,i,a,o){let{id:s,output:c,cameraParameters:l,normalSpace:u,sampledWidth:d,width:f,stride:p}=t,m=n===`normals`&&u===`camera`,_=n===`normals`?3:4,v=[`x`,`y`,`z`,`w`].slice(0,_),y=c.ids===void 0?[h(`pointValidity`,c.validity)]:[h(`ids`,c.ids),h(`pointCount`,c.status.count)],b=v.map((e,t)=>`attributeOutput[destination + ${t}u] = value.${e};`).join(`
`),x=v.map((e,t)=>`attributeInput[source + ${t}u]`).join(`, `);return g(e,{id:`${s}-gather-${n}`,operation:s,invocationCount:c.positions.length,bindings:[...y,h(`attributeInput`,r),h(`attributeOutput`,i,`read_write`),...a?[h(`attributeValidity`,a)]:[],...o?[h(`gatheredValidity`,o,`read_write`)]:[],...m?[h(`camera`,l)]:[]],declarations:m?E:``,body:`
      ${c.ids===void 0?`${O(d,f,p)}
             let usable = pointValidity[pointValidityOffset + index] != 0u;`:`let usable = index < pointCount[pointCountOffset];
             var sourcePixel = 0u;
             if (usable) { sourcePixel = ids[idsOffset + index]; }`}
      var hasAttribute = usable;
      ${a?`if (usable) { hasAttribute = attributeValidity[attributeValidityOffset + sourcePixel] != 0u; }`:``}
      var value = vec${_}f(0.0);
      if (hasAttribute) {
        let source = attributeInputOffset + sourcePixel * ${_}u;
        let rasterValue = vec${_}f(${x});
        value = ${m?`readSceneRotation() * rasterValue`:`rasterValue`};
      }
      let destination = attributeOutputOffset + index * ${_}u;
      ${b}
      ${o?`gatheredValidity[gatheredValidityOffset + index] = u32(hasAttribute);`:``}
    `})}function A(e,t){let{id:r,width:a,height:c,stride:l,sampledWidth:u,sampledCount:d,output:f,cameraKind:_,cameraParameters:v,depth:y,validity:b,normals:x,normalValidity:S,colors:C,colorValidity:w,lossEvidence:E,namedViews:A,boundViews:j}=t,M=a*c,N=f.positions.length,P=f.ids!==void 0;s(r,e,Object.values(A)),i(e,r,j),o(e.device,r,`invalid depth flags scratch`,M*4,`reduce width or height`),P&&N>0&&o(e.device,r,`projected position scratch`,d*12,`reduce width or height or increase stride`);let F=n(e,`${r}-invalid-depth-flags`,`uint32`,M),I=f.validity??n(e,`${r}-kept`,`uint32`,d),L=P?N>0?n(e,`${r}-projected`,`float32x3`,d):void 0:f.positions,R=_===`perspective`,z=[g(e,{id:`${r}-unproject`,operation:r,invocationCount:M,bindings:[h(`depth`,y),h(`inputValidity`,b),h(`camera`,v),h(`invalidDepth`,F,`read_write`),h(`pointValidity`,I,`read_write`),...L?[h(`projectedPositions`,L,`read_write`)]:[]],declarations:D,body:`
        let hasDepth = inputValidity[inputValidityOffset + index] != 0u;
        let cameraDepth = depth[depthOffset + index];
        let validDepth = isSplatFinite(cameraDepth)${R?` && bitcast<u32>(cameraDepth) > 0u && bitcast<u32>(cameraDepth) < 0x80000000u`:``};
        invalidDepth[invalidDepthOffset + index] = u32(hasDepth && !validDepth);

        let column = index % ${a}u;
        let row = index / ${a}u;
        ${l===1?``:`if (column % ${l}u != 0u || row % ${l}u != 0u) { return; }`}
        let sampleIndex = (row / ${l}u) * ${u}u + column / ${l}u;
        var point = ProjectedPoint(vec3f(0.0), false);
        if (hasDepth && validDepth) {
          let pixelCentre = vec2f(f32(column) + 0.5, f32(row) + 0.5);
          point = unprojectDepth(pixelCentre, cameraDepth, ${R?`cameraDepth`:`1.0`});
        }
        pointValidity[pointValidityOffset + sampleIndex] = u32(point.usable);
        ${L?`
          let destination = projectedPositionsOffset + sampleIndex * 3u;
          let position = ${P?`point.position`:`select(missingPoint(index), point.position, point.usable)`};
          projectedPositions[destination] = position.x;
          projectedPositions[destination + 1u] = position.y;
          projectedPositions[destination + 2u] = position.z;`:``}
      `}),...new p({id:`${r}-invalid-depth-count`,operation:`sum`,input:F,output:f.status.invalidDepthCount}).getCommandNodes(e)];if(f.ids!==void 0){let t=n(e,`${r}-offsets`,`uint32`,d),i=[h(`kept`,I),h(`offsets`,t)];z.push(...new m({id:`${r}-scan`,mode:`exclusive`,input:I,output:t}).getCommandNodes(e),g(e,{id:`${r}-publish-counts`,operation:r,invocationCount:1,bindings:[...i,h(`pointCount`,f.status.count,`read_write`),h(`requiredCount`,f.status.requiredCount,`read_write`),h(`overflow`,f.status.overflow,`read_write`)],body:`
          let lastSample = ${d-1}u;
          let required = offsets[offsetsOffset + lastSample] + kept[keptOffset + lastSample];
          pointCount[pointCountOffset] = min(required, ${N}u);
          requiredCount[requiredCountOffset] = required;
          overflow[overflowOffset] = u32(required > ${N}u);`})),L&&z.push(g(e,{id:`${r}-scatter-points`,operation:r,invocationCount:d,bindings:[...i,h(`projectedPositions`,L),h(`positions`,f.positions,`read_write`),h(`ids`,f.ids,`read_write`)],declarations:T,body:`
          if (index < ${N}u) {
            let lastSample = ${d-1}u;
            let liveCount = offsets[offsetsOffset + lastSample] + kept[keptOffset + lastSample];
            if (index >= liveCount) {
              let tail = positionsOffset + index * 3u;
              let missing = missingPoint(index);
              positions[tail] = missing.x;
              positions[tail + 1u] = missing.y;
              positions[tail + 2u] = missing.z;
            }
          }
          if (kept[keptOffset + index] == 0u) { return; }
          let destinationRow = offsets[offsetsOffset + index];
          if (destinationRow >= ${N}u) { return; }
          ${O(u,a,l)}
          ids[idsOffset + destinationRow] = sourcePixel;
          let source = projectedPositionsOffset + index * 3u;
          let destination = positionsOffset + destinationRow * 3u;
          positions[destination] = projectedPositions[source];
          positions[destination + 1u] = projectedPositions[source + 1u];
          positions[destination + 2u] = projectedPositions[source + 2u];`}))}if(N>0&&x&&f.normals&&z.push(k(e,t,`normals`,x,f.normals,S,f.normalValidity)),N>0&&C&&f.colors&&z.push(k(e,t,`colors`,C,f.colors,w,f.colorValidity)),f.status.candidateOverflow){let t=f.status.candidateOverflow,i=E.length>7?n(e,`${r}-partial-candidate-loss`,`uint32`,1):void 0,a=i?[{inputs:E.slice(0,7),destination:i},{inputs:E.slice(7),destination:t}]:[{inputs:E,destination:t}];for(let{inputs:n,destination:o}of a){let a=n.map(({view:e},t)=>h(`upstreamStatus${t}`,e)),s=n.map(({lossWhenZero:e},t)=>`upstreamStatus${t}[upstreamStatus${t}Offset] ${e?`==`:`!=`} 0u`);i&&o===t&&(a.push(h(`partialLoss`,i)),s.push(`partialLoss[partialLossOffset] != 0u`)),z.push(g(e,{id:o===i?`${r}-reduce-candidate-overflow`:`${r}-publish-candidate-overflow`,operation:r,invocationCount:1,bindings:[...a,h(`candidateOverflow`,o,`read_write`)],body:`
            candidateOverflow[candidateOverflowOffset] = u32(${s.join(` || `)||`false`});`}))}}return z}var j=`gpu-splat-depth-to-point-cloud`,M=[`cameraKind`,`cameraParameters`,`width`,`height`,`depth`,`validity`,`depthKind`],N=[`overflow`,`candidateOverflow`,`complete`,`precisionCullCount`],P=[`invalidDepthCount`,`candidateOverflow`],F=[...P,`count`,`requiredCount`,`overflow`];function I(t,n,i){e(t,n!=null,`output must be given`);let a=r(n,[`positions`,`normals`,`normalValidity`,`colors`,`colorValidity`,`validity`,`ids`,`status`]),{status:o}=a;if(b(t,o,i?F:P),i){e(t,a.validity===void 0,`output.validity is only for fixed output`),e(t,a.ids!==void 0,`output.ids is required for compact output`);let n=r(o,F);return{...a,validity:void 0,ids:a.ids,status:n}}return e(t,a.ids===void 0,`output.ids is only for compact output`),e(t,a.validity!==void 0,`output.validity is required for fixed output`),{...a,ids:void 0,validity:a.validity,status:r(o,P)}}var L=class{id;spatialContext;estimatedCommandNodeCount;inputs;sampledWidth;sampledCount;constructor(n){let i=r(n,[`id`,`spatialContext`,...M,`depthRaster`,`depthStatus`,`stride`,`compact`,`normals`,`normalSpace`,`normalValidity`,`normalStatus`,`colors`,`colorValidity`,`colorStatus`,`output`]),o=i.id??j;this.id=o,this.spatialContext=t(o,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(o,this.spatialContext.frame?.unit?.degreesPerUnit===void 0,`spatialContext.frame units must be linear`);let{depthRaster:s,depthStatus:p,normals:m,normalValidity:h,normalStatus:g,colors:_,colorValidity:y,colorStatus:b,stride:C=1,compact:T=!1,normalSpace:E=`scene`}=i;s!==void 0&&(e(o,typeof s==`object`&&!!s,`depthRaster must be an object`),e(o,M.every(e=>i[e]===void 0)&&p===void 0,`supply either depthRaster or raw depth views and metadata`));let D=s&&r(s,[...M,`status`]),{width:O,height:k,cameraKind:A,cameraParameters:P,depth:F,validity:L,depthKind:R}=D??i;e(o,R===`z`,`${D?`depthRaster.depthKind`:`depthKind`} must be 'z'; range is unsupported`),v(o,O,k),l(o,`stride`,C,1,w,`GPU_SPLAT_MAXIMUM_IMAGE_AXIS_PIXELS`),e(o,A===`perspective`||A===`orthographic`,`cameraKind must be 'perspective' or 'orthographic'`),e(o,E===`camera`||E===`scene`,`normalSpace must be 'camera' or 'scene'`),e(o,typeof T==`boolean`,`compact must be a boolean`);let z=O*k;this.sampledWidth=Math.ceil(O/C),this.sampledCount=this.sampledWidth*Math.ceil(k/C);let B=I(o,i.output,T);u(B.positions,[`float32x3`],`${o} output.positions`);let V=B.positions.length;T?l(o,`output.positions.length`,V,0,this.sampledCount,`sampled pixel count`):c(o,`output.positions`,B.positions,this.sampledCount);for(let[t,n,r,i,a,s]of[[`normals`,m,B.normals,h,B.normalValidity,g],[`colors`,_,B.colors,y,B.colorValidity,b]]){e(o,n===void 0==(r===void 0),`${t} and output.${t} must be supplied together`);let c=t===`normals`?`normal`:`color`;e(o,n!==void 0||i===void 0&&a===void 0&&s===void 0,`${c}Validity, output.${c}Validity and ${c}Status require ${t}`),e(o,i===void 0||a!==void 0,`output.${c}Validity is required with ${c}Validity`)}let H=S(o),U=D?`depthRaster.status`:`depthStatus`,W=H(U,D?D.status:p,N);D&&x(o,U,W);let G=[[U,W],[`normalStatus`,H(`normalStatus`,g,N)],[`colorStatus`,H(`colorStatus`,b,N)]],K=G.flatMap(([e,t])=>N.flatMap(n=>{let r=t[n];return r===void 0?[]:[{path:`${e}.${n}`,view:r,lossWhenZero:n===`complete`}]})),ee=Object.fromEntries(G.flatMap(([e,t])=>Object.entries(t).map(([t,n])=>[`${e}.${t}`,n]))),{candidateOverflow:q}=B.status;e(o,K.length===0||q!==void 0,`output.status.candidateOverflow is required with upstream raster loss evidence`);let te=Object.fromEntries(K.map(({path:e,view:t})=>[e,t])),J={cameraParameters:P,depth:F,validity:L,normals:m,normalValidity:h,colors:_,colorValidity:y},ne={"output.ids":B.ids,"output.validity":B.validity,"output.normals":B.normals,"output.normalValidity":B.normalValidity,"output.colors":B.colors,"output.colorValidity":B.colorValidity},Y=B.ids===void 0?{}:{"output.status.count":B.status.count,"output.status.requiredCount":B.status.requiredCount,"output.status.overflow":B.status.overflow},X={...Y,"output.status.invalidDepthCount":B.status.invalidDepthCount,...q===void 0?{}:{"output.status.candidateOverflow":q}},re=[[`cameraParameters`,P,`float32`,24],[`depth`,F,`float32`,z],[`validity`,L,`uint32`,z],...h===void 0?[]:[[`normalValidity`,h,`uint32`,z]],...y===void 0?[]:[[`colorValidity`,y,`uint32`,z]],...B.normalValidity===void 0?[]:[[`output.normalValidity`,B.normalValidity,`uint32`,V]],...B.colorValidity===void 0?[]:[[`output.colorValidity`,B.colorValidity,`uint32`,V]],...m===void 0?[]:[[`normals`,m,`float32x3`,z]],..._===void 0?[]:[[`colors`,_,`float32x4`,z]],...B.ids===void 0?[[`output.validity`,B.validity,`uint32`,V]]:[[`output.ids`,B.ids,`uint32`,V]],...B.normals===void 0?[]:[[`output.normals`,B.normals,`float32x3`,V]],...B.colors===void 0?[]:[[`output.colors`,B.colors,`float32x4`,V]],...Object.entries(X).map(([e,t])=>[e,t,`uint32`,1])];for(let[e,t,n,r]of re)u(t,[n],`${o} ${e}`),c(o,e,t,r);let Z={"output.positions":B.positions,...ne,...X},Q={...J,...ee};if(f(o,Z,Q),a(o,Z,{separateDispatches:!0}),a(o,Y,{strictAlignedBindings:!0}),V>0&&a(o,{"output.positions":B.positions,"output.ids":B.ids,"output.validity":B.validity},{strictAlignedBindings:!0}),V>0)for(let e of[{"output.normals":B.normals,"output.normalValidity":B.normalValidity},{"output.colors":B.colors,"output.colorValidity":B.colorValidity}])a(o,e,{strictAlignedBindings:!0}),f(o,e,{"output.validity":B.validity,"output.ids":B.ids,"output.status.count":B.ids===void 0?void 0:B.status.count});let ie={...Q,...Z},$={...J,...te,...Z};if(V===0)for(let e of[`normals`,`normalValidity`,`colors`,`colorValidity`,`output.positions`,`output.ids`,`output.normals`,`output.normalValidity`,`output.colors`,`output.colorValidity`])delete $[e];this.inputs={cameraParameters:P,depth:F,validity:L,normals:m,normalValidity:h,colors:_,colorValidity:y,width:O,height:k,cameraKind:A,stride:C,normalSpace:E,output:B,lossEvidence:K,namedViews:ie,boundViews:$},this.estimatedCommandNodeCount=6+(T?8+Number(V>0):0)+(V>0?Number(m!==void 0)+Number(_!==void 0):0)+Number(q!==void 0)+Number(K.length>7),d(o,this.estimatedCommandNodeCount)}getCommandNodes(e){return A(e,{...this.inputs,id:this.id,sampledWidth:this.sampledWidth,sampledCount:this.sampledCount})}};export{L as t};