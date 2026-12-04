import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r}from"./construction-snapshot-DoJVhTks.js";import{a as i,i as a,s as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{C as s,D as c,N as l,_ as u,j as d,v as f,w as p,x as m}from"./gpu-contributor-utils-OuVhDNj4.js";import{t as h}from"./gpu-reduction-3lRYdrui.js";import{t as g}from"./gpu-scan-DYqXBYCv.js";import{n as _,t as v}from"./philox-random-CF1QEW4n.js";import{t as y}from"./scaled-quotient-wgsl-UDyhQag6.js";import{o as b}from"./wgsl-common-BKrfDSni.js";import{d as x,s as S,t as ee}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as C,n as w,r as T,t as E}from"./splat-scene-BBLMb_cA.js";var D=128,O=`
  let centreBase = positionsOffset + 3u * row;
  let scaleBase = scalesOffset + 3u * row;
  let rotationBase = rotationsOffset + 4u * row;
  let centre = vec3f(positions[centreBase], positions[centreBase + 1u], positions[centreBase + 2u]);
  let scale = vec3f(scales[scaleBase], scales[scaleBase + 1u], scales[scaleBase + 2u]);
  let rotation = vec4f(rotations[rotationBase], rotations[rotationBase + 1u],
    rotations[rotationBase + 2u], rotations[rotationBase + 3u]);`,k=`
override PHILOX_SAMPLING_PURPOSE: u32;

struct TruncatedNormalDraw {
  normal: vec3f,
  fallback: u32
}

fn drawSplatNormal(row: u32, sampleIndex: u32, seed: u32, sigma: f32) -> TruncatedNormalDraw {
  let sigmaSquared = sigma * sigma;
  let key = vec2u(seed, PHILOX_SAMPLING_PURPOSE);
  for (var attempt = 0u; attempt < ${D}u; attempt += 1u) {
    let words = philox4x32(vec4u(row, sampleIndex, attempt, 0u), key);
    if (sigma <= 2.0) {
      let unitCube = 2.0 * vec3f(philoxOpenUnitFloat(words.x), philoxOpenUnitFloat(words.y),
        philoxOpenUnitFloat(words.z)) - vec3f(1.0);
      let unitRadiusSquared = dot(unitCube, unitCube);
      if (unitRadiusSquared <= 1.0 &&
          philoxOpenUnitFloat(words.w) <= exp(-0.5 * sigmaSquared * unitRadiusSquared)) {
        return TruncatedNormalDraw(unitCube * sigma, 0u);
      }
    } else {
      let firstRadius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.x)));
      let firstAngle = 6.283185307179586 * philoxOpenUnitFloat(words.y);
      let secondRadius = sqrt(-2.0 * log(philoxOpenUnitFloat(words.z)));
      let secondAngle = 6.283185307179586 * philoxOpenUnitFloat(words.w);
      let normal = vec3f(firstRadius * cos(firstAngle), firstRadius * sin(firstAngle),
        secondRadius * cos(secondAngle));
      if (dot(normal, normal) <= sigmaSquared) { return TruncatedNormalDraw(normal, 0u); }
    }
  }
  return TruncatedNormalDraw(vec3f(0.0), 1u);
}
`,A=`
fn isStoredSplatPointInSupport(
  storedPoint: vec3f, centre: vec3f, scale: vec3f, rotation: vec4f, sigma: f32
) -> bool {
  if (all(bitcast<vec3u>(storedPoint) == bitcast<vec3u>(centre))) { return true; }
  // A device can flush subnormal support widths before arithmetic. Only the exact centre is
  // certified in this case. The caller has already validated finite, positive scene scales.
  if (bitcast<u32>(sigma) < 0x00800000u ||
      any(bitcast<vec3u>(scale) < vec3u(0x00800000u))) { return false; }
  let localOffset = transpose(getSplatRotationMatrix(rotation)) * (storedPoint - centre);
  if (!isSplatFinite(localOffset.x) || !isSplatFinite(localOffset.y) ||
      !isSplatFinite(localOffset.z)) { return false; }
  // Divide by both widths without forming scale * sigma or sigma squared, which can underflow.
  let relative = vec3f(
    getScaledQuotient(localOffset.x, scale.x, sigma, 0),
    getScaledQuotient(localOffset.y, scale.y, sigma, 0),
    getScaledQuotient(localOffset.z, scale.z, sigma, 0)
  );
  return isSplatFinite(relative.x) && isSplatFinite(relative.y) && isSplatFinite(relative.z)
    && all(abs(relative) <= vec3f(1.0)) && dot(relative, relative) <= 1.0;
}
`;function j(e,t){let{id:r,scene:a,output:l,samplesPerSplat:u,includeCenters:d,compact:f,parameters:p,literalParameters:m}=t,{positions:w,scales:T,rotations:E,opacities:D,mask:j,colors:F}=a,{status:I}=l,L=w.length,R=L*u,z=l.positions.length,B=z>0&&u>Number(d),V={"output.positions":l.positions,"output.sourceRows":l.sourceRows,"output.validity":l.validity,"output.colors":l.colors,"output.weights":l.weights},H=Object.entries(I).filter(e=>e[1]!==void 0);if(c(r,e,[...Object.values(a),p,...Object.values(V)]),i(e,r,{...L>0&&{"scene.positions":w,"scene.scales":T,"scene.rotations":E,"scene.opacities":D,"scene.mask":j,parameters:p},...z>0&&{...V,"scene.colors":l.colors?F:void 0},...Object.fromEntries(H.map(([e,t])=>[`output.status.${e}`,t]))}),L===0)return H.map(([t,n])=>ee(e,{id:`${r}-empty-${t}`,operation:r,view:n,type:`u32`,value:t===`complete`?`1u`:`0u`}));s(e.device,r,`row flag scratch`,L*4,`use a smaller packed scene`),B&&s(e.device,r,`fallback flag scratch`,R*4,`reduce samplesPerSplat or the scene row count`),m&&s(e.device,r,`packed parameters`,m.byteLength,`use a device that supports the three parameter words`);let{parameters:U,nodes:W}=o(e,`${r}-parameters`,p??m),G=n(e,`${r}-kept`,`uint32`,L),K=n(e,`${r}-invalid`,`uint32`,L),q=f?n(e,`${r}-offsets`,`uint32`,L):void 0,J=f?void 0:n(e,`${r}-kept-count`,`uint32`,1),Y=B?n(e,`${r}-fallback-flags`,`uint32`,R):void 0,X=B?n(e,`${r}-fallback`,`uint32`,1):void 0,Z=x(`parameters`,U),Q=[x(`positions`,w),x(`scales`,T),x(`rotations`,E)];if(W.push(S(e,{id:`${r}-classify`,operation:r,invocationCount:L,bindings:[...Q,x(`opacities`,D),Z,...j?[x(`mask`,j)]:[],x(`kept`,G,`read_write`),x(`invalid`,K,`read_write`)],declarations:C,body:`
        let row = index;
        ${j?`if (mask[maskOffset + row] == 0u) {
          kept[keptOffset + row] = 0u;
          invalid[invalidOffset + row] = 0u;
          return;
        }`:``}
        ${O}
        let opacity = opacities[opacitiesOffset + row];
        let rowValid = isSplatRowValid(centre, scale, rotation, opacity);
        kept[keptOffset + row] = u32(rowValid &&
          opacity >= bitcast<f32>(parameters[parametersOffset + 2u]));
        invalid[invalidOffset + row] = u32(!rowValid);`}),...new h({id:`${r}-invalid-count`,input:K,output:I.invalidCount,operation:`sum`}).getCommandNodes(e)),q?W.push(...new g({id:`${r}-scan`,input:G,output:q}).getCommandNodes(e)):J&&W.push(...new h({id:`${r}-kept-count`,input:G,output:J,operation:`sum`}).getCommandNodes(e)),z>0){let t=[x(`kept`,G),...q?[x(`rowOffsets`,q)]:[]],n=`
      let row = index / ${u}u;
      let sampleIndex = index % ${u}u;
      let isKept = kept[keptOffset + row] != 0u;
      ${f?`if (!isKept) { return; }
      let pointIndex = rowOffsets[rowOffsetsOffset + row] * ${u}u + sampleIndex;
      if (pointIndex >= ${z}u) { return; }`:`let pointIndex = index;`}`,i=x(`pointPositions`,l.positions,`read_write`),a=[...t,...Q,Z,i,...Y?[x(`fallbackFlags`,Y,`read_write`)]:[]];W.push(S(e,{id:`${r}-draw`,operation:r,variant:f?`compact-draw`:`fixed-draw`,invocationCount:R,bindings:B?a:[...t,Q[0],i],declarations:b+(B?C+_+k:``),constants:B?{PHILOX_SAMPLING_PURPOSE:v.splatToPointCloud.id}:{},body:`
          ${Y?`fallbackFlags[fallbackFlagsOffset + index] = 0u;`:``}
          ${n}
          var point = vec3f(getQuietNaN(index));
          if (isKept) {
            ${B?O:`let centreBase = positionsOffset + 3u * row;
            let centre = vec3f(positions[centreBase], positions[centreBase + 1u], positions[centreBase + 2u]);`}
            point = centre;
            ${B?`let sigma = bitcast<f32>(parameters[parametersOffset + 1u]);
            if (${d?`sampleIndex != 0u && `:``}sigma > 0.0) {
              let draw = drawSplatNormal(row, sampleIndex, parameters[parametersOffset], sigma);
              fallbackFlags[fallbackFlagsOffset + index] = draw.fallback;
              if (draw.fallback == 0u) {
                let candidate = centre + getSplatRotationMatrix(rotation) * (scale * draw.normal);
                if (isSplatFinite(candidate.x) && isSplatFinite(candidate.y) && isSplatFinite(candidate.z)) {
                  point = candidate;
                } else {
                  fallbackFlags[fallbackFlagsOffset + index] = 1u;
                }
              }
            }`:``}
          }
          let pointBase = pointPositionsOffset + 3u * pointIndex;
          pointPositions[pointBase] = point.x;
          pointPositions[pointBase + 1u] = point.y;
          pointPositions[pointBase + 2u] = point.z;`}),S(e,{id:`${r}-point-attributes`,operation:r,invocationCount:R,bindings:[...t,x(`sourceRows`,l.sourceRows,`read_write`),...f?[]:[x(`validity`,l.validity,`read_write`)],...l.weights?[x(`opacities`,D),x(`weights`,l.weights,`read_write`)]:[],...l.colors?[M(`rowColors`,F,`read`),M(`pointColors`,l.colors,`read_write`)]:[]],body:`
          ${n}
          sourceRows[sourceRowsOffset + pointIndex] = select(0xffffffffu, row, isKept);
          ${f?``:`validity[validityOffset + pointIndex] = u32(isKept);`}
          ${l.weights?`weights[weightsOffset + pointIndex] = select(
            0.0, opacities[opacitiesOffset + row] / ${u}.0, isKept);`:``}
          ${l.colors?N(l.colors.format===`unorm8x4`?1:4):``}`})),B&&W.push(S(e,{id:`${r}-stored-support`,operation:r,invocationCount:R,bindings:a,declarations:C+y+A,body:`
            ${n}
            if (!isKept || fallbackFlags[fallbackFlagsOffset + index] != 0u) { return; }
            ${d?`if (sampleIndex == 0u) { return; }`:``}
            let sigma = bitcast<f32>(parameters[parametersOffset + 1u]);
            if (sigma <= 0.0) { return; }
            ${O}
            let pointBase = pointPositionsOffset + 3u * pointIndex;
            let storedPoint = vec3f(pointPositions[pointBase], pointPositions[pointBase + 1u],
              pointPositions[pointBase + 2u]);
            if (!isStoredSplatPointInSupport(storedPoint, centre, scale, rotation, sigma)) {
              pointPositions[pointBase] = centre.x;
              pointPositions[pointBase + 1u] = centre.y;
              pointPositions[pointBase + 2u] = centre.z;
              fallbackFlags[fallbackFlagsOffset + index] = 1u;
            }`}))}Y&&X&&W.push(...new h({id:`${r}-approximation`,input:Y,output:X,operation:`max`}).getCommandNodes(e));let $=q?`rowOffsets[rowOffsetsOffset + ${L-1}u] + kept[keptOffset + ${L-1}u]`:`keptCount[keptCountOffset]`;if(W.push(S(e,{id:`${r}-status`,operation:r,invocationCount:1,bindings:[...q?[x(`kept`,G),x(`rowOffsets`,q)]:[x(`keptCount`,J)],...X?[x(`fallback`,X)]:[],...H.filter(([e])=>e!==`invalidCount`).map(([e,t])=>x(e,t,`read_write`))],body:`
      let rowTotal = ${$};
      let required = rowTotal * ${u}u;
      let clipped = required > ${z}u;
      let approximated = ${X?`fallback[fallbackOffset]`:`0u`};
      count[countOffset] = min(required, ${z}u);
      requiredCount[requiredCountOffset] = required;
      overflow[overflowOffset] = u32(clipped);
      approximation[approximationOffset] = approximated;
      ${I.complete?`complete[completeOffset] = u32(!clipped && approximated == 0u);`:``}`})),q&&z>0){let t=l.colors,n=t?.format===`unorm8x4`?1:4;W.push(S(e,{id:`${r}-compact-tail`,operation:r,invocationCount:z,bindings:[x(`kept`,G),x(`rowOffsets`,q),x(`validity`,l.validity,`read_write`),x(`pointPositions`,l.positions,`read_write`),x(`sourceRows`,l.sourceRows,`read_write`),...l.weights?[x(`weights`,l.weights,`read_write`)]:[],...t?[M(`pointColors`,t,`read_write`)]:[]],declarations:b,body:`
          let rowTotal = ${$};
          let isKept = index < rowTotal * ${u}u;
          validity[validityOffset + index] = u32(isKept);
          if (isKept) { return; }
          let pointBase = pointPositionsOffset + 3u * index;
          let missing = getQuietNaN(index);
          pointPositions[pointBase] = missing;
          pointPositions[pointBase + 1u] = missing;
          pointPositions[pointBase + 2u] = missing;
          sourceRows[sourceRowsOffset + index] = 0xffffffffu;
          ${l.weights?`weights[weightsOffset + index] = 0.0;`:``}
          ${t?P(n,()=>`0u`,`index`):``}`}))}return W}function M(e,t,n){return{name:e,view:t,type:`u32`,access:n}}function N(e){return`let rowColorBase = rowColorsOffset + ${e}u * row;\n`+P(e,e=>`select(0u, rowColors[rowColorBase + ${e}u], isKept)`,`pointIndex`)}function P(e,t,n){return`let pointColorBase = pointColorsOffset + ${e}u * ${n};\n`+Array.from({length:e},(e,n)=>`pointColors[pointColorBase + ${n}u] = ${t(n)};`).join(`
`)}var F=`gpu-splat-to-point-cloud`,I=4,L=5,R=4096,z=8388608,B=4294967295;function V(e={}){return H(F,e)}function H(e,t){let{seed:n=0,maximumSigma:r=3,minimumOpacity:i=0}=t;u(e,`seed`,n,0,B,`GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SEED`),m(e,`maximumSigma`,r,0,8),m(e,`minimumOpacity`,i,0,1);let a=new Uint32Array(3);return a[0]=n,new Float32Array(a.buffer).set([r,i],1),a}var U=[`count`,`requiredCount`,`overflow`,`invalidCount`,`approximation`,`complete`],W=class{id;estimatedCommandNodeCount;spatialContext;scene;output;samplesPerSplat;includeCenters;compact;parameters;literalParameters;constructor(n){let i=r(n,[`id`,`scene`,`spatialContext`,`samplesPerSplat`,`includeCenters`,`compact`,`parameters`,`seed`,`maximumSigma`,`minimumOpacity`,`output`]),o=i.id??F;this.id=o,this.spatialContext=t(o,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(o,i.scene!=null,`scene must be given`),this.scene=E(i.scene),this.samplesPerSplat=i.samplesPerSplat,u(o,`samplesPerSplat`,this.samplesPerSplat,1,R,`GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_SAMPLES_PER_SPLAT`);let s=w(o,this.scene),c=s*this.samplesPerSplat;u(o,`scene row count * samplesPerSplat`,c,0,z,`GPU_SPLAT_TO_POINT_CLOUD_MAXIMUM_POINTS`),this.includeCenters=i.includeCenters??!1,this.compact=i.compact??!1,this.parameters=i.parameters,this.parameters===void 0?this.literalParameters=H(o,i):(d(this.parameters,[`uint32`],`${o} parameters`),l(o,`parameters`,this.parameters,3)),e(o,i.output!=null,`output must be given`);let m=r(i.output,[`positions`,`sourceRows`,`validity`,`colors`,`weights`,`status`]);T(o,m.status,U);let h=Object.freeze(r(m.status,U));this.output=Object.freeze({...m,status:h}),d(m.positions,[`float32x3`],`${o} output.positions`);let g=m.positions.length;this.compact?u(o,`output.positions.length`,g,0,c):l(o,`output.positions`,m.positions,c),d(m.sourceRows,[`uint32`],`${o} output.sourceRows`),d(m.validity,[`uint32`],`${o} output.validity`);let _=this.scene.colors;m.colors!==void 0&&(e(o,_!==void 0,`scene.colors is required for output.colors`),d(m.colors,[_.format],`${o} output.colors`)),m.weights!==void 0&&d(m.weights,[`float32`],`${o} output.weights`);let v={};for(let e of[`positions`,`sourceRows`,`validity`,`colors`,`weights`]){let t=m[e];t!==void 0&&(l(o,`output.${e}`,t,g),v[`output.${e}`]=t)}for(let t of U){let n=h[t];if(t===`complete`&&n===void 0)continue;let r=`output.status.${t}`;e(o,n!==void 0,`${r} must be a one-row uint32 view`),d(n,[`uint32`],`${o} ${r}`),l(o,r,n,1),v[r]=n}p(o,v,{...Object.fromEntries(Object.entries(this.scene).map(([e,t])=>[`scene.${e}`,t])),parameters:this.parameters}),a(o,Object.fromEntries(Object.entries(v).filter(([,e])=>e.length>0)),{strictAlignedBindings:!0}),this.estimatedCommandNodeCount=s===0?U.length-Number(h.complete===void 0):2+Number(this.parameters===void 0)+Number(g>0&&this.samplesPerSplat>Number(this.includeCenters))+I+(this.compact?L:I)+(g?6+Number(this.compact):1),f(o,this.estimatedCommandNodeCount)}getCommandNodes(e){return j(e,{id:this.id,scene:this.scene,output:this.output,samplesPerSplat:this.samplesPerSplat,includeCenters:this.includeCenters,compact:this.compact,parameters:this.parameters,literalParameters:this.literalParameters})}};export{V as n,W as t};