import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{d as t,n}from"./construction-snapshot-DoJVhTks.js";import{t as r}from"./gpu-reduction-3lRYdrui.js";import{C as i,D as a,F as o,N as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{b as p}from"./spatial-context-DmS4L1rK.js";import{a as m,s as h}from"./graph-chunk-dispatch-DLy3DHz3.js";import{d as g,s as _,t as v,u as y}from"./wgsl-kernel-nodes-fscJqtt3.js";import{i as b,n as x,r as S,t as C}from"./splat-scene-BBLMb_cA.js";import{r as w}from"./splat-density-wgsl-rKD1kaGt.js";import{i as T}from"./splat-limits-CvlJG0xx.js";import{t as E}from"./splat-overlap-neighbor-snapshot-B0nJmy_5.js";var D=`gpu-splat-density`,O=12,k=[`fieldDensities`,`neighborDensities`,`supportCounts`,`kthDistances`,`kthDensities`,`rowStatus`,`eligibleNeighborDensities`],A=[`candidateOverflow`,`invalidCount`],j=524288,M=Object.freeze({INVALID:1,MASKED:2,TRUNCATED:4,KTH_MISSING:8,KTH_ZERO_DISTANCE:16,INVALID_PARAMETERS:32,NEIGHBORHOOD_INCOMPLETE:64,KTH_DISTANCE_UNRESOLVED:128});function N(e,t){c(D,`neighbors.capacity`,t,1,64,`GPU_SPLAT_MAXIMUM_NEIGHBOR_CAPACITY`);let{radius:n}=e;return P(D,e,t,n===`neighbors`?0:F(D,n))}function P(t,{neighborCount:n=1,minimumAlpha:r=T,includeSelf:i=!1},a,o){return c(t,`neighborCount`,n,1,a,`neighbors.capacity`),f(t,`minimumAlpha`,r,0,1),e(t,typeof i==`boolean`,`includeSelf must be a boolean`),new Float32Array([o,n,r,Number(i)])}function F(t,n){f(t,`radius`,n);let r=Math.fround(n),i=Math.fround(r**2);return e(t,r>0&&i>0&&Number.isFinite(i),`radius must be positive with a finite nonzero float32 square`),r}var I=class{id;estimatedCommandNodeCount;spatialContext;scene;neighbors;output;rowCount;parameters;literalParameters;neighborhoodRadius;useKth;constructor(t){let r=n(t,[`id`,`spatialContext`,`scene`,`neighbors`,`output`,`parameters`,`radius`,`neighborCount`,`minimumAlpha`,`includeSelf`]),i=r.id??D;this.id=i,this.spatialContext=p(i,r.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(i,r.scene!=null,`scene must be given`),this.scene=C(r.scene),c(i,`scene.positions.length`,this.scene.positions?.length,0,j,`GPU_SPLAT_DENSITY_MAXIMUM_ROWS`),this.rowCount=x(i,this.scene),e(i,r.output!=null,`output must be given`);let a=n(r.output,[...k,`status`]);S(i,a.status,A),this.output=Object.freeze({...a,status:Object.freeze(n(a.status,A))}),this.useKth=!!(a.kthDistances||a.kthDensities),this.neighbors=E(i,r.neighbors,this.rowCount,{scenePositions:this.scene.positions,squaredDistances:this.useKth});let f=this.neighbors.radius,m=typeof f==`object`?f:void 0;if(this.parameters=r.parameters,this.parameters)l(this.parameters,[`float32`],`${i} parameters`),s(i,`parameters`,this.parameters,4),typeof f==`number`&&(this.neighborhoodRadius=F(i,f));else{let t=0;if(!m){let n=typeof f==`number`?f:r.radius;e(i,n!==void 0,`radius must be given without parameters`),t=F(i,n)}this.literalParameters=P(i,r,this.neighbors.capacity,t)}m&&(l(m,[`float32`],`${i} neighbors.radius`),c(i,`neighbors.radius.length`,m.length,1),this.neighborhoodRadius=m);let h=this.getOutputViews(),g=new Map;for(let[t,n]of Object.entries(h)){if(n===void 0&&(t===`output.kthDistances`||t===`output.kthDensities`||t===`output.eligibleNeighborDensities`))continue;e(i,n!=null,`${t} must be given`);let r=t.startsWith(`output.status.`);l(n,[r||t===`output.rowStatus`||t===`output.supportCounts`?`uint32`:`float32`],`${i} ${t}`),s(i,t,n,r?1:this.rowCount);let a=n.buffer.defaultBuffer?o(n.buffer.defaultBuffer):n.buffer,c=g.get(a);e(i,c===void 0,`${t} must not share a buffer with ${c}`),g.set(a,t)}d(i,h,{...this.getInputViews(),"scene.colors":this.scene.colors,"scene.semanticIds":this.scene.semanticIds}),this.estimatedCommandNodeCount=this.rowCount?11+Number(!this.parameters)+Number(this.neighborhoodRadius!==void 0):2,u(i,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:n,rowCount:o,output:s,useKth:c}=this,{positions:l,scales:u,rotations:d,opacities:f,mask:p}=this.scene,{indices:x,counts:S,squaredDistances:C,capacity:T,status:E}=this.neighbors,D=this.getInputViews(),j=this.getOutputViews();if(a(n,e,[...Object.values(D),...Object.values(j),this.scene.colors,this.scene.semanticIds]),o===0)return m(e,n,s.status),A.map(t=>v(e,{id:`${n}-clear-${t}`,operation:n,view:s.status[t],type:`u32`,value:`0u`}));m(e,n,{...D,"neighbors.squaredDistances":c?C:void 0,...j});let N=k.length-Number(!s.eligibleNeighborDensities);for(let[t,r]of[[`packed scene scratch`,O],[`packed density scratch`,N],[`status flag scratch`,1]])i(e.device,n,t,o*r*Uint32Array.BYTES_PER_ELEMENT,`use a smaller packed scene`);this.parameters&&this.neighborhoodRadius===void 0||i(e.device,n,`initial parameters`,4*Float32Array.BYTES_PER_ELEMENT,`use a device with a storage binding for density parameters`);let{parameters:P,nodes:F}=h(e,`${n}-initial-parameters`,this.parameters??this.literalParameters),I=P;if(this.neighborhoodRadius!==void 0){I=t(e,`${n}-resolved-parameters`,`float32`,4);let r=typeof this.neighborhoodRadius==`number`?void 0:this.neighborhoodRadius,i=typeof this.neighborhoodRadius==`number`?y(this.neighborhoodRadius):`neighborhood[neighborhoodOffset + 0u]`;F.push(_(e,{id:`${n}-resolve-radius`,operation:n,invocationCount:4,bindings:[g(`settings`,P),...r?[g(`neighborhood`,r)]:[],g(`resolved`,I,`read_write`)],body:`resolved[resolvedOffset + index] = select(settings[settingsOffset + index], ${i}, index == 0u);`}))}let L=t(e,`${n}-packed-scene`,`uint32`,o*O),R=t(e,`${n}-packed-results`,`uint32`,o*N),z=t(e,`${n}-overflow-flags`,`uint32`,o),B=t(e,`${n}-invalid-flags`,`uint32`,o),V=M,H=V.INVALID|V.MASKED,U=V.TRUNCATED|V.NEIGHBORHOOD_INCOMPLETE,W=k.flatMap((e,t)=>{let n=s[e];return n?[{name:e,word:t,view:n}]:[]});return[...F,_(e,{id:`${n}-pack-scene`,operation:n,invocationCount:o,bindings:[g(`positions`,l),g(`scales`,u),g(`rotations`,d),g(`opacities`,f),...p?[g(`mask`,p)]:[],...E?[g(`neighborhoodStatus`,E)]:[],g(`packedScene`,L,`read_write`)],declarations:b,body:`
          let positionIndex = positionsOffset + 3u * index;
          let scaleIndex = scalesOffset + 3u * index;
          let rotationIndex = rotationsOffset + 4u * index;
          let position = vec3f(positions[positionIndex], positions[positionIndex + 1u],
            positions[positionIndex + 2u]);
          let scale = vec3f(scales[scaleIndex], scales[scaleIndex + 1u], scales[scaleIndex + 2u]);
          let rotation = vec4f(rotations[rotationIndex], rotations[rotationIndex + 1u],
            rotations[rotationIndex + 2u], rotations[rotationIndex + 3u]);
          let opacity = opacities[opacitiesOffset + index];
          let masked = ${p?`mask[maskOffset + index] == 0u`:`false`};
          let invalid = !masked && !isSplatRowValid(position, scale, rotation, opacity);
          let neighborhood = ${E?`neighborhoodStatus[neighborhoodStatusOffset + index]`:`0u`};
          let base = packedSceneOffset + ${O}u * index;
          packedScene[base] = select(0u, ${V.INVALID}u, invalid) |
            select(0u, ${V.MASKED}u, masked) |
            select(0u, ${V.TRUNCATED}u, (neighborhood & 2u) != 0u) |
            select(0u, ${V.NEIGHBORHOOD_INCOMPLETE}u, (neighborhood & 5u) != 0u);
          packedScene[base + 1u] = bitcast<u32>(position.x);
          packedScene[base + 2u] = bitcast<u32>(position.y);
          packedScene[base + 3u] = bitcast<u32>(position.z);
          packedScene[base + 4u] = bitcast<u32>(scale.x);
          packedScene[base + 5u] = bitcast<u32>(scale.y);
          packedScene[base + 6u] = bitcast<u32>(scale.z);
          packedScene[base + 7u] = bitcast<u32>(rotation.x);
          packedScene[base + 8u] = bitcast<u32>(rotation.y);
          packedScene[base + 9u] = bitcast<u32>(rotation.z);
          packedScene[base + 10u] = bitcast<u32>(rotation.w);
          packedScene[base + 11u] = bitcast<u32>(opacity);
        `}),_(e,{id:`${n}-walk`,operation:n,invocationCount:o,bindings:[g(`packedScene`,L),g(`indices`,x),g(`counts`,S),...c&&C?[g(`squaredDistances`,C)]:[],g(`parameters`,I),g(`packedResults`,R,`read_write`),g(`overflowFlags`,z,`read_write`),g(`invalidFlags`,B,`read_write`)],declarations:b+w+`
          const NEIGHBOR_CAPACITY = ${T}u;
          fn readPackedPosition(base: u32) -> vec3f {
            return vec3f(bitcast<f32>(packedScene[base + 1u]),
              bitcast<f32>(packedScene[base + 2u]), bitcast<f32>(packedScene[base + 3u]));
          }
        `,body:`
          let queryBase = packedSceneOffset + ${O}u * index;
          let count = counts[countsOffset + index];
          let truncated = count > NEIGHBOR_CAPACITY;
          let inputFlags = packedScene[queryBase];
          var rowFlags = inputFlags | select(0u, ${V.TRUNCATED}u, truncated);
          var fieldDensity = vec2f(0.0);
          var neighborDensity = 0.0;
          var supportCount = 0u;
          var kthDistance = 0.0;
          var kthDensity = 0.0;
          ${s.eligibleNeighborDensities?`var eligibleDensity = 0.0;`:``}
          if ((inputFlags & ${H}u) == 0u) {
            let radius = parameters[parametersOffset];
            let rank = parameters[parametersOffset + 1u];
            let minimumAlphaWord = bitcast<u32>(parameters[parametersOffset + 2u]);
            let selfSwitch = parameters[parametersOffset + 3u];
            // These are the positive f32 radii whose square rounds to a finite, nonzero f32.
            let validRadius: bool = radius > 0x1p-75f && radius < 0x1p64f;
            let validRank = isSplatFinite(rank) && rank >= 1.0 &&
              rank <= f32(NEIGHBOR_CAPACITY) && rank == floor(rank);
            if (!isSplatFinite(radius) || !validRadius || !validRank ||
                (minimumAlphaWord > 0x3f800000u && minimumAlphaWord != 0x80000000u) ||
                !isSplatFinite(selfSwitch) ||
                (selfSwitch != 0.0 && selfSwitch != 1.0)) {
              rowFlags |= ${V.INVALID_PARAMETERS}u;
            } else {
              let position = readPackedPosition(queryBase);
              let listBase = index * NEIGHBOR_CAPACITY;
              let retained = min(count, NEIGHBOR_CAPACITY);
              ${c?`var usableRank = 0u;`:``}
              ${s.eligibleNeighborDensities?`var eligibleCount = 0u;`:``}
              for (var slot = 0u; slot < retained; slot++) {
                let neighbor = indices[indicesOffset + listBase + slot];
                if (neighbor == index || neighbor >= ${o}u) { continue; }
                let neighborBase = packedSceneOffset + ${O}u * neighbor;
                if ((packedScene[neighborBase] & ${H}u) != 0u) { continue; }
                ${s.eligibleNeighborDensities?`eligibleCount += 1u;`:``}
                let scale = vec3f(bitcast<f32>(packedScene[neighborBase + 4u]),
                  bitcast<f32>(packedScene[neighborBase + 5u]), bitcast<f32>(packedScene[neighborBase + 6u]));
                let rotation = vec4f(bitcast<f32>(packedScene[neighborBase + 7u]),
                  bitcast<f32>(packedScene[neighborBase + 8u]), bitcast<f32>(packedScene[neighborBase + 9u]),
                  bitcast<f32>(packedScene[neighborBase + 10u]));
                let opacity = bitcast<f32>(packedScene[neighborBase + 11u]);
                let center = readPackedPosition(neighborBase);
                let squaredOffset = getSplatDensitySquaredOffset(position, center, scale, rotation);
                let contribution = opacity * exp(-0.5 * squaredOffset);
                fieldDensity = addSplatDensityWide(fieldDensity, vec2f(contribution, 0.0));
                supportCount += u32(getSplatDensitySupports(
                  squaredOffset, bitcast<u32>(opacity), minimumAlphaWord,
                  areSplatDensityCentersCoincident(position, center)));
                ${c?`
                  let distanceWord = bitcast<u32>(squaredDistances[squaredDistancesOffset + listBase + slot]);
                  if (distanceWord < 0x7f800000u || distanceWord == 0x80000000u) {
                    usableRank += 1u;
                    if (usableRank == u32(rank)) {
                      kthDistance = getSplatDensityNeighborDistance(
                        distanceWord & 0x7fffffffu, position, center);
                      if (kthDistance > 0.0) {
                        kthDensity = getSplatBallDensity(usableRank, kthDistance);
                      } else {
                        rowFlags |= select(${V.KTH_DISTANCE_UNRESOLVED}u,
                          ${V.KTH_ZERO_DISTANCE}u, areSplatDensityCentersCoincident(position, center));
                      }
                    }
                  }
                `:``}
              }
              if (selfSwitch == 1.0) {
                let selfOpacity = bitcast<f32>(packedScene[queryBase + 11u]);
                fieldDensity = addSplatDensityWide(fieldDensity, vec2f(selfOpacity, 0.0));
              }
              neighborDensity = getSplatBallDensity(count, radius);
              ${s.eligibleNeighborDensities?`eligibleDensity = getSplatBallDensity(eligibleCount, radius);`:``}
              ${c?`if (usableRank < u32(rank)) { rowFlags |= ${V.KTH_MISSING}u; }`:``}
            }
          }
          let resultBase = packedResultsOffset + ${N}u * index;
          packedResults[resultBase] = bitcast<u32>(fieldDensity.x + fieldDensity.y);
          packedResults[resultBase + 1u] = bitcast<u32>(neighborDensity);
          packedResults[resultBase + 2u] = supportCount;
          packedResults[resultBase + 3u] = bitcast<u32>(kthDistance);
          packedResults[resultBase + 4u] = bitcast<u32>(kthDensity);
          packedResults[resultBase + 5u] = rowFlags;
          ${s.eligibleNeighborDensities?`packedResults[resultBase + 6u] = bitcast<u32>(eligibleDensity);`:``}
          overflowFlags[overflowFlagsOffset + index] = u32((rowFlags & ${U}u) != 0u);
          invalidFlags[invalidFlagsOffset + index] = u32((inputFlags & ${V.INVALID}u) != 0u);
        `}),_(e,{id:`${n}-publish`,operation:n,invocationCount:o,bindings:[g(`packedResults`,R),...W.map(({name:e,view:t})=>g(e,t,`read_write`))],body:`
          let base = packedResultsOffset + ${N}u * index;
          ${W.map(({name:e,word:t,view:n})=>{let r=`packedResults[base + ${t}u]`;return`${e}[${e}Offset + index] = ${n.format===`float32`?`bitcast<f32>(${r})`:r};`}).join(`
`)}
        `}),...new r({id:`${n}-candidate-overflow`,input:z,output:s.status.candidateOverflow,operation:`max`}).getCommandNodes(e),...new r({id:`${n}-invalid-count`,input:B,output:s.status.invalidCount,operation:`sum`}).getCommandNodes(e)]}getInputViews(){let{scene:e,neighbors:t,parameters:n,neighborhoodRadius:r}=this;return{"scene.positions":e.positions,"scene.scales":e.scales,"scene.rotations":e.rotations,"scene.opacities":e.opacities,"scene.mask":e.mask,"neighbors.indices":t.indices,"neighbors.counts":t.counts,"neighbors.squaredDistances":t.squaredDistances,"neighbors.status":t.status,"neighbors.radius":typeof r==`number`?void 0:r,parameters:n}}getOutputViews(){let{output:e}=this;return{"output.fieldDensities":e.fieldDensities,"output.neighborDensities":e.neighborDensities,"output.eligibleNeighborDensities":e.eligibleNeighborDensities,"output.supportCounts":e.supportCounts,"output.kthDistances":e.kthDistances,"output.kthDensities":e.kthDensities,"output.rowStatus":e.rowStatus,"output.status.candidateOverflow":e.status.candidateOverflow,"output.status.invalidCount":e.status.invalidCount}}};export{M as n,N as r,I as t};