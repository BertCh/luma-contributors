import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{c as t,d as n,f as r,i,l as a,n as o,o as s,r as c,s as l,t as u,u as d}from"./mesh-differential-nodes-pdlt7Pmt.js";import{b as f}from"./spatial-context-DmS4L1rK.js";import{d as p,n as m,r as h}from"./construction-snapshot-DoJVhTks.js";import{C as g,N as _,O as v,P as y,_ as b,j as x,v as S,w as C,x as w}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as T,i as E}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as D}from"./gpu-pcg-DqXP2T_P.js";import{t as O}from"./gpu-reduction-3lRYdrui.js";import{p as k,r as A}from"./wgsl-common-BKrfDSni.js";import{d as j,s as M,t as N,u as P}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as F}from"./mesh-component-labeling-CjX7ejLy.js";import{n as I}from"./define-run-CmSjKmXo.js";import{M as L,N as R}from"./pointer-overlay-BrluZLp7.js";import{Rf as z}from"./entry-preview-BpX85BBF.js";var ee=1e-5,B=`
const HEAT_CODE: u32 = 0u;
const SOURCE_VERTEX: u32 = 1u;
const SOURCE_COMPONENT: u32 = 2u;
const TIME_STEP: u32 = 3u;
const INVALID_PARAMETERS: u32 = 1u;
const INVALID_SOURCE: u32 = 2u;
const INVALID_MESH: u32 = 3u;
const COMPONENT_LIMIT_REACHED: u32 = 4u;
const HEAT_BREAKDOWN: u32 = 5u;
const POISSON_BREAKDOWN: u32 = 6u;
const DISTANCE_NONFINITE: u32 = 7u;
const HEAT_DIRECTION_UNRESOLVED: u32 = 8u;
const SOURCE_NOT_MINIMUM: u32 = 9u;
`,V=`
const DISTANCE_CODE: u32 = 0u;
const DISTANCE_CONVERGED: u32 = 1u;
const DISTANCE_ITERATION_LIMIT_REACHED: u32 = 2u;
const DISTANCE_COMPLETE: u32 = 3u;
`,H=`
const UNRESOLVED_DIRECTION: u32 = 0u;
const NONFINITE_DISTANCE: u32 = 1u;
`;function U(e,t,n){let{id:c,assembly:l,triangles:d,laplacian:f,mass:m,options:h,output:g,maximumIterations:_,toleranceSquared:v}=n,y=m.length,b=f.values.length,{labels:x,fixedPoint:S}=F(e,t,{id:c,operation:o,laplacian:f,fixedPoint:{resourceSuffix:`components-converged`,bindingName:`reachedFixedPoint`},eligibility:{binding:j(`diagnostics`,l.diagnostics),declarations:u,disableWhen:`diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] != 0u ||
      diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u`}}),C=(t,n)=>p(e,`${c}-${t}`,`float32`,n),w=p(e,`${c}-heat-state`,`uint32`,4),T=p(e,`${c}-distance-status`,`uint32`,4),E=p(e,`${c}-distance-evidence`,`uint32`,2),I=C(`heat-matrix`,b),L=C(`poisson-matrix`,b),R=C(`heat-right-hand-side`,y),z=C(`poisson-right-hand-side`,y),U=C(`heat-solution`,y),W=C(`poisson-solution`,y),G=C(`gauge-candidates`,y),K=C(`minimum-potential`,1),q=p(e,`${c}-heat-directions`,`float32x3`,d.length);t.push(M(e,{id:`${c}-check-heat-parameters`,operation:o,invocationCount:1,bindings:[{name:`parameters`,view:h.parameters,type:`f32`,access:`read`},{name:`mass`,view:m,type:`f32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`reachedFixedPoint`,view:S,type:`u32`,access:`read`},{name:`diagnostics`,view:l.diagnostics,type:`u32`,access:`read`},{name:`heatState`,view:w,type:`u32`,access:`read_write`}],declarations:k+u+B,body:`
  let source = parameters[parametersOffset];
  let timeStep = parameters[parametersOffset + 1u];
  var resultCode = 0u;
  var sourceVertex = 0u;
  var component = 0xffffffffu;
  if (!isFiniteValue(source) || source < 0.0 || source >= ${y}.0 ||
      floor(source) != source || !isFiniteValue(timeStep) ||
      timeStep < ${P(a)} ||
      timeStep > ${P(s)}) {
    resultCode = INVALID_PARAMETERS;
  } else if (diagnostics[diagnosticsOffset + INCIDENT_LIMIT_EXCEEDED] != 0u ||
             diagnostics[diagnosticsOffset + STIFFNESS_UNSUPPORTED] != 0u) {
    resultCode = INVALID_MESH;
  } else if (reachedFixedPoint[reachedFixedPointOffset] == 0u) {
    resultCode = COMPONENT_LIMIT_REACHED;
  } else {
    sourceVertex = u32(source);
    component = labels[labelsOffset + sourceVertex];
    if (mass[massOffset + sourceVertex] <= 0.0) { resultCode = INVALID_SOURCE; }
  }
  heatState[heatStateOffset + HEAT_CODE] = resultCode;
  heatState[heatStateOffset + SOURCE_VERTEX] = sourceVertex;
  heatState[heatStateOffset + SOURCE_COMPONENT] = component;
  heatState[heatStateOffset + TIME_STEP] = bitcast<u32>(timeStep);`}),M(e,{id:`${c}-heat-matrices`,operation:o,invocationCount:b,bindings:[{name:`entryRows`,view:l.entryRows,type:`u32`,access:`read`},{name:`columns`,view:f.columnIndices,type:`u32`,access:`read`},{name:`stiffness`,view:f.values,type:`f32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`mass`,view:m,type:`f32`,access:`read`},{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`heatMatrix`,view:I,type:`f32`,access:`read_write`},{name:`poissonMatrix`,view:L,type:`f32`,access:`read_write`}],declarations:B,body:`
  let row = entryRows[entryRowsOffset + index];
  let column = columns[columnsOffset + index];
  var heatValue = 0.0;
  var poissonValue = 0.0;
  if (row < ${y}u) {
    let diagonal = row == column;
    heatValue = select(0.0, 1.0, diagonal);
    poissonValue = heatValue;
    if (heatState[heatStateOffset + HEAT_CODE] == 0u &&
        labels[labelsOffset + row] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
      let source = heatState[heatStateOffset + SOURCE_VERTEX];
      let cotangent = stiffness[stiffnessOffset + index];
      let timeStep = bitcast<f32>(heatState[heatStateOffset + TIME_STEP]);
      heatValue = cotangent;
      if (diagonal) { heatValue += mass[massOffset + row] / timeStep; }
      // Ground both the source row and column; the source diagonal becomes one.
      if (row != source && column != source) { poissonValue = cotangent; }
    }
  }
  heatMatrix[heatMatrixOffset + index] = heatValue;
  poissonMatrix[poissonMatrixOffset + index] = poissonValue;`}),M(e,{id:`${c}-initialize-solves`,operation:o,invocationCount:y,bindings:[{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`heatRightHandSide`,view:R,type:`f32`,access:`read_write`},{name:`heatSolution`,view:U,type:`f32`,access:`read_write`},{name:`poissonSolution`,view:W,type:`f32`,access:`read_write`}],declarations:B,body:`
  let source = index == heatState[heatStateOffset + SOURCE_VERTEX];
  heatRightHandSide[heatRightHandSideOffset + index] =
    select(0.0, 1.0, source && heatState[heatStateOffset + HEAT_CODE] == 0u);
  heatSolution[heatSolutionOffset + index] = 0.0;
  poissonSolution[poissonSolutionOffset + index] = 0.0;`}));let J=(n,r,i,a)=>{let o=new D({id:`${c}-${n}`,rowOffsets:f.rowOffsets,columnIndices:f.columnIndices,values:r,rhs:i,solution:a,columns:y,iterations:_,toleranceSquared:v,spmvStatistics:{maxNonZerosPerRow:257}});return t.push(...o.getCommandNodes(e)),o.getResult()},Y=J(`heat-pcg`,I,R,U);t.push(N(e,{id:`${c}-clear-distance-evidence`,operation:o,view:E,type:`u32`,value:`0u`}),M(e,{id:`${c}-negative-unit-gradient`,operation:o,invocationCount:d.length,bindings:[{name:`triangles`,view:d,type:`u32`,access:`read`},{name:`geometry`,view:l.geometry,type:`f32`,access:`read`},{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`vertexValues`,view:U,type:`f32`,access:`read`},{name:`directions`,view:q,type:`f32`,access:`read_write`},{name:`distanceEvidence`,view:E,type:`atomic<u32>`,access:`read_write`}],declarations:B+H+r,body:`
  var direction = vec3f(0.0);
  if (heatState[heatStateOffset + HEAT_CODE] == 0u && readArea(index) > 0.0) {
    let firstVertex = readTriangle(index).x;
    if (labels[labelsOffset + firstVertex] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
      let gradientValue = getGradient(index);
      var resolved = false;
      if (finiteVector(gradientValue)) {
        let scale = maximumComponentMagnitude(gradientValue);
        if (scale > 0.0) {
          let scaled = gradientValue / scale;
          let unitDirection = -scaled / length(scaled);
          resolved = finiteVector(unitDirection);
          if (resolved) { direction = unitDirection; }
        }
      }
      // The residual can pass before heat reaches a face. Keep the last estimate, but every
      // retained face in the source component needs a direction for completeness.
      if (!resolved) {
        atomicStore(&distanceEvidence[distanceEvidenceOffset + UNRESOLVED_DIRECTION], 1u);
      }
    }
  }
  let first = directionsOffset + 3u * index;
  directions[first] = direction.x;
  directions[first + 1u] = direction.y;
  directions[first + 2u] = direction.z;`}),i(e,{id:`${c}-integrated-heat-adjoint`,vertexCount:y,faceElementCount:d.length*9,assembly:l,faceVectors:q,result:z}),M(e,{id:`${c}-ground-poisson-right-hand-side`,operation:o,invocationCount:y,bindings:[{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`poissonRightHandSide`,view:z,type:`f32`,access:`read_write`}],declarations:B,body:`
  let slot = poissonRightHandSideOffset + index;
  if (heatState[heatStateOffset + HEAT_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT] &&
      index != heatState[heatStateOffset + SOURCE_VERTEX]) {
    // Solve for distance in units of sqrt(timeStep), including in the residual criterion.
    poissonRightHandSide[slot] =
      poissonRightHandSide[slot] / sqrt(bitcast<f32>(heatState[heatStateOffset + TIME_STEP]));
  } else {
    poissonRightHandSide[slot] = 0.0;
  }`}));let X=J(`poisson-pcg`,L,z,W);t.push(M(e,{id:`${c}-check-heat-solves`,operation:o,invocationCount:1,bindings:[{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`diagnostics`,view:l.diagnostics,type:`u32`,access:`read`},{name:`heatResidual`,view:Y.residualSquared.view,type:`f32`,access:`read`},{name:`heatBreakdown`,view:Y.breakdown.view,type:`u32`,access:`read`},{name:`poissonResidual`,view:X.residualSquared.view,type:`f32`,access:`read`},{name:`poissonBreakdown`,view:X.breakdown.view,type:`u32`,access:`read`},{name:`distanceStatus`,view:T,type:`u32`,access:`read_write`}],declarations:B+V+u+k,body:`
  let heatError = heatResidual[heatResidualOffset];
  let poissonError = poissonResidual[poissonResidualOffset];
  var resultCode = heatState[heatStateOffset + HEAT_CODE];
  if (resultCode == 0u) {
    if (heatBreakdown[heatBreakdownOffset] != 0u || !isFiniteValue(heatError) || heatError < 0.0) {
      resultCode = HEAT_BREAKDOWN;
    } else if (poissonBreakdown[poissonBreakdownOffset] != 0u ||
               !isFiniteValue(poissonError) || poissonError < 0.0) {
      resultCode = POISSON_BREAKDOWN;
    }
  }
  let toleranceSquared = ${P(v)};
  let converged = resultCode == 0u && heatError <= toleranceSquared && poissonError <= toleranceSquared;
  let limited = resultCode == COMPONENT_LIMIT_REACHED || (resultCode == 0u && !converged);
  distanceStatus[distanceStatusOffset + DISTANCE_CODE] = resultCode;
  distanceStatus[distanceStatusOffset + DISTANCE_CONVERGED] = u32(converged);
  distanceStatus[distanceStatusOffset + DISTANCE_ITERATION_LIMIT_REACHED] = u32(limited);
  distanceStatus[distanceStatusOffset + DISTANCE_COMPLETE] =
    u32(converged && diagnostics[diagnosticsOffset + INVALID_TRIANGLES] == 0u);`}),M(e,{id:`${c}-gauge-candidates`,operation:o,invocationCount:y,bindings:[{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`distanceStatus`,view:T,type:`u32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`solution`,view:W,type:`f32`,access:`read`},{name:`gaugeCandidates`,view:G,type:`f32`,access:`read_write`}],declarations:B+V+k,body:`
  // Zero is the grounded potential at the source and a neutral candidate for inactive rows.
  var candidate = 0.0;
  if (distanceStatus[distanceStatusOffset + DISTANCE_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT] &&
      index != heatState[heatStateOffset + SOURCE_VERTEX]) {
    let potential = solution[solutionOffset + index];
    if (isFiniteValue(potential)) { candidate = min(0.0, potential); }
  }
  gaugeCandidates[gaugeCandidatesOffset + index] = candidate;`}),...new O({id:`${c}-minimum-potential`,input:G,operation:`min`,output:K}).getCommandNodes(e),M(e,{id:`${c}-write-distances`,operation:o,invocationCount:y,bindings:[{name:`heatState`,view:w,type:`u32`,access:`read`},{name:`distanceStatus`,view:T,type:`u32`,access:`read`},{name:`labels`,view:x,type:`u32`,access:`read`},{name:`solution`,view:W,type:`f32`,access:`read`},{name:`minimumPotential`,view:K,type:`f32`,access:`read`},{name:`distance`,view:g.distance,type:`f32`,access:`read_write`},{name:`validity`,view:g.validity,type:`u32`,access:`read_write`},{name:`distanceEvidence`,view:E,type:`atomic<u32>`,access:`read_write`}],declarations:B+V+H+k+A,body:`
  var value = getNaN();
  var usable = false;
  if (distanceStatus[distanceStatusOffset + DISTANCE_CODE] == 0u &&
      labels[labelsOffset + index] == heatState[heatStateOffset + SOURCE_COMPONENT]) {
    let lengthScale = sqrt(bitcast<f32>(heatState[heatStateOffset + TIME_STEP]));
    let potential = select(
      solution[solutionOffset + index], 0.0, index == heatState[heatStateOffset + SOURCE_VERTEX]
    );
    let shifted = (potential - minimumPotential[minimumPotentialOffset]) * lengthScale;
    usable = isFiniteValue(shifted);
    if (usable) {
      value = shifted;
    } else {
      atomicStore(&distanceEvidence[distanceEvidenceOffset + NONFINITE_DISTANCE], 1u);
    }
  }
  distance[distanceOffset + index] = value;
  validity[validityOffset + index] = u32(usable);`}),M(e,{id:`${c}-geodesic-status`,operation:o,invocationCount:1,bindings:[{name:`distanceStatus`,view:T,type:`u32`,access:`read`},{name:`distanceEvidence`,view:E,type:`u32`,access:`read`},{name:`minimumPotential`,view:K,type:`f32`,access:`read`},{name:`code`,view:g.status.code,type:`u32`,access:`read_write`},{name:`complete`,view:g.status.complete,type:`u32`,access:`read_write`},{name:`converged`,view:g.status.converged,type:`u32`,access:`read_write`},{name:`iterationLimitReached`,view:g.status.iterationLimitReached,type:`u32`,access:`read_write`},{name:`approximation`,view:g.status.approximation,type:`u32`,access:`read_write`}],declarations:B+V+H,body:`
  let resultCode = distanceStatus[distanceStatusOffset + DISTANCE_CODE];
  let finite = distanceEvidence[distanceEvidenceOffset + NONFINITE_DISTANCE] == 0u;
  let resolved = distanceEvidence[distanceEvidenceOffset + UNRESOLVED_DIRECTION] == 0u;
  let undershoot = minimumPotential[minimumPotentialOffset] <
    -${P(ee)};
  var publishedCode = resultCode;
  if (resultCode == 0u) {
    if (!finite) { publishedCode = DISTANCE_NONFINITE; }
    else if (!resolved) { publishedCode = HEAT_DIRECTION_UNRESOLVED; }
    else if (undershoot) { publishedCode = SOURCE_NOT_MINIMUM; }
  }
  code[codeOffset] = publishedCode;
  complete[completeOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_COMPLETE], publishedCode == 0u);
  converged[convergedOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_CONVERGED], finite && resolved);
  iterationLimitReached[iterationLimitReachedOffset] =
    select(0u, distanceStatus[distanceStatusOffset + DISTANCE_ITERATION_LIMIT_REACHED], finite);
  approximation[approximationOffset] = u32(resultCode == 0u);`}))}var W=[`code`,`complete`,`invalidCount`],G=[`code`,`complete`,`converged`,`iterationLimitReached`,`approximation`],K=1024,q=64,J=class{id;spatialContext;estimatedCommandNodeCount;props;maximumIterations;toleranceSquared;constructor(r){let i=m(r,[`id`,`spatialContext`,`positions`,`triangles`,`vertexValues`,`faceVectors`,`geodesic`,`output`]),a=i.id??`mesh-differential-operators`;this.id=a;let o={id:a,contributor:`GPUMeshDifferentialOperators`};this.spatialContext=f(a,i.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(a,i.output&&typeof i.output==`object`,`output must be an object`);let s=m(i.output,[`laplacian`,`mass`,`gradient`,`divergence`,`geodesic`,`status`]);e(a,s.laplacian&&typeof s.laplacian==`object`,`output.laplacian must be an object`),e(a,s.status&&typeof s.status==`object`,`output.status must be an object`);let c=m(s.laplacian,[`rowOffsets`,`columnIndices`,`values`]),u=h(a,s.status,W);e(a,i.vertexValues===void 0==(s.gradient===void 0),`vertexValues and output.gradient must be supplied together`),e(a,i.faceVectors===void 0==(s.divergence===void 0),`faceVectors and output.divergence must be supplied together`),e(a,i.geodesic===void 0==(s.geodesic===void 0),`geodesic and output.geodesic must be supplied together`),i.geodesic!==void 0&&e(a,i.geodesic!==null&&typeof i.geodesic==`object`,`geodesic must be an object`),s.geodesic!==void 0&&e(a,s.geodesic!==null&&typeof s.geodesic==`object`,`output.geodesic must be an object`);let d=i.geodesic&&m(i.geodesic,[`parameters`,`maximumIterations`,`toleranceSquared`]),p=s.geodesic&&m(s.geodesic,[`distance`,`validity`,`status`]);p&&e(a,p.status&&typeof p.status==`object`,`output.geodesic.status must be an object`);let g=p&&Object.freeze({...p,status:h(a,p.status,G,`output.geodesic.status`)});this.props=Object.freeze({...i,spatialContext:this.spatialContext,geodesic:d,output:Object.freeze({...s,laplacian:c,status:u,geodesic:g})}),x(i.positions,[`float32x3`],o,`positions`),x(i.triangles,[`uint32x3`],o,`triangles`);let v=i.positions.length,T=i.triangles.length;b(a,`positions.length`,v,3,t),b(a,`triangles.length`,T,1,l);let D=n(v,T),O=(e,t,n,r)=>{x(t,[n],o,e),_(a,e,t,r)};O(`output.laplacian.rowOffsets`,c.rowOffsets,`uint32`,v+1),O(`output.laplacian.columnIndices`,c.columnIndices,`uint32`,D),O(`output.laplacian.values`,c.values,`float32`,D),O(`output.mass`,s.mass,`float32`,v);for(let e of W)O(`output.status.${e}`,u[e],`uint32`,1);i.vertexValues!==void 0&&s.gradient!==void 0&&(O(`vertexValues`,i.vertexValues,`float32`,v),O(`output.gradient`,s.gradient,`float32x3`,T)),i.faceVectors!==void 0&&s.divergence!==void 0&&(O(`faceVectors`,i.faceVectors,`float32x3`,T),O(`output.divergence`,s.divergence,`float32`,v)),this.maximumIterations=d?.maximumIterations??q;let k=d?.toleranceSquared??1e-12;if(d&&g){b(a,`geodesic.maximumIterations`,this.maximumIterations,1,128),w(a,`geodesic.toleranceSquared`,k,0),O(`geodesic.parameters`,d.parameters,`float32`,2),O(`output.geodesic.distance`,g.distance,`float32`,v),O(`output.geodesic.validity`,g.validity,`uint32`,v);for(let e of G)O(`output.geodesic.status.${e}`,g.status[e],`uint32`,1)}this.toleranceSquared=Math.fround(k);let{inputs:A,outputs:j}=Y(this.props);C(a,j,A),E(a,j,{separateDispatches:!0}),E(a,{"output.status.code":u.code,"output.status.complete":u.complete,"output.status.invalidCount":u.invalidCount},{strictAlignedBindings:!0}),g&&(E(a,{"output.geodesic.distance":g.distance,"output.geodesic.validity":g.validity},{strictAlignedBindings:!0}),E(a,Object.fromEntries(G.map(e=>[`output.geodesic.status.${e}`,g.status[e]])),{strictAlignedBindings:!0})),y(a,{"output.divergence":s.divergence},{"output.mass":s.mass}),this.estimatedCommandNodeCount=K+(d?192*this.maximumIterations:0),S(a,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{output:r}=n,{inputs:i,outputs:a}=Y(n);T(e,t,{...i,...a}),v(t,`storage bindings per mesh kernel`,8,e.device.limits.maxStorageBuffersPerShaderStage),v(t,`mesh workgroup size`,256,Math.min(e.device.limits.maxComputeWorkgroupSizeX,e.device.limits.maxComputeInvocationsPerWorkgroup)),g(e.device,t,`mesh CSR and sort scratch`,4*r.laplacian.values.length,`reduce positions.length or triangles.length`),g(e.device,t,`mesh face geometry`,32*n.triangles.length,`reduce triangles.length`),g(e.device,t,`mesh face incidence ranges`,8*n.positions.length,`reduce positions.length`);let o=[],s=c(e,o,t,n);return n.geodesic&&r.geodesic&&U(e,o,{id:t,assembly:s,triangles:n.triangles,laplacian:r.laplacian,mass:r.mass,options:n.geodesic,output:r.geodesic,maximumIterations:this.maximumIterations,toleranceSquared:this.toleranceSquared}),o}};function Y(e){let{positions:t,triangles:n,vertexValues:r,faceVectors:i,geodesic:a,output:o}=e;return{inputs:{positions:t,triangles:n,vertexValues:r,faceVectors:i,"geodesic.parameters":a?.parameters},outputs:{"output.laplacian.rowOffsets":o.laplacian.rowOffsets,"output.laplacian.columnIndices":o.laplacian.columnIndices,"output.laplacian.values":o.laplacian.values,"output.mass":o.mass,"output.gradient":o.gradient,"output.divergence":o.divergence,"output.status.code":o.status.code,"output.status.complete":o.status.complete,"output.status.invalidCount":o.status.invalidCount,"output.geodesic.distance":o.geodesic?.distance,"output.geodesic.validity":o.geodesic?.validity,"output.geodesic.status.code":o.geodesic?.status.code,"output.geodesic.status.complete":o.geodesic?.status.complete,"output.geodesic.status.converged":o.geodesic?.status.converged,"output.geodesic.status.iterationLimitReached":o.geodesic?.status.iterationLimitReached,"output.geodesic.status.approximation":o.geodesic?.status.approximation}}}var X=13,Z=12,Q=X**2,$=2*Z**2,te=.1,ne=.8,re=.14,ie=.66,ae=I({parameters:z,rebuildOn:[`maximumIterations`],caption:`Colors show estimated distance along a synthetic folded mesh from the selected vertex.`,createInputs({world:e}){let t=new Float32Array(507),n=new Float32Array(338),r=new Uint32Array($*3),i=new Uint32Array($);for(let a=0;a<X;a++)for(let o=0;o<X;o++){let s=a*X+o,c=4.5*Math.max(0,1-Math.abs(o-Z/2)/3);if(t.set([o,a,c],s*3),n.set([e.width*(te+ne*o/Z),re+ie*a/Z+.025*c],s*2),a===Z||o===Z)continue;let l=2*(a*Z+o),u=s+1,d=s+X,f=d+1,p=(a+o)%2==0?[s,u,f,s,f,d]:[s,u,d,u,f,d];r.set(p,l*3),i.set([p[1],p[5]],l)}return{positions:t,projected:n,triangles:r,owners:i,pointIndex:R(n),sourceVertex:80}},build(e,t,{maximumIterations:r}){let i=e.upload(`mesh-positions`,`float32x3`,t.positions),a=e.upload(`mesh-triangles`,`uint32x3`,t.triangles),o=e.upload(`projected-positions`,`float32x2`,t.projected),s=e.upload(`display-owners`,`uint32`,t.owners),c=e.allocate(`heat-parameters`,`float32`,2),l=e.allocate(`distance`,`float32`,Q),u=e.allocate(`heat-iteration-limit-reached`,`uint32`,1),f=e.allocate(`heat-complete`,`uint32`,1),p=n(Q,$),m=t=>e.allocate(t,`uint32`,1).view;return e.graph.add(new J({positions:i.view,triangles:a.view,geodesic:{parameters:c.view,maximumIterations:r},output:{laplacian:{rowOffsets:e.allocate(`row-offsets`,`uint32`,170).view,columnIndices:e.allocate(`column-indices`,`uint32`,p).view,values:e.allocate(`stiffness`,`float32`,p).view},mass:e.allocate(`mass`,`float32`,Q).view,status:{code:m(`mesh-code`),complete:m(`mesh-complete`),invalidCount:m(`mesh-invalid-count`)},geodesic:{distance:l.view,validity:e.allocate(`heat-validity`,`uint32`,Q).view,status:{code:m(`heat-code`),complete:f.view,converged:m(`heat-converged`),iterationLimitReached:u.view,approximation:m(`heat-approximation`)}}}})),{outputs:{projected:o,triangles:a,owners:s,distance:l,limitReached:u,complete:f},update({timeStep:e}){c.write(d({sourceVertex:t.sourceVertex,timeStep:e}))}}},interaction:{kind:`place`,hint:`move the source`,rest:[.23333333333333334,.53],resolve(e,{inputs:t,outputs:n,peek:r}){let i=L(t.pointIndex,e.x,e.y,t.sourceVertex),a=i!==t.sourceVertex;t.sourceVertex=i;let o=r(n.limitReached)?.[0],s=r(n.complete)?.[0],c=o?` · budget reached`:` · incomplete`;return{rerun:a,glyphs:[{shape:`crosshair`,at:[t.projected[2*i],t.projected[2*i+1]]}],readout:`sourceVertex ${i}${!a&&s===0?c:``}`}}},draw:({outputs:e})=>[{layer:`triangles`,context:!0,positions:e.projected,triangles:e.triangles,count:$,alpha:.45},{layer:`polygons`,positions:e.projected,indices:e.triangles,owners:e.owners,values:e.distance,triangleCount:$,range:[0,18],alpha:.82}]});export{ae as default};