import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{b as t}from"./spatial-context-DmS4L1rK.js";import{d as n,n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{C as a,N as o,O as s,_ as c,j as l,v as u,w as d,x as f}from"./gpu-contributor-utils-OuVhDNj4.js";import{a as p,i as m}from"./graph-chunk-dispatch-DLy3DHz3.js";import{c as h,d as g,f as _,i as v,r as y,s as b}from"./mesh-differential-nodes-pdlt7Pmt.js";import{t as x}from"./gpu-pcg-DqXP2T_P.js";import{t as S}from"./gpu-reduction-3lRYdrui.js";import{p as C,r as w}from"./wgsl-common-BKrfDSni.js";import{d as T,s as ee,t as te,u as E}from"./wgsl-kernel-nodes-fscJqtt3.js";import{t as ne}from"./mesh-component-labeling-CjX7ejLy.js";import{n as D}from"./define-run-CmSjKmXo.js";import{If as O,Lf as k}from"./entry-preview-BpX85BBF.js";import{n as A,t as j}from"./kernel-C81WZCjN.js";var M=`GPUMeshHelmholtzHodge`,N=[`code`,`complete`,`converged`,`iterationLimitReached`],P=Math.fround(1e-20),F=34028234663852886e22,re=2**62,ie=2**63,I=1024,L=Object.freeze({SUCCESS:0,INCOMPLETE_MESH:1,COMPONENT_LIMIT:2,NONFINITE_RIGHT_HAND_SIDE:3,SOLVER_BREAKDOWN:4,NONFINITE_PROJECTION:5,RESIDUAL_CHECK_FAILED:6}),R=Object.entries(L).map(([e,t])=>`const ${e}: u32 = ${t}u;\n`).join(``),z=`
const INVALID_RIGHT_HAND_SIDE: u32 = 0u;
const INVALID_RESULT: u32 = 1u;
const RIGHT_HAND_SIDE_OUT_OF_RANGE: u32 = 2u;
`,B=`
const RESULT_CODE: u32 = 0u;
const RESULT_CONVERGED: u32 = 1u;
const RESULT_SQUARED_NORM: u32 = 2u;
`,ae=`
  // Check every vertex before grounding, including the equations dropped from the solve.
  let value = rightHandSide[rightHandSideOffset + index];
  if (!isFiniteValue(value)) {
    atomicStore(&evidence[evidenceOffset + INVALID_RIGHT_HAND_SIDE], 1u);
  } else if (labels[labelsOffset + index] != index && abs(value) > MAXIMUM_RIGHT_HAND_SIDE) {
    atomicStore(&evidence[evidenceOffset + RIGHT_HAND_SIDE_OUT_OF_RANGE], 1u);
  }
`,V=`
  let row = entryRows[entryRowsOffset + index];
  let column = columns[columnsOffset + index];
  var value = 0.0;
  if (row < VERTEX_COUNT) {
    // The CSR includes explicit diagonals and topological edges with a zero cotangent.
    // On failure use identity so the mandatory PCG setup has a finite, zero-RHS system.
    value = select(0.0, 1.0, row == column);
    if (inputCode[inputCodeOffset] == SUCCESS &&
        labels[labelsOffset + row] != row && labels[labelsOffset + column] != column) {
      value = stiffness[stiffnessOffset + index];
    }
  }
  groundedValues[groundedValuesOffset + index] = value;
`,oe=`
  if (inputCode[inputCodeOffset] != SUCCESS ||
      labels[labelsOffset + index] == index || mass[massOffset + index] == 0.0) {
    rightHandSide[rightHandSideOffset + index] = 0.0;
  }
  solution[solutionOffset + index] = 0.0;
`,se=R+z+_,ce=`
  var gradientValue = vec3f(0.0);
  var residualValue = vec3f(0.0);
  if (solveCode[solveCodeOffset] == SUCCESS) {
    let first = faceVectorsOffset + 3u * index;
    let faceVector = vec3f(faceVectors[first], faceVectors[first + 1u], faceVectors[first + 2u]);
    let evaluatedGradient = getGradient(index);
    let evaluatedResidual = faceVector - evaluatedGradient;
    if (finiteVector(evaluatedGradient) && finiteVector(evaluatedResidual)) {
      gradientValue = evaluatedGradient;
      residualValue = evaluatedResidual;
    } else {
      atomicStore(&evidence[evidenceOffset + INVALID_RESULT], 1u);
    }
  }
  let gradientFirst = gradientCandidateOffset + 3u * index;
  let residualFirst = residualCandidateOffset + 3u * index;
  gradientCandidate[gradientFirst] = gradientValue.x;
  gradientCandidate[gradientFirst + 1u] = gradientValue.y;
  gradientCandidate[gradientFirst + 2u] = gradientValue.z;
  residualCandidate[residualFirst] = residualValue.x;
  residualCandidate[residualFirst + 1u] = residualValue.y;
  residualCandidate[residualFirst + 2u] = residualValue.z;
`,le=`
  let value = residualAdjoint[residualAdjointOffset + index];
  let square = value * value;
  var contribution = 0.0;
  if (!isFiniteValue(square) || !isFiniteValue(solution[solutionOffset + index])) {
    atomicStore(&evidence[evidenceOffset + INVALID_RESULT], 1u);
  } else {
    contribution = square;
  }
  squaredResiduals[squaredResidualsOffset + index] = contribution;
`,ue=R+z+B+C+w,H=`
  var resultCode = solveCode[solveCodeOffset];
  let weakNormSquared = measuredResidualSquared[measuredResidualSquaredOffset];
  let recursiveNormSquared = solverResidualSquared[solverResidualSquaredOffset];
  if (resultCode == SUCCESS) {
    if (evidence[evidenceOffset + INVALID_RESULT] != 0u || !isFiniteValue(weakNormSquared)) {
      resultCode = NONFINITE_PROJECTION;
    } else if (weakNormSquared > TOLERANCE_SQUARED &&
               recursiveNormSquared <= SOLVER_TOLERANCE_SQUARED) {
      resultCode = RESIDUAL_CHECK_FAILED;
    }
  }
  summary[summaryOffset + RESULT_CODE] = resultCode;
  summary[summaryOffset + RESULT_CONVERGED] =
    u32(resultCode == SUCCESS && weakNormSquared <= TOLERANCE_SQUARED);
  summary[summaryOffset + RESULT_SQUARED_NORM] =
    bitcast<u32>(select(getNaN(), weakNormSquared, resultCode == SUCCESS));
`,U=R+B+w,de=`
  let usable = summary[summaryOffset + RESULT_CODE] == SUCCESS;
  let gradientFirst = gradientCandidateOffset + 3u * index;
  let residualFirst = residualCandidateOffset + 3u * index;
  let gradientDestination = gradientOffset + 3u * index;
  let residualDestination = residualOffset + 3u * index;
  gradient[gradientDestination] = select(getNaN(), gradientCandidate[gradientFirst], usable);
  gradient[gradientDestination + 1u] = select(getNaN(), gradientCandidate[gradientFirst + 1u], usable);
  gradient[gradientDestination + 2u] = select(getNaN(), gradientCandidate[gradientFirst + 2u], usable);
  residual[residualDestination] = select(getNaN(), residualCandidate[residualFirst], usable);
  residual[residualDestination + 1u] = select(getNaN(), residualCandidate[residualFirst + 1u], usable);
  residual[residualDestination + 2u] = select(getNaN(), residualCandidate[residualFirst + 2u], usable);
`;function W(e,t,r,i,a){let{positions:o,triangles:s,faceVectors:c,output:l}=r,u=o.length,d=s.length,f=g(u,d),p=(r,i)=>n(e,`${t}-${r}`,`uint32`,i),m=(r,i)=>n(e,`${t}-${r}`,`float32`,i),h=r=>n(e,`${t}-${r}`,`float32x3`,d),_=(n,r)=>ee(e,{...r,id:`${t}-${n}`,operation:M}),b={rowOffsets:p(`row-offsets`,u+1),columnIndices:p(`column-indices`,f),values:m(`stiffness`,f)},w=m(`mass`,u),D={code:p(`mesh-code`,1),complete:p(`mesh-complete`,1),invalidCount:p(`mesh-invalid-count`,1)},O=[],k=y(e,O,`${t}-assembly`,{positions:o,triangles:s,output:{laplacian:b,mass:w,status:D}}),{labels:A,fixedPoint:j}=ne(e,O,{id:t,operation:M,laplacian:b,fixedPoint:{resourceSuffix:`component-fixed-point`,bindingName:`fixedPoint`},eligibility:{binding:T(`meshComplete`,D.complete),disableWhen:`meshComplete[meshCompleteOffset] == 0u`},accountWorkload:!0}),N=p(`evidence`,3),P=p(`input-code`,1),F=p(`solve-code`,1),I=p(`summary`,3),L=m(`right-hand-side`,u),B=m(`solution`,u),W=m(`grounded-values`,f),G=h(`gradient-candidate`),K=h(`residual-candidate`),q=m(`residual-adjoint`,u),J=m(`squared-residuals`,u),Y=m(`measured-residual-squared`,1),X=Math.fround(Math.min(a/(4*u),re)),Z=ie/Math.sqrt(u);O.push(te(e,{id:`${t}-clear-evidence`,operation:M,view:N,type:`u32`,value:`0u`}),v(e,{id:`${t}-input-adjoint`,vertexCount:u,faceElementCount:d*9,assembly:k,faceVectors:c,result:L}),_(`validate-right-hand-side`,{invocationCount:u,bindings:[T(`rightHandSide`,L),T(`labels`,A),T(`evidence`,N,`atomic`)],declarations:z+C+`const MAXIMUM_RIGHT_HAND_SIDE: f32 = ${E(Z)};\n`,body:ae}),_(`input-code`,{invocationCount:1,bindings:[T(`meshComplete`,D.complete),T(`fixedPoint`,j),T(`evidence`,N),T(`inputCode`,P,`read_write`)],declarations:R+z,body:`
  var resultCode = SUCCESS;
  if (meshComplete[meshCompleteOffset] == 0u) {
    resultCode = INCOMPLETE_MESH;
  } else if (fixedPoint[fixedPointOffset] == 0u) {
    resultCode = COMPONENT_LIMIT;
  } else if (evidence[evidenceOffset + INVALID_RIGHT_HAND_SIDE] != 0u) {
    resultCode = NONFINITE_RIGHT_HAND_SIDE;
  } else if (evidence[evidenceOffset + RIGHT_HAND_SIDE_OUT_OF_RANGE] != 0u) {
    resultCode = SOLVER_BREAKDOWN;
  }
  inputCode[inputCodeOffset] = resultCode;
`}),_(`ground-matrix`,{invocationCount:f,bindings:[T(`entryRows`,k.entryRows),T(`columns`,b.columnIndices),T(`stiffness`,b.values),T(`labels`,A),T(`inputCode`,P),T(`groundedValues`,W,`read_write`)],declarations:R+`const VERTEX_COUNT: u32 = ${u}u;`,body:V}),_(`initialize-solve`,{invocationCount:u,bindings:[T(`labels`,A),T(`mass`,w),T(`inputCode`,P),T(`rightHandSide`,L,`read_write`),T(`solution`,B,`read_write`)],declarations:R,body:oe}));let Q=new x({id:`${t}-pcg`,rowOffsets:b.rowOffsets,columnIndices:b.columnIndices,values:W,rhs:L,solution:B,columns:u,iterations:i,toleranceSquared:X,spmvStatistics:{maxNonZerosPerRow:257}});O.push(...Q.getCommandNodes(e));let{residualSquared:$,initialResidualSquared:fe,breakdown:pe}=Q.getResult();return O.push(_(`solve-code`,{invocationCount:1,bindings:[T(`inputCode`,P),T(`solverResidualSquared`,$.view),T(`initialResidualSquared`,fe.view),T(`breakdown`,pe.view),T(`solveCode`,F,`read_write`)],declarations:R+C,body:`
  var resultCode = inputCode[inputCodeOffset];
  let recursiveNorm = solverResidualSquared[solverResidualSquaredOffset];
  let startingNorm = initialResidualSquared[initialResidualSquaredOffset];
  if (resultCode == SUCCESS &&
      (breakdown[breakdownOffset] != 0u ||
       !isFiniteValue(recursiveNorm) || recursiveNorm < 0.0 ||
       !isFiniteValue(startingNorm) || startingNorm < 0.0)) {
    resultCode = SOLVER_BREAKDOWN;
  }
  solveCode[solveCodeOffset] = resultCode;
`}),_(`project-faces`,{invocationCount:d,bindings:[T(`triangles`,s),T(`geometry`,k.geometry),T(`vertexValues`,B),T(`faceVectors`,c),T(`solveCode`,F),T(`gradientCandidate`,G,`read_write`),T(`residualCandidate`,K,`read_write`),T(`evidence`,N,`atomic`)],declarations:se,body:ce}),v(e,{id:`${t}-residual-adjoint`,vertexCount:u,faceElementCount:d*9,assembly:k,faceVectors:K,result:q}),_(`square-weak-residual`,{invocationCount:u,bindings:[T(`residualAdjoint`,q),T(`solution`,B),T(`squaredResiduals`,J,`read_write`),T(`evidence`,N,`atomic`)],declarations:z+C,body:le}),...new S({id:`${t}-weak-residual-norm`,input:J,operation:`sum`,output:Y}).getCommandNodes(e),_(`classify`,{invocationCount:1,bindings:[T(`solveCode`,F),T(`evidence`,N),T(`measuredResidualSquared`,Y),T(`solverResidualSquared`,$.view),T(`summary`,I,`read_write`)],declarations:ue+`const TOLERANCE_SQUARED: f32 = ${E(a)};\nconst SOLVER_TOLERANCE_SQUARED: f32 = ${E(X)};\n`,body:H}),_(`publish-potential`,{invocationCount:u,bindings:[T(`solution`,B),T(`labels`,A),T(`summary`,I),T(`potential`,l.potential,`read_write`)],declarations:U,body:`
  let usable = summary[summaryOffset + RESULT_CODE] == SUCCESS;
  let value = select(solution[solutionOffset + index], 0.0, labels[labelsOffset + index] == index);
  potential[potentialOffset + index] = select(getNaN(), value, usable);
`}),_(`publish-faces`,{invocationCount:d,bindings:[T(`summary`,I),T(`gradientCandidate`,G),T(`residualCandidate`,K),T(`gradient`,l.gradient,`read_write`),T(`residual`,l.residual,`read_write`)],declarations:U,body:de}),_(`publish-status`,{invocationCount:1,bindings:[T(`summary`,I),T(`code`,l.status.code,`read_write`),T(`complete`,l.status.complete,`read_write`),T(`converged`,l.status.converged,`read_write`),T(`iterationLimitReached`,l.status.iterationLimitReached,`read_write`),T(`residualSquared`,l.residualSquared,`read_write`)],declarations:U,body:`
  let resultCode = summary[summaryOffset + RESULT_CODE];
  let reachedTolerance = summary[summaryOffset + RESULT_CONVERGED];
  code[codeOffset] = resultCode;
  complete[completeOffset] = reachedTolerance;
  converged[convergedOffset] = reachedTolerance;
  iterationLimitReached[iterationLimitReachedOffset] =
    u32(resultCode == COMPONENT_LIMIT || (resultCode == SUCCESS && reachedTolerance == 0u));
  residualSquared[residualSquaredOffset] = bitcast<f32>(summary[summaryOffset + RESULT_SQUARED_NORM]);
`})),O}var G=class{id;spatialContext;estimatedCommandNodeCount;props;maximumIterations;toleranceSquared;constructor(n){let a=r(n,[`id`,`spatialContext`,`positions`,`triangles`,`faceVectors`,`maximumIterations`,`toleranceSquared`,`output`]),s=a.id??`mesh-helmholtz-hodge`;this.id=s,this.spatialContext=t(s,a.spatialContext,{coordinateSpaces:[`planar`],metrics:[`native`]}),e(s,a.output&&typeof a.output==`object`,`output must be an object`);let p=r(a.output,[`potential`,`gradient`,`residual`,`residualSquared`,`status`]);e(s,p.status&&typeof p.status==`object`,`output.status must be an object`);let g=i(s,p.status,N);this.props=Object.freeze({...a,spatialContext:this.spatialContext,output:Object.freeze({...p,status:g})});let _={id:s,contributor:M};l(a.positions,[`float32x3`],_,`positions`),l(a.triangles,[`uint32x3`],_,`triangles`);let v=a.positions.length,y=a.triangles.length;c(s,`positions.length`,v,3,h),c(s,`triangles.length`,y,1,b);let x=(e,t,n,r)=>{l(t,[n],_,e),o(s,e,t,r)};x(`faceVectors`,a.faceVectors,`float32x3`,y),x(`output.potential`,p.potential,`float32`,v),x(`output.gradient`,p.gradient,`float32x3`,y),x(`output.residual`,p.residual,`float32x3`,y),x(`output.residualSquared`,p.residualSquared,`float32`,1);for(let e of N)x(`output.status.${e}`,g[e],`uint32`,1);this.maximumIterations=a.maximumIterations??64,c(s,`maximumIterations`,this.maximumIterations,1,128);let S=a.toleranceSquared??1e-12;f(s,`toleranceSquared`,S,P,F),this.toleranceSquared=Math.fround(S);let{inputs:C,outputs:w}=K(this.props);d(s,w,C),m(s,w,{separateDispatches:!0}),m(s,{"output.gradient":p.gradient,"output.residual":p.residual},{strictAlignedBindings:!0}),m(s,{"output.residualSquared":p.residualSquared,...Object.fromEntries(N.map(e=>[`output.status.${e}`,g[e]]))},{strictAlignedBindings:!0}),this.estimatedCommandNodeCount=I+96*this.maximumIterations,u(s,this.estimatedCommandNodeCount)}getCommandNodes(e){let{id:t,props:n}=this,{inputs:r,outputs:i}=K(n);p(e,t,{...r,...i});let{limits:o}=e.device;s(t,`storage bindings per mesh kernel`,8,o.maxStorageBuffersPerShaderStage),s(t,`mesh workgroup size`,256,Math.min(o.maxComputeWorkgroupSizeX,o.maxComputeInvocationsPerWorkgroup));let c=n.positions.length,l=n.triangles.length;return a(e.device,t,`mesh CSR and sort scratch`,4*g(c,l),`reduce positions.length or triangles.length`),a(e.device,t,`mesh face geometry and vector scratch`,32*l,`reduce triangles.length`),a(e.device,t,`mesh vertex scratch`,8*c,`reduce positions.length`),W(e,t,n,this.maximumIterations,this.toleranceSquared)}};function K(e){let{positions:t,triangles:n,faceVectors:r,output:i}=e;return{inputs:{positions:t,triangles:n,faceVectors:r},outputs:{"output.potential":i.potential,"output.gradient":i.gradient,"output.residual":i.residual,"output.residualSquared":i.residualSquared,"output.status.code":i.status.code,"output.status.complete":i.status.complete,"output.status.converged":i.status.converged,"output.status.iterationLimitReached":i.status.iterationLimitReached}}}var q=[[0,0],[4,0],[4,2],[0,2],[1,1]],J=[[0,1,4],[1,2,4],[3,2,4],[3,0,4]],Y=[[-1,0],[0,-1/3],[1,0],[0,1]],X=[2,-1];function Z(e,t,n,r,i,a){let o=e.allocate(t,`float32x4`,3*n.length),s=e.graph.createDataView(n.view.buffer,{format:`float32`,length:3*n.length});return j(e,{id:`${t}-display`,invocationCount:n.length,bindings:[{name:`fieldWords`,buffer:A(s),access:`read`},{name:`centers`,buffer:r,access:`read`},{name:`code`,buffer:i,access:`read`},{name:`segments`,buffer:o,access:`read_write`}],body:`
  let segmentWord = segmentsOffset + 3u * index;
  var shaft = vec4f(-2.0);
  var leftHead = shaft;
  var rightHead = shaft;
  if (code[codeOffset] == 0u) {
    let fieldWord = fieldWordsOffset + 3u * index;
    let delta = vec2f(fieldWords[fieldWord], fieldWords[fieldWord + 1u]) * ${a.toExponential(8)};
    let magnitude = length(delta);
    if (magnitude > 0.000001) {
      let center = centers[centersOffset + index];
      let tip = center + 0.5 * delta;
      let back = tip - 0.28 * delta;
      let wing = 0.17 * vec2f(-delta.y, delta.x);
      shaft = vec4f(center - 0.5 * delta, tip);
      leftHead = vec4f(back + wing, tip);
      rightHead = vec4f(back - wing, tip);
    }
  }
  segments[segmentWord] = shaft;
  segments[segmentWord + 1u] = leftHead;
  segments[segmentWord + 2u] = rightHead;`}),o}var Q=D({parameters:k,rebuildOn:[`maximumIterations`,`toleranceSquared`],caption:`Gradient at left and residual at right for a synthetic unequal-area triangle fan.`,createInputs({world:e}){return{scale:Math.min(.105*e.width,.21),panelCenters:[.25*e.width,.75*e.width],flow:[...X]}},build(e,t,{maximumIterations:n,toleranceSquared:r}){let i=q.length,a=J.length,o=e.upload(`mesh-positions`,`float32x3`,new Float32Array(q.flatMap(([e,t])=>[e,t,0]))),s=e.upload(`mesh-triangles`,`uint32x3`,new Uint32Array(J.flat())),c=e.allocate(`face-vectors`,`float32x3`,a),l=e.allocate(`gradient`,`float32x3`,a),u=e.allocate(`residual`,`float32x3`,a),d=e.allocate(`residual-squared`,`float32`,1),f={code:e.allocate(`code`,`uint32`,1),complete:e.allocate(`complete`,`uint32`,1),converged:e.allocate(`converged`,`uint32`,1),iterationLimitReached:e.allocate(`iteration-limit-reached`,`uint32`,1)};return e.graph.add(new G({positions:o.view,triangles:s.view,faceVectors:c.view,maximumIterations:n,toleranceSquared:Number(O[r]),output:{potential:e.allocate(`potential`,`float32`,i).view,gradient:l.view,residual:u.view,residualSquared:d.view,status:{code:f.code.view,complete:f.complete.view,converged:f.converged.view,iterationLimitReached:f.iterationLimitReached.view}}})),{outputs:{triangles:s,panels:[[`gradient`,l],[`residual`,u]].map(([n,r],i)=>{let a=q.map(([e,n])=>[t.panelCenters[i]+(e-2)*t.scale,.47+(n-1)*t.scale]),o=J.flatMap(e=>[e.reduce((e,t)=>e+a[t][0],0)/3,e.reduce((e,t)=>e+a[t][1],0)/3]);return{positions:e.upload(`${n}-panel`,`float32x2`,new Float32Array(a.flat())),arrows:Z(e,`${n}-arrows`,r,e.upload(`${n}-centers`,`float32x2`,new Float32Array(o)),f.code,.43*t.scale)}}),status:f,residualSquared:d},update(){c.write(new Float32Array(Y.flatMap(([e,n])=>[e+t.flow[0],n+t.flow[1],0])))}}},interaction:{kind:`aim`,hint:`steer the flow`,rest:[.5,.5],resolve(e,{inputs:t,outputs:n,peek:r,world:i}){let a=X[0]+4*(e.unitX-.5),o=X[1]+4*(.5-e.unitY),s=a!==t.flow[0]||o!==t.flow[1];t.flow=[a,o];let c=r(n.status.code)?.[0],l=r(n.status.iterationLimitReached)?.[0],u=r(n.residualSquared)?.[0],d=i.width/2,f=`Flow ${a.toFixed(1)}, ${o.toFixed(1)}`,p=u!==void 0&&Number.isFinite(u)?` · weak residual² ${u.toExponential(1)}`:``,m=c!==void 0&&c!==L.SUCCESS?`Projection failed (${c})`:`${f}${l?` · budget`:``}${p}`;return{rerun:s,glyphs:[{shape:`arrow`,from:[d,.83],to:[d+a*.35*t.scale,.83+o*.35*t.scale]}],readout:m}}},draw:({outputs:e})=>[...e.panels.map(t=>({layer:`triangles`,context:!0,positions:t.positions,triangles:e.triangles,count:J.length})),{layer:`lines`,segments:e.panels[0].arrows,color:[.051,.616,.573,1]},{layer:`lines`,segments:e.panels[1].arrows,color:[.82,.475,.161,1]}]});export{Q as default};