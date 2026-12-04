import{r as e}from"./analysis-validation-error-CvcPbFHS.js";import{_ as t,w as n}from"./gpu-contributor-utils-OuVhDNj4.js";import{n as r,r as i}from"./construction-snapshot-DoJVhTks.js";import{a,i as o}from"./graph-chunk-dispatch-DLy3DHz3.js";import{t as s}from"./agreement-view-validation-DX9CBDqW.js";import{d as c,s as l,u}from"./wgsl-kernel-nodes-fscJqtt3.js";import{r as d,u as f}from"./wgsl-common-BKrfDSni.js";import{n as p}from"./define-run-CmSjKmXo.js";import{a as m}from"./pointer-overlay-BrluZLp7.js";import{yp as h}from"./entry-preview-BpX85BBF.js";var g=`binary-extent-agreement`,_=2**56;function v({positiveClassIndex:e}){return t(g,`positiveClassIndex`,e,0,1),Uint32Array.of(e)}function y(e,t,n,r,i,a){return l(e,{id:`${t}-publish`,operation:`binary-extent-agreement`,invocationCount:1,bindings:[c(`uint32Parameters`,n),c(`confusionMatrix`,r),c(`sourceComplete`,i),c(`metrics`,a.metrics,`read_write`),c(`complete`,a.status.complete,`read_write`)],declarations:`
${d}
${f}
const MAXIMUM_CELL_MASS: f32 = ${u(_)};

fn isValidCellMass(cellMass: f32) -> bool {
  return isFiniteBits(cellMass) && cellMass >= 0.0 && cellMass <= MAXIMUM_CELL_MASS;
}
`,body:`
  var criticalSuccessIndex = getNaN();
  var frequencyBias = getNaN();
  var certified = false;
  let positiveClassIndex = uint32Parameters[uint32ParametersOffset];
  if (positiveClassIndex <= 1u && sourceComplete[sourceCompleteOffset] == 1u) {
    let negativeClassIndex = 1u - positiveClassIndex;
    let hit = confusionMatrix[confusionMatrixOffset + 3u * positiveClassIndex];
    let miss = confusionMatrix[confusionMatrixOffset + 2u * positiveClassIndex + negativeClassIndex];
    let falseAlarm = confusionMatrix[confusionMatrixOffset + 2u * negativeClassIndex + positiveClassIndex];
    let correctRejection = confusionMatrix[confusionMatrixOffset + 3u * negativeClassIndex];
    certified = isValidCellMass(hit) && isValidCellMass(miss) &&
      isValidCellMass(falseAlarm) && isValidCellMass(correctRejection);
    if (certified) {
      let observed = hit + miss;
      let unionMass = observed + falseAlarm;
      if (unionMass > 0.0) {
        criticalSuccessIndex = hit / unionMass;
      }
      if (observed > 0.0) {
        let ratio = (hit + falseAlarm) / observed;
        if (isFiniteBits(ratio)) {
          frequencyBias = ratio;
        }
      }
    }
  }
  metrics[metricsOffset] = criticalSuccessIndex;
  metrics[metricsOffset + 1u] = frequencyBias;
  complete[completeOffset] = u32(certified);
`})}var b=class{id;output;uint32Parameters;confusionMatrix;sourceComplete;constructor(t){let{id:a=g,uint32Parameters:c,agreement:l,output:u}=r(t,[`id`,`uint32Parameters`,`agreement`,`output`]);this.id=a,s(a,`uint32Parameters`,c,`uint32`,1),this.uint32Parameters=c,e(a,!!l,`agreement must supply the binary confusion table`);let{confusionMatrix:d,status:f}=r(l,[`confusionMatrix`,`status`]);e(a,!!f,`agreement.status must supply the completeness certificate`);let{complete:p}=r(f,[`complete`]);s(a,`agreement.confusionMatrix`,d,`float32`,4),s(a,`agreement.status.complete`,p,`uint32`,1),this.confusionMatrix=d,this.sourceComplete=p,e(a,!!u,`output must supply the caller-owned result views`);let{metrics:m,status:h}=r(u,[`metrics`,`status`]);e(a,!!h,`output.status must supply the caller-owned status view`);let _=i(a,h,[`complete`]);s(a,`output.metrics`,m,`float32x2`,1),s(a,`output.status.complete`,_.complete,`uint32`,1),this.output=Object.freeze({metrics:m,status:_});let v={"output.metrics":m,"output.status.complete":_.complete};o(a,v,{strictAlignedBindings:!0}),n(a,v,{confusionMatrix:d,sourceComplete:p,uint32Parameters:c})}getCommandNodes(e){let{id:t,uint32Parameters:n,confusionMatrix:r,sourceComplete:i,output:o}=this;return a(e,t,{uint32Parameters:n,"agreement.confusionMatrix":r,"agreement.status.complete":i,"output.metrics":o.metrics,"output.status.complete":o.status.complete}),[y(e,t,n,r,i,o)]}},x=p({parameters:h,caption:`Switch the event class or change the 0→1 cell in a synthetic weighted confusion table.`,createInputs:()=>null,build(e){let t=e.allocate(`confusion-mass`,`float32`,4),n=e.upload(`confusion-complete`,`uint32`,Uint32Array.of(1)),r=e.allocate(`event-class`,`uint32`,1),i=e.allocate(`extent-scores`,`float32x2`,1),a=e.allocate(`extent-complete`,`uint32`,1);return e.graph.add(new b({uint32Parameters:r.view,agreement:{confusionMatrix:t.view,status:{complete:n.view}},output:{metrics:i.view,status:{complete:a.view}}})),{outputs:{confusion:t,metrics:i,complete:a},update({positiveClassIndex:e,confusionMatrix:n}){r.write(v({positiveClassIndex:e})),t.write(Float32Array.of(2,n,1,7))}}},async afterRun({outputs:e,read:t,upload:n}){let[r,i]=await Promise.all([t(e.metrics),t(e.complete)]);if(new Uint32Array(i.buffer,i.byteOffset,1)[0]===1)return n(`display-extent-scores`,`float32`,new Float32Array(r.buffer,r.byteOffset,2))},interaction:m(h,{kind:`pad`,hint:`set class and mass`,x:`positiveClassIndex`,y:`confusionMatrix`,decorate:({positiveClassIndex:e,confusionMatrix:t},n)=>({glyphs:[{shape:`crosshair`,at:[n.x,n.y]}],readout:`Event ${e} · 0→1 mass ${t}`})}),draw:({outputs:e,extra:t})=>[{layer:`chart`,kind:`bars`,context:!0,values:e.confusion,range:[0,8],rectangle:[.08,.23,.54,.76]},{layer:`text`,context:!0,labels:[{text:`Cell mass`,at:[.31,.16],space:`canvas`},...[`0→0`,`0→1`,`1→0`,`1→1`].map((e,t)=>({text:e,at:[.1375+t*.115,.81],space:`canvas`}))]},...t?[{layer:`chart`,kind:`bars`,values:t,range:[0,2],rectangle:[.62,.23,.92,.76]},{layer:`text`,labels:[{text:`Scores`,at:[.77,.16],space:`canvas`},{text:`CSI`,at:[.695,.81],space:`canvas`},{text:`Bias`,at:[.845,.81],space:`canvas`}]}]:[]]});export{x as default};