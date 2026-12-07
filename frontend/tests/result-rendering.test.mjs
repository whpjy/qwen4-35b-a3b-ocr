import assert from "node:assert/strict";
import test from "node:test";
import { registerHooks } from "node:module";
import { existsSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import ts from "typescript";
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { adaptResult } from "../src/resultAdapter.ts";

// Render the actual production components with only JSX/CSS compilation hooks.
registerHooks({
  resolve(specifier,context,next) {
    if (specifier.startsWith(".") && !/\.[a-z]+$/i.test(specifier)) {
      for (const suffix of [".tsx",".ts"]) {
        const url=new URL(specifier+suffix,context.parentURL);
        if (existsSync(fileURLToPath(url))) return {url:url.href,shortCircuit:true};
      }
    }
    return next(specifier,context);
  },
  load(url,context,next) {
    if (url.endsWith(".module.css")) return {format:"module",source:"export default new Proxy({}, {get:(_,key)=>String(key)});",shortCircuit:true};
    if (url.endsWith(".tsx")) return {format:"module",source:ts.transpileModule(readFileSync(fileURLToPath(url),"utf8"),
      {compilerOptions:{module:ts.ModuleKind.ESNext,jsx:ts.JsxEmit.ReactJSX,target:ts.ScriptTarget.ES2022}}).outputText,shortCircuit:true};
    return next(url,context);
  }
});
const {default:BusinessResult,Registration,Commercial,SchemaCatalog}=await import("../src/BusinessResult.tsx");
const {CommercialFields}=await import("../src/CommercialFields.tsx");
const {commercialSections}=await import("../src/commercialResult.ts");
const {commercialPageScope}=await import("../src/commercialPageScope.ts");
const context=(kind,payload)=>({kind,payload,availableEvidence:[],onEvidence(){},onAsset(){}});
const render=(Component,props)=>renderToStaticMarkup(React.createElement(Component,props));

test('commercial page shows all values without categories, review badges or evidence controls',()=>{
  const sections=commercialSections({standard_fields:[
    {key:'license_plate',value_original:'云A0123B',processing_status:'resolved',value_status:'present'},
    {key:'vin',value_original:'LTEST0123456789012',processing_status:'needs_review',value_status:'conflict'},
    {key:'has_insurer_seal',value:false,value_original:'',processing_status:'resolved',value_status:'present'},
  ],insurance_items:[{name:'合成附加险',attributes:[{label_original:'新增责任额度',value_original:'12345.67',processing_status:'needs_review'}]}],
  extra_fields:[{label_original:'其他场景字段',value_original:'保留原文',processing_status:'resolved'}],
  special_agreements:{fragments:[{title:'约定原文',text:'第一行\n<script>这是原文</script>'}]}});
  const html=render(CommercialFields,{sections,search:''});
  assert.match(html,/号牌号码/);assert.match(html,/云A0123B/);assert.match(html,/>否</);
  assert.match(html,/合成附加险/);assert.match(html,/新增责任额度/);assert.match(html,/12345.67/);
  assert.match(html,/其他场景字段/);assert.match(html,/第一行/);assert.match(html,/&lt;script&gt;/);
  assert.doesNotMatch(html,/<script>/);assert.doesNotMatch(html,/工具调用|tokens|three_model_/);
  assert.match(html,/LTEST0123456789012/);
  assert.doesNotMatch(html,/已提取|待复核|依据|reviewField|warningTag|fieldStatus|<h3|<summary/);
  const search=render(CommercialFields,{sections,search:'12345.67'});
  assert.match(search,/新增责任额度/);assert.doesNotMatch(search,/号牌号码/);
});

test('missing commercial sections never imply no insurance or no agreements',()=>{
  const html=render(CommercialFields,{sections:commercialSections({}).filter(s=>s.id==='items'),search:''});
  assert.match(html,/未返回字段/);assert.doesNotMatch(html,/未投保|没有特别约定/);
});

function mixedCommercialFixture() {
  const observation=(key,value,page,id)=>({key,value_original:value,value_status:'present',processing_status:'resolved',image_index:page,observation_id:id,evidence_refs:[{evidence_id:id}]});
  const observations=[observation('policy_number','POLICY-A',1,'a1'),observation('policy_number','POLICY-B',2,'b1'),
    observation('insured_name','张甲',1,'a2'),observation('insured_name','李乙',2,'b2'),
    observation('insured_identity_number','111111111111111111',1,'a3'),observation('insured_identity_number','222222222222222222',2,'b3')];
  return {document:{pages:[{image_index:1},{image_index:2}]},assessments:{policy_identity_status:'mismatch'},
    observations,evidence:observations.map(o=>({evidence_id:o.observation_id,page_number:o.image_index})),
    standard_fields:[{key:'policy_number',value_status:'conflict',value_original:'',source_observation_ids:['a1','b1']},
      {key:'insured_name',value_status:'conflict',value_original:'',source_observation_ids:['a2','b2']},
      {key:'insured_identity_number',value_original:'222222222222222222',value_status:'present',evidence_refs:[{evidence_id:'b3'}]},
      {key:'has_insurer_seal',value:true,value_status:'present'}],
    insurance_items:[{image_index:1,name:'甲页险种',attributes:[{label_original:'保额',value_original:'123.45'}]},
      {image_index:2,name:'乙页险种',attributes:[{label_original:'保额',value_original:'678.90'}]}],
    extra_fields:[{image_index:1,label_original:'附加字段',value_original:'仅甲页'}],
    special_agreements:{text:'不能跨页显示的合并文本',fragments:[{image_index:1,title:'特别约定',text:'甲页约定'},{image_index:2,title:'特别约定',text:'乙页约定'}]},
    seal_information:{observations:[{image_index:1,present:false,text:''},{image_index:2,present:true,text:'乙页印章'}]}};
}

test('mixed policies follow selected image without borrowing another page field or seal',()=>{
  const payload=mixedCommercialFixture(),before=JSON.stringify(payload);
  for (const page of [1,2]) {
    const view=commercialPageScope(payload,page);
    assert.equal(view.scoped,true);
    const html=render(CommercialFields,{sections:commercialSections(view.payload),search:''});
    assert.match(html,page===1?/POLICY-A/:/POLICY-B/);
    assert.match(html,page===1?/张甲/:/李乙/);
    assert.match(html,page===1?/111111111111111111/:/222222222222222222/);
    assert.doesNotMatch(html,page===1?/POLICY-B|李乙|222222222222222222|乙页险种|乙页约定|乙页印章/:/POLICY-A|张甲|111111111111111111|甲页险种|甲页约定|仅甲页/);
    assert.match(html,page===1?/>否</:/>是</);
    assert.doesNotMatch(html,/存在冲突|不能跨页显示的合并文本|待复核/);
  }
  assert.equal(JSON.stringify(payload),before,'page display must not rewrite committed results');
});

test('same-policy continuation stays combined and an unmapped mixed page borrows no values',()=>{
  const payload=mixedCommercialFixture();
  payload.assessments.policy_identity_status='single_number_observed';
  payload.observations.find(o=>o.observation_id==='b1').value_original='POLICY-A';
  assert.equal(commercialPageScope(payload,2).scoped,false);
  payload.assessments.policy_identity_status='mismatch';
  const empty=commercialPageScope(payload,3);
  const html=render(CommercialFields,{sections:commercialSections(empty.payload),search:''});
  assert.doesNotMatch(html,/POLICY-A|张甲|李乙|123.45|678.90/);
});

test('same-page conflicts display all literal candidates and search can find either',()=>{
  const sections=commercialSections({standard_fields:[{key:'license_plate',value_status:'conflict',value_original:'',
    candidates:[{value_original:'云A12345'},{value_original:'云A1234S'}]}]});
  const html=render(CommercialFields,{sections,search:'云A1234S'});
  assert.match(html,/云A12345/);assert.match(html,/云A1234S/);assert.doesNotMatch(html,/存在冲突/);
});

test("real result component renders Chinese fields with distinct states and safe long text",()=>{
  const view=adaptResult("business_license",{fixed_fields:[{key:"company_name",processing_status:"needs_review",value_status:"conflict",value_original:""},
    {key:"business_scope",processing_status:"resolved",value_status:"present",value_original:"第一行\n<script>合成测试</script>"}]});
  const html=render(BusinessResult,{view,availableEvidence:[],onEvidence(){},onAsset(){}});
  assert.match(html,/名称/);assert.match(html,/存在冲突/);assert.match(html,/需要复核/);assert.match(html,/经营范围/);
  assert.match(html,/&lt;script&gt;/);assert.doesNotMatch(html,/<script>/);
});

test("registration records, page states, same-book check and negatives have separate views",()=>{
  const payload={registration_records:[{record_id:"1",original_name:"转移登记",raw_text:"合成原文",needs_review:true,actual_page_number:3}],
    registration_pages:[{actual_page_number:2,status:"missing"},{actual_page_number:4,status:"blank"}],
    same_book_check:{status:"mismatch",merged_as_same_certificate:false},negative_information_status:"inconclusive",negative_information:[]};
  const ctx=context("registration_certificate",payload);
  assert.match(render(Registration,{section:"records",payload,context:ctx}),/转移登记/);
  const pages=render(Registration,{section:"pages",payload,context:ctx});
  assert.match(pages,/缺页/);assert.match(pages,/票面空白/);
  const same=render(Registration,{section:"sameBook",payload,context:ctx});
  assert.match(same,/不匹配/);assert.match(same,/是否合并为同本证书/);assert.match(same,/>否</);
  const negative=render(Registration,{section:"negative",payload,context:ctx});
  assert.match(negative,/尚不能确定/);assert.doesNotMatch(negative,/已确认无负面/);
});

test("commercial dynamic attributes, extra fields and complete agreement text are rendered",()=>{
  const payload={insurance_items:[{name:"合成附加险",category:"additional",attributes:[{label_original:"绝对免赔率",value_original:"10%"},{label_original:"保额",value_original:"123456"}]}],
    extra_fields:[{label_original:"自定义业务字段",value_original:"附加原文"}],
    special_agreements:{present:true,attachment_status:"incomplete",fragments:[{title:"特别约定附件",kind:"attachment",text:"首行\n末行完整保留",attachment_reference:"附件一"}]},seal_information:{present:false,status:"not_found_in_supplied_pages"}};
  const ctx=context("commercial_insurance",payload);
  const items=render(Commercial,{section:"items",payload,context:ctx});assert.match(items,/合成附加险/);assert.match(items,/绝对免赔率/);assert.match(items,/123456/);
  assert.match(render(Commercial,{section:"extra",payload,context:ctx}),/自定义业务字段/);
  const agreements=render(Commercial,{section:"agreements",payload,context:ctx});assert.match(agreements,/末行完整保留/);assert.match(agreements,/附件一/);assert.match(agreements,/>否</);
});

test("pre-run schema catalog is labeled as a dictionary, with Chinese component names",()=>{
  const html=render(SchemaCatalog,{kind:"vehicle_certificate"});assert.match(html,/标准字典 35 项/);assert.match(html,/外廓尺寸/);assert.match(html,/长/);
});

const {default:VerificationOverview}=await import('../src/VerificationOverview.tsx');
test('verification overview displays degraded output, actual stage time and escaped errors',()=>{
  const html=render(VerificationOverview,{pages:2,onErrors(){},report:{output_status:'partial',elapsed_seconds:31.25,
    source_fallback:{mode:'pp_ocr_and_qwen'},verification_counts:{verified:12,needs_review:3},
    stages:[{stage:1,elapsed_seconds:20.25}],errors:[{stage:'recognize_image',arguments:{model:'hunyuan_ocr',asset_id:'page001'},error:'<script>timeout</script>'}]}});
  assert.match(html,/PP-OCR＋Qwen 降级兜底/);assert.match(html,/31.3/);assert.match(html,/20.3s/);
  assert.match(html,/待复核/);assert.match(html,/一致性通过不等于人工准确率/);
  assert.ok(!html.includes('<script>'));assert.match(html,/&lt;script&gt;/);
});
test('completed overview preserves zero exceptions and does not invent phase durations',()=>{
  const html=render(VerificationOverview,{pages:1,onErrors(){},report:{output_status:'complete',stages:[],verification_counts:{verified:1,needs_review:0}}});
  assert.match(html,/识别已完成/);assert.match(html,/待开始/);assert.ok(!html.includes('NaN'));
  assert.ok(!html.includes('查看 0 条异常记录'));
});
