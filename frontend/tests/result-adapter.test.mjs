import assert from "node:assert/strict";
import test from "node:test";
import { adaptResult, evidenceLinks, SCHEMAS, schemaLabels } from "../src/resultAdapter.ts";

const field = (key, rest={}) => ({key,value_original:"合成测试值",processing_status:"resolved",value_status:"present",review_required:false,...rest});
const flat = view => view.policies.flatMap(p => p.groups.flatMap(g => g.fields));

test("six material field dictionaries use the backend's canonical names, order and groups", () => {
  const counts = {business_license:9,vehicle_certificate:35,vehicle_invoice:34,registration_certificate:10,commercial_insurance:46,compulsory_insurance:56};
  for (const [kind,count] of Object.entries(counts)) {
    const schema=SCHEMAS[kind];
    assert.equal(schema.fields.length,count);
    const fields=schema.fields.map(d=>field(d.key));
    const payload=kind==="compulsory_insurance" ? {policies:[{field_groups:schema.groups.map(g=>({...g,fields:fields.filter(f=>schema.fields.find(d=>d.key===f.key).group_id===g.group_id)}))}]} : {[kind==="commercial_insurance"?"standard_fields":"fixed_fields"]:fields};
    const view=adaptResult(kind,payload);
    assert.equal(view.count,count);
    const displayOrder=schema.groups?.length ? schema.groups.flatMap(g=>schema.fields.filter(d=>d.group_id===g.group_id)) : schema.fields;
    assert.deepEqual(flat(view).map(f=>f.label),displayOrder.map(d=>d.label));
    assert.equal(view.reviewCount,0);
    assert.deepEqual(schemaLabels(kind,schema.fields.map(d=>d.key)),schema.fields.map(d=>d.label));
  }
});

test("unprocessed, blank, absent, dash, unreadable and conflict remain distinct", () => {
  const states=[null,"blank","not_present","dash","unreadable","conflict"];
  const view=adaptResult("business_license",{fixed_fields:states.map((status,i)=>field(SCHEMAS.business_license.fields[i].key,
    {value_status:status,value_original:"",processing_status:status===null?"not_extracted":status==="conflict"?"needs_review":"resolved"}))});
  assert.deepEqual(flat(view).map(f=>f.valueStatus),states.map(s=>s??""));
  assert.equal(flat(view)[0].processing,"not_extracted");
  assert.equal(flat(view).find(f=>f.valueStatus==="conflict").review,true);
  assert.equal(flat(view).find(f=>f.valueStatus==="not_present").review,false);
});

test("multiple compulsory policies never overwrite identical field keys", () => {
  const payload={policies:["A","B"].map(value=>({field_groups:[{group_id:"policy",label:"保单信息",fields:[field("policy_number",{value_original:value}),field("vin",{value_original:value+"-VIN"})]}],assessments:{processing:{status:"incomplete"}}}))};
  const view=adaptResult("compulsory_insurance",payload);
  assert.equal(view.policies.length,2);assert.equal(view.count,4);
  assert.notEqual(flat(view)[0].id,flat(view)[2].id);
  assert.deepEqual(flat(view).filter(f=>f.key==="vin").map(f=>f.value),["A-VIN","B-VIN"]);
  assert.equal(view.policies[1].assessments.processing.status,"incomplete");
});

test("commercial results preserve false seal observations and don't invent all dictionary fields", () => {
  const view=adaptResult("commercial_insurance",{standard_fields:[field("has_insurer_seal",{value_original:"",value:false})],insurance_items:[{name:"动态险种"}]});
  // The actual commercial contract uses empty original text plus boolean value.
  assert.equal(flat(view)[0].value,"否");
  const bool=adaptResult("commercial_insurance",{standard_fields:[{key:"has_insurer_seal",value:false,processing_status:"resolved"}]});
  assert.equal(flat(bool)[0].value,"否");assert.equal(bool.count,1);assert.equal(bool.expectedCount,46);
  assert.equal(view.payload.insurance_items[0].name,"动态险种");
});

test("composite children and conflicting source candidates survive adaptation", () => {
  const payload={fixed_fields:[field("overall_dimensions",{components:[field("length",{label:"长",value_original:"100"}),field("width",{label:"宽",value_original:"200"})]}),
    field("vin",{value_original:"",value_status:"conflict",processing_status:"needs_review",source_field_ids:["a","b"]})],
    fields:[{field_id:"a",value_original:"VIN-A"},{field_id:"b",value_original:"VIN-B"}]};
  const view=adaptResult("vehicle_certificate",payload);
  assert.deepEqual(flat(view).find(f=>f.key==="overall_dimensions").components.map(c=>c.label),["长","宽"]);
  assert.deepEqual(flat(view).find(f=>f.key==="vin").candidates.map(c=>c.value_original),["VIN-A","VIN-B"]);
});

test("evidence uses native registry, Python Unicode offsets, and valid tool evidence routes", () => {
  const payload={evidence:[{evidence_id:"native_123",source_run_id:"e0007",asset_id:"page003",text:"😀名称甲",page_number:3}]};
  const [link]=evidenceLinks([{evidence_id:"native_123",role:"value",text_span:{start:3,end:4}}],payload,["e0007"]);
  assert.equal(link.quote,"甲");assert.equal(link.runId,"e0007");assert.equal(link.assetId,"page003");
  assert.equal(evidenceLinks([{evidence_id:"native_unavailable"}],{},["e0001"])[0].runId,"");
});

test("legacy English keys gain canonical Chinese names without fabricated business results", () => {
  const view=adaptResult("registration_certificate",undefined,{vin:{value:"VIN",status:"needs_review",reason:"待复核",evidence_ids:["e0001"]}},["e0001"]);
  assert.equal(view.hasBusiness,false);assert.equal(flat(view)[0].label,"车辆识别代号/车架号");
  assert.equal(flat(view)[0].processing,"needs_review");assert.equal(flat(view)[0].evidence[0].runId,"e0001");
});

test("zero returned compulsory policies does not fabricate an empty policy", () => {
  const view=adaptResult("compulsory_insurance",{policies:[],assessments:{processing:{status:"incomplete"}}});
  assert.equal(view.count,0);assert.deepEqual(view.policies,[]);
});

test("commercial conflicting observations retain both source values and file provenance", () => {
  const view=adaptResult("commercial_insurance",{standard_fields:[field("vin",{value_status:"conflict",processing_status:"needs_review",value_original:"",source_observation_ids:["a","b"]})],
    observations:[{observation_id:"a",value_original:"VIN-A",source_file:"a.jpg"},{observation_id:"b",value_original:"VIN-B",source_file:"b.jpg"}]});
  const [vin]=flat(view);
  assert.equal(vin.value,"");assert.equal(vin.candidates.length,2);
  assert.deepEqual(vin.candidates.map(c=>c.source_file),["a.jpg","b.jpg"]);
});
