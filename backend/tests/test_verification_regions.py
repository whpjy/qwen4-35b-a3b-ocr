from harness_ocr.verification_regions import context_window,priority,risk


def target(key='arbitrary',**extra):
    return {'id':key,'key':key,'label':'设备编码','aliases':[],'asset_id':'page001',
        'initial_value':'AB12S345','candidates':{},**extra}


def test_context_window_uses_label_and_neighbours_not_a_paragraph_mention():
    source={'tokens':[{'text':'请参照设备编码办理','bbox':[0,5,150,20]},
        {'text':'设备编码/SERIAL','bbox':[10,60,150,80]},
        {'text':'AB12S345','bbox':[160,60,250,80]},
        {'text':'上一个角色','bbox':[10,30,120,50]},
        {'text':'下一个角色','bbox':[10,90,120,110]},
        {'text':'远处文字','bbox':[10,180,120,200]}]}
    p=context_window(target(),source,600,400)
    assert p['anchor_text']=='设备编码/SERIAL'
    assert p['bbox'][1]<30 and 110<p['bbox'][3]<180
    assert p['bbox'][0]==0 and p['bbox'][2]==600


def test_repeated_labels_require_a_unique_proven_coordinate_anchor():
    source={'tokens':[{'text':'设备编码','bbox':[10,20,120,40]},
                      {'text':'设备编码','bbox':[10,100,120,120]}]}
    assert context_window(target(),source,600,400) is None
    t=target(candidates={'pp_ocr':{'value':'AB12S345','fragments':[{'role':'label','bbox':[10,100,120,120]}]}})
    assert context_window(t,source,600,400)['anchor_bbox']==[10,100,120,120]


def test_risk_prioritizes_invalid_identifiers_and_arbitrary_role_conflicts():
    invalid=target('vin',initial_value='LNKFCA4GXSWS535404')
    duplicate=target('new_owner',initial_value='张甲',stage1_support={'pp_ocr':False,'hunyuan_ocr':False})
    peer=target('new_operator',initial_value='张甲')
    ordinary=target('new_telephone')
    tasks=[ordinary,duplicate,peer,invalid]
    assert risk(invalid,tasks)['reasons']==['invalid_format']
    assert 'role_value_collision' in risk(duplicate,tasks)['reasons']
    assert priority(invalid,tasks)<priority(duplicate,tasks)<priority(ordinary,tasks)
    supported={**duplicate,'stage1_support':{'pp_ocr':True}}
    assert 'role_value_collision' not in risk(supported,[supported,peer])['reasons']


def test_equal_value_on_another_page_is_not_a_role_collision():
    t=target('alpha',initial_value='张甲');peer=target('beta',initial_value='张甲',asset_id='page002')
    assert not risk(t,[t,peer])['reasons']
