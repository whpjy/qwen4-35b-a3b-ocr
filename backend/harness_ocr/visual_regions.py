"""Bounded region geometry and original-color evidence; no document templates."""
import math
import re
import unicodedata
import numpy as np
from PIL import Image


def compact(value):
    return ''.join(unicodedata.normalize('NFKC',str(value)).split()).upper()


def box_from_1000(value,width,height):
    if not isinstance(value,list) or len(value)!=4:return None
    if not all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1000 for v in value):return None
    a,b,c,d=value
    if c<=a or d<=b:return None
    box=[round(a*width/1000),round(b*height/1000),round(c*width/1000),round(d*height/1000)]
    return box if box[2]-box[0]>=8 and box[3]-box[1]>=8 else None


def color_evidence(path,box):
    with Image.open(path) as source:
        image=source.convert('RGB').crop(tuple(box))
        image.thumbnail((1200,1200))
        rgb=np.asarray(image,dtype=np.float32)
    red=(rgb[:,:,0]>95)&(rgb[:,:,0]>rgb[:,:,1]*1.32)&(rgb[:,:,0]>rgb[:,:,2]*1.25)
    dark=np.min(rgb,axis=2)<155
    ys,xs=np.where(red)
    return {'red_pixels':int(red.sum()),'pixels':int(red.size),'red_fraction':float(red.mean()),
        'dark_fraction':float(dark.mean()),'red_extent_fraction':float(
            (xs.max()-xs.min()+1)*(ys.max()-ys.min()+1)/red.size) if len(xs) else 0,
        'original_color':True}


def red_candidates(path,limit=3):
    """Propose regions only. Red components alone never establish a stamp."""
    import cv2
    with Image.open(path) as src:
        image=src.convert('RGB');width,height=image.size;image.thumbnail((1200,1800));rgb=np.asarray(image)
    r,g,b=[rgb[:,:,i].astype(np.float32) for i in range(3)]
    mask=((r>95)&(r>g*1.32)&(r>b*1.25)).astype('uint8')*255
    k=max(3,round(min(rgb.shape[:2])*.015));kernel=np.ones((k,k),'uint8')
    merged=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)
    count,_,stats,_=cv2.connectedComponentsWithStats(merged)
    candidates=[]
    for x,y,w,h,area in stats[1:count]:
        fraction=w*h/(rgb.shape[0]*rgb.shape[1])
        if w<25 or h<20 or not .0005<=fraction<=.3 or not .3<=w/h<=7:continue
        pad=max(6,round(min(w,h)*.15))
        box=[max(0,round((x-pad)*width/rgb.shape[1])),max(0,round((y-pad)*height/rgb.shape[0])),
             min(width,round((x+w+pad)*width/rgb.shape[1])),min(height,round((y+h+pad)*height/rgb.shape[0]))]
        candidates.append((int(area),box))
    return [b for _,b in sorted(candidates,reverse=True)[:limit]]


def confirmed_color(reading,evidence):
    """Semantic stamp identity AND physical color evidence must agree."""
    if reading.get('kind')!='stamp' or reading.get('belongs_to_issuer') is not True:return None
    if reading.get('color')=='red' and evidence['red_pixels']>=20 and evidence['red_fraction']>=.002 and evidence['red_extent_fraction']>=.03:
        return True
    if reading.get('color')=='other' and evidence['red_fraction']<.0005 and evidence['dark_fraction']>=.002:
        return False
    return None


def maximal_literal_reads(readings):
    """Consolidate whole readings only within an explicit common entity.

    Do not fix characters, remove purpose/serials, or merge conflicting names.
    Raw observations and their evidence stay in the result.
    """
    selected=[]
    for row in readings:
        text=row.get('text','').strip()
        if not text:continue
        issuer=row.get('issuer','').strip()
        # A claimed entity must actually be visible in its reading.
        group=compact(issuer) if issuer and compact(issuer) in compact(text) else 'region:'+str(row.get('asset_id'))
        def compatible_read(r):
            return r['_group']==group and all(not r.get(k) or not row.get(k) or compact(r[k])==compact(row[k])
                                             for k in ['purpose','serial'])
        same=[r for r in selected if compatible_read(r)]
        if any(compact(text) in compact(r['text']) for r in same):continue
        selected=[r for r in selected if not compatible_read(r) or compact(r['text']) not in compact(text)]
        selected.append({**row,'text':text,'_group':group})
    return [{k:v for k,v in r.items() if k!='_group'} for r in selected]


def scoped_agreements(fragments):
    """Keep policy text separate from attachment text, preserving all records."""
    body=[r['text'] for r in fragments if r.get('kind')!='attachment' and r.get('text')]
    attachments=[r['text'] for r in fragments if r.get('kind')=='attachment' and r.get('text')]
    return {'text':'\n'.join(dict.fromkeys(body)),'attachment_text':'\n'.join(dict.fromkeys(attachments))}
