"""Bounded complete-page input preparation; never crop documents at ingestion."""
from pathlib import Path
import hashlib
import io
import time
from PIL import Image,ImageOps
import pypdfium2 as pdfium

def prepare_inputs(uploads,output,limits):
    if not uploads or len(uploads)>limits['max_pages']:raise ValueError('Request file/page budget exceeded')
    if sum(len(raw) for _,raw in uploads)>limits['max_upload_bytes']:raise ValueError('Request upload byte budget exceeded')
    deadline=time.monotonic()+limits['max_seconds'];plans=[];total=0
    for file_index,(name,raw) in enumerate(uploads,1):
        if time.monotonic()>=deadline:raise TimeoutError('Input validation deadline reached')
        if not raw:raise ValueError('Empty upload')
        suffix=Path(name).suffix.lower();count=1
        if suffix=='.pdf':
            doc=pdfium.PdfDocument(raw)
            try:
                count=len(doc)
                if not count or total+count>limits['max_pages']:raise ValueError('Request page budget exceeded')
                for i in range(count):
                    page=doc[i]
                    try:
                        w,h=page.get_size()
                        if w*h*(200/72)**2>limits['max_image_pixels']:raise ValueError('PDF pixel budget exceeded')
                    finally:page.close()
            finally:doc.close()
        else:
            with Image.open(io.BytesIO(raw)) as image:
                if image.width*image.height>limits['max_image_pixels']:raise ValueError('Image pixel budget exceeded')
                if getattr(image,'n_frames',1)>1 and image.format!='MPO':raise ValueError('Use PDF for multi-frame input')
        total+=count
        if total>limits['max_pages']:raise ValueError('Request page budget exceeded')
        plans.append((file_index,Path(name.replace('\\','/')).name,raw,suffix,count))
    output=Path(output);(output/'assets').mkdir(parents=True,exist_ok=True);(output/'originals').mkdir(exist_ok=True)
    assets={}
    for fi,name,raw,suffix,count in plans:
        (output/'originals'/f'{fi:03d}{suffix}').write_bytes(raw)
        doc=pdfium.PdfDocument(raw) if suffix=='.pdf' else None
        if doc is not None:
            try:doc.init_forms()
            except Exception:pass
        try:
            for local in range(count):
                if time.monotonic()>=deadline:raise TimeoutError('Input rendering deadline reached')
                page=bitmap=None
                try:
                    if doc is not None:
                        page=doc[local];bitmap=page.render(scale=200/72,draw_annots=True,may_draw_forms=True);image=bitmap.to_pil()
                    else:image=Image.open(io.BytesIO(raw));image.seek(0)
                    oriented=ImageOps.exif_transpose(image)
                    canvas=Image.new('RGB',oriented.size,'white');canvas.paste(oriented.convert('RGB'),mask=oriented.getchannel('A') if 'A' in oriented.getbands() else None)
                    if canvas.width*canvas.height>limits['max_image_pixels']:raise ValueError('Rendered pixel budget exceeded')
                    number=len(assets)+1;identity=f'page{number:03d}';relative=f'assets/{identity}.png';canvas.save(output/relative)
                    assets[identity]={'asset_id':identity,'path':relative,'width':canvas.width,'height':canvas.height,
                        'source_page':number,'image_index':number,'page_number':number,
                        'source_file':name,'source_file_index':fi,'source_image_index':local+1,
                        'source_from_asset':[[1,0,0],[0,1,0],[0,0,1]],'sha256':hashlib.sha256((output/relative).read_bytes()).hexdigest(),'input_name':name}
                finally:
                    if bitmap is not None:bitmap.close()
                    if page is not None:page.close()
                    if doc is None and 'image' in locals():image.close()
        finally:
            if doc is not None:doc.close()
    return assets
