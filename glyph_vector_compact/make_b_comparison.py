import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import cairosvg
import io
from PIL import Image,ImageDraw,ImageFont
from matplotlib.font_manager import findfont


def anchors(svg):
    root=ET.fromstring(svg);all_points=[]
    for path in root.findall('.//{http://www.w3.org/2000/svg}path'):
        current=[]
        for match in re.finditer(r'([MLCZ])([^MLCZ]*)',path.attrib['d']):
            op=match.group(1);numbers=[float(v) for v in match.group(2).split()]
            if op=='M':current=[numbers[-2:]]
            elif op in ('L','C'):current.append(numbers[-2:])
            elif op=='Z':
                if len(current)>1 and sum((a-b)**2 for a,b in zip(current[0],current[-1]))<1e-8:current.pop()
                all_points.extend(current);current=[]
    return all_points


def main():
    root=Path(__file__).resolve().parent;demo=root/'demo_b'
    old=(demo/'b_v2_previous.svg').read_text()
    new=(demo/'b_model_v3_compact.svg').read_text()
    old_points,new_points=anchors(old),anchors(new)
    assert len(old_points)==50 and len(new_points)==25
    panel_w,panel_h=420,609
    sheet=Image.new('RGB',(920,735),'white');draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype(findfont('DejaVu Sans'),23)
    small=ImageFont.truetype(findfont('DejaVu Sans'),16)
    for j,(svg,points,label) in enumerate(((old,old_points,'Cũ: 50 điểm neo'),(new,new_points,'Mới: 25 điểm neo'))):
        tree=ET.fromstring(svg);tree.set('viewBox','48 12 160 232')
        for rect in tree.findall('{http://www.w3.org/2000/svg}rect'):tree.remove(rect)
        for path in tree.findall('.//{http://www.w3.org/2000/svg}path'):
            path.set('stroke','#3678ff');path.set('stroke-width','.35');path.set('stroke-linejoin','round')
        image=Image.open(io.BytesIO(cairosvg.svg2png(bytestring=ET.tostring(tree),output_width=panel_w,output_height=panel_h,background_color='white'))).convert('RGB')
        x0=20+j*460;y0=58
        sheet.paste(image,(x0,y0));draw.text((x0+30,18),label,font=font,fill='black')
        for x,y in points:
            px=x0+(x-48)*panel_w/160;py=y0+(y-12)*panel_h/232
            draw.rectangle((px-2.5,py-2.5,px+2.5,py+2.5),fill='#3678ff')
    draw.text((25,688),'Chấm xanh là điểm neo trên đường biên; không tính tay nắm Bézier.',font=small,fill='#333333')
    draw.text((25,711),'Cả hai bản đều được tạo từ model; bản mới dùng checkpoint đã fine-tune.',font=small,fill='#333333')
    sheet.save(demo/'anchor_comparison.png')
    (demo/'anchor_count_audit.json').write_text(json.dumps({'old_anchor_count':len(old_points),'new_anchor_count':len(new_points),
        'reduction_percent':100*(1-len(new_points)/len(old_points)),'counts_verified_from_actual_svg_paths':True,
        'old_points':old_points,'new_points':new_points},indent=2)+'\n')
    # Preserve the original page position as an optional SVG/PDF.
    mapping=json.loads((demo/'source_page_mapping.json').read_text())['normalized_svg_to_original_page_matrix']
    d=ET.fromstring(new).find('.//{http://www.w3.org/2000/svg}path').attrib['d']
    page=('<svg xmlns="http://www.w3.org/2000/svg" width="209.973333mm" height="297.010667mm" viewBox="0 0 2480 3508">'
          '<g transform="matrix('+' '.join(str(v) for v in mapping)+')"><path fill="black" fill-rule="evenodd" d="'+d+'"/></g></svg>')
    (demo/'b_model_v3_original_page.svg').write_text(page)
    cairosvg.svg2pdf(bytestring=page.encode(),write_to=str(demo/'b_model_v3_original_page.pdf'))
    print('Actual SVG endpoints verified: 50 -> 25, reduction 50%')


if __name__=='__main__':main()
