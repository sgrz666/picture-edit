"""Build a compact inspection sheet from the generated comparison panels."""
import argparse
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--report',required=True)
    ap.add_argument('--filename',default='six_frame_review.jpg')
    args=ap.parse_args();root=Path(args.report)
    files=sorted((root/'comparisons').glob('*.jpg'))
    width=660;row_h=405
    sheet=Image.new('RGB',(width,row_h*len(files)+42),'#17191c')
    draw=ImageDraw.Draw(sheet)
    font=ImageFont.truetype('DejaVuSans.ttf',16)
    draw.text((12,12),'RGB input                 v2 mesh                   repaired mesh',font=font,fill='white')
    for n,path in enumerate(files):
        im=Image.open(path);tile=im.width//7
        y=42+n*row_h
        draw.text((12,y+5),path.stem,font=font,fill='#b9d7c7')
        for col,source in enumerate([0,2,3]):
            p=im.crop((source*tile,70,(source+1)*tile,im.height))
            p.thumbnail((216,370))
            sheet.paste(p,(col*220+(220-p.width)//2,y+28))
    dest=root/args.filename
    if dest.exists():raise FileExistsError(dest)
    sheet.save(dest,quality=94)
    print(dest)


if __name__=='__main__':main()
