"""Compare two extracted releases of a dermoscopy dataset. No images leave this computer."""
import argparse, csv, hashlib, json, sys
from pathlib import Path
from collections import defaultdict, Counter
import pandas as pd
from PIL import Image
COUNTS={'isic':25331,'derm7pt':1011,'ph2':200}
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def rgb(p):
    with Image.open(p) as im:
        im=im.convert('RGB')
        return hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
def index(root,kind):
    paths=[p for p in root.rglob('*') if p.is_file() and '__MACOSX' not in p.parts and not p.name.startswith('._')]
    files=defaultdict(list)
    for p in paths: files[p.name.lower()].append(p)
    def one(name):
        got=files[name.lower()]
        check(len(got)==1,f'{root}: expected one {name}, found {len(got)}')
        return got[0]
    data={}
    def put(key,label,lesion,p):
        check(key not in data and key and label,f'Duplicate or empty key/label: {key}')
        data[key]=(label,lesion,p)
    if kind=='isic':
        def frame(suffix):
            a=pd.read_csv(one('ISIC_2019_Training_'+suffix+'.csv'),dtype=str,keep_default_na=False)
            return a.set_index('image',verify_integrity=True)
        truth=frame('GroundTruth');meta=frame('Metadata')
        check(set(truth.index)==set(meta.index),'Different ground truth and metadata IDs')
        cs='MEL NV BCC AK BKL DF VASC SCC'.split()
        y=truth[cs].astype(float)
        check(y.isin([0,1]).all().all() and y.sum(axis=1).eq(1).all(),'Expected one diagnosis per image')
        for key,label in y.idxmax(axis=1).items():
            put(key,label,meta.at[key,'lesion_id'].strip(),one(key+'.jpg'))
    elif kind=='derm7pt':
        a=pd.read_csv(one('meta.csv'),dtype=str,keep_default_na=False)
        for r in a.itertuples():
            name=str(r.derm).strip().replace(chr(92),'/').lower()
            candidates=files[Path(name).name]
            hits=[p for p in candidates if p.as_posix().lower().endswith('/'+name)]
            if not hits and len(candidates)==1:hits=candidates
            check(len(hits)==1,'Missing or ambiguous dermoscopy image '+name)
            put(str(r.case_num).strip(),str(r.diagnosis).strip().casefold(),name,hits[0])
    else:
        a=pd.read_excel(one('PH2_dataset.xlsx'),header=None,dtype=str,keep_default_na=False)
        for row in a.itertuples(index=False,name=None):
            key=str(row[0]).strip()
            if not key.startswith('IMD'):continue
            labels=[name for name,v in zip(['common','atypical','melanoma'],row[2:5]) if str(v).strip().upper()=='X']
            check(len(labels)==1,'Unexpected clinical diagnosis for '+key)
            images=[p for p in paths if p.name.lower() in {key.lower()+'.bmp',key.lower()+'_dermoscopic_image.bmp'} and 'dermoscopic_image' in p.parent.name.lower()]
            check(len(images)==1,'Expected a unique dermoscopic BMP for '+key)
            put(key,labels[0],'',images[0])
    check(len({v[2] for v in data.values()})==len(data),'One image path assigned to multiple cases')
    return data
def compare(kind,official,mirror,dest):
    first,second=Path(official).resolve(),Path(mirror).resolve()
    check(first!=second and first.is_dir() and second.is_dir(),'Provide two distinct extracted roots')
    a=index(first,kind);b=index(second,kind)
    keys=sorted(set(a)|set(b));rows=[]
    for i,k in enumerate(keys):
        if i%1000==0:print(kind,i,'/',len(keys),flush=True)
        row={'id':k}
        for side,items in [('official',a),('mirror',b)]:
            if k in items:
                y,l,p=items[k];row.update({side+'_label':y,side+'_metadata_key':l,side+'_sha256':sha(p)})
        if k not in a or k not in b:status='missing_id'
        else:
            check(not a[k][2].samefile(b[k][2]),'Both roots refer to the same image file')
            if row['official_sha256']==row['mirror_sha256']:status='identical'
            elif rgb(a[k][2])==rgb(b[k][2]):status='pixels_only'
            else:status='different_pixels'
            row['label_equal']=a[k][0]==b[k][0];row['metadata_key_equal']=a[k][1]==b[k][1]
        row['status']=status;rows.append(row)
    out=Path(dest);out.mkdir(exist_ok=True,parents=True)
    df=pd.DataFrame(rows);df.to_csv(out/(kind+'_private_manifest.csv'),index=False)
    report=dict(dataset=kind,expected=COUNTS[kind],official=len(a),mirror=len(b),status=dict(Counter(x['status'] for x in rows)),
                label_differences=sum(x.get('label_equal') is False for x in rows),key_differences=sum(x.get('metadata_key_equal') is False for x in rows),
                official_class_counts=dict(Counter(v[0] for v in a.values())),mirror_class_counts=dict(Counter(v[0] for v in b.values())))
    report['all_selected_files_and_fields_match']=len(keys)==COUNTS[kind] and all(x['status']=='identical' and x['label_equal'] and x['metadata_key_equal'] for x in rows)
    expected={'isic': '4e9a1d24987395ddfbad475ac11d5e388ab5ff088a172de5a932ef21b8d5f774', 'derm7pt': '6f885939ab7c738ef8da2c5391d454567df26481240fdd35b28a7cc2132bd479', 'ph2': '4b61e6786703b3b8f964bf83c7eb45d3ec5cef5ac8953f95aadcfc2fe6fd52b5'}
    selected=[(key,y,l) for key,(y,l,p) in b.items() if kind!='isic' or l]
    signature=hashlib.sha256(json.dumps(sorted(selected),ensure_ascii=True,separators=(',',':')).encode()).hexdigest()
    report['study_metadata_matches']=signature==expected[kind]
    report['study_metadata_rows']=len(selected)
    report['study_metadata_sha256']=expected[kind]
    report['mirror_metadata_sha256']=signature
    print(json.dumps(report,indent=2));(out/(kind+'_summary.json')).write_text(json.dumps(report,indent=2))
    return report
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dataset',choices=COUNTS)
    for n in ['official','mirror','output']:p.add_argument(n,type=Path)
    args=p.parse_args()
    report = compare(args.dataset, args.official, args.mirror, args.output)
    if not (report['all_selected_files_and_fields_match'] and report['study_metadata_matches']):
        sys.exit(1)
