
import sys, json, math, torch
from pathlib import Path
import src.train as T
from src.constants import CLASS_NAMES
mode,name,model,hw,*args=sys.argv[1:]
out=Path('results')/name
plan=json.loads((out/'plan.json').read_text())
weights=plan['weights']
expected=torch.tensor([weights[k] for k in CLASS_NAMES],dtype=torch.float32)
base_build,base_config=T.build_model,T.build_config

def config(*a):
    cfg=base_config(*a)
    cfg['model'].update(finetune_from=plan['init'],class_weights=weights,objective='weighted_ce_plus_soft_dice',dice_fraction=plan['dice'])
    return cfg

cfg=config(model,hw,name,args)
h,m=cfg['hw'],cfg['model']
parent=out/'Run3'/'best.pt'
assert cfg['train']['total_iters']==11520 and h['eval_interval']==1152
assert m['lr']==0.0000075 and m['warmup_iters']==288 and m['head_lr_mult']==3.0

import torch.nn.functional as F
from types import MethodType

def mixed_loss(logits, masks, weight, fraction):
    z=logits.float()
    valid=masks.ne(255)
    safe=masks.masked_fill(~valid,0)
    ce=F.cross_entropy(z,masks,weight=weight,ignore_index=255,reduction='sum')
    ce=ce/(weight[safe]*valid).sum().clamp_min(1e-6)
    probs=z.softmax(1)*valid.unsqueeze(1)
    # Accumulate per-class true positive mass without allocating a dense one-hot target.
    index=safe.flatten()
    truth=z.new_zeros(z.size(1)).scatter_add_(0,index,valid.float().flatten())
    tp=z.new_zeros(z.size(1)).scatter_add_(0,index,probs.gather(1,safe[:,None]).flatten())
    dice=(2*tp+1)/(probs.sum((0,2,3))+truth+1)
    present=truth.gt(0)
    penalty=((1-dice)*present).sum()/present.sum().clamp_min(1)
    return (1-fraction)*ce+fraction*penalty

def objective(self, images, masks):
    logits=F.interpolate(self.predict_logits(images),size=masks.shape[-2:],mode='bilinear',align_corners=False)
    return mixed_loss(logits,masks,self.class_weight,plan['dice'])

def build(m):
    # Buffer riêng cho Run 5, không ghi đè class_weights.json dùng chung.
    net=base_build(dict(m,loss='ce'))
    net.class_weight=expected.clone()
    net.compute_loss=MethodType(objective,net)
    if mode!='resume':
        ck=torch.load(parent,map_location='cpu',weights_only=True)
        assert ck['config']['run_name']==Path(plan['init']).parent.name and ck['iter']==plan['parent_iter']
        assert abs(ck['miou']-0.6143282832609726)<1e-6
        net.load_state_dict(ck['model'],strict=True)
        print('R3 best loaded',ck['iter'],ck['miou'],flush=True)
    return net

T.build_model=build
T.build_config=config
T.SAVE_EVERY_ITERS=plan['save_every']
T.SAVE_EVERY_SEC=600
import csv, numpy as np
from collections import Counter
from src.evaluate import predict, eval_loader
from src.metrics import summarize, confusion

PERIODS={'sang':'Sáng','chieu':'Chiều','toi':'Tối'}
EXPECTED={'minival':dict(sang=51,chieu=23,toi=143,bdd=500),
          'test':dict(sang=332,chieu=332,toi=332,bdd=1000)}

def day_groups(split,ids):
    groups={}
    with open('dataset_pairs.csv',encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            if row['split']!=split: continue
            key=row['id']
            assert key not in groups, key
            if row['source']=='bdd100k':
                assert not row['time_group']
                groups[key]='bdd'
            else:
                assert row['source']=='data_bn_fn1' and row['time_group'] in PERIODS
                groups[key]=row['time_group']
    assert len(ids)==len(groups) and set(ids)==set(groups)
    assert Counter(groups.values())==EXPECTED[split]
    return groups

@torch.no_grad()
def by_time(model,loader,precision,split):
    groups=day_groups(split,loader.dataset.ids)
    counts={g:torch.zeros((19,19),device='cuda',dtype=torch.long) for g in EXPECTED[split]}
    model.eval()
    seen=set()
    for images,masks,ids in loader:
        y=masks.cuda(non_blocking=True)
        pred=predict(model,images.cuda(non_blocking=True),y.shape[-2:],precision).argmax(1)
        for key,pr,gt in zip(ids,pred,y):
            assert key not in seen
            seen.add(key)
            counts[groups[key]].add_(confusion(pr,gt))
    assert seen==set(groups)
    total=sum(counts.values()).cpu().numpy()
    by_group={}
    for g,title in PERIODS.items():
        cm=counts[g].cpu().numpy()
        assert cm.sum()>0
        by_group[g]=dict(n_images=EXPECTED[split][g],**summarize(cm),confusion=cm.tolist())
    print(split,'| chung %.2f%%'%(100*summarize(total)['miou']),
          *['| %s %.2f%% (%d ảnh)'%(title,100*by_group[g]['miou'],by_group[g]['n_images']) for g,title in PERIODS.items()],flush=True)
    return total,by_group

def write_day(target,split,step,cm,parts):
    stats=dict(iter=step,split=split,n_images=sum(EXPECTED[split].values()),**summarize(cm),by_time=parts)
    for g in PERIODS: stats['miou_'+g]=parts[g]['miou']
    tmp=target.with_suffix('.tmp')
    tmp.write_text(json.dumps(stats,indent=2,allow_nan=False))
    tmp.replace(target)
    table=target.with_suffix('.csv')
    tmp=table.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(['IoU (%)','Chung',*PERIODS.values()])
        cols=[stats,*parts.values()]
        w.writerow(['Số ảnh',*[v['n_images'] for v in cols]])
        w.writerow(['mIoU',*[round(v['miou']*100,4) for v in cols]])
        for k in CLASS_NAMES:
            w.writerow([k,*['NA' if v['per_class'][k] is None else round(v['per_class'][k]*100,4) for v in cols]])
    tmp.replace(table)
    return stats

import random, hashlib
from src.transforms import TrainTransform
from src.datasets import make_dataset as original_dataset

class ExposureCrop(TrainTransform):
    def random_crop(self,img,mask):
        ch,cw=self.crop
        h,w=mask.shape
        if h<ch or w<cw:
            dh,dw=max(0,ch-h),max(0,cw-w)
            img=F.pad(img,(0,dw,0,dh))
            mask=F.pad(mask,(0,dw,0,dh),value=255)
            h,w=mask.shape
        crop_img,crop_mask=super().random_crop(img,mask)
        if not (crop_mask!=255).any():
            valid=torch.nonzero(mask!=255)
            if len(valid)==0: raise ValueError('Mask không còn pixel hợp lệ')
            y,x=random.choice(valid).tolist()
            r=max(0,min(y-ch//2,h-ch))
            c=max(0,min(x-cw//2,w-cw))
            crop_img,crop_mask=img[:,r:r+ch,c:c+cw],mask[r:r+ch,c:c+cw]
        if random.random()<plan['gamma_prob']:
            lo,hi=plan['gamma_range']
            gamma=math.exp(random.uniform(math.log(lo),math.log(hi)))
            lut=(torch.arange(256,dtype=torch.float32)/255).pow(gamma).mul(255).round().byte()
            crop_img=lut[crop_img.long()]
        return crop_img,crop_mask

class TrainSet(torch.utils.data.Dataset):
    def __init__(self,base):
        self.base=base
        tf=base.transform
        self.transform=ExposureCrop(tf.base_short,tf.crop,tf.mean,tf.std,scale=tuple(plan['scale']))
        self.a,self.b=[base.ids.index(k) for k in plan['duplicate']]
        assert len(base)==9216
        rgb,a=base.load(self.a)
        other,b=base.load(self.b)
        assert torch.equal(rgb,other)
        bad=(a!=255)&(b!=255)&(a!=b)
        assert int(bad.sum())==3979
        self.merged=torch.where(a==255,b,a).masked_fill(bad,255)
        rows=list(csv.DictReader(open('dataset_pairs.csv',encoding='utf-8-sig')))
        # The single redundant slot samples one extra daytime training scene each epoch.
        pool={r['id'] for r in rows if r['split']=='train' and r['time_group'] in ('sang','chieu')}
        self.extra=[i for i,k in enumerate(base.ids) if k in pool]
        assert len(self.extra)==523
    def __len__(self): return len(self.base)
    def __getitem__(self,i):
        if i==self.b: i=random.choice(self.extra)
        x,y=self.base.load(i)
        if i==self.a: y=self.merged
        x,y=self.transform(x,y)
        return x,y,self.base.ids[i]

def dataset(data_cfg,split,transform):
    ds=original_dataset(data_cfg,split,transform)
    return TrainSet(ds) if split=='train' else ds
T.make_dataset=dataset

base_factor=T.lr_factor

def factor(it,*a):
    global step
    step=it+1
    T.SAVE_EVERY_ITERS=plan['first_save'] if step<=plan['first_save'] else plan['save_every']
    return base_factor(it,*a)

def val_by_time(model,loader,precision):
    cm,parts=by_time(model,loader,precision,'minival')
    write_day(out/f'minival_step_{step:05d}.json','minival',step,cm,parts)
    return cm

T.lr_factor,T.run_eval=factor,val_by_time
if mode=='final':
    # Calibration and one locked final test. Never tune parameters against the test split.
    import copy, hashlib, time
    from src.evaluate import save_metrics
    root=Path(h['ckpt_root'])
    candidates={'r3':parent,'run5':root/name/'best.pt'}
    profiles={'plain':{},'detail':{'pole':1.18,'traffic sign':1.22,'traffic light':1.18,'terrain':1.10,'person':1.08},
              'recall':{'pole':1.30,'traffic sign':1.35,'traffic light':1.25,'terrain':1.15,'person':1.12,'sidewalk':1.1,'bus':1.08}}
    views={'s512':[(512,False)],'flip640':[(640,False),(640,True)],'multi':[(512,False),(512,True),(640,False),(640,True)]}
    
    def digest(path):
        with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    def write_json(path,values):
        tmp=path.with_suffix('.part')
        tmp.write_text(json.dumps(values,indent=2,allow_nan=False))
        tmp.replace(path)
    def loader(split,short):
        config=copy.deepcopy(cfg)
        config['hw'].update(eval_short=short,batch_size=2,num_workers=1)
        return eval_loader(config,split)
    
    @torch.no_grad()
    def evaluate(which,split,options):
        file=candidates[which]
        ck=torch.load(file,map_location='cpu',weights_only=True)
        assert ck['config']['run_name']==(Path(plan['init']).parent.name if which=='r3' else name)
        model=base_build(dict(m,loss='ce'))
        model.load_state_dict(ck.pop('model'),strict=True)
        model.cuda().eval()
        needed=sorted(set(v for view,profile in options for v in views[view]))
        sizes=sorted(set(v[0] for v in needed))
        loaders=[loader(split,s) for s in sizes]
        groups=day_groups(split,loaders[0].dataset.ids)
        labels=list(EXPECTED[split])
        offsets={p:torch.tensor([math.log(profiles[p].get(c,1.)) for c in CLASS_NAMES],device='cuda').reshape(1,-1,1,1) for _,p in options}
        counts={k:torch.zeros(4*361+1,device='cuda',dtype=torch.long) for k in options}
        seen=set()
        for j,parts in enumerate(zip(*loaders)):
            y,ids=parts[0][1:]
            assert all(list(x[2])==list(ids) for x in parts)
            assert not seen.intersection(ids)
            seen.update(ids)
            y=y.cuda(non_blocking=True)
            stride=torch.tensor([labels.index(groups[k])*361 for k in ids],device='cuda').view(-1,1,1)
            idx=y*19+stride
            valid=y!=255
            ones=torch.ones_like(y).flatten()
            outputs={}
            for s,(x,_,_) in zip(sizes,parts):
                x=x.cuda(non_blocking=True)
                flips=[f for sz,f in needed if sz==s]
                batch=torch.cat([x.flip(-1) if f else x for f in flips])
                logits=predict(model,batch,y.shape[-2:],h['precision'])
                for f,z in zip(flips,logits.chunk(len(flips))):
                    outputs[s,f]=z.flip(-1) if f else z
            for view in dict.fromkeys(k[0] for k in options):
                scores=sum(outputs[p] for p in views[view])/len(views[view])
                for key in options:
                    if key[0]!=view: continue
                    pred=(scores+offsets[key[1]]).argmax(1)
                    index=torch.where(valid,idx+pred,4*361).flatten()
                    counts[key].scatter_add_(0,index,ones)
            if j%100==0: print(which,split,len(seen),'/',len(groups),flush=True)
        assert seen==set(groups)
        return ck['iter'],{k:v[:-1].reshape(4,19,19).cpu().numpy() for k,v in counts.items()}
    
    def split_stats(cms):
        parts={g:dict(n_images=EXPECTED[current_split][g],**summarize(c),confusion=c.tolist())
               for g,c in zip(EXPECTED[current_split],cms) if g in PERIODS}
        return cms.sum(0),parts
    
    def calibrate():
        items=[]
        options=[(v,p) for v in views for p in profiles]
        for key,path in candidates.items():
            checkpoint_hash=digest(path)
            cache=out/f'calibration_{key}_{checkpoint_hash}.json'
            if not cache.exists():
                it,mats=evaluate(key,'minival',options)
                write_json(cache,[dict(which=key,view=v,profile=p,step=it,sha256=checkpoint_hash,matrices=cm.tolist()) for (v,p),cm in mats.items()])
            items.extend(json.loads(cache.read_text()))
        for row in items:
            cm,parts=split_stats(np.array(row.pop('matrices')))
            stats=summarize(cm)
            row.update(miou=stats['miou'],per_class=stats['per_class'],night=parts['toi']['miou'],cm=cm,parts=parts)
        baseline=items[0]
        assert baseline['which']=='r3' and baseline['view']=='s512' and baseline['profile']=='plain'
        assert abs(baseline['miou']-0.6143282832609726)<0.001
        with (out/'minival_sweep.csv').open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.writer(f)
            w.writerow(['model','view','profile','miou','sang','chieu','toi','worst_delta_pp',*CLASS_NAMES])
            for r in items:
                assert np.array_equal(r['cm'].sum(1),baseline['cm'].sum(1))
                r['worst']=min(100*(r['per_class'][k]-baseline['per_class'][k]) for k in CLASS_NAMES)
                w.writerow([r['which'],r['view'],r['profile'],r['miou'],*[r['parts'][g]['miou'] for g in PERIODS],r['worst'],*[r['per_class'][k] for k in CLASS_NAMES]])
        eligible=[r for r in items if r['worst']>=-1.5 and r['night']>=baseline['night']-0.005]
        winner=max(eligible,key=lambda r:(r['miou'],r['night']))
        print('Selected on minival',winner['which'],winner['view'],winner['profile'],winner['miou'],flush=True)
        write_day(out/'selected_minival_by_time.json','minival',winner['step'],winner['cm'],winner['parts'])
        return dict(which=winner['which'],run_name=(Path(plan['init']).parent.name if winner['which']=='r3' else name),iter=winner['step'],
                    ckpt='best.pt',sha256=winner['sha256'],view=winner['view'],profile=winner['profile'],
                    factors=profiles[winner['profile']],views=views[winner['view']],precision=h['precision'],
                    aggregation='mean logits then add ln(factors)',miou_minival=winner['miou'])
    
    assert (out/'minival_step_11520.json').exists()
    current_split='minival'
    locked=out/'inference.json'
    if not locked.exists(): write_json(locked,calibrate())
    recipe=json.loads(locked.read_text())
    assert digest(candidates[recipe['which']])==recipe['sha256']
    selected=recipe['view'],recipe['profile']
    assert [list(v) for v in views[selected[0]]]==recipe['views'] and profiles[selected[1]]==recipe['factors']
    current_split='test'
    if not (out/'test_complete.json').exists():
        it,mats=evaluate(recipe['which'],'test',[selected])
        cm,parts=split_stats(mats[selected])
        save_metrics(out,'test',cm,iter=it,n_images=1996,recipe=recipe)
        result=write_day(out/'test_by_time.json','test',it,cm,parts)
        write_json(out/'test_complete.json',dict(recipe=recipe,miou=result['miou']))
    print('Run 5 DONE',recipe['run_name'],recipe['view'],recipe['profile'])
    print((out/'test_by_time.csv').read_text(encoding='utf-8-sig'))
    sys.exit(0)

if mode!='check':
    sys.exit(T.main(['--model',model,'--hw',hw,'--run-name',name,'--set',*args]))

from src.train import seed_all,make_optimizer,build_transforms,make_dataset,DataLoader,forever,set_lr,lr_factor,train_step
day_groups('minival',Path('splits/minival.txt').read_text().split())
day_groups('test',Path('splits/test.txt').read_text().split())
seed_all(cfg['seed'])
net=build(m).cuda().train()
assert torch.equal(net.class_weight.cpu(),expected)
opt=make_optimizer(net,m)
scaler=torch.amp.GradScaler('cuda')
ds=make_dataset(cfg['data'],'train',build_transforms(cfg)[0])
assert len(ds)==9216 and cfg['train']['total_iters']*h['batch_size']*h['accum']==10*len(ds)
batches=forever(DataLoader(ds,batch_size=h['batch_size'],shuffle=True))
print('R5 GPU',torch.cuda.get_device_name(),'train',len(ds),'steps',cfg['train']['total_iters'],'warmup',m['warmup_iters'],'eval',h['eval_interval'])
updates=0
for i in range(24):
    scale_before=scaler.get_scale()
    set_lr(opt,lr_factor(i,m['warmup_iters'],cfg['train']['total_iters']))
    loss=train_step(net,opt,scaler,batches,h['precision'],h['accum'],m.get('grad_clip'))
    assert math.isfinite(loss) and loss>0
    scale_after=scaler.get_scale()
    updates+=int(scale_after>=scale_before)
    print('R5 check',i+1,'loss',round(loss,5),'scale',scale_after,'updates',updates,flush=True)
    if updates>=3: break
assert updates>=3
assert any(float(st.get('step',0))>0 for st in opt.state.values())
print('R5 CHECK PASS','peak GB',round(torch.cuda.max_memory_allocated()/2**30,2))
