"""Eligibility is route-aware; missing modalities remain missing, rows stay recorded."""
from dataclasses import asdict,replace
import torch
from torch.nn import functional as F
from ...native_v5.contracts import NativeControlOptionsV5
from ...native_v5.detail import inner_feather
from ..data import NativeFullDatasetV62
from ...native_v5.local import gather_source
from ...native_dual_depth import DualControlOptions
from ...native_local_condition import RIGID_FACE_SLOTS
from ...native_local_control import resolve_local_ownership
from .io import verify,read_json_ref
from .config import digest
from ...native_v6.spatial_weights import read_spatial_index,read_spatial_components

def route_options(route,kind):
    raw={}
    if route.branch=='body':raw.update(face=False,hand=False,detail=False,interaction=False)
    elif route.branch=='face':raw.update(hand=False,detail=False,interaction=False)
    elif route.branch=='hand':raw.update(face=False,detail=False,interaction=False)
    elif route.branch=='detail':raw.update(interaction=False,face_identity_gain=0.,face_texture_gain=0.,face_geometry_gain=0.,hand_geometry_gain=0.,hand_texture_gain=0.)
    elif route.branch=='interaction':raw.update(face=False,hand=False,detail=False)
    raw.update(route.controls)
    if kind=='single':raw['interaction']=False
    options=NativeControlOptionsV5(**raw)
    mode=route.base_controls.get('depth_mode','full_geometry');physical=mode=='full_geometry'
    base={'depth_mode':mode,'detail':physical,'interaction':options.interaction and kind=='dual',
        'raster':options.interaction and kind=='dual' and physical,'part_contact':options.interaction and kind=='dual' and physical}
    base.update(route.base_controls)
    return options,DualControlOptions(**base)

def source_detail_support(refs,sample):
    bank=sample.get('source_bank_v5')
    if bank is not None:
        result=torch.zeros(6,dtype=torch.bool)
        for region,person in enumerate((0,1,0,0,1,1)):
            source=bank.sources[int(bank.target_qwen_image_indices[0,person])]
            local=source.detail
            if local is None:continue
            physical=int(bank.target_person_indices[0,person])
            slot=physical if region<2 else 2+2*physical+(region-2)%2
            sh,sw=source.token_hw
            box=local.boxes[0,slot]
            if not local.valid[0,slot]:continue
            yy,xx=torch.meshgrid((torch.arange(16)+.5)/16,(torch.arange(16)+.5)/16,indexing='ij')
            grid=(box[:2]+torch.stack((xx,yy),-1)*(box[2:]-box[:2]))[None]*2-1
            support=F.interpolate(local.support[0:1,slot:slot+1].float(),size=(sh,sw),mode='area')
            result[region]=(F.grid_sample(support,grid,align_corners=False)>1e-6).any()
        return result
    if refs is None:return torch.zeros(6,dtype=torch.bool)
    c=sample['local_condition_v4'];sh,sw=sample['source_token_hw'];out=torch.zeros(6,dtype=torch.bool)
    yy,xx=torch.meshgrid((torch.arange(16)+.5)/16,(torch.arange(16)+.5)/16,indexing='ij');unit=torch.stack((xx,yy),-1)
    for r,p in enumerate((0,1,0,0,1,1)):
        if not c.person_valid[0,p]:continue
        src=int(c.source_indices[0,p]);sr=src if r<2 else 2+2*src+(r-2)%2
        if not refs.valid[0,sr]:continue
        box=refs.boxes[0,sr];grid=(box[:2]+unit*(box[2:]-box[:2]))[None]*2-1
        support=F.interpolate(refs.support[0:1,sr:sr+1].float(),size=(sh,sw),mode='area')
        out[r]=(F.grid_sample(support,grid,align_corners=False)>1e-6).any()
    return out

def sample_status(sample,route,config):
    c=sample['local_condition_v4'];s=sample['training_supervision_v5'];r=sample['local_references_v4']
    options,base=route_options(route,sample['native_scene_kind']);reasons=[]
    if not s.paired.all():reasons.append('unpaired_target_rgb')
    if sample['native_scene_kind']=='dual' and base.depth_mode=='full_geometry' and any(m['mode']!='full_geometry' for m in sample['dual_depth'].metadata):reasons.append('explicit_depth_mode_mismatch')
    if base.identity:
        bank=sample.get('source_bank_v5')
        source_valid=sample['source_person_mask'].flatten(1).any(1) if bank is None else bank.source_valid[0]
        if not source_valid[c.source_indices[0,c.person_valid[0]]].all():reasons.append('body_identity_source_missing')
    weights=inner_feather(resolve_local_ownership(c,face=options.face,hand=options.hand),c.boxes,config.eligibility_feather_px)
    cells=(F.avg_pool2d(weights,16).flatten(2)>0).sum(-1)[0]
    pv=c.face_point_valid.clone();parameters=c.jaw_valid|c.expression_valid
    for p in range(2):
        meta=c.metadata[0]
        if meta['expression_mode']=='off' or (meta['expression_mode']=='source' and not meta.get('expression_retargeted',[False,False])[p]):
            rigid=torch.zeros(72,dtype=torch.bool);rigid[list(RIGID_FACE_SLOTS)]=True;pv[:,p]&=rigid;parameters[:,p]=False
    face_geo=(pv.any(-1)|parameters)&c.face_roi_valid
    av=gather_source(r.arcface_valid,c).any(-1)&c.face_roi_valid
    tv=gather_source(r.face_dino_valid,c).any(-1)&c.face_roi_valid
    hv=gather_source(r.hand_dino_valid,c).any(-1)&c.hand_roi_valid
    hand_geo=(c.hand_point_valid.any(-1)|c.hand_pose_valid|c.mesh_valid)&c.hand_roi_valid
    large=cells>=config.eligibility_min_spatial_cells;visible=cells>0
    face_usable=((av[0]&visible[:2]&(options.strength('face_identity')>0))|
        (tv[0]&visible[:2]&(options.strength('face_texture')>0))|(face_geo[0]&large[:2]&(options.strength('face_geometry')>0)))
    hand_usable=((hv[0].flatten()&visible[2:]&(options.strength('hand_texture')>0))|
        (hand_geo[0].flatten()&large[2:]&(options.strength('hand_geometry')>0)))
    detail_usable=source_detail_support(sample.get('detail_references_v5'),sample)&large&c.region_valid[0]
    detail_usable &= torch.tensor([options.face and options.face_strength>0]*2+[options.hand and options.hand_strength>0]*4)
    detail_usable &= options.strength('detail')>0
    interaction=sample['native_scene_kind']=='dual' and options.interaction and base.interaction and options.interaction_strength>0
    if interaction and not sample['dual_depth'].projected.any():interaction=False
    branch_ok={'body':options.body_strength>0,'face':bool(face_usable.any()),'hand':bool(hand_usable.any()),
        'detail':bool(detail_usable.any()),'interaction':bool(interaction)}
    branch_ok['poselink']=bool(route.poselink_strength>0 and sample['valid_image_mask'].any())
    branch_ok['joint']=any(branch_ok.values())
    if not branch_ok[route.branch]:reasons.append('route_has_no_usable_inputs')
    return {'eligible':not reasons,'reasons':reasons,'branch_usable':branch_ok,'cells':cells.tolist(),
        'effective_regions':{'face':face_usable.tolist(),'hand':hand_usable.tolist(),'detail':detail_usable.tolist()},
        'face_area':float(s.weights[:,:2].sum()),'hand_area':float(s.weights[:,2:].sum()),
        'auxiliary_faces':int(s.auxiliary_valid.sum()),'null_hand_context_only':bool(hand_geo.any() and not hv.any()),
        'present':{'face_geometry':face_geo.tolist(),'hand_geometry':hand_geo.tolist(),'arcface':av.tolist(),'face_dino':tv.tolist(),'hand_dino':hv.tolist()},
        'capabilities':{'jaw':c.jaw_valid.tolist(),'expression':c.expression_valid.tolist(),'hand_pose':c.hand_pose_valid.tolist(),
            'bps':c.mesh_valid.tolist(),'hand_2d':c.hand_point_valid.any(-1).tolist(),'face_2d':c.face_point_valid.any(-1).tolist()},
        'bucket':[list(sample['target_token_hw']),list(sample['source_token_hw']),sample['native_scene_kind'],sample['data_profile'],r.arcface.shape[2]]}

def validate_evaluation_split(config,groups,targets,images=None):
    if groups['train'] & groups['validation']:
        raise ValueError('Original-video/sequence leakage between train and validation')
    if config.experiment_mode=='standard' and groups['observation']:
        raise ValueError('Same-scene observation requires fixed_pair_overfit')
    if config.experiment_mode=='fixed_pair_overfit' and (targets.get('train',set()) & targets.get('observation',set())):
        raise ValueError('Observation target must never be a training target')
    others=set().union(*(v for k,v in groups.items() if k!='test'))
    if groups.get('test',set()) & others:raise ValueError('Original note/sequence leakage into test')
    if images is not None:
        if config.experiment_mode=='standard' and (images.get('train',set()) & images.get('validation',set())):
            raise ValueError('Source/Target RGB leakage between train and validation')
        others=set().union(*(v for k,v in images.items() if k!='test'))
        if images.get('test',set()) & others:raise ValueError('Source/Target RGB leakage into test')


class DataPlan:
    def __init__(self,config):
        self.config=config;self.datasets={};self.group_indices={};self.bindings={};self.status={};self.records=[];self.conditions={};self.spatial={};self.regional={}
        split_groups={'train':set(),'validation':set(),'observation':set(),'test':set()}
        targets={k:set() for k in split_groups};images={k:set() for k in split_groups};identities={}
        for spec in config.sources:
            manifest=verify(spec.manifest);groups,bound=read_json_ref(spec.groups)
            dataset=NativeFullDatasetV62(manifest['path'],load_target=True,data_profile=spec.data_profile)
            ids={r['pair_id'] for r in dataset.rows}
            if set(groups)!=ids or any(not isinstance(v,str) or not v for v in groups.values()):raise ValueError('Explicit original-video/sequence group for every pair required')
            split_groups[spec.role]|=set(groups.values())
            self.datasets[spec.source_id]=dataset;self.group_indices[spec.source_id]=groups
            closure=[]
            for row in dataset.rows:
                closure.append({k:row.get(k) for k in ('pair_id','v4_manifest','detail','supervision','references','qwen_condition','sample','source_bank','pose_repair_v61')})
            identities[spec.source_id]={'manifest':manifest,'groups':bound,'closure':closure,'role':spec.role}
            needs_spatial=any(any(route.loss.spatial_coefficients) and
                (spec.role!='train' or not route.source_ids or spec.source_id in route.source_ids) for route in config.stage.routes)
            if needs_spatial and spec.spatial_weights is None:raise ValueError('Spatial weighting requires an index for source: '+spec.source_id)
            spatial_index=None
            if spec.spatial_weights is not None:
                spatial_index,spatial_ref=read_spatial_index(spec.spatial_weights)
                identities[spec.source_id]['spatial_weights']={'index':spatial_ref,'entries':spatial_index['entries']}
            for index in range(len(dataset)):
                sample=dataset[index]
                extra_status=self.sample_metadata(sample)
                if spatial_index is not None:
                    meta=sample['local_condition_v4'].metadata[0];key=meta['driver_rgb_sha256']+':'+meta['target_canvas_id']
                    entry=spatial_index['entries'].get(key)
                    if entry is None:raise ValueError('Spatial index misses GT/Canvas for source/pair: '+spec.source_id+'/'+dataset.rows[index]['pair_id'])
                    self.spatial[(spec.source_id,index)]=entry
                    self._attach_spatial(spec.source_id,index,sample)
                if getattr(spec,'region_supervision',None) is not None:
                    from ...region_supervision import read_region_index,attach_region
                    if spec.source_id not in self.regional:
                        idx,regional_ref=read_region_index(spec.region_supervision)
                        self.regional[spec.source_id]=idx
                        identities[spec.source_id]['region_supervision']={'index':regional_ref,'entries':idx['entries']}
                    meta=sample['local_condition_v4'].metadata[0]
                    key=meta['driver_rgb_sha256']+':'+meta['target_canvas_id']
                    if key not in self.regional[spec.source_id]['entries']:raise ValueError('Regional index misses target GT/Canvas')
                    attach_region(sample,self.regional[spec.source_id]['entries'][key])
                targets[spec.role].add(sample['local_condition_v4'].metadata[0]['driver_rgb_sha256'])
                meta=sample['local_condition_v4'].metadata[0]
                images[spec.role].update(meta[k] for k in ('driver_rgb_sha256','source_rgb_sha256') if meta.get(k))
                if sample.get('source_bank_v5') is not None:
                    images[spec.role].update(s.rgb_sha256 for s in sample['source_bank_v5'].sources)
                if config.qwen_condition_profile!='legacy_single':
                    from ..conditioning import read_condition
                    ref=dataset.rows[index].get('qwen_condition')
                    if ref is None:raise ValueError('Missing explicit per-pair multi-image condition')
                    condition=read_condition(ref,sample)
                    if condition['profile']!=config.qwen_condition_profile:raise ValueError('Declared Qwen profile differs')
                    self.conditions[(spec.source_id,index)]=(ref,condition)
                if spec.scene_kind!='any' and spec.scene_kind!=sample['native_scene_kind']:raise ValueError('Source scene kind assertion differs')
                for route in config.stage.routes:
                    status={**sample_status(sample,route,config),**extra_status}
                    from ...region_supervision import attach_region_status
                    status=attach_region_status(sample,status)
                    if spec.role=='train' and route.source_ids and spec.source_id not in route.source_ids:status={**status,'eligible':False,'reasons':status['reasons']+['source_not_selected_for_route']}
                    self.status[(route.name,spec.source_id,index)]=status
                    self.records.append({'source_id':spec.source_id,'role':spec.role,'index':index,'pair_id':dataset.rows[index]['pair_id'],'route':route.name,**status})
        validate_evaluation_split(config,split_groups,targets,images)
        if config.experiment_mode=='fixed_pair_overfit' and not split_groups['observation']:
            raise ValueError('Fixed-pair experiment requires explicitly declared observation samples')
        self.identity={'sources':identities,'config_sha256':config.signature()};self.signature=digest(self.identity)
        self.pools={}
        for route in config.stage.routes:
            sources=[s for s in config.sources if s.role=='train' and (not route.source_ids or s.source_id in route.source_ids)]
            if not sources:raise ValueError('Route has no selected training sources: '+route.name)
            for s in sources:
                pool=[i for i in range(len(self.datasets[s.source_id])) if self.status[(route.name,s.source_id,i)]['eligible']]
                if not pool:raise ValueError('Positive-weight route/source pool is empty: '+route.name+'/'+s.source_id)
                self.pools[(route.name,s.source_id)]=pool
            selected=[self.status[(route.name,s.source_id,i)] for s in sources for i in self.pools[(route.name,s.source_id)]]
            for term,field in (('face','face_area'),('hand','hand_area'),('identity','auxiliary_faces'),('perceptual','auxiliary_faces')):
                if getattr(route.loss,term)>0 and not any(row[field]>0 for row in selected):raise ValueError('Requested loss has no eligible data: '+route.name+'/'+term)
            if config.experiment_mode=='standard' and not any(row['role']=='validation' and row['route']==route.name and row['eligible'] for row in self.records):raise ValueError('Route has no eligible held-out validation samples: '+route.name)
    def sample_metadata(self,sample):
        return {}

    def _attach_spatial(self,source,index,sample):
        entry=self.spatial[(source,index)];meta=sample['local_condition_v4'].metadata[0]
        maps=read_spatial_components(entry['file'],gt_rgb_sha256=meta['driver_rgb_sha256'],
            target_canvas_id=meta['target_canvas_id'],canvas=sample['target_canvas'])
        if maps['metadata']!=entry['metadata']:raise ValueError('Spatial index/NPZ metadata differs')
        if maps['valid'].shape!=sample['valid_image_mask'].shape or not torch.equal(maps['valid'],sample['valid_image_mask'].float()):
            raise ValueError('Spatial valid differs from actual image coverage')
        sample['spatial_weights_v5']={'components':{k:maps[k] for k in ('body','joint','hand')},
            'valid':maps['valid'],'target_token_hw':tuple(sample['target_token_hw'])}
        return sample
    def sample(self,source,index):
        sample=self.datasets[source][index]
        if (source,index) in self.spatial:sample=self._attach_spatial(source,index,sample)
        if source in self.regional:
            from ...region_supervision import attach_region
            meta=sample['local_condition_v4'].metadata[0]
            sample=attach_region(sample,self.regional[source]['entries'][meta['driver_rgb_sha256']+':'+meta['target_canvas_id']])
        return sample
    def report(self):return {'schema':'native_v62_data_preflight_v1','level':'data','passed':True,'signature':self.signature,'identity':self.identity,
        'experiment_mode':self.config.experiment_mode,'evaluation_kind':'same_scene_observation' if self.config.experiment_mode=='fixed_pair_overfit' else 'held_out_validation',
        'rows':self.records,'all_rows_retained':True,'model_constructed':False,'gradient_passed':False}
