"""One V6.2 installation; all streams read the same post-block target Hidden."""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass,replace,asdict
from functools import partial, wraps
import inspect,weakref
import torch
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from ..native_integration import _prepare_execution
from ..native_body import _IdentitySafeAdd
from .prepared import PreparedNativeFullControlV62
from ..native_v5.contracts import NativeControlOptionsV5
from ..native_v6.pose_layout import build_pose_layout
from ..native_v5.observation import observe_residual
from .observation import observe_branch


@dataclass(frozen=True)
class Binding:
    control: PreparedNativeFullControlV62
    options: NativeControlOptionsV5
    valid_mask: torch.Tensor | None
    conv_input_gate: bool
    reference_roles: tuple
    poselink_strength: float
    reference_canvas_ids: tuple


@dataclass(frozen=True)
class Execution:
    body: object
    prepared: PreparedNativeFullControlV62 | None
    options: NativeControlOptionsV5
    static_geometry: tuple=()
    pose_layout: object=None
    poselink_strength: float=1.


def body_delta(body,query,geometry,layer,sigma):
    """Same Native Body algebra, with its Query also reused by Interaction."""
    if layer not in body.config.injection_layers: return query.new_zeros(*query.shape[:2],body.config.hidden_dim)
    g=geometry.tokens;time=body.time_projection(sigma.float()[:,None])[:,None]
    fused=query+g+query*body.geometry_modulation(g).tanh()
    fused=body.fusion(fused+body.layer_embedding.weight[layer]+time)
    return body.output_heads[6*layer//body.config.num_layers](fused)


class BlockMixin:
    def forward(self,*args,native_v62_execution=None,**kwargs):
        original=super().forward(*args,**kwargs);owner=self._native_v62_owner()
        if owner is None: raise RuntimeError('V6.2 transformer owner missing')
        execution=native_v62_execution or owner._native_v62_execution.get()
        if execution is None or not execution.body.enabled: return original
        e=execution.body;p=execution.prepared;options=execution.options;layer=self._native_v62_layer
        config=owner._native_v62_config;strength=owner.native_v62_strength
        with torch.autocast(device_type=original.device.type,enabled=False):
            hidden=original[:,e.target_mask].float()
            query=owner.native_body.query_projection(owner.native_body.query_norm(hidden))
            geometry=execution.static_geometry[6*layer//config.num_layers] if execution.static_geometry else e.geometry
            body_gain=strength('body',layer,e.sigma,options)
            delta=body_delta(owner.native_body,query,geometry,layer,e.sigma)*body_gain[:,None,None] if body_gain.any() else hidden.new_zeros(hidden.shape)
            gate=p.gates.body[...,None]
            if execution.static_geometry and p.local is not None and body_gain.any() and bool((gate!=1).any()):
                # Static legacy locals are folded into geometry before the
                # nonlinear Body controller. Gate only its base-geometry effect;
                # preserve the local contribution by a same-Hidden contrast.
                base=body_delta(owner.native_body,query,e.geometry,layer,e.sigma)*body_gain[:,None,None]
                controlled=base*gate+(delta-base)
                delta=torch.where(gate==1,delta,controlled)
            else:
                delta=delta*gate
            if e.valid_mask is not None: delta=delta*e.valid_mask[...,None]
            observe_branch('body',delta,hidden,layer=layer,metadata=p.gates.metadata)
            observe_residual('body',delta,layer=layer,sigma=e.sigma,gain=body_gain)
            if layer in config.injection_layers:
                gain=strength('interaction',layer,e.sigma,options)
                if gain.any() and p.relation_valid.any():
                    update=owner.native_v62_interaction(query,p,layer=layer,sigma=e.sigma)*gain[:,None,None]
                    if e.valid_mask is not None: update=update*e.valid_mask[...,None]
                    update=update*p.gates.interaction[...,None]
                    observe_branch('interaction',update,hidden,layer=layer,metadata=p.gates.metadata)
                    observe_residual('interaction',update,layer=layer,sigma=e.sigma,gain=gain)
                    delta=delta+update
                else:
                    observe_residual('interaction',None,layer=layer,sigma=e.sigma,gain=gain,condition_valid=p.relation_valid.any())
                if config.local_mode=='dynamic' and p.local is not None:
                    for family,regions in owner._native_v62_local_regions:
                        if not getattr(options,family) or getattr(options,family+'_strength')==0:
                            observe_residual(family,None,layer=layer,sigma=e.sigma,condition_valid=False)
                            continue
                        update=getattr(owner,'native_v62_'+family)(hidden,p.local,layer=layer,sigma=e.sigma,
                            target_hw=p.body.target_token_hw,regions=regions,strength=strength,options=options)
                        if e.valid_mask is not None: update=update*(e.valid_mask!=0)[...,None]
                        observe_branch(family,update,hidden,layer=layer,metadata=p.gates.metadata)
                        observe_residual(family,update,layer=layer,sigma=e.sigma)
                        delta=delta+update
            if layer in owner.native_v62_poselink.config.injection_layers and execution.poselink_strength:
                update=owner.native_v62_poselink(hidden, original.float(), execution.pose_layout, p.pose,
                    layer=layer, sigma=e.sigma, strength=execution.poselink_strength, spatial=p.spatial,routing=p.routing)
                # PoseLink applies its exact prepared canvas coverage once internally.
                if e.valid_mask is not None:
                    expected=p.pose.coverage
                    if not torch.equal(e.valid_mask.float(), expected):
                        raise ValueError('V6.2 injection coverage differs from PoseLink canvas')
                observe_branch('poselink',update,hidden,layer=layer,metadata=p.gates.metadata)
                observe_residual('poselink',update,layer=layer,sigma=e.sigma)
                delta=delta+update
        result=original.clone();result[:,e.target_mask]=_IdentitySafeAdd.apply(original[:,e.target_mask],delta.to(original.dtype))
        return result


class TransformerMixin:
    def _install_native_checkpoint_bridge(self):
        original = getattr(self, '_gradient_checkpointing_func', None)
        if getattr(original, '_native_v62_bridge', False):
            return
        standard = (getattr(original, '__module__', '') == 'diffusers.models.modeling_utils'
                    and getattr(original, '__name__', '') == '_gradient_checkpointing_func')
        explicit = (isinstance(original, partial) and original.func is torch_checkpoint
                    and original.keywords.get('use_reentrant') is False)
        if not (standard or explicit):
            raise ValueError('Native control requires non-reentrant checkpointing')

        @wraps(original)
        def checkpoint_block(block, *args):
            execution = self._native_v62_execution.get()
            if execution is None:
                return original(block, *args)
            return self._native_checkpoint_block(original, block, execution, *args)

        checkpoint_block._native_v62_bridge = True
        self._gradient_checkpointing_func = checkpoint_block

    def _native_checkpoint_block(self, checkpoint, block, execution, *args):
        return checkpoint(partial(block, native_v62_execution=execution), *args)

    def forward(self,*args,native_full_control=None,native_full_options=None,native_valid_mask=None,
                native_conv_input_gate=True,native_enabled=True,native_reference_roles=None,native_poselink_strength=1.,native_reference_canvas_ids=(),**kwargs):
        if self._native_v62_execution.get() is not None: raise RuntimeError('Reentrant V6.2 forward unsupported')
        if 'native_geometry' in kwargs or getattr(self,'_pic_edit_qwen21_control_active',False): raise ValueError('Do not stack V6.2 and another control installer')
        binding=self._native_v62_binding.get()
        if binding is not None:
            if native_full_control is not None: raise ValueError('Duplicate V6.2 binding')
            native_full_control=binding.control;native_full_options=binding.options
            native_valid_mask=binding.valid_mask;native_conv_input_gate=binding.conv_input_gate
            native_reference_roles=binding.reference_roles;native_poselink_strength=binding.poselink_strength
            native_reference_canvas_ids=binding.reference_canvas_ids
        import math
        if type(native_poselink_strength) not in (int,float) or not math.isfinite(native_poselink_strength) or native_poselink_strength<0:
            raise ValueError('Finite nonnegative V6 PoseLink strength required')
        options=native_full_options or NativeControlOptionsV5();options.validate()
        if native_enabled:
            if not isinstance(native_full_control,PreparedNativeFullControlV62): raise ValueError('Prepared V6.2 conditions required')
            native_full_control.validate()
            if any(m['options']!=asdict(options) for m in native_full_control.metadata): raise ValueError('Prepared options differ; re-encode when enabled modalities change')
        bound=self._native_v62_signature.bind(self,*args,**kwargs);bound.apply_defaults()
        features=None if native_full_control is None else native_full_control.body
        body=_prepare_execution(self,bound.arguments,features,native_enabled,native_valid_mask,1.,native_conv_input_gate)
        static=[];config=self._native_v62_config
        if native_enabled and config.local_mode=='static' and native_full_control.local is not None:
            for layer in config.injection_layers:
                value=features.geometry
                for family,regions in self._native_v62_local_regions:
                    if not getattr(options,family) or getattr(options,family+'_strength')==0: continue
                    delta=getattr(self,'native_v62_'+family).static_delta_v5(native_full_control.local,
                        layer=layer,sigma=body.sigma,target_hw=features.target_token_hw,regions=regions,
                        strength=self.native_v62_strength,options=options)
                    value=_IdentitySafeAdd.apply(value,delta)
                static.append(self.native_body.prepare_geometry(replace(features,geometry=value),
                    conv_input_valid=(body.valid_mask!=0) if native_conv_input_gate and body.valid_mask is not None else None))
        layout=None
        if native_enabled and native_poselink_strength:
            roles=tuple(native_reference_roles or ())
            ids=tuple(native_reference_canvas_ids)
            if (len(ids)!=len(roles) or any(not isinstance(v,str) or not v for v in ids)
                    or any(v!=native_full_control.pose.canvas_ids[0] for v,r in zip(ids,roles)
                           if r not in ('source','source_a','source_b','source_face'))):
                raise ValueError('V6.2 Pose reference Canvas differs from prepared geometry Canvas')
            layout=build_pose_layout(self,bound.arguments['img_mask'],bound.arguments['img_shapes'],roles)
            if not torch.equal(layout.target_mask.to(body.target_mask.device),body.target_mask):
                raise ValueError('PoseLink and Native Body target token layout differ')
        if torch.is_grad_enabled() and self.gradient_checkpointing:
            self._install_native_checkpoint_bridge()
        execution=Execution(body,native_full_control,options,tuple(static),layout,native_poselink_strength);token=self._native_v62_execution.set(execution)
        try:
            return super().forward(*args,**kwargs)
        finally:
            self._native_v62_execution.reset(token)


def _validate_native_installation(model, runtime):
    from diffusers.models.transformers.transformer_qwenimage21 import QwenImage21Transformer2DModel
    from .runtime import NativeFullRuntimeV62
    if not isinstance(model,QwenImage21Transformer2DModel) or not isinstance(runtime,NativeFullRuntimeV62): raise ValueError('Native Qwen21 and V6.2 required')
    if any(hasattr(model, name) for name in ('native_body', 'control_blocks', 'contact_hand_adapter')):
        raise ValueError('Install Native control once on a clean Qwen')
    if not model.config.causal_condition or model.inner_dim!=runtime.config.hidden_dim or len(model.transformer_blocks)!=runtime.config.num_layers:
        raise ValueError('Native causal Qwen21 dimensions differ')
    if any(p.dtype!=torch.float32 for p in runtime.parameters()): raise ValueError('Keep V6.2 modules FP32')


def _attach_native_control(model, runtime, transformer_mixin):
    before=dict(model.named_parameters());flags={id(p):p.requires_grad for p in runtime.parameters()};signature=inspect.signature(type(model).forward)
    model.requires_grad_(False)
    for name,module in (('native_body',runtime.body),('native_v62_face',runtime.face_controller),('native_v62_hand',runtime.hand_controller),
                        ('native_v62_interaction',runtime.interaction_head),('native_v62_strength',runtime.strength),('native_v62_poselink',runtime.poselink)):
        if module is not None: model.add_module(name,module)
    for p in runtime.parameters(): p.requires_grad_(flags[id(p)])
    model._native_v62_config=runtime.config;model._native_v62_signature=signature
    model._native_v62_execution=ContextVar('native_v62_execution_'+str(id(model)),default=None)
    model._native_v62_binding=ContextVar('native_v62_binding_'+str(id(model)),default=None)
    model._native_v62_local_regions=(('face',(0,1)),)
    if runtime.hand_controller is not None:
        model._native_v62_local_regions+=(('hand',(2,3,4,5)),)
    model.__class__=type(transformer_mixin.__name__+type(model).__name__,(transformer_mixin,type(model)),{})
    for i,block in enumerate(model.transformer_blocks):
        block._native_v62_owner=weakref.ref(model);block._native_v62_layer=i
        block.__class__=type('NativeFullV62'+type(block).__name__,(BlockMixin,type(block)),{})
    after=dict(model.named_parameters())
    if any(after[n] is not p for n,p in before.items()): raise RuntimeError('A base Qwen parameter was replaced')
    return {'architecture':'native_full_v62','batch_size':1,'kv_cache':False,'new_qwen_tokens':0,
            'shared_query':'Body+Interaction','base_frozen':True,'requires_grad_preserved':True,'local_mode':runtime.config.local_mode}


def install_native_full_v62(model, runtime):
    _validate_native_installation(model, runtime)
    if runtime.hand_controller is None:
        raise ValueError('Use the installation entry point for this Native runtime')
    return _attach_native_control(model, runtime, TransformerMixin)


@contextmanager
def bind_native_full_v62(model,control,*,options=None,valid_mask=None,conv_input_gate=True,reference_roles=(),poselink_strength=1.,reference_canvas_ids=()):
    if not isinstance(model,TransformerMixin) or model._native_v62_binding.get() is not None: raise ValueError('Clean installed V6.2 binding required')
    token=model._native_v62_binding.set(Binding(control,options or NativeControlOptionsV5(),valid_mask,conv_input_gate,tuple(reference_roles),poselink_strength,tuple(reference_canvas_ids)))
    try: yield model
    finally: model._native_v62_binding.reset(token)
