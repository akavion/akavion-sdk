"""Actual C++ hooks with source-shaped Python doubles; no framework packages.

Selected veRL method/helper bodies use code objects compiled from hash-pinned
public source files. Package imports, TensorDict, tensors, workers and Ray are
explicit doubles. This is not real tensor, Ray, distributed or GPU evidence.
"""
import ast
import copy
import builtins
import dataclasses
from contextlib import nullcontext
import functools
import importlib
import importlib.metadata
import math
from pathlib import Path
import pickle
import sys
import types
import unittest

MODULE_DIR, SOURCE_ROOT = map(Path, sys.argv[1:3])
del sys.argv[1:3]
sys.path[:0] = [str(MODULE_DIR), str(Path(__file__).resolve().parents[1])]
import _akavion_verl_cpp as cpp
import akavion_verl_bridge as bridge


def can_return_tuple(func):
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)
    return wrapper


def _inject_tracing_into_class():
    def span_wrapper(method):
        @functools.wraps(method)
        def _resume_span(*args, **kwargs):
            return method(*args, **kwargs)
        return _resume_span
    return span_wrapper


class Attr(dict):
    def __getattr__(self, key):
        try:return self[key]
        except KeyError:raise AttributeError(key) from None
    def __setattr__(self, key, value): self[key] = value


def attrs(value):
    if isinstance(value, dict): return Attr({key: attrs(val) for key, val in value.items()})
    if isinstance(value, list): return [attrs(val) for val in value]
    return value


def plain(value):
    if isinstance(value, dict): return {key: plain(val) for key, val in value.items()}
    if isinstance(value, list): return [plain(val) for val in value]
    return value


def fake_module(name, file=None):
    if name in sys.modules: return sys.modules[name]
    result = types.ModuleType(name)
    result.__file__ = str(file or SOURCE_ROOT.joinpath(*name.split('.')).with_suffix('.py'))
    result.__path__ = []
    sys.modules[name] = result
    if '.' in name:
        parent, child = name.rsplit('.', 1)
        setattr(fake_module(parent), child, result)
    return result


def code(root, path, qualname):
    top = compile((root / path).read_bytes(), str((root / path).resolve()), 'exec', dont_inherit=True)
    def find(node):
        if node.co_qualname == qualname: return node
        for child in node.co_consts:
            if isinstance(child, types.CodeType):
                found = find(child)
                if found is not None: return found
    return find(top)


def upstream(modname, qualname):
    mod = fake_module(modname)
    fn = types.FunctionType(code(SOURCE_ROOT, modname.replace('.', '/') + '.py', qualname), mod.__dict__)
    fn.__qualname__ = qualname
    # Preserve source literal defaults as well as the exact code object. No
    # annotations, imports, decorator factories or package modules execute.
    node=ast.parse(Path(mod.__file__).read_bytes())
    for part in qualname.split('.'):
        node=next(child for child in node.body if getattr(child,'name',None)==part)
    fn.__defaults__=tuple(ast.literal_eval(value) for value in node.args.defaults) or None
    fn.__kwdefaults__={arg.arg:ast.literal_eval(value) for arg,value in zip(node.args.kwonlyargs,node.args.kw_defaults) if value is not None} or None
    if '.' in qualname:
        cls, key = qualname.split('.')
        if not hasattr(mod, cls): setattr(mod, cls, type(cls, (), {'__module__': modname}))
        setattr(getattr(mod, cls), key, fn)
    else: setattr(mod, qualname, fn)
    return fn


class Scalar(int):
    def item(self): return int(self)


class Number(float):
    def detach(self):return self
    def item(self):return float(self)
    def backward(self):pass
    def __mul__(self,other):return Number(float(self)*other)
    __rmul__=__mul__
    def __truediv__(self,other):return Number(float(self)/other)
    def clamp(self,min=None,max=None):return Number(builtins.max(min,float(self)) if min is not None else float(self))


def tensor_map(value,fn):
    if isinstance(value,list):return [tensor_map(child,fn) for child in value]
    return fn(value)


def tensor_zip(a,b,fn):
    if isinstance(a,list):return [tensor_zip(v,b[i] if isinstance(b,list) else b,fn) for i,v in enumerate(a)]
    return fn(a,b)


def flatten(value):
    return [n for child in value for n in flatten(child)] if isinstance(value,list) else [value]


PADDED_OLD=[]


class Tensor:
    is_nested = False
    def __init__(self, rows, detached=False): self.rows, self.detached = rows, detached
    @property
    def ndim(self): return 2 if self.rows and isinstance(self.rows[0], list) else 1
    @property
    def shape(self): return (len(self.rows), len(self.rows[0])) if self.ndim == 2 else (len(self.rows),)
    def __iter__(self): return iter(self.rows)
    def __getitem__(self, index):
        if isinstance(index, tuple):
            row, column = index
            return Tensor(self.rows[row][column], self.detached)
        val = self.rows[index]
        return Tensor(val, self.detached) if isinstance(val, list) else Scalar(val)
    def diff(self): return Tensor([b-a for a,b in zip(self.rows, self.rows[1:])])
    def max(self): return Scalar(max(self.rows))
    def cumsum(self, dim=0):
        total=0; result=[]
        for item in self.rows: total+=item; result.append(total)
        return Tensor(result)
    def __add__(self, other): return Tensor(tensor_zip(self.rows,other.rows if isinstance(other,Tensor) else other,lambda a,b:a+b))
    def __sub__(self, other): return Tensor(tensor_zip(self.rows,other.rows if isinstance(other,Tensor) else other,lambda a,b:a-b))
    def __mul__(self, other): return Tensor(tensor_zip(self.rows,other.rows if isinstance(other,Tensor) else other,lambda a,b:a*b))
    def __neg__(self):return Tensor(tensor_map(self.rows,lambda a:-a))
    def __lt__(self,other):return Tensor(tensor_map(self.rows,lambda a:a<other))
    def float(self):return self
    def eq(self, value): return Tensor([v==value for v in self.rows])
    def any(self): return any(self.rows)
    def detach(self): return Tensor(copy.deepcopy(self.rows), True)
    def to(self, *args, **kwargs): return self
    def tolist(self): return copy.deepcopy(self.rows)
    def sum(self):return Number(sum(flatten(self.rows)))


class Nested:
    is_nested = True
    def __init__(self, rows, detached=False): self.rows, self.detached = rows, detached
    def values(self): return Tensor([val for row in self.rows for val in row], self.detached)
    def offsets(self):
        offsets=[0]
        for row in self.rows: offsets.append(offsets[-1]+len(row))
        return Tensor(offsets)
    def padded(self):
        width=max(map(len,self.rows))
        return Tensor([row+[0]*(width-len(row)) for row in self.rows], self.detached)


class TD(dict):
    on_pad=None
    def __init__(self, values, rows=2, batch_size=None): super().__init__(values); self.shape=(rows if batch_size is None else batch_size,)
    def cpu(self): return self
    def clone(self, recurse=False): return TD(dict(self), self.shape[0])
    def select(self, *keys): return TD({key:self[key] for key in keys}, self.shape[0])
    def to_padded_tensor(self):
        if TD.on_pad is not None and all(key in self for key in ['old_log_probs','advantages','response_mask']):TD.on_pad()
        out=TD({k:(v.padded() if isinstance(v,Nested) else v) for k,v in self.items()},self.shape[0])
        if 'old_log_probs' in out:PADDED_OLD.append(out['old_log_probs'])
        return out


class LlamaConfig:
    def to_dict(self): return {'rope_parameters':{'rope_type':'default','rope_theta':10000.0},**self.values}


class LlamaForCausalLM:
    def __init__(self):
        self._forward_hooks={}; self._forward_pre_hooks={}; self._backward_hooks={}
    def named_modules(self): return [('',self)]
    def forward(self, value): return value


DenseModel = LlamaForCausalLM

def setup_doubles():
    # Refuse accidental consumption of an installed framework. Everything below
    # is a local test object, and no third-party dependency is executed.
    assert not any(name in sys.modules for name in ['torch','ray','tensordict','transformers','verl'])
    verl=fake_module('verl', SOURCE_ROOT/'verl/__init__.py')
    for path in cpp.source_pins():
        if path.endswith('.py') and path.startswith('verl/') and not path.endswith('__init__.py'):
            fake_module(path[:-3].replace('/','.'))
    for mod,cls,methods in [
        ('verl.trainer.ppo.v1.trainer_base','PPOTrainer',['__init__','_build_replay_buffer','_resolve_filter_groups_metric','_init_dataloader','_load_checkpoint','_reissue_inflight_prompts','_submit_batch_to_rollout','_get_required_batch_multiple','_balance_batch','_compute_old_log_prob','_compute_ref_log_prob','_compute_advantage','_update_actor','_step_once']),
        ('verl.workers.engine_workers','ActorRolloutRefWorker',['set_loss_fn','update_actor']),
        ('verl.workers.engine_workers','TrainingWorker',['train_mini_batch','train_batch','set_loss_fn']),
        ('verl.workers.engine.base','BaseEngine',['train_batch']),
    ]:
        for name in methods: upstream(mod,cls+'.'+name)
    losses=fake_module('verl.workers.utils.losses')
    upstream(losses.__name__,'ppo_loss')
    padding=fake_module('verl.workers.utils.padding')
    for name in ['no_padding_2_padding','response_to_nested','response_from_nested']: upstream(padding.__name__,name)
    torch=fake_module('torch',Path(__file__))
    torch.Tensor=(Tensor,Nested);torch.__version__='2.11.0+cpu'; torch.float32='float32'; torch.jagged='jagged'
    torch.stack=lambda rows,dim=0:Tensor([row.rows for row in rows],all(row.detached for row in rows))
    torch.full_like=lambda tensor,value,dtype:Nested([[value]*len(row) for row in tensor.rows])
    torch.nested=types.SimpleNamespace(as_nested_tensor=lambda rows,layout:Nested([r.rows for r in rows],all(r.detached for r in rows)))
    nn=fake_module('torch.nn',Path(__file__))
    nn.Module=DenseModel
    model_mod=fake_module('transformers.models.llama.modeling_llama',Path(__file__).resolve())
    DenseModel.__module__=model_mod.__name__
    DenseModel.forward=types.FunctionType(code(Path(__file__).resolve().parent,Path(__file__).name,'LlamaForCausalLM.forward'),model_mod.__dict__)
    DenseModel.__name__='LlamaForCausalLM'
    generic=fake_module('transformers.utils.generic',Path(__file__).resolve())
    generic.functools=functools
    factory=types.FunctionType(code(Path(__file__).resolve().parent,Path(__file__).name,'can_return_tuple'),generic.__dict__)
    DenseModel.forward=factory(DenseModel.forward)
    model_mod.LlamaForCausalLM=DenseModel
    cfg_mod=fake_module('transformers.models.llama.configuration_llama',Path(__file__).resolve())
    LlamaConfig.__module__=cfg_mod.__name__
    LlamaConfig.to_dict=types.FunctionType(code(Path(__file__).resolve().parent,Path(__file__).name,'LlamaConfig.to_dict'),cfg_mod.__dict__)
    cfg_mod.LlamaConfig=LlamaConfig
    for name,version in [('transformers','5.9.0'),('ray','2.55.1'),('tensordict','0.10.0')]: fake_module(name,Path(__file__)).__version__=version
    fake_module('tensordict').TensorDict=TD
    omega=fake_module('omegaconf',Path(__file__))
    omega.__version__='2.3.1'
    fake_module('hydra',Path(__file__)).__version__='1.3.3'
    original_distribution=importlib.metadata.distribution
    importlib.metadata.distribution=lambda name:(types.SimpleNamespace(version='0.1.9.dev0',read_text=lambda filename:'{"vcs_info":{"commit_id":"434f8c476b4be24bc087e6e95070e64efcc739f9"}}') if name=='transferqueue' else original_distribution(name))
    omega.OmegaConf=types.SimpleNamespace(is_config=lambda obj:isinstance(obj,Attr),to_container=lambda obj,**kw:plain(obj),resolve=lambda cfg:None,set_struct=lambda *args:None,select=lambda *args:None)
    tu=fake_module('verl.utils.tensordict_utils')
    tu.get=lambda data,key,default=None:data.get(key,default)
    tu.get_non_tensor_data=lambda data,key,default=None:data.get(key,default)
    padding.tu=tu; padding.torch=torch
    padding.F=types.SimpleNamespace(pad=lambda tensor,pad:Tensor(tensor.rows+[0]*pad[-1],tensor.detached))
    policy_calls=[]
    core=fake_module('verl.trainer.ppo.core_algos')
    for name in ['get_policy_loss_fn','compute_policy_loss_vanilla','agg_loss','kl_penalty']:upstream(core.__name__,name)
    core.POLICY_LOSS_REGISTRY={'vanilla':core.compute_policy_loss_vanilla}
    core.AlgoConfig=type('AlgoConfig',(),{})
    core.torch=torch
    def masked_sum(tensor,mask):return Number(sum(a*b for a,b in zip(flatten(tensor.rows),flatten(mask.rows))))
    core.verl_F=types.SimpleNamespace(masked_sum=masked_sum,masked_mean=lambda tensor,mask:Number(masked_sum(tensor,mask)/sum(flatten(mask.rows))))
    torch.clamp=lambda tensor,min,max:Tensor(tensor_map(tensor.rows,lambda a:builtins.min(builtins.max(a,min),max)))
    torch.exp=lambda tensor:Tensor(tensor_map(tensor.rows,math.exp))
    torch.maximum=lambda a,b:Tensor(tensor_zip(a.rows,b.rows,max))
    torch.min=lambda a,b:Tensor(tensor_zip(a.rows,b.rows,min))
    torch.gt=lambda a,b:Tensor(tensor_zip(a.rows,b.rows,lambda x,y:x>y))
    torch.where=lambda cond,a,b:Tensor([[x if choice else y for choice,x,y in zip(cr,ar,br)] for cr,ar,br in zip(cond.rows,a.rows,b.rows)])
    class Metric:
        def __init__(self,**kwargs): self.kwargs=kwargs
        @staticmethod
        def from_dict(value,**kwargs): return value
    losses.no_padding_2_padding=padding.no_padding_2_padding
    losses.get_policy_loss_fn=core.get_policy_loss_fn
    losses.agg_loss=core.agg_loss;losses.kl_penalty=core.kl_penalty
    losses.Metric=Metric
    losses.AggregationType=types.SimpleNamespace(MEAN='mean',SUM='sum')
    class Timer:
        last=0.0
        def __init__(self,**kwargs):pass
        def __enter__(self):return self
        def __exit__(self,*args):pass
    workers=fake_module('verl.workers.engine_workers')
    workers.maybe_fix_3d_position_ids=lambda data:None
    workers.Timer=Timer;workers.tu=tu;workers.NonTensorData=lambda value:value;workers.torch=torch
    workers.Metric=Metric
    torch.profiler=types.SimpleNamespace(record_function=lambda name:nullcontext())
    tu.pop=lambda data,key,default=None:data.pop(key,default)
    tu.assign_non_tensor=lambda data,**kwargs:data.update(kwargs)
    tu.make_iterator=lambda data,**kwargs:iter([data])
    tu.get_tensordict=lambda tensor_dict,non_tensor_dict:TD(non_tensor_dict,rows=0)
    fake_module('verl.workers.engine.base').maybe_fix_3d_position_ids=lambda data:None
    config_type=dataclasses.make_dataclass('FSDPActorConfig',[
        (name,object,dataclasses.field(default=None)) for name in [
            'ppo_epochs','ppo_mini_batch_size','ppo_micro_batch_size_per_gpu','entropy_coeff','calculate_entropy',
            'calculate_sum_pi_squared','loss_agg_mode','use_kl_loss','kl_loss_coef','kl_loss_type','clip_ratio',
            'clip_ratio_low','clip_ratio_high','clip_ratio_c','use_dynamic_bsz','loss_scale_factor','policy_loss',
            'global_batch_info','model_config']])
    config_type.get=lambda self,key,default=None:getattr(self,key,default)
    fake_module('verl.workers.config').FSDPActorConfig=config_type
    distill=upstream('verl.trainer.distillation.losses','is_distillation_enabled')
    fake_module('verl.trainer.distillation').is_distillation_enabled=distill
    registry=fake_module('verl.trainer.ppo.v1.trainer_base')
    registry.TRAINER_REGISTRY={}
    upstream(registry.__name__,'register_trainer')
    upstream(registry.__name__,'get_trainer_cls')
    class ReplayBuffer:
        def __init__(self,**kwargs):self.kwargs=kwargs
        def sample(self,**kwargs):return Meta(),{}
    class ReplayBufferAsync(ReplayBuffer):pass
    registry.ReplayBuffer=ReplayBuffer;registry.ReplayBufferAsync=ReplayBufferAsync
    registry.need_critic=lambda cfg:False
    registry.need_reference_policy=lambda cfg:True
    registry.need_teacher_policy=lambda cfg:False
    registry.build_checkpoint_callback=lambda cfg:None
    registry.RolloutMoELoadBalanceMetricsAccumulator=lambda **kwargs:None
    registry.marked_timer=lambda *args,**kwargs:nullcontext()
    registry.response_from_nested=padding.response_from_nested
    registry.response_to_nested=padding.response_to_nested
    registry.TensorDict=TD;registry.agg_loss=core.agg_loss
    registry.math=math;registry.torch=torch
    torch.int64='int64';torch.tensor=lambda rows,**kwargs:Tensor(rows)
    def upsample(value,multiple,eos):
        assert len(value)%multiple==0
        return value
    registry.upsample_batch_to_divisible_size=upsample
    registry.calculate_workload=lambda values:values
    registry.get_seqlen_balanced_partitions=lambda values,k_partitions,**kwargs:[list(range(len(values.rows)))]
    registry.log_seqlen_unbalance=lambda **kwargs:{}
    registry.np=types.SimpleNamespace(array=lambda values,**kwargs:values)
    class DataProto:
        def __init__(self,batch):self.batch=batch;self.non_tensor_batch={}
    registry.DataProto=DataProto
    def advantage(data,**kwargs):
        # Explicit advantage math double; actual pinned pipeline/body and
        # metadata replacement run, but no real GRPO tensor claim is made.
        data.batch['advantages']=Tensor([[1,1],[1,1]])
        data.batch['returns']=Tensor([[1,1],[1,1]])
        return data
    registry.compute_advantage_for_multi_trajectories=advantage
    registry.create_rl_dataset=lambda *args,**kwargs:list(range(8))
    registry.create_rl_sampler=lambda *args:None
    registry.collate_fn=lambda val:val
    registry.open_dict=lambda cfg:nullcontext()
    registry.OmegaConf=omega.OmegaConf
    registry.logger=types.SimpleNamespace(info=lambda *args:None,warning=lambda *args:None)
    class Loader:
        def __init__(self,**kwargs):self.kwargs=kwargs
        def __len__(self):return 4
    registry.StatefulDataLoader=Loader
    registry.os=__import__('os');registry.torch=torch
    registry._tq_supports_checkpoint=lambda:True
    class Sync(registry.PPOTrainer):
        _add_prompts_to_generate=lambda *args:None
        def _init_resource_pool_mgr(self):pass
        def init(self):
            self.tokenizer=None;self.processor=None
            self._init_dataloader()
            if Sync.init_extra:Sync.init_extra(self)
        def fit(self,*args):
            if Sync.fit_extra:return Sync.fit_extra(self)
        init_extra=None
        fit_extra=None
        on_sample_begin=lambda self:None
        on_sample_end=lambda self:None
    fake_module('verl.trainer.ppo.v1.trainer_sync').PPOTrainerSync=Sync
    registry.TRAINER_REGISTRY['sync']=Sync
    fake_module('verl.trainer.ppo.v1').get_trainer_cls=registry.get_trainer_cls
    main=fake_module('verl.trainer.main_ppo')
    for method in ['__init__','run']:upstream(main.__name__,'TaskRunnerV1.'+method)
    main.TaskRunnerV1.init_agent_loop_manager=lambda self:None
    tracing=fake_module('ray.util.tracing.tracing_helper',Path(__file__).resolve())
    tracing.functools=functools
    span_factory=types.FunctionType(code(Path(__file__).resolve().parent,Path(__file__).name,'_inject_tracing_into_class'),tracing.__dict__)()
    main.TaskRunnerV1.run=span_factory(main.TaskRunnerV1.run)
    main.TaskRunnerV1.__init__=span_factory(main.TaskRunnerV1.__init__)
    main.TaskRunnerV1.__ray_metadata__=types.SimpleNamespace(modified_class=main.TaskRunnerV1)
    main.configure_verl_logging=lambda:None;main.pprint=lambda *args:None
    main.OmegaConf=omega.OmegaConf
    decorators=fake_module('verl.single_controller.base.decorator')
    decorators.Dispatch=types.SimpleNamespace(ONE_TO_ALL='all')
    decorators.register=lambda **kwargs:lambda fn:fn
    decorators.make_nd_compute_dataproto_dispatch_fn=lambda **kwargs:'actor'
    fake_module('ray').remote=lambda cls:cls
    registry.is_distillation_enabled=distill
    registry.rename_dict=lambda values,prefix:{prefix+key:value for key,value in values.items()}
    registry.reduce_metrics=lambda values:values
    return types.SimpleNamespace(verl=verl,torch=torch,config_type=config_type,policy_calls=policy_calls,workers=fake_module('verl.workers.engine_workers'),losses=losses)


DOUBLES=setup_doubles()


def worker(rank=0,world=1):
    actor={'ppo_epochs':1,'ppo_mini_batch_size':2,'ppo_micro_batch_size_per_gpu':2,
           'entropy_coeff':0.0,'calculate_entropy':False,'calculate_sum_pi_squared':False,
           'loss_agg_mode':'token-mean','use_kl_loss':False,'kl_loss_coef':0.0,'kl_loss_type':'k3',
           'clip_ratio':0.2,'clip_ratio_low':None,'clip_ratio_high':None,'clip_ratio_c':3.0,
           'use_dynamic_bsz':False,'loss_scale_factor':None,'policy_loss':{'loss_mode':'vanilla'},'strategy':'fsdp','use_torch_compile':False,'data_loader_seed':42,'shuffle':False}
    raw=attrs({'actor':actor,'model':{'trust_remote_code':False,'use_remove_padding':False,'use_fused_kernels':False},
               'rollout':{'n':1,'temperature':1.0,'calculate_log_probs':False,'log_prob_micro_batch_size_per_gpu':2,'log_prob_use_dynamic_bsz':False,'log_prob_max_token_len_per_gpu':100}})
    model_config=Attr(trust_remote_code=False,lora_rank=0,mtp=Attr(enable=False),hf_config=LlamaConfig())
    engine_config=Attr(strategy='fsdp',forward_only=False,ulysses_sequence_parallel_size=1,
                       use_torch_compile=False,use_dynamic_bsz=False,use_remove_padding=False,use_fused_kernels=False,
                       infer_micro_batch_size_per_gpu=2,micro_batch_size_per_gpu=2,max_token_len_per_gpu=100)
    model_config.hf_config.values={'model_type':'llama','attention_dropout':0.0}
    engine_mod=fake_module('verl.workers.engine.fsdp.transformer_impl')
    if not hasattr(engine_mod,'FSDPEngineWithLMHead'):
        base=fake_module('verl.workers.engine.base').BaseEngine
        class Engine(base):
            def get_data_parallel_size(self):return self.world
            def get_data_parallel_rank(self):return self.rank
            def train_mode(self,**kwargs):return nullcontext()
            def is_mp_src_rank_with_outputs(self):return False
            def optimizer_zero_grad(self):self.events.append('zero')
            def optimizer_step(self):self.events.append('step');return 1.0
            def lr_scheduler_step(self):return 1e-6
            def forward_backward_batch(self,data,loss_function,forward_only):
                self.events.append('forward')
                result=loss_function(model_output=self.model_output,data=data)
                return {'metrics':{},'loss':[result[0]],'model_output':{}}
        engine_mod.FSDPEngineWithLMHead=Engine
    engine=engine_mod.FSDPEngineWithLMHead()
    engine.rank=rank;engine.world=world;engine.events=[]
    engine.model_output={'log_probs':Nested([[99,10,20],[99,30,40]])}
    engine.model_config=model_config;engine.module=DenseModel();engine.module.config=model_config.hf_config
    engine.engine_config=engine_config;engine.optimizer_config=Attr(lr=1e-6)
    loss_cfg=DOUBLES.config_type(**{key:val for key,val in actor.items() if key in {f.name for f in dataclasses.fields(DOUBLES.config_type)}})
    loss_cfg.model_config=model_config; loss_cfg.global_batch_info={}
    actor_worker=DOUBLES.workers.TrainingWorker()
    actor_worker.engine=engine; actor_worker.engine_config=engine_config
    actor_worker.model_config=model_config;actor_worker.profiler=types.SimpleNamespace(step=lambda:None)
    actor_worker.loss_fn=functools.partial(DOUBLES.losses.ppo_loss,config=loss_cfg)
    obj=DOUBLES.workers.ActorRolloutRefWorker()
    obj.config=raw; obj.actor=actor_worker; obj._is_actor=True;obj.rank=rank;obj.world_size=world
    return obj


def contract(obj,lease='a'*32,world=1):
    import json
    rollout={key:obj.config.rollout.get(key) for key in ['n','temperature','log_prob_micro_batch_size_per_gpu','log_prob_use_dynamic_bsz','log_prob_max_token_len_per_gpu']}
    snapshot={'actor':plain(obj.config.actor),'model':plain(obj.config.model),'rollout':plain(rollout)}
    return dict(schema='akavion.verl-worker-contract.v1',lease_id=lease,config=json.dumps(snapshot,sort_keys=True,separators=(',',':')),observe=False,world_size=world)


def batch(lease='a'*32,generation=1):
    return TD({'prompts':Nested([[1],[1]]),'responses':Nested([[2,3],[2,3]]),'response_mask':Nested([[1,1],[1,1]]),
               'old_log_probs':Nested([[float('nan')]*2]*2),'advantages':Nested([[1,1],[1,1]]),
               'dp_size':1,'batch_num_tokens':4,'global_batch_size':2,'epochs':1,'mini_batch_size':2,
               'akavion_verl_generation':{'lease_id':lease,'generation':generation}})


class Group:
    def __init__(self,workers):
        self.workers=workers;self.world_size=len(workers);self.corrupt=False;self.baseline_calls=0
        self._dispatch_info={'actor':list(range(len(workers)))}
    def akavion_prepare(self,value):
        reports=[cpp.prepare_worker(w,value) for w in self.workers]
        if self.corrupt:reports[-1]['rank']=0
        return reports
    def akavion_arm(self,*args):return [cpp.arm_worker(w,*args) for w in self.workers]
    def akavion_release(self,value):return [cpp.release_worker(w,value) for w in self.workers]
    def compute_log_prob(self,value):
        self.baseline_calls+=1
        if getattr(self,'fail_baseline',False):
            raise RuntimeError('synthetic Baseline forward reached; no tensor computation claimed')
        self.store.fields.update(log_probs=Nested([[99,10,20],[99,30,40]]),entropy=Nested([[0,0,0],[0,0,0]]))
        return Meta()
    def update_actor(self,value):
        for w in self.workers:
            td=self.store.get(keys=value.keys,partition_id=value.partition_id)
            td.update(value.extra_info)
            td.update(dp_size=1,batch_num_tokens=4)
            cpp.update_worker(w,td,w.update_actor)
        return TD({'metrics':{'mfu':0.0}},rows=0)
    def compute_ref_log_prob(self,value):
        self.store.fields['log_probs']=Nested([[99,10,20],[99,30,40]])
        return Meta()


def trainer(group):
    import os
    raw=copy.deepcopy(group.workers[0].config)
    cfg=attrs({'actor_rollout_ref':raw,'trainer':{'use_v1':True,'critic_warmup':0,'total_epochs':1,'total_training_steps':None,'resume_mode':'resume_path','resume_from_path':'/source-shaped/global_step_1','del_local_ckpt_after_load':False,'v1':{'trainer_mode':'sync','sampler':{'custom_sampler':None,'max_off_policy_threshold':0,'max_off_policy_strategy':'drop','sampler_kwargs':{}},'sync':{'parameter_sync_step':1}}},
               'algorithm':{'adv_estimator':'grpo','use_kl_in_reward':False,'rollout_correction':None,'gamma':1.0,'lam':1.0},'data':{'train_batch_size':2,'gen_batch_size':2,'train_files':[],'val_files':[],'dataloader_num_workers':0,'val_batch_size':2},'transfer_queue':{'enable':True}})
    typ=bridge.register()
    obj=typ(cfg);obj.actor_rollout_wg=group;obj.ref_policy_wg=group
    obj.global_steps=1;obj.ref_in_actor=False
    obj.reward_loop_manager=types.SimpleNamespace(reward_loop_worker_handles=[])
    obj.tokenizer=types.SimpleNamespace(eos_token_id=0)
    return obj


class Meta:
    def __init__(self,rows=2):
        self.rows=rows;self.keys=['synthetic-'+str(i) for i in range(rows)]
        self.partition_id='train';self.extra_info={'temperature':1.0}
        self.tags=[{'seq_len':3,'is_padding':False} for _ in self.keys]
    def __len__(self):return self.rows
    def reorder(self,indices):
        self.keys=[self.keys[i] for i in indices];self.tags=[self.tags[i] for i in indices]


class Store:
    """TransferQueue-shaped custody: every put returns FRESH empty metadata."""
    def __init__(self,group):
        self.group=group;group.store=self
        self.fields=dict(batch());self.fields.pop('akavion_verl_generation')
        self.fields.update(uid=Tensor([1,2]),rm_scores=Nested([[1,1],[1,1]]))
        self.writes=[];self.outputs=[]
        tq=fake_module('transfer_queue',Path(__file__))
        tq.kv_batch_get=self.get;tq.kv_batch_put=self.put
        tq.init=lambda cfg:None;tq.close=lambda:None
        DOUBLES.verl.trainer.ppo.v1.trainer_base.tq=tq
    def get(self,keys,partition_id,select_fields=None):
        assert keys==Meta().keys and partition_id=='train'
        return TD({key:val for key,val in self.fields.items() if select_fields is None or key in select_fields})
    def put(self,keys,partition_id,fields=None,**kwargs):
        assert keys==Meta().keys and partition_id=='train'
        if fields is not None:self.fields.update(fields)
        self.writes.append(set(fields or {}));out=Meta();out.extra_info={}
        self.outputs.append(out)
        return out


class HookContracts(unittest.TestCase):
    def test_composed_engine_install_sequence_restore_and_capabilities(self):
        import os
        from unittest.mock import patch
        engine_mod=fake_module('verl.workers.engine.fsdp.transformer_impl')
        original=worker().actor.engine.__class__.forward_backward_batch
        canonical=upstream(engine_mod.__name__,'FSDPEngine.forward_backward_batch')
        engine_mod.FSDPEngineWithLMHead.forward_backward_batch=canonical
        try:
            with patch.dict(os.environ,AKAVION_STRATEGY='composed_exact'):
                def setup(world=1):
                    w=worker(world=world)
                    w.actor.engine.scaler=None
                    w.actor.engine_config.use_orig_params=True
                    c=contract(w,world=world);c['strategy']='composed_exact'
                    return w,c
                w,c=setup()
                report=cpp.prepare_worker(w,c)
                self.assertEqual(report['packing_counts']['packed_windows'],0)
                self.assertIs(w.actor.engine.forward_backward_batch.func,bridge.forward_backward)
                with self.assertRaisesRegex(ValueError,'verl_packing_sequence'):
                    cpp.engine_batch(batch(),w.actor.loss_fn,False,w.actor.engine.forward_backward_batch.keywords['lease_id'])
                ack=cpp.release_worker(w,'a'*32)
                self.assertEqual(ack['packing_counts']['gradient_rows'],0)
                self.assertNotIn('forward_backward_batch',w.actor.engine.__dict__)
                self.assertIs(w.actor.engine.forward_backward_batch.__func__,canonical)
                for field in ['world','scaler','use_orig_params']:
                    w,c=setup(world=2 if field=='world' else 1)
                    if field=='scaler':w.actor.engine.scaler=object()
                    if field=='use_orig_params':w.actor.engine_config.use_orig_params=False
                    with self.assertRaisesRegex(ValueError,'verl_packing_capability'):
                        cpp.prepare_worker(w,c)
                    self.assertNotIn('forward_backward_batch',w.actor.engine.__dict__)
                    self.assertFalse(cpp._worker_leases)
                for key,value,reason in [('use_kl_loss',True,'verl_packing_kl_loss'),
                        ('loss_agg_mode','seq-mean-token-sum-norm','verl_packing_loss_denominator')]:
                    w,c=setup()
                    w.config.actor[key]=value
                    c=contract(w);c['strategy']='composed_exact'
                    with self.assertRaisesRegex(ValueError,reason):cpp.prepare_worker(w,c)
                    self.assertFalse(cpp._worker_leases)
        finally:
            engine_mod.FSDPEngineWithLMHead.forward_backward_batch=original

    def test_torch_version_unicode_storage_and_ray_target(self):
        class Version(str):
            def __str__(self):raise AssertionError('custom conversion executed')
        prior=DOUBLES.torch.__version__
        DOUBLES.torch.__version__=Version('2.11.0+cpu')
        try:
            cpp.inspect_stack()
        finally:
            DOUBLES.torch.__version__=prior
        traced=fake_module('verl.trainer.main_ppo').TaskRunnerV1.run
        prior=traced.__wrapped__
        traced.__wrapped__=lambda *args:None
        try:
            with self.assertRaisesRegex(ValueError,'verl_wrapper_closure'):cpp.inspect_stack()
        finally:
            traced.__wrapped__=prior
    def setUp(self):
        import os
        from unittest.mock import patch
        self.env=patch.dict(os.environ,AKAVION_MODE='optimize',AKAVION_STRATEGY='old_logprob_reuse',AKAVION_ON_UNAVAILABLE='refuse')
        self.env.start();self.addCleanup(self.env.stop)

    def tearDown(self):
        for key,state in list(cpp._worker_leases.items()):
            # Tests keep strong owner references; release via each test cleanup.
            self.fail('worker lease leaked from test: '+key)

    def test_prepare_error_is_retained_if_cleanup_also_fails(self):
        group=Group([worker()]);obj=trainer(group)
        def prepare(value):raise ValueError('synthetic_prepare_failure')
        def release(value):raise ValueError('synthetic_cleanup_failure')
        group.akavion_prepare=prepare;group.akavion_release=release
        with self.assertRaisesRegex(ValueError,'synthetic_cleanup_failure') as caught:
            cpp.initialize_trainer(obj)
        self.assertIsInstance(caught.exception.__cause__,ValueError)
        self.assertEqual(str(caught.exception.__cause__),'synthetic_prepare_failure')

    def test_cleanup_existing_cause_is_retained(self):
        group=Group([worker()]);obj=trainer(group)
        def prepare(value):raise ValueError('synthetic_prepare_failure')
        def release(value):
            try:raise RuntimeError('synthetic_cleanup_inner')
            except RuntimeError as inner:raise ValueError('synthetic_cleanup_failure') from inner
        group.akavion_prepare=prepare;group.akavion_release=release
        with self.assertRaisesRegex(ValueError,'synthetic_cleanup_failure') as caught:
            cpp.initialize_trainer(obj)
        inner=caught.exception.__cause__
        self.assertIsInstance(inner,RuntimeError)
        self.assertEqual(str(inner),'synthetic_cleanup_inner')
        self.assertEqual(str(inner.__cause__),'synthetic_prepare_failure')

    def test_all_rank_readiness_and_rollback(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ,AKAVION_MODE='optimize',AKAVION_STRATEGY='old_logprob_reuse',AKAVION_ON_UNAVAILABLE='baseline'):
            for corrupt in [False,True]:
                group=Group([worker(0,2),worker(1,2)]);group.corrupt=corrupt
                originals=[w.actor.loss_fn for w in group.workers]
                obj=trainer(group)
                status=cpp.initialize_trainer(obj)
                self.assertEqual(status['status'],'baseline' if corrupt else 'worker_hooks_ready')
                cpp.release_trainer(obj)
                self.assertEqual([w.actor.loss_fn for w in group.workers],originals)
                self.assertFalse(cpp._worker_leases)

    def test_driver_skip_worker_update_and_cleanup(self):
        import os
        from unittest.mock import patch
        with patch.dict(os.environ,AKAVION_MODE='optimize',AKAVION_STRATEGY='old_logprob_reuse',AKAVION_ON_UNAVAILABLE='refuse'):
            w=worker();original=w.actor.loss_fn;group=Group([w]);obj=trainer(group)
            store=Store(group)
            cpp.initialize_trainer(obj)
            value=obj._step_once({}, {}, 2)
            self.assertEqual(group.baseline_calls,0)
            self.assertEqual(store.writes,[{'old_log_probs'},{'ref_log_prob'},{'advantages','returns'}])
            self.assertEqual(len({id(meta) for meta in store.outputs}),3)
            # Ref uses the original metadata, advantage replaces it. Native
            # update re-attaches only its own lease/keys/partition/generation.
            self.assertIs(value,store.outputs[-1])
            self.assertNotIn('akavion_verl_generation',value.extra_info)
            self.assertEqual(w.actor.engine.events,['zero','forward','step'])
            self.assertEqual(PADDED_OLD[-1].rows,[[99,10],[99,30]])
            self.assertTrue(PADDED_OLD[-1].detached)
            self.assertTrue(math.isnan(store.fields['old_log_probs'].rows[0][0]))
            cpp.release_trainer(obj)
            self.assertIs(w.actor.loss_fn,original)
            status=bridge.status(obj)
            self.assertEqual(status['optimized_updates'],1)
            self.assertEqual(status['skipped_forwards'],1)
            self.assertEqual(status['status'],'released')
            self.assertEqual(status['strategy'],'old_logprob_reuse')
            self.assertFalse(cpp._worker_leases)

    def test_running_updates_do_not_read_compile_or_resnapshot_sources(self):
        from unittest.mock import patch
        group=Group([worker()]);obj=trainer(group);store=Store(group)
        cpp.initialize_trainer(obj)
        def forbidden(*args,**kwargs):
            raise AssertionError('deep validation reached the training path')
        try:
            with patch.object(Path,'read_bytes',forbidden), patch('builtins.compile',forbidden), \
                    patch.object(DenseModel,'named_modules',forbidden), \
                    patch.object(type(group.workers[0].actor.engine.model_config.hf_config),'to_dict',forbidden):
                obj._step_once({}, {}, 2)
                obj.global_steps+=1
                obj._step_once({}, {}, 2)
            self.assertEqual(group.workers[0].actor.engine.events,
                             ['zero','forward','step','zero','forward','step'])
            cpp.release_trainer(obj)
            status=bridge.status(obj)
            self.assertEqual(status['optimized_updates'],2)
            self.assertEqual(status['skipped_forwards'],2)
            self.assertEqual(status['verification_policy'],'startup_only_v2')
        finally:
            if cpp._worker_leases:cpp.release_trainer(obj)

    def test_bad_balanced_cardinality_falls_back_before_sentinel(self):
        import os
        from unittest.mock import patch
        writes=[];tq=fake_module('transfer_queue',Path(__file__))
        tq.kv_batch_put=lambda **kwargs:writes.append(kwargs)
        with patch.dict(os.environ,AKAVION_MODE='optimize',AKAVION_STRATEGY='old_logprob_reuse',AKAVION_ON_UNAVAILABLE='baseline'):
            w=worker();original=w.actor.loss_fn;group=Group([w]);obj=trainer(group)
            group.fail_baseline=True
            cpp.initialize_trainer(obj)
            base=DOUBLES.verl.trainer.ppo.v1.trainer_base.PPOTrainer
            baseline=types.MethodType(base._compute_old_log_prob,obj)
            with self.assertRaisesRegex(RuntimeError,'synthetic Baseline forward reached'):
                cpp.old_log_prob(obj,Meta(rows=3),{},baseline)
            self.assertEqual(group.baseline_calls,1)
            self.assertFalse(writes)
            self.assertIs(w.actor.loss_fn,original)
            self.assertEqual(cpp.runtime_status(obj)['status'],'poisoned')
            self.assertEqual(cpp.runtime_status(obj)['strategy'],'baseline')
            cpp.release_trainer(obj)

    def test_pickle(self):
        fn=functools.partial(bridge.loss,lease_id='a'*32)
        again=pickle.loads(pickle.dumps(fn))
        self.assertIs(again.func,bridge.loss)
        self.assertEqual(again.keywords,fn.keywords)

    def test_sync_registry_constructor_loader_and_checkpoint_paths(self):
        import os
        from unittest.mock import patch
        base=DOUBLES.verl.trainer.ppo.v1.trainer_base
        sync=DOUBLES.verl.trainer.ppo.v1.trainer_sync.PPOTrainerSync
        tq=fake_module('transfer_queue',Path(__file__))
        for mode,unavailable in [('off',False),('baseline',False),('observe',False),('optimize',False),('optimize',True)]:
            for failing in [False,True]:
                group=Group([worker()]);Store(group)
                cfg=trainer(group).config
                if unavailable:cfg.actor_rollout_ref.actor.ppo_epochs=2
                before=copy.deepcopy(cfg)
                records=[];prompts=[];checkpoint_checks=[]
                base._tq_supports_checkpoint=lambda:checkpoint_checks.append(True) or True
                tq.kv_batch_put=lambda **kwargs:prompts.append(kwargs) or Meta()
                group.load_checkpoint=lambda **kwargs:None
                def init(obj):
                    obj.actor_rollout_wg=group;obj.global_steps=1
                def fit(obj):
                    records.append(obj)
                    with self.assertRaisesRegex(ValueError,'verl_registry_busy'):
                        cpp.run_task_runner(cfg,bridge.register())
                    self.assertEqual(obj.trainer_mode,'sync')
                    self.assertIs(type(obj.replay_buffer),base.ReplayBuffer)
                    self.assertEqual(obj.replay_buffer.kwargs['gen_batch_size'],2)
                    self.assertIs(obj.replay_buffer.kwargs['trainer_config'],cfg.trainer.v1.sync)
                    self.assertEqual(obj.train_dataloader.kwargs['batch_size'],2)
                    self.assertEqual(obj._reissue_inflight_prompts('train'),0)
                    obj._load_checkpoint()
                    obj.agent_loop_manager=types.SimpleNamespace(generate_sequences=lambda value:None)
                    obj._submit_batch_to_rollout(TD({'uid':Meta().keys,'prompts':Nested([[1],[1]])}))
                    if failing:raise RuntimeError('source-shaped fit failure')
                sync.init_extra=init;sync.fit_extra=fit
                try:
                    with patch.dict(os.environ,AKAVION_MODE=mode,AKAVION_ON_UNAVAILABLE='baseline'),patch.object(base.os.path,'exists',return_value=False):
                        if failing:
                            with self.assertRaisesRegex(RuntimeError,'source-shaped fit failure'):
                                cpp.run_task_runner(cfg,bridge.register())
                        else:
                            status=cpp.run_task_runner(cfg,bridge.register())
                            self.assertEqual(status['status'],'released')
                            self.assertEqual(status['optimized_updates'],0)
                    self.assertIs(base.TRAINER_REGISTRY['sync'],sync)
                    self.assertEqual(cfg,before)
                    self.assertEqual(len(records),1)
                    self.assertEqual(checkpoint_checks,[])
                    self.assertEqual(len(prompts),1)
                    self.assertNotIn('fields',prompts[0])
                    self.assertFalse(cpp._worker_leases)
                finally:
                    sync.init_extra=None;sync.fit_extra=None

    def test_warmup_and_mixed_history(self):
        group=Group([worker()]);obj=trainer(group);store=Store(group)
        cpp.initialize_trainer(obj)
        obj._step_once({}, {}, 2)
        obj.global_steps=2;obj.config.trainer.critic_warmup=3
        obj._step_once({}, {}, 2)
        self.assertEqual(group.baseline_calls,1)
        self.assertEqual(cpp.runtime_status(obj)['optimized_updates'],1)
        cpp.release_trainer(obj)
        status=bridge.status(obj)
        self.assertEqual(status['status'],'released_mixed')
        self.assertEqual(status['strategy'],'mixed')
        self.assertEqual(status['skipped_forwards'],1)
        self.assertEqual(status['baseline_forwards'],1)

    def test_unknown_wraps_and_deep_copied_model_projection(self):
        original=DOUBLES.losses.ppo_loss
        @functools.wraps(original)
        def wrapper(*args,**kwargs):return original(*args,**kwargs)
        DOUBLES.losses.ppo_loss=wrapper
        try:
            w=worker()
            with self.assertRaisesRegex(ValueError,'verl_unknown_wrapper'):cpp.prepare_worker(w,contract(w))
            self.assertFalse(cpp._worker_leases)
        finally:DOUBLES.losses.ppo_loss=original
        w=worker();w.actor.engine.module.config=copy.deepcopy(w.actor.engine.model_config.hf_config)
        self.assertIsNot(w.actor.engine.module.config,w.actor.engine.model_config.hf_config)
        cpp.prepare_worker(w,contract(w));cpp.release_worker(w,'a'*32)
        w.actor.engine.module.config.values['attention_dropout']=0.1
        with self.assertRaisesRegex(ValueError,'verl_model_config_projection'):cpp.prepare_worker(w,contract(w))

    def test_known_wrapper_code_and_closure_are_checked(self):
        mod=fake_module('verl.single_controller.base.decorator')
        original=DOUBLES.workers.ActorRolloutRefWorker.set_loss_fn
        wrapper_code=code(SOURCE_ROOT,'verl/single_controller/base/decorator.py','register.<locals>.decorator.<locals>.inner')
        def wrapped(fn):
            values={'func':fn,'materialize_futures':False}
            result=types.FunctionType(wrapper_code,mod.__dict__,closure=tuple(types.CellType(values[name]) for name in wrapper_code.co_freevars))
            return functools.update_wrapper(result,fn)
        w=worker();known=wrapped(original)
        w.set_loss_fn=types.MethodType(known,w)
        cpp.prepare_worker(w,contract(w));cpp.release_worker(w,'a'*32)
        w=worker();forged=wrapped(original)
        forged.__closure__[wrapper_code.co_freevars.index('func')].cell_contents=lambda *args:None
        w.set_loss_fn=types.MethodType(forged,w)
        with self.assertRaisesRegex(ValueError,'verl_wrapper_closure'):cpp.prepare_worker(w,contract(w))

    def test_worker_busy_release_owner_replacement_and_reentrant_loss(self):
        # Arbitrary Python reached by original loss can re-enter native code.
        # A strong C++ owner must survive even removal of all public owners.
        for action in ['release','owner','registry','loss_recursion','thread']:
            w=worker();cpp.prepare_worker(w,contract(w));cpp.arm_worker(w,'a'*32,1,2)
            held=w._akavion_worker_state
            errors=[]
            def injected():
                if action=='release':
                    with self.assertRaisesRegex(ValueError,'verl_reentrant_lease'):cpp.release_worker(w,'a'*32)
                elif action=='owner':w._akavion_worker_state=None
                elif action=='registry':cpp._worker_leases.clear()
                elif action=='loss_recursion':
                    with self.assertRaisesRegex(ValueError,'verl_reentrant_lease'):
                        w.actor.loss_fn(model_output={'log_probs':Nested([[99,10,20],[99,30,40]])},data=batch())
                elif action=='thread':
                    import threading
                    def release():
                        try:cpp.release_worker(w,'a'*32)
                        except ValueError as exc:errors.append(str(exc))
                    thread=threading.Thread(target=release);thread.start();thread.join()
                    self.assertEqual(errors,['verl_reentrant_lease'])
            TD.on_pad=injected
            try:
                if action in ['owner','registry']:
                    expected='verl_worker_owner_changed'
                    with self.assertRaisesRegex(ValueError,expected):
                        cpp.update_worker(w,batch(),w.update_actor)
                else:cpp.update_worker(w,batch(),w.update_actor)
            finally:
                TD.on_pad=None
                w._akavion_worker_state=held
                # Cleanup can recover from a missing registry via worker owner.
                cpp.release_worker(w,'a'*32)

    def test_driver_reentrant_release_and_metadata_identity(self):
        group=Group([worker()]);obj=trainer(group);Store(group)
        cpp.initialize_trainer(obj)
        base=DOUBLES.verl.trainer.ppo.v1.trainer_base.PPOTrainer
        value=obj._compute_old_log_prob(Meta(),{})
        value.extra_info={};value.keys=list(reversed(value.keys))
        try:
            with self.assertRaisesRegex(ValueError,'verl_batch_identity'):
                obj._update_actor(value,{})
            self.assertEqual(group.workers[0].actor.engine.events,[])
        finally:cpp.release_trainer(obj)
        group=Group([worker()]);obj=trainer(group);store=Store(group)
        cpp.initialize_trainer(obj)
        put=store.put
        def reenter(**kwargs):
            if set(kwargs.get('fields',{}))=={'old_log_probs'}:
                with self.assertRaisesRegex(ValueError,'verl_reentrant_lease'):cpp.release_trainer(obj)
            return put(**kwargs)
        fake_module('transfer_queue').kv_batch_put=reenter
        obj._step_once({}, {}, 2)
        cpp.release_trainer(obj)

    def test_control_exceptions_are_preserved_and_cleanup_can_retry(self):
        for error in [KeyboardInterrupt,SystemExit,MemoryError]:
            group=Group([worker()]);obj=trainer(group);store=Store(group)
            cpp.initialize_trainer(obj)
            original_get=store.get
            def fail(**kwargs):raise error('explicit source-shaped interrupt')
            fake_module('transfer_queue').kv_batch_get=fail
            try:
                with self.assertRaises(error):obj._compute_old_log_prob(Meta(),{})
                self.assertEqual(cpp.runtime_status(obj)['status'],'poisoned')
                self.assertEqual(group.baseline_calls,0)
            finally:
                fake_module('transfer_queue').kv_batch_get=original_get
                cpp.release_trainer(obj)
                status=cpp.runtime_status(obj)
                self.assertTrue(status['released'])
                self.assertTrue(status['poisoned'])
                self.assertEqual(status['strategy'],'old_logprob_reuse')
                self.assertEqual(status['optimized_updates'],0)

    def test_trainer_attribute_replacement_retains_cleanup_owner(self):
        group=Group([worker()]);obj=trainer(group);store=Store(group)
        cpp.initialize_trainer(obj);held=obj._akavion_verl_state
        def replace(**kwargs):
            obj._akavion_verl_state=None
            return store.get(**kwargs)
        fake_module('transfer_queue').kv_batch_get=replace
        try:
            with self.assertRaisesRegex(ValueError,'verl_trainer_owner_changed'):
                obj._compute_old_log_prob(Meta(),{})
            self.assertEqual(cpp.runtime_status(obj)['status'],'poisoned')
            self.assertFalse(group.workers[0].actor.engine.events)
            cpp.release_trainer(obj)
            self.assertFalse(cpp._worker_leases)
        finally:obj._akavion_verl_state=held

    def test_loss_interrupt_and_fit_cleanup_preserve_control_exception(self):
        sync=DOUBLES.verl.trainer.ppo.v1.trainer_sync.PPOTrainerSync
        for error in [KeyboardInterrupt,SystemExit,MemoryError]:
            group=Group([worker()]);obj=trainer(group);Store(group)
            cpp.initialize_trainer(obj)
            original_release=group.akavion_release
            def fail():raise error('explicit loss callback interrupt')
            def fit(current):return current._step_once({}, {}, 2)
            def failed_release(token):raise RuntimeError('explicit RPC cleanup failure')
            sync.fit_extra=fit;TD.on_pad=fail
            group.akavion_release=failed_release
            try:
                with self.assertRaises(error):obj.fit()
                self.assertEqual(cpp.runtime_status(obj)['status'],'poisoned')
                self.assertTrue(cpp._worker_leases)
                self.assertNotIn('step',group.workers[0].actor.engine.events)
            finally:
                sync.fit_extra=None;TD.on_pad=None
                group.akavion_release=original_release
                cpp.release_trainer(obj)

    def test_prepare_restoration_failure_retains_poisoned_owner(self):
        w=worker();actor_type=type(w.actor)
        original_loss=w.actor.loss_fn
        # Code-source checking rejects patched setters before install. Instead
        # use actor attribute assignment to fail INSIDE the pinned setter body.
        class FailingActor(actor_type):
            failures=2
            def __setattr__(self,key,value):
                if key=='loss_fn' and hasattr(self,'loss_fn') and self.failures:
                    object.__setattr__(self,'failures',self.failures-1)
                    if self.failures==1:object.__setattr__(self,key,value)
                    raise RuntimeError('source-shaped setter failure')
                object.__setattr__(self,key,value)
        w.actor.__class__=FailingActor
        with self.assertRaisesRegex(RuntimeError,'source-shaped setter failure'):cpp.prepare_worker(w,contract(w))
        self.assertEqual(len(cpp._worker_leases),1)
        self.assertIsNot(w.actor.loss_fn,original_loss)
        with self.assertRaisesRegex(ValueError,'verl_poisoned_lease'):cpp.arm_worker(w,'a'*32,1,2)
        cpp.release_worker(w,'a'*32)
        self.assertIs(w.actor.loss_fn,original_loss)

    def test_missing_actor_environment_and_unknown_cleanup_refuse(self):
        import os
        from unittest.mock import patch
        w=worker();original=w.actor.loss_fn
        with patch.dict(os.environ,AKAVION_MODE='baseline'):
            with self.assertRaisesRegex(ValueError,'verl_worker_mode_unavailable'):cpp.prepare_worker(w,contract(w))
        self.assertIs(w.actor.loss_fn,original)
        with self.assertRaisesRegex(ValueError,'verl_cleanup_unknown_owner'):cpp.release_worker(w,'a'*32)

    def test_actor_thread_update_and_nested_loss(self):
        import threading
        w=worker();cpp.prepare_worker(w,contract(w));cpp.arm_worker(w,'a'*32,1,2)
        errors=[]
        def update():
            try:cpp.update_worker(w,batch(),w.update_actor)
            except BaseException as error:errors.append(error)
        thread=threading.Thread(target=update);thread.start();thread.join()
        try:
            self.assertEqual(errors,[])
            self.assertEqual(w.actor.engine.events,['zero','forward','step'])
        finally:cpp.release_worker(w,'a'*32)

    def test_real_source_nested_loss_and_release(self):
        w=worker(); original=w.actor.loss_fn
        report=cpp.prepare_worker(w,contract(w))
        self.assertEqual(report['rank'],0)
        try:
            cpp.arm_worker(w,'a'*32,1,2)
            data=batch(); model={'log_probs':Nested([[99,10,20],[99,30,40]])}
            before=w.actor.loss_fn
            result=cpp.update_worker(w,data,w.update_actor)
            self.assertIsNone(result)
            self.assertEqual(w.actor.engine.events,['zero','forward','step'])
            self.assertEqual(PADDED_OLD[-1].rows,[[99,10],[99,30]])
            self.assertTrue(PADDED_OLD[-1].detached)
            self.assertTrue(math.isnan(data['old_log_probs'].rows[0][0]))
            self.assertIs(w.actor.loss_fn,before)
        finally: cpp.release_worker(w,'a'*32)
        self.assertIs(w.actor.loss_fn,original)

    def test_fail_before_update_on_invalid_live_protocol(self):
        for mutation in ['missing_marker','loss','replay']:
            w=worker();cpp.prepare_worker(w,contract(w));cpp.arm_worker(w,'a'*32,1,2)
            data=batch(); called=[]
            if mutation=='missing_marker': del data['akavion_verl_generation']
            replacement=w.actor.loss_fn
            if mutation=='loss': w.actor.loss_fn=lambda **kwargs:None
            if mutation=='replay': data['akavion_verl_generation']['generation']=0
            try:
                with self.assertRaisesRegex(ValueError,'verl_'):
                    cpp.update_worker(w,data,w.update_actor)
                self.assertEqual(called,[])
                self.assertEqual(w.actor.engine.events,[])
            finally:
                if mutation=='loss':w.actor.loss_fn=replacement
                cpp.release_worker(w,'a'*32)

    def test_unknown_model_and_type_refuse_without_install(self):
        w=worker();original=w.actor.loss_fn
        w.actor.engine.model_config.trust_remote_code=True
        with self.assertRaisesRegex(ValueError,'verl_custom_model'):cpp.prepare_worker(w,contract(w))
        self.assertIs(w.actor.loss_fn,original)
        self.assertFalse(cpp._worker_leases)
        for val in [True,-1,1.0,2**65]:
            w=worker();w.rank=val
            if type(val) is int and (val < 0 or val > 2**64-1):
                with self.assertRaises(OverflowError):cpp.prepare_worker(w,contract(w))
            else:
                with self.assertRaisesRegex(ValueError,'verl_'):cpp.prepare_worker(w,contract(w))
            self.assertFalse(cpp._worker_leases)

    def test_unfused_witness_elision_old_logprob_runs_before_arm(self):
        import os
        from unittest.mock import patch
        engine_mod=sys.modules['verl.workers.engine.fsdp.transformer_impl']
        original_fb=worker().actor.engine.__class__.forward_backward_batch
        original_fs=getattr(engine_mod.FSDPEngineWithLMHead,'forward_step',None)
        canonical=upstream(engine_mod.__name__,'FSDPEngine.forward_backward_batch')
        engine_mod.FSDPEngineWithLMHead.forward_backward_batch=canonical
        engine_mod.FSDPEngineWithLMHead.forward_step=lambda self_eng,mb,loss_function,forward_only:(0.0,{'loss':0.0})
        engine_mod.tu=sys.modules['verl.utils.tensordict_utils']
        engine_mod.get_device_id=lambda:'cpu'
        torch_mod=sys.modules['torch']
        orig_dist=getattr(torch_mod,'distributed',None)
        orig_no_grad=getattr(torch_mod,'no_grad',None)
        torch_mod.distributed=types.SimpleNamespace(all_reduce=lambda *a,**k:None,ReduceOp=types.SimpleNamespace(SUM='sum'))
        torch_mod.no_grad=nullcontext
        engine_mod.torch=torch_mod
        engine_mod.nullcontext=nullcontext
        engine_mod.prepare_micro_batches=lambda data,**kw:([data],None)
        engine_mod.postprocess_batch_func=lambda output_lst,indices,data:output_lst
        orig_Class=DOUBLES.workers.ActorRolloutRefWorker
        try:
            env=dict(
                AKAVION_MODE='optimize',
                AKAVION_STRATEGY='configured_schedule',
                AKAVION_ON_UNAVAILABLE='refuse',
                AKAVION_RESCORE_FUSION='0',
                AKAVION_ROW_PACKING='0',
                AKAVION_WITNESS_ELISION='1',
                AKAVION_FAST_WEIGHT_SYNC='0',
            )
            with patch.dict(os.environ,**env):
                w=worker()
                w.actor.engine.scaler=None
                w.actor.engine.ulysses_sequence_parallel_size=1
                w.actor.engine.get_data_parallel_group=lambda:None
                w.actor.engine_config.use_orig_params=True
                group=Group([w]);obj=trainer(group);store=Store(group)
                obj.total_training_steps=2
                obj.config.actor_rollout_ref.actor.use_kl_loss=False
                w.config.actor.use_kl_loss=False
                w.actor.loss_fn.keywords['config'].use_kl_loss=False
                cpp.initialize_trainer(obj)
                forward_only_calls=[]
                orig_compute=group.compute_log_prob
                def compute_with_engine_forward(meta):
                    lease_id=w.actor.engine.forward_backward_batch.keywords['lease_id']
                    b=batch()
                    b['loss_mask']=types.SimpleNamespace(sum=lambda:types.SimpleNamespace(to=lambda dev:types.SimpleNamespace(item=lambda:4)))
                    res=cpp.engine_batch(b,None,True,lease_id)
                    self.assertEqual(res,[{'loss':0.0}])
                    forward_only_calls.append(True)
                    return orig_compute(meta)
                group.compute_log_prob=compute_with_engine_forward
                base=DOUBLES.verl.trainer.ppo.v1.trainer_base.PPOTrainer
                baseline_old=types.MethodType(base._compute_old_log_prob,obj)
                out_meta=cpp.old_log_prob(obj,Meta(),{},baseline_old)
                self.assertEqual(forward_only_calls,[True])
                self.assertEqual(out_meta.extra_info['akavion_verl_generation']['fused'],False)
                status=cpp.runtime_status(obj)
                self.assertEqual(status['baseline_forwards'],1)
                self.assertEqual(status['skipped_forwards'],0)
                cpp.release_trainer(obj)
                self.assertFalse(cpp._worker_leases)
        finally:
            if orig_dist is not None:torch_mod.distributed=orig_dist
            if orig_no_grad is not None:torch_mod.no_grad=orig_no_grad
            if original_fs is not None:engine_mod.FSDPEngineWithLMHead.forward_step=original_fs
            elif hasattr(engine_mod.FSDPEngineWithLMHead,'forward_step'):delattr(engine_mod.FSDPEngineWithLMHead,'forward_step')
            engine_mod.FSDPEngineWithLMHead.forward_backward_batch=original_fb
            DOUBLES.workers.ActorRolloutRefWorker=orig_Class

    def test_source_method_patch_refused(self):
        original=DOUBLES.losses.ppo_loss
        DOUBLES.losses.ppo_loss=lambda **kwargs:None
        try:
            w=worker()
            with self.assertRaisesRegex(ValueError,'verl_loaded_method'):cpp.prepare_worker(w,contract(w))
            self.assertFalse(cpp._worker_leases)
        finally:DOUBLES.losses.ppo_loss=original
        group=Group([worker()]);obj=trainer(group);store=Store(group)
        original_advantage=obj._compute_advantage
        @functools.wraps(original_advantage)
        def custom_advantage(*args,**kwargs):return original_advantage(*args,**kwargs)
        obj._compute_advantage=custom_advantage
        try:
            with self.assertRaisesRegex(ValueError,'verl_unknown_wrapper'):
                cpp.initialize_trainer(obj)
            self.assertEqual(store.writes,[])
            self.assertEqual(group.workers[0].actor.engine.events,[])
        finally:cpp.release_trainer(obj)

    def test_bridge_loaded_callable_patch_refuses_before_worker_install(self):
        original=bridge.loss
        bridge.loss=lambda *args,**kwargs:None
        try:
            w=worker()
            with self.assertRaisesRegex(ValueError,'verl_loaded_method'):
                cpp.prepare_worker(w,contract(w))
            self.assertFalse(cpp._worker_leases)
        finally:
            bridge.loss=original

    def test_weight_digest_batched_finiteness_check(self):
        import types
        torch_mod = DOUBLES.torch
        orig_no_grad = getattr(torch_mod, 'no_grad', None)
        orig_isfinite = getattr(torch_mod, 'isfinite', None)
        orig_cat = getattr(torch_mod, 'cat', None)
        orig_uint8 = getattr(torch_mod, 'uint8', None)

        class _NoGrad:
            def __enter__(self): return None
            def __exit__(self, *a): return False

        class _Buf:
            def __init__(self, vals):
                self._vals = list(vals)
                self.dtype = 'float32'
                self.shape = (len(self._vals),)
                self.device = 'cpu'
                self.requires_grad = True
            def detach(self): return self
            def numel(self): return len(self._vals)
            def untyped_storage(self): return types.SimpleNamespace(size=lambda: len(self._vals) * 4)
            def contiguous(self): return self
            def view(self, *_a): return self
            def cpu(self): return self
            def numpy(self):
                import struct
                raw = b''.join(struct.pack('<f', float(v)) for v in self._vals)
                return types.SimpleNamespace(tobytes=lambda: raw)

        class _Check:
            def __init__(self, ok, device='cuda:0'):
                self._ok = bool(ok)
                self.device = device
            def all(self): return self
            def reshape(self, *_a): return self
            def cpu(self): return _Check(self._ok, device='cpu')
            def __bool__(self): return self._ok

        torch_mod.no_grad = lambda: _NoGrad()
        torch_mod.uint8 = 'uint8'
        torch_mod.isfinite = lambda t: _Check(all(v == v and abs(v) != float('inf') for v in t._vals))
        torch_mod.cat = lambda items: (
            _Check(all(bool(x) for x in items))
            if items and isinstance(items[0], _Check)
            else _Buf([v for it in items for v in it._vals])
        )
        try:
            bridge. _REGISTERED = None
            cls = bridge.register()
            # Retrieve AkavionWorker via a fake trainer's configure_workers or closure
            worker_fn = next(
                c.cell_contents for c in cls._init_resource_pool_mgr.__closure__
                if getattr(c.cell_contents, '__name__', '') == 'AkavionWorker'
            )
            fake_mod = types.SimpleNamespace(
                named_parameters=lambda: [('lora_A', _Buf([1.0, 2.0])), ('lora_B', _Buf([0.0, -1.0]))]
            )
            fake_self = types.SimpleNamespace(
                actor=types.SimpleNamespace(engine=types.SimpleNamespace(module=fake_mod)),
                config=types.SimpleNamespace(
                    model={'lora_rank': 16},
                    rollout={'free_cache_engine': True},
                ),
            )
            ok, digest1, lora_mode, free_cache = worker_fn.akavion_weight_digest(fake_self)
            self.assertTrue(ok)
            self.assertEqual(len(digest1), 64)
            self.assertTrue(lora_mode)
            self.assertTrue(free_cache)
            ok_skip, digest_skip, _, _ = worker_fn.akavion_weight_digest(fake_self, True)
            self.assertTrue(ok_skip)
            self.assertEqual(digest_skip, '')

            fake_mod_nan = types.SimpleNamespace(
                named_parameters=lambda: [('lora_A', _Buf([1.0, float('nan')]))]
            )
            fake_self_nan = types.SimpleNamespace(
                actor=types.SimpleNamespace(engine=types.SimpleNamespace(module=fake_mod_nan)),
                config=fake_self.config,
            )
            ok_nan, _, _, _ = worker_fn.akavion_weight_digest(fake_self_nan)
            self.assertFalse(ok_nan)

            # Verify Full-FT skips speculative SHA-256 on both on_init_end and zero-grad on_step_end,
            # while LoRA adapter mode hashes on zero-grad steps to earn stationary skips.
            orig_fws = getattr(bridge._cpp, 'fast_weight_sync_enabled', None)
            orig_rec = getattr(bridge._cpp, 'record_weight_sync', None)
            import sys as _sys
            from contextlib import contextmanager as _cm
            fake_debug = types.ModuleType('verl.utils.debug')
            @_cm
            def _marked_timer(*_a, **_kw):
                yield
            fake_debug.marked_timer = _marked_timer
            saved_debug = _sys.modules.get('verl.utils.debug')
            _sys.modules['verl.utils.debug'] = fake_debug
            try:
                recorded_events = []
                bridge._cpp.fast_weight_sync_enabled = lambda _tr: True
                bridge._cpp.record_weight_sync = lambda _tr, ev: recorded_events.append(ev)

                for is_lora in (False, True):
                    recorded_events.clear()
                    skip_flags = []
                    def _wg_digest(skip_hash=False, _lora=is_lora):
                        skip_flags.append(bool(skip_hash))
                        return [(True, '' if skip_hash else 'a' * 64, _lora, False)]

                    fake_trainer = object.__new__(cls)
                    fake_trainer.config = types.SimpleNamespace(
                        trainer={'resume_mode': 'disable'},
                        actor_rollout_ref=types.SimpleNamespace(
                            model={'lora_rank': 16 if is_lora else 0},
                            rollout={'load_format': 'dummy', 'name': 'vllm', 'free_cache_engine': False},
                            actor={'strategy': 'megatron', 'megatron': {}},
                        ),
                    )
                    fake_trainer.actor_rollout_wg = types.SimpleNamespace(akavion_weight_digest=_wg_digest)
                    fake_trainer.checkpoint_manager = types.SimpleNamespace(
                        update_weights=lambda _s: None,
                        wake_up_replicas=lambda: None,
                        resume_kv_cache_replicas=lambda: None,
                    )
                    fake_trainer.timing_raw = {}
                    fake_trainer.global_steps = 1
                    # Dummy super().on_init_end
                    orig_base_init = cls.__bases__[0].on_init_end if hasattr(cls.__bases__[0], 'on_init_end') else None
                    cls.__bases__[0].on_init_end = lambda _s: None
                    try:
                        cls.on_init_end(fake_trainer)
                    finally:
                        if orig_base_init is None:
                            delattr(cls.__bases__[0], 'on_init_end')
                        else:
                            cls.__bases__[0].on_init_end = orig_base_init

                    # Step 1: zero gradient norm (_akv_step_known_mutated = False)
                    fake_trainer._akv_step_known_mutated = False
                    cls.on_step_end(fake_trainer)
                    # Step 2: positive gradient norm (_akv_step_known_mutated = True)
                    fake_trainer.global_steps = 2
                    fake_trainer._akv_step_known_mutated = True
                    cls.on_step_end(fake_trainer)

                    if not is_lora:
                        self.assertEqual(skip_flags, [True, True, True])
                        self.assertEqual(recorded_events, ['executed', 'executed', 'executed'])
                    else:
                        self.assertEqual(skip_flags, [False, False, True])
                        self.assertEqual(recorded_events, ['executed', 'stationary_skipped', 'executed'])
            finally:
                if saved_debug is None:
                    _sys.modules.pop('verl.utils.debug', None)
                else:
                    _sys.modules['verl.utils.debug'] = saved_debug
                if orig_fws is not None:
                    bridge._cpp.fast_weight_sync_enabled = orig_fws
                if orig_rec is not None:
                    bridge._cpp.record_weight_sync = orig_rec
        finally:
            for attr, orig in [('no_grad', orig_no_grad), ('isfinite', orig_isfinite),
                               ('cat', orig_cat), ('uint8', orig_uint8)]:
                if orig is None and hasattr(torch_mod, attr):
                    delattr(torch_mod, attr)
                elif orig is not None:
                    setattr(torch_mod, attr, orig)


if __name__=='__main__':unittest.main()
